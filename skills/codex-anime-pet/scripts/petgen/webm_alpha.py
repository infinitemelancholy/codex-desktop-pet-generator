"""Attach the lossless VP9 alpha from this exporter's companion WebM."""

from dataclasses import dataclass
from mmap import ACCESS_READ, mmap
import subprocess

from .windows_paths import native

ALPHA_VIDEO_FILTER = ('[0:v]split[color][alpha];[color]format=yuv420p[yuv];'
                       '[alpha]alphaextract,split[mask][opacity];[yuv][mask]alphamerge[packed];'
                       '[opacity]scale=in_range=pc:out_range=pc,format=yuv420p[plane]')


# Element IDs and Block layout in RFC 9559. The codec-defined addition 1
# carries the VP9 alpha frame in the WebM produced by FFmpeg's libvpx wrapper.
_SEGMENT = 0x18538067
_INFO = 0x1549A966
_TRACKS = 0x1654AE6B
_CLUSTER = 0x1F43B675
_GROUP = 0xA0
_BLOCK = 0xA1
_SIMPLE = 0xA3
_ADDITIONS = 0x75A1
_MORE = 0xA6
_ADDITIONAL_ID = 0xEE
_ADDITIONAL = 0xA5
_CRC = 0xBF
# FFmpeg regenerates SeekHead and Cues after additions change block offsets.
_DROP_INDEX = {0x114D9B74, 0x1C53BB6B, _CRC}
VP9_OUTPUT = ('-c:v', 'libvpx-vp9', '-b:v', '0', '-deadline', 'good', '-cpu-used', '5',
              '-row-mt', '1', '-auto-alt-ref', '0', '-g', '60')
LOSSLESS_PLANE = ('-pix_fmt', 'yuv420p', '-lossless', '1', '-color_range', 'pc')


@dataclass(frozen=True)
class _Element:
    tag: int
    start: int
    data: int
    end: int


def _vint(data, at, end, *, identifier=False):
    if at >= end or not data[at]:
        raise ValueError('Invalid WebM variable-length integer')
    length = 9 - data[at].bit_length()
    if at + length > end or (identifier and length > 4):
        raise ValueError('Truncated WebM variable-length integer')
    raw = int.from_bytes(data[at:at+length], 'big')
    return (raw if identifier else raw ^ (1 << (7 * length))), length


def _elements(data, start, end):
    while start < end:
        tag, id_length = _vint(data, start, end, identifier=True)
        size, size_length = _vint(data, start+id_length, end)
        payload = start + id_length + size_length
        stop = payload + size
        if size == (1 << (7 * size_length)) - 1:
            if tag != _SEGMENT:
                raise ValueError('Unexpected unknown-size WebM element')
            stop = end
        if stop > end:
            raise ValueError('Truncated WebM element')
        yield _Element(tag, start, payload, stop)
        start = stop


def _children(data, element):
    return _elements(data, element.data, element.end)


def _one(elements, tag):
    matches = [item for item in elements if item.tag == tag]
    if len(matches) != 1:
        raise ValueError(f'Expected one WebM element {tag:#x}')
    return matches[0]


def _unsigned(data, element):
    return int.from_bytes(data[element.data:element.end], 'big')


def _segment(data, *, alpha):
    segment = _one(_elements(data, 0, len(data)), _SEGMENT)
    info = _one(_children(data, segment), _INFO)
    scale = _unsigned(data, _one(_children(data, info), 0x2AD7B1))
    tracks = _one(_children(data, segment), _TRACKS)
    track = _one(_children(data, tracks), 0xAE)
    children = list(_children(data, track))
    if scale != 1_000_000 or _unsigned(data, _one(children, 0x83)) != 1:
        raise ValueError('Expected the exporter’s single VP9 video with millisecond timestamps')
    codec = _one(children, 0x86)
    if data[codec.data:codec.end] != b'V_VP9':
        raise ValueError('Expected VP9 from FFmpeg')
    video = _one(children, 0xE0)
    alpha_mode = [_unsigned(data, item) for item in _children(data, video) if item.tag == 0x53C0]
    if (alpha and alpha_mode != [1]) or (not alpha and alpha_mode):
        raise ValueError('Unexpected mode on the exporter’s VP9 track')
    return segment, _unsigned(data, _one(children, 0xD7))


@dataclass(frozen=True)
class _Packet:
    time: int
    key: bool
    start: int
    end: int


def _packets(data, segment, track):
    for cluster in _children(data, segment):
        if cluster.tag != _CLUSTER:
            continue
        elements = list(_children(data, cluster))
        clock = _unsigned(data, _one(elements, 0xE7))
        for item in elements:
            if item.tag not in (_GROUP, _SIMPLE):
                continue
            block = _one(_children(data, item), _BLOCK) if item.tag == _GROUP else item
            stream, width = _vint(data, block.data, block.end)
            offset = block.data + width
            start = offset + 3
            if (stream != track or start >= block.end or data[offset+2] & 6
                    or (data[start] & 0xF0) != 0x80):
                raise ValueError('Expected an unlaced VP9 profile zero video packet')
            time = clock + int.from_bytes(data[offset:offset+2], 'big', signed=True)
            yield _Packet(time, not (data[start] & 12), start, block.end)


def _header(tag, size):
    width = max(1, (size.bit_length()+6)//7)
    if size == (1 << (7 * width)) - 1:
        width += 1
    return (tag.to_bytes((tag.bit_length()+7)//8, 'big')
            + (size | (1 << (7 * width))).to_bytes(width, 'big'))


def _replace_alpha(data, element, payload):
    additions = _one(_children(data, element), _ADDITIONS)
    more = _one(_children(data, additions), _MORE)
    entries = list(_children(data, more))
    identity = [_unsigned(data, item) for item in entries if item.tag == _ADDITIONAL_ID]
    if identity not in ([], [1]):
        raise ValueError('FFmpeg WebM block does not contain its expected VP9 alpha addition')
    target = _one(entries, _ADDITIONAL)
    parts = b''.join(_header(_ADDITIONAL, len(payload)) + payload if item == target
                     else data[item.start:item.end] for item in entries if item.tag != _CRC)
    inner = _header(_MORE, len(parts)) + parts
    replacement = _header(_ADDITIONS, len(inner)) + inner
    group = b''.join(replacement if item == additions else data[item.start:item.end]
                     for item in _children(data, element) if item.tag != _CRC)
    return _header(_GROUP, len(group)) + group


def _stage_webm(color, alpha, target, frames):
    with (open(native(color), 'rb') as color_file, open(native(alpha), 'rb') as alpha_file,
          mmap(color_file.fileno(), 0, access=ACCESS_READ) as color_data,
          mmap(alpha_file.fileno(), 0, access=ACCESS_READ) as alpha_data):
        color_segment, color_track = _segment(color_data, alpha=True)
        alpha_segment, alpha_track = _segment(alpha_data, alpha=False)
        color_packets = list(_packets(color_data, color_segment, color_track))
        alpha_packets = list(_packets(alpha_data, alpha_segment, alpha_track))
        if (len(color_packets) != frames or len(alpha_packets) != frames
                or [p.time for p in color_packets] != [p.time for p in alpha_packets]):
            raise ValueError('The VP9 color and lossless alpha packet clocks differ')
        if any(color_packet.key and not alpha_packet.key
               for color_packet, alpha_packet in zip(color_packets, alpha_packets, strict=True)):
            return False

        replacement = iter(alpha_packets)
        with open(native(target), 'wb') as output:
            output.write(color_data[:color_segment.start])
            # Unknown size is allowed on this Segment. Clusters have exact sizes.
            output.write(b'\x18\x53\x80\x67\x01\xff\xff\xff\xff\xff\xff\xff')
            for element in _children(color_data, color_segment):
                if element.tag in _DROP_INDEX:
                    continue
                if element.tag != _CLUSTER:
                    output.write(color_data[element.start:element.end])
                    continue
                chunks = []
                for item in _children(color_data, element):
                    if item.tag == _GROUP:
                        alpha_packet = next(replacement)
                        payload = alpha_data[alpha_packet.start:alpha_packet.end]
                        chunks.append(_replace_alpha(color_data, item, payload))
                    elif item.tag not in (_CRC, _SIMPLE):
                        chunks.append(color_data[item.start:item.end])
                    elif item.tag == _SIMPLE:
                        raise ValueError('Expected a VP9 alpha addition on every color frame')
                output.write(_header(_CLUSTER, sum(map(len, chunks))))
                output.writelines(chunks)
            if next(replacement, None) is not None:
                raise ValueError('Expected one VP9 alpha addition per video packet')
        return True


def _run(ffmpeg, args, hidden):
    result = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', *args], capture_output=True, creationflags=hidden)
    if result.returncode:
        raise RuntimeError('FFmpeg could not mux lossless WebM alpha: ' + result.stderr.decode(errors='replace').strip())


def mux_lossless_alpha(ffmpeg, color, alpha, target, *, frames, hidden):
    temporary = target.with_name('alpha-additions.webm')
    if not _stage_webm(color, alpha, temporary, frames):
        # Adaptive color keyframes can diverge from alpha. Recode only the
        # lossless plane and ask FFmpeg to follow the color source keyframes.
        aligned = target.with_name('alpha-aligned.webm')
        graph = ('[0:v]format=yuv420p[color];[1:v]extractplanes=y[alpha];'
                 '[color][alpha]alphamerge,alphaextract,'
                 'scale=in_range=pc:out_range=pc,format=yuv420p[plane]')
        _run(ffmpeg, ['-i', native(color), '-i', native(alpha), '-filter_complex', graph,
                      '-map', '[plane]', '-an', *VP9_OUTPUT, *LOSSLESS_PLANE,
                      '-force_key_frames', 'source', native(aligned)], hidden)
        if not _stage_webm(color, aligned, temporary, frames):
            raise RuntimeError('FFmpeg did not align lossless alpha to the color keyframes')
    _run(ffmpeg, ['-i', native(temporary), '-map', '0:v:0', '-c:v', 'copy', native(target)], hidden)
