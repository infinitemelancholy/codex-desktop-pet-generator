"""Apply registered PNG artwork directly to an existing VRM material."""
from io import BytesIO
import json
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

from PIL import Image

from .project import sha256
from .vrm_library import parse_glb


def retexture(source, name, texture, output):
    source, texture, output = (Path(path).resolve() for path in (source, texture, output))
    if output in (texture, source):
        raise ValueError('Choose a separate output file for the new outfit revision')
    doc = parse_glb(source, 'VRMC_vrm')
    matches = [material for material in doc['materials'] if material.get('name') == name]
    if len(matches) != 1:
        raise ValueError('Choose one unique material name from the model')
    material = matches[0]
    color = material.get('pbrMetallicRoughness', {}).get('baseColorTexture')
    if not color:
        raise ValueError('The material requires an existing base-color texture and UV layout')
    png = texture.read_bytes()
    with Image.open(BytesIO(png)) as bitmap:
        if bitmap.format != 'PNG':
            raise ValueError('Supply the registered artwork as a PNG')
        bitmap.verify()
    with source.open('rb') as stream:
        stream.seek(12)
        json_size, = struct.unpack('<I', stream.read(4))
        stream.seek(20 + json_size)
        length, tag = struct.unpack('<I4s', stream.read(8))
        if tag != b'BIN\0' or len(doc['buffers']) != 1 or 'uri' in doc['buffers'][0]:
            raise ValueError('Use a VRM with one embedded binary buffer')
        binary = bytearray(stream.read(length))
        if len(binary) != length or stream.read(1):
            raise ValueError('Unexpected VRM binary chunks')
    # Append the new pigment so all geometry, accessor ranges and shared textures
    # keep their original byte offsets. Work from the base outfit for each revision.
    binary.extend(bytes(-len(binary) % 4))
    doc['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=len(png)))
    binary.extend(png)
    doc['buffers'][0]['byteLength'] = len(binary)
    doc['images'].append(dict(bufferView=len(doc['bufferViews']) - 1, mimeType='image/png'))
    previous = color['index']
    original = doc['textures'][previous]
    updated = {'source': len(doc['images']) - 1}
    if 'sampler' in original:
        updated['sampler'] = original['sampler']
    doc['textures'].append(updated)
    color['index'] = len(doc['textures']) - 1
    shade = material.get('extensions', {}).get('VRMC_materials_mtoon', {}).get('shadeMultiplyTexture')
    if shade and shade['index'] == previous:
        shade['index'] = color['index']
    header = json.dumps(doc, ensure_ascii=False, separators=(',', ':')).encode()
    header += b' ' * (-len(header) % 4)
    binary.extend(bytes(-len(binary) % 4))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        pending = Path(handle.name)
    try:
        with pending.open('wb') as handle:
            handle.write(struct.pack('<4sIII4s', b'glTF', 2, 28 + len(header) + len(binary), len(header), b'JSON'))
            handle.write(header)
            handle.write(struct.pack('<I4s', len(binary), b'BIN\0'))
            handle.write(binary)
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    return dict(path=str(output), sha256=sha256(output), material=name, artworkSha256=sha256(texture))
