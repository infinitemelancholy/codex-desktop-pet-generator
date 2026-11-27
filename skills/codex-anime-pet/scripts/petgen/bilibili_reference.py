"""Import complete media delivered during normal anonymous Bilibili embed playback."""
import math
from pathlib import Path
import re
import shutil
import subprocess
from urllib.parse import parse_qs, urlencode, urlsplit

from .video_preview import _browser_path


_PLAYER = 'https://player.bilibili.com/player.html'
_SITE_HOSTS = {'bilibili.com', 'www.bilibili.com', 'm.bilibili.com'}
_VIEW_PATH = '/x/web-interface/wbi/view/detail'
_PLAY_PATH = '/x/player/wbi/playurl'
_BV = r'BV[A-Za-z0-9]{10}'


def is_bilibili_video_url(url):
    parsed = urlsplit(url)
    if parsed.hostname in _SITE_HOSTS:
        return re.fullmatch(rf'/video/(?:{_BV}|av[1-9][0-9]*)/?', parsed.path) is not None
    return parsed.hostname == 'player.bilibili.com' and parsed.path == '/player.html'


def _selection(url):
    parsed = urlsplit(url)
    if (not is_bilibili_video_url(url) or parsed.scheme not in ('http', 'https')
            or parsed.username is not None or parsed.port not in (None, 80, 443)):
        raise ValueError('Use a public Bilibili UGC video or its official embed URL')
    query = parse_qs(parsed.query, keep_blank_values=True)
    if set(query) & {'seasonId', 'episodeId'}:
        raise ValueError('The Bilibili reference must identify a public UGC video')

    def unique_value(key, expression):
        values = query.get(key)
        if not values:
            return None
        if len(values) != 1 or not re.fullmatch(expression, values[0]):
            raise ValueError(f'Invalid Bilibili {key} selector')
        return values[0]

    if parsed.hostname in _SITE_HOSTS:
        video = parsed.path.strip('/').split('/')[-1]
        identity = {'bvid': video} if video.startswith('BV') else {'aid': video[2:]}
    else:
        identity = {key: value for key, value in (
            ('bvid', unique_value('bvid', _BV)), ('aid', unique_value('aid', r'[1-9][0-9]*'))
        ) if value is not None}
        if not identity:
            raise ValueError('The Bilibili embed must identify a UGC video by BV or AV ID')
    cid = unique_value('cid', r'[1-9][0-9]*')
    page = unique_value('p', r'[1-9][0-9]*')
    alias = unique_value('page', r'[1-9][0-9]*')
    if page and alias and page != alias:
        raise ValueError('Conflicting Bilibili part selectors')
    part = int(page or alias) if page or alias else None
    params = {**identity, 'autoplay': 0, 'danmaku': 0, 'muted': 1}
    if cid is not None:
        params['cid'] = cid
    else:
        params['p'] = part or 1
    return _PLAYER + '?' + urlencode(params), identity, part, cid


def _asset_key(url):
    parsed = urlsplit(url)
    if parsed.scheme == 'https' and parsed.hostname and parsed.username is None:
        return parsed.hostname, parsed.path
    return None


def _confirmed_part(responses, identity, part, cid, duration):
    confirmed = set()
    for response in responses:
        if response.status != 200:
            continue
        record = response.json()
        if record.get('code') != 0:
            continue
        view = (record.get('data') or {}).get('View', {})
        if any(str(view.get(key)) != value for key, value in identity.items()):
            continue
        rights = view.get('rights') or {}
        if rights.get('pay') or rights.get('ugc_pay') or view.get('is_chargeable_season'):
            raise RuntimeError('This Bilibili video requires payment')
        if rights.get('download') == 0:
            raise RuntimeError('This Bilibili video does not permit downloads')
        for row in view.get('pages', []):
            if cid is None and row.get('page') != (part or 1):
                continue
            if cid is not None and (str(row['cid']) != cid or (part is not None and row.get('page') != part)):
                continue
            if isinstance(row.get('duration'), (int, float)) and abs(row['duration'] - duration) <= 2:
                confirmed.add(str(row['cid']))
    if len(confirmed) != 1:
        raise RuntimeError('The official Bilibili player did not verify the complete requested video part')
    return next(iter(confirmed))


def _save_track(candidates, observed, destination):
    for track in candidates:
        base = track.get('baseUrl') or track.get('base_url')
        backups = track.get('backupUrl') or track.get('backup_url') or ()
        keys = {_asset_key(url) for url in (base, *backups) if isinstance(url, str)} - {None}
        # A candidate must have been delivered by this browser during playback.
        ranges = []
        for response in observed:
            if response.status not in (200, 206) or _asset_key(response.url) not in keys:
                continue
            if response.status == 206:
                range_header = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.header_value('content-range') or '')
                if range_header is None:
                    continue
                start, end, total = map(int, range_header.groups())
            else:
                contents = response.body()
                ranges = [(0, len(contents) - 1, len(contents), contents)]
                break
            ranges.append((start, end, total, response))
        if not ranges:
            continue
        ranges.sort(key=lambda part: part[0])
        covered = 0
        total = ranges[0][2]
        for start, end, length, _ in ranges:
            if start > covered or length != total or end >= total:
                break
            covered = max(covered, end + 1)
        if not total or covered != total:
            continue
        with destination.open('wb') as output:
            written = 0
            for start, end, _, received in ranges:
                if end < written:
                    continue
                body = received if isinstance(received, bytes) else received.body()
                if len(body) != end - start + 1:
                    raise RuntimeError('The Bilibili player returned a truncated media response')
                if written == 0 and body[4:8] not in (b'ftyp', b'styp'):
                    raise RuntimeError('The Bilibili player did not supply a supported MP4 track')
                output.write(body[written - start:])
                written = end + 1
        return
    raise RuntimeError('Normal anonymous Bilibili playback did not deliver a complete media track')


def download_bilibili_reference(url, scratch):
    """Save one verified public Bilibili part to an existing scratch directory."""
    embed, identity, part, cid = _selection(url)
    try:
        from playwright.sync_api import Error, sync_playwright
    except ImportError as error:
        raise RuntimeError('Official Bilibili embed import requires Playwright, or import a permitted local video with --file') from error
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise RuntimeError('Bilibili embed import requires FFmpeg on PATH')
    root = Path(scratch).resolve(strict=True)
    video_path, audio_path = root / 'video.m4s', root / 'audio.m4s'
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=_browser_path(None), headless=True)
        try:
            page = browser.new_page()
            page.add_init_script("document.addEventListener('encrypted', () => {window.petgenEncrypted = true}, true)")
            info, playback, media = [], [], []

            def response_received(response):
                address = urlsplit(response.url)
                if address.hostname == 'api.bilibili.com' and address.path in (_VIEW_PATH, _PLAY_PATH):
                    (info if address.path == _VIEW_PATH else playback).append(response)
                elif address.path.lower().endswith(('.m4s', '.mp4', '.m4a')):
                    media.append(response)

            page.on('response', response_received)
            navigation = page.goto(embed, wait_until='domcontentloaded', timeout=20000)
            if navigation is None or navigation.status != 200 or urlsplit(navigation.url).netloc != 'player.bilibili.com':
                raise RuntimeError('The official Bilibili player did not open anonymously')
            video = page.locator('video')
            video.wait_for(state='visible', timeout=15000)
            box = video.bounding_box()
            if box is None:
                raise RuntimeError('The Bilibili player did not display its video surface')
            # The normal play overlay, rather than the video itself, receives the click.
            page.mouse.click(box['x'] + box['width']/2, box['y'] + box['height']/2)
            page.wait_for_function('''() => {
              const v=document.querySelector('video');return v?.readyState>=2&&(v.currentTime>0||v.ended);
            }''', timeout=20000)
            rendered = video.evaluate('v => ({duration:v.duration,width:v.videoWidth,height:v.videoHeight})')
            if not isinstance(rendered['duration'], (int, float)) or not math.isfinite(rendered['duration']) or rendered['duration'] <= 0:
                raise RuntimeError('The Bilibili embed did not yield one finite on-demand video')
            page.wait_for_function('''() => {
              const v=document.querySelector('video');return window.petgenEncrypted||v?.mediaKeys||v?.error||v?.ended;
            }''', timeout=(rendered['duration'] + 30) * 1000)
            if not video.evaluate('v => v.ended && !v.error && !v.mediaKeys && !window.petgenEncrypted'):
                raise RuntimeError('The complete unencrypted Bilibili video was not available anonymously')

            selected = _confirmed_part(info, identity, part, cid, rendered['duration'])
            tracks = []
            for response in playback:
                query = parse_qs(urlsplit(response.url).query)
                if response.status != 200 or query.get('cid') != [selected]:
                    continue
                result = response.json()
                data = result.get('data') or {}
                if result.get('code') == 0 and not data.get('is_preview') and data.get('dash'):
                    tracks.append(data['dash'])
            if not tracks:
                raise RuntimeError('No ordinary, complete DASH stream was available for the requested Bilibili part')
            videos = [entry for dash in tracks for entry in dash.get('video', [])
                      if entry.get('width') == rendered['width'] and entry.get('height') == rendered['height']]
            _save_track(videos, media, video_path)
            audio = [entry for dash in tracks for entry in dash.get('audio') or ()]
            if audio:
                _save_track(audio, media, audio_path)
        except Error as error:
            raise RuntimeError('Official Bilibili playback did not provide a complete public video. A permitted local file can be imported with --file') from error
        finally:
            browser.close()

    target = root / 'motion.mp4'
    command = [ffmpeg, '-v', 'error', '-n', '-i', str(video_path)]
    if audio:
        command += ['-i', str(audio_path), '-map', '0:v:0', '-map', '1:a:0']
    else:
        command += ['-map', '0:v:0']
    result = subprocess.run(command + ['-c', 'copy', '-movflags', '+faststart', str(target)], capture_output=True)
    if result.returncode or not target.is_file() or not target.stat().st_size:
        raise RuntimeError('FFmpeg could not package the complete Bilibili playback as MP4')
    return target
