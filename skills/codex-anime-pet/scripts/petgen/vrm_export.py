"""Export a verified VRM release through the preview's fixed animation clock."""

import json
import math
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlencode, urlsplit

from .local_preview import PreviewHandler, _browser_path, _stop, preview_server
from .project import sha256
from .vrm_library import motion_for, verify
from .webm_alpha import ALPHA_VIDEO_FILTER, LOSSLESS_PLANE, VP9_OUTPUT, mux_lossless_alpha
from .windows_paths import makedirs, native, read_text, replace, resolve


_CAPTURE = """
<script>
window.addEventListener('load', async () => {
    const config = CONFIG;
    async function send(path, body) {
        let answer;
        try {
            answer = await fetch(config.route + '/' + path, {method: 'POST', body});
        } catch (error) {
            throw Error('Could not deliver ' + path + ': ' + error.message);
        }
        if (!answer.ok) throw Error('Frame sink rejected ' + path);
    }
    try {
        const player = window.petPlayer;
        await player.ready;
        await player.play(config.action);
        const duration = player.snapshot().duration;
        if (!Number.isFinite(duration) || duration <= 0) throw Error('Animation has no positive duration');
        // VRMA timestamps are float32. Preserve exact grid boundaries after decoding.
        const nearest = Math.round(duration * config.fps);
        const frames = Math.max(2, Math.fround(nearest / config.fps) === duration
            ? nearest : Math.ceil(duration * config.fps));
        await send('plan', JSON.stringify({duration, frames}));
        for (let i = 0; i < frames; i++) {
            const previous = player.snapshot().time;
            const target = i === frames - 1 ? duration : i / config.fps;
            if (i) player.step(Math.max(0, target - previous) + (i === frames - 1 ? 1e-10 : 0));
            const png = player.capture();
            const [encoding, payload] = png.split(',', 2);
            if (encoding !== 'data:image/png;base64' || !payload) throw Error('The player could not capture PNG frame ' + i);
            const image = Uint8Array.from(atob(payload), ascii => ascii.charCodeAt(0));
            await send('frame/' + i, image);
        }
        const end = player.snapshot();
        await send('done', JSON.stringify({
            time: end.lastCompletedTime, action: end.lastCompletedActionId,
            motionSha256: end.lastCompletedMotionSha256,
        }));
    } catch (error) {
        await send('error', String(error.message ?? error).slice(0, 4000));
    }
}, {once: true});
</script>
"""

_PNG = b'\x89PNG\r\n\x1a\n'


def frame_count(duration, fps):
    nearest = math.floor(duration * fps + .5)
    quantized = struct.unpack('<f', struct.pack('<f', nearest / fps))[0]
    return max(2, nearest if quantized == duration else math.ceil(duration * fps))


def export_video(library, revision, outfit, action, output, width=1920, height=1080, fps=60):
    """Render the full action on a fixed clock, ending with the exact terminal pose."""
    if any(type(size) is not int or size < 2 or size % 2 for size in (width, height)):
        raise ValueError('Transparent video width and height must be positive even integers')
    if type(fps) is not int or not 0 < fps <= 1000:
        raise ValueError('Video fps must be a whole number in 1..1000')
    destination = resolve(Path(output).expanduser())
    if destination.suffix.lower() != '.webm':
        raise ValueError('Transparent VRM video output must end in .webm')
    base, manifest = verify(Path(library).expanduser().resolve(), revision)
    if outfit not in manifest['outfits']:
        raise ValueError(f'Unknown video outfit: {outfit}')
    if action not in manifest['actions']:
        raise ValueError(f'Unknown video action: {action}')
    if destination.is_relative_to(base.resolve()):
        raise ValueError('Video output must be outside the frozen VRM release')
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise ValueError('FFmpeg is required on PATH for VRM video export')
    executable = _browser_path(None)
    filename = '/__pet_capture_' + secrets.token_hex(16)
    capture_route = filename + '/stream'
    options = {'route': capture_route, 'action': action, 'fps': fps}
    layout = (f'<style>html,body,#stage{{width:{width}px!important;height:{height}px!important;'
              'margin:0!important;overflow:hidden!important}</style>')
    html = read_text(base / 'index.html').replace(
        '</body>', layout + _CAPTURE.replace('CONFIG', json.dumps(options).replace('<', '\\u003c')) + '</body>',
    ).encode('utf-8')
    finished = Event()
    progress = {'frames': 0, 'expected': None, 'duration': None, 'last': None,
                'changed': monotonic(), 'error': None}

    class CaptureHandler(PreviewHandler):
        protocol_version = 'HTTP/1.1'

        def end_headers(self):
            # Reuse one HTTP connection for frames, rather than allocating a
            # loopback socket for each large PNG sent by the browser.
            if self.command in ('GET', 'HEAD') and not self.close_connection:
                self.send_header('Connection', 'close')
            super().end_headers()

        def do_GET(self):
            if urlsplit(self.path).path != filename:
                return super().do_GET()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self):
            endpoint = urlsplit(self.path).path
            if not endpoint.startswith(capture_route + '/') or finished.is_set():
                return self.send_error(404)
            route = endpoint[len(capture_route) + 1:]
            self.connection.settimeout(15)
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                limit = width * height * 5 if route.startswith('frame/') else 4096
                if not 0 < size <= limit:
                    raise ValueError('Invalid video capture body size')
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('Truncated video capture body')
                if route == 'plan':
                    plan = json.loads(body)
                    duration, count = plan['duration'], plan['frames']
                    if (progress['expected'] is not None or not math.isfinite(duration)
                            or not 0 < duration * fps < 2**53
                            or count != frame_count(duration, fps)):
                        raise ValueError('Invalid VRM animation frame plan')
                    progress['duration'] = duration
                    progress['expected'] = count
                elif route.startswith('frame/'):
                    index = int(route[6:])
                    if (progress['expected'] is None or index != progress['frames']
                            or index >= progress['expected']):
                        raise ValueError('VRM video frame arrived out of order')
                    if (len(body) < 26 or body[:8] != _PNG
                            or struct.unpack('>II', body[16:24]) != (width, height) or body[25] not in (4, 6)):
                        raise ValueError(f'Expected a transparent {width} x {height} PNG from the VRM preview')
                    encoder.stdin.write(body)
                    progress['frames'] += 1
                elif route == 'done':
                    end = json.loads(body)
                    if (progress['expected'] is None or progress['frames'] != progress['expected']
                            or end.get('action') != action
                            or end.get('motionSha256') != motion_for(manifest['actions'][action], outfit)['sha256']
                            or end.get('time') != progress['duration']):
                        raise ValueError('VRM preview did not finish at the terminal action pose')
                    progress['last'] = end['time']
                elif route == 'error':
                    raise RuntimeError(body.decode('utf-8', errors='replace'))
                else:
                    raise ValueError('Unknown video capture route')
                progress['changed'] = monotonic()
            except (OSError, ValueError, RuntimeError) as error:
                progress['error'] = str(error)
                finished.set()
                return self.send_error(400)
            self.send_response(204)
            if route == 'done':
                self.send_header('Connection', 'close')
            self.end_headers()
            if route == 'done':
                finished.set()

    makedirs(destination.parent, exist_ok=True)
    hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with TemporaryDirectory(dir=native(destination.parent), prefix='.petgen-vrm-') as workspace, \
         TemporaryDirectory(prefix='petgen-vrm-browser-', ignore_cleanup_errors=True) as profile, \
         TemporaryFile() as errors, preview_server(base, handler=CaptureHandler) as server:
        frame_color = Path(workspace) / 'color.webm'
        frame_alpha = Path(workspace) / 'alpha.webm'
        partial = Path(workspace) / 'capture.webm'
        encoding = [ffmpeg, '-v', 'error', '-nostdin', '-f', 'image2pipe', '-framerate', str(fps), '-i', '-',
                    '-filter_complex', ALPHA_VIDEO_FILTER,
                    '-map', '[packed]', '-an', *VP9_OUTPUT, '-pix_fmt', 'yuva420p', '-crf', '18', native(frame_color),
                    '-map', '[plane]', '-an', *VP9_OUTPUT, *LOSSLESS_PLANE, native(frame_alpha)]
        encoder = subprocess.Popen(encoding, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=errors, creationflags=hidden)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            query = urlencode({'manifest': 'manifest.json', 'outfit': outfit, 'embedded': '1', 'clock': 'fixed'})
            url = f'http://127.0.0.1:{server.server_port}{filename}?{query}'
            chrome = subprocess.Popen([executable, '--headless=new', '--no-first-run', '--mute-audio',
                '--disable-background-networking', '--disable-extensions', '--force-device-scale-factor=1',
                '--enable-unsafe-swiftshader', f'--window-size={width},{height}', f'--user-data-dir={profile}', url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=hidden)
            try:
                while not finished.wait(.25):
                    if encoder.poll() is not None:
                        errors.seek(0)
                        raise RuntimeError('FFmpeg stopped during VRM export: ' + errors.read().decode(errors='replace').strip())
                    if chrome.poll() is not None:
                        raise RuntimeError('Browser exited before finishing the VRM video')
                    if monotonic() - progress['changed'] > 45:
                        raise RuntimeError('VRM video export made no progress for 45 seconds')
            finally:
                _stop(chrome)
            if progress['error']:
                raise RuntimeError('VRM video preview failed: ' + progress['error'])
            encoder.stdin.close()
            if encoder.wait(timeout=45):
                errors.seek(0)
                raise RuntimeError('FFmpeg could not encode the VRM video: ' + errors.read().decode(errors='replace').strip())
            mux_lossless_alpha(ffmpeg, frame_color, frame_alpha, partial, frames=progress['frames'], hidden=hidden)
            result = dict(path=str(destination), action=action, outfit=outfit, width=width, height=height, fps=fps,
                          frames=progress['frames'], seconds=progress['frames'] / fps, alpha=True,
                          sourceDurationSeconds=progress['duration'], terminalSampleSeconds=progress['last'],
                          sha256=sha256(partial))
            replace(partial, destination)
            return result
        finally:
            _stop(encoder)
            encoder.stdin.close()
            server.shutdown()
            worker.join()
