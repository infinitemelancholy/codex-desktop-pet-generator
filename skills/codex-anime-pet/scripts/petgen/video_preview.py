"""Render a frozen preview to a 60 fps MP4 or transparent WebM."""
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import struct
import subprocess
from tempfile import TemporaryDirectory, TemporaryFile
from threading import Event, Thread
from time import monotonic
from urllib.parse import urlencode, urlsplit

from .deployment import PreviewHandler, _build, preview_server
from .project import sha256
from .webm_alpha import LOSSLESS_PLANE, VP9_OUTPUT, mux_lossless_alpha
from .windows_paths import is_file, makedirs, native, read_text, replace, resolve

FPS = 60
_LOSSLESS_RGBA_OUTPUT = ('-pix_fmt', 'gbrap', '-strict', 'experimental', '-lossless', '1', '-colorspace', 'rgb')
WIDTH, HEIGHT = 1920, 1080
ALPHA_FRAME_SIZE = (456, 494)
_ALPHA_VIDEO_FILTER = ('[0:v]split[color][alpha];[color]format=yuv420p[yuv];'
                       '[alpha]alphaextract,split[mask][opacity];[yuv][mask]alphamerge[packed];'
                       '[opacity]scale=in_range=pc:out_range=pc,format=yuv420p[plane]')

_CAPTURE_SCRIPT = """
<script>
(async()=>{
 const config=CONFIG;
 const post=async(route,body)=>{
  const response=await fetch(config.path+'/'+route,{method:'POST',body});
  if(!response.ok)throw Error('Video export HTTP '+response.status);
 };
 try{
  await previewReady;
  if(typeof modelPreview.captureFrame!=='function')throw Error('Build preview lacks video capture; rebuild this revision with the current generator');
  let alphaFrame;
  if(config.alpha){
   const actor=document.getElementById('model');
   const canvas=Object.assign(document.createElement('canvas'),{width:config.width,height:config.height});
   const ctx=canvas.getContext('2d');
   const view=modelScene.renderBounds??[0,0,...modelScene.imageSize],crop=config.bounds??view;
   const scale=Math.min(canvas.width/(crop[2]-crop[0]),canvas.height/(crop[3]-crop[1]));
   const x=(canvas.width-(crop[2]-crop[0])*scale)/2+(view[0]-crop[0])*scale;
   const y=(canvas.height-(crop[3]-crop[1])*scale)/2+(view[1]-crop[1])*scale;
   const w=(view[2]-view[0])*scale,h=(view[3]-view[1])*scale;
   alphaFrame=()=>{
    ctx.clearRect(0,0,canvas.width,canvas.height);
    ctx.drawImage(actor,x,y,w,h);
    return new Promise((resolve,reject)=>canvas.toBlob(blob=>blob?resolve(blob):reject(Error('Could not encode transparent frame')),'image/png'));
   };
  }
  const view={actionId:config.action,yawDegrees:config.yaw};
  const first=modelPreview.captureFrame(0,view);
  const frames=config.frames??Math.ceil(first.durationMs*60/1000);
  await post('plan',String(frames));
  for(let i=0;i<frames;i++){
   const frame=i===0?first:modelPreview.captureFrame(i,view);
   await post('frame/'+i,alphaFrame?await alphaFrame():await (await fetch(frame.dataURL)).blob());
  }
  await post('done','');
 }catch(error){
  await post('error',String(error.message??error).slice(0,4000));
 }
})();
</script>
"""


def _browser_path(browser):
    if browser is not None:
        path = resolve(Path(browser).expanduser(), strict=True)
        if not path.is_file():
            raise ValueError('Browser must be a Chrome or Edge executable file')
        return str(path)
    for name in ('chrome', 'chromium', 'chromium-browser', 'google-chrome', 'msedge', 'microsoft-edge'):
        if executable := shutil.which(name):
            return executable
    for variable in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        if base := os.environ.get(variable):
            for relative in ('Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe'):
                path = Path(base) / relative
                if path.is_file():
                    return str(path)
    raise ValueError('Chrome or Edge is required. Pass --browser with its executable path.')


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=8)


def _source_audio_clock(target, scene, outfit_scene, action_id, source_hash):
    if outfit_scene:
        scene = json.loads(read_text(target / outfit_scene))
    motion_base, motion_url = target, scene.get('motionURL')
    if performance := scene.get('performances', {}).get(action_id):
        performance_path = target / performance['sceneURL']
        scene = json.loads(read_text(performance_path))
        if performance.get('motionURL'):
            motion_url = performance['motionURL']
        else:
            if scene.get('sceneResourceBase') != 'package-root':
                motion_base = performance_path.parent
            motion_url = scene.get('motionURL')
    clip = (json.loads(read_text(motion_base / motion_url)).get('actions', {}).get(action_id)
            if motion_url else None)
    if not clip or clip.get('source') != 'observed-reference' or clip.get('loop'):
        raise ValueError('Original audio needs a non-looping action with a frozen observed source clock')
    start, duration = clip.get('sourceStartPtsMs'), clip.get('durationMs')
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in (start, duration)):
        raise ValueError('The selected action has no finite frozen source PTS interval for audio')
    # The compiler may repeat its final observed frame at the clip endpoint.
    frames = [frame for frame in clip['frames'] if frame['timeMs'] < duration]
    if not frames:
        raise ValueError('The selected action has no source exposures for audio alignment')
    if any((frame.get('sourceFrameId') or '').partition(':')[0] != source_hash for frame in frames):
        raise ValueError('Audio source must be the original media referenced by the selected frozen action')
    for frame in frames:
        pts = frame.get('sourcePtsMs')
        if type(pts) not in (int, float) or not math.isclose(pts, start + frame['timeMs'], abs_tol=1e-6, rel_tol=0):
            raise ValueError('The selected action does not have one continuous source PTS interval for audio')
    return start, duration


def _audio_track(source, start_ms):
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        raise ValueError('FFprobe is required on PATH to align the original audio')
    result = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'a:0', '-show_entries',
        'format=start_time:stream=codec_name,start_time,duration', '-of', 'json', native(source)],
        capture_output=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    if result.returncode:
        raise ValueError('FFprobe could not read the audio source: '+result.stderr.decode(errors='replace').strip())
    media = json.loads(result.stdout)
    if not media.get('streams'):
        raise ValueError('The original media has no audio stream')
    stream = media['streams'][0]
    origin = float(media.get('format', {}).get('start_time', math.nan))
    offset = start_ms / 1000 - origin
    if not math.isfinite(offset) or offset < -1e-6:
        raise ValueError('The original media container origin cannot be aligned to the frozen source PTS')
    end = float(stream.get('start_time', math.nan)) + float(stream.get('duration', math.nan)) - origin
    return max(0, offset), end, stream['codec_name']


def _mux_audio(ffmpeg, picture, source, destination, *, duration, offset, end, codec, hidden):
    # Only copy complete, already-aligned AAC. Sample-accurate cuts require decoding.
    copying = codec == 'aac' and offset <= 1e-6 and end <= duration + 1/FPS
    audio_options = ['-c:a', 'copy'] if copying else [
        '-af', f'atrim=start={offset:.9f}:end={offset+duration:.9f},asetpts=PTS-{offset:.9f}/TB', '-c:a', 'aac']
    result = subprocess.run([ffmpeg, '-v', 'error', '-nostdin', '-xerror', '-abort_on', 'empty_output_stream',
        '-i', native(picture), '-i', native(source), '-map', '0:v:0', '-map', '1:a:0',
        '-c:v', 'copy', *audio_options, '-movflags', '+faststart', native(destination)],
        capture_output=True, creationflags=hidden)
    if result.returncode:
        raise RuntimeError('FFmpeg could not mux the aligned original audio: '+result.stderr.decode(errors='replace').strip())
    return 'copy' if copying else 'aac'


def render_video(directory, revision, output, *, action_id='idle', outfit_id=None, seconds=None,
                 browser=None, alpha=False, frame_size=None, frame_bounds=None, yaw=0, audio_source=None,
                 lossless_rgba=False):
    """Sample a fixed camera at 60 Hz and optionally mux the action's original media audio."""
    if seconds is not None and (not math.isfinite(seconds) or seconds <= 0 or seconds > (2**53-1)/FPS):
        raise ValueError('Video seconds must be positive and finite')
    if not isinstance(action_id, str) or not action_id:
        raise ValueError('Video action must be a nonempty ID')
    if type(yaw) not in (int, float) or not math.isfinite(yaw):
        raise ValueError('Video yaw must be a finite angle in degrees')
    yaw = (yaw + 180) % 360 - 180
    alpha = alpha or lossless_rgba
    if alpha and audio_source is not None:
        raise ValueError('Original audio is supported for MP4 video export')
    frames_requested = None if seconds is None else math.ceil(seconds*FPS)
    destination = resolve(Path(output).expanduser())
    extension = '.webm' if alpha else '.mp4'
    if destination.suffix.lower() != extension:
        raise ValueError(f'Video output must end in {extension}')
    if frame_size is not None and (not alpha or not isinstance(frame_size,(tuple,list)) or len(frame_size) != 2 or
            any(type(k) is not int or k < 2 or k % 2 for k in frame_size)):
        raise ValueError('Transparent video frame_size requires two positive even dimensions')
    if frame_bounds is not None and (
            not alpha or not isinstance(frame_bounds, (tuple,list)) or len(frame_bounds) != 4
            or any(type(k) not in (int, float) or not math.isfinite(k) for k in frame_bounds)
            or frame_bounds[2] <= frame_bounds[0] or frame_bounds[3] <= frame_bounds[1]):
        raise ValueError('Transparent video frame_bounds requires finite left, top, right and bottom bounds')
    width, height = (frame_size or ALPHA_FRAME_SIZE) if alpha else (WIDTH, HEIGHT)
    executable = _browser_path(browser)
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        raise ValueError('FFmpeg is required on PATH for video export')
    _, _, target = _build(directory, revision)
    scene = json.loads(read_text(target/'model-scene.json'))
    manifest = json.loads(read_text(target/'character.json'))
    outfits = scene.get('outfitScenes') or manifest.get('outfits', {})
    default_outfit = scene.get('defaultOutfit') or manifest.get('defaultOutfit') or scene.get('outfitId') or next(iter(outfits), None)
    if outfit_id is not None and outfit_id not in (outfits or {default_outfit: None}):
        raise ValueError('Unknown video outfit: '+str(outfit_id))
    if audio_source is not None:
        source = resolve(Path(audio_source).expanduser())
        if not is_file(source):
            raise ValueError('Original audio source must be a local media file')
        if source == destination:
            raise ValueError('Video output must be different from the original audio source')
        audio_hash = sha256(source)
        outfit_scene = scene.get('outfitScenes', {}).get(outfit_id) if outfit_id != default_outfit else None
        start_ms, source_duration_ms = _source_audio_clock(target, scene, outfit_scene, action_id, audio_hash)
        offset, audio_end, audio_codec = _audio_track(source, start_ms)

    makedirs(destination.parent, exist_ok=True)
    route = '/__petgen_video_'+secrets.token_hex(16)
    config = json.dumps(dict(path=route, action=action_id, frames=frames_requested, yaw=yaw,
                             alpha=alpha, width=width, height=height, bounds=frame_bounds)).replace('<', '\\u003c')
    preview = read_text(target/'model-preview.html')
    if alpha:
        # Set the capture size before the frozen preview computes its render fit.
        backing_width, backing_height = width, height
        if frame_bounds is not None:
            chosen = outfits.get(outfit_id) if outfit_id != default_outfit else None
            camera_scene = json.loads(read_text(target / chosen)) if isinstance(chosen, str) else scene
            view = camera_scene.get('renderBounds') or [0, 0, *camera_scene['imageSize']]
            scale = min(width/(frame_bounds[2]-frame_bounds[0]), height/(frame_bounds[3]-frame_bounds[1]))
            backing_width = max(width, math.ceil((view[2] - view[0]) * scale))
            backing_height = max(height, math.ceil((view[3] - view[1]) * scale))
        before, script, after = preview.partition('<script')
        setup = ("<script>{const c=document.getElementById('composition');"
                 f"c.width={backing_width};c.height={backing_height};"
                 "}</script>")
        preview = before + setup + script + after
    html = (preview + _CAPTURE_SCRIPT.replace('CONFIG', config)).encode('utf-8')
    progress = dict(frames=0, expected=None, timestamp=monotonic(), error=None)
    completed = Event()
    png_header = b'\x89PNG\r\n\x1a\n'

    class VideoHandler(PreviewHandler):
        # The browser sends one POST per captured frame. Reuse its connection.
        protocol_version = 'HTTP/1.1'

        def end_headers(self):
            if self.command in ('GET', 'HEAD') and not self.close_connection:
                self.send_header('Connection', 'close')
            super().end_headers()

        def do_GET(self):
            if self.path != preview_route:
                return super().do_GET()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self):
            endpoint = urlsplit(self.path).path
            if not endpoint.startswith(route+'/') or completed.is_set():
                self.send_error(404)
                return
            message = endpoint[len(route)+1:]
            self.connection.settimeout(15)
            try:
                length = int(self.headers.get('Content-Length', '-1'))
                limit = width*height*5 if message.startswith('frame/') else 4096
                if not 0 <= length <= limit:
                    raise ValueError('Invalid preview response size')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('Preview response body was truncated')
                if message == 'plan':
                    count = int(body)
                    if progress['expected'] is not None or not 0 < count < 2**53 or frames_requested not in (None, count):
                        raise ValueError('Invalid preview frame plan')
                    progress['expected'] = count
                elif message.startswith('frame/'):
                    index = int(message[6:])
                    if index != progress['frames'] or progress['expected'] is None or index >= progress['expected']:
                        raise ValueError('Preview frame arrived out of order')
                    if len(body) < 26 or body[:8] != png_header or struct.unpack('>II', body[16:24]) != (width, height):
                        raise ValueError(f'Preview frame is not a {width} × {height} PNG')
                    if alpha and body[25] not in (4, 6):
                        raise ValueError('Transparent preview frame has no alpha channel')
                    encoder.stdin.write(body)
                    progress['frames'] += 1
                elif message == 'done':
                    if progress['expected'] is None or progress['frames'] != progress['expected']:
                        raise ValueError('Preview ended before every frame arrived')
                elif message == 'error':
                    raise RuntimeError(body.decode('utf-8', errors='replace'))
                else:
                    raise ValueError('Unknown video capture message')
                progress['timestamp'] = monotonic()
            except (OSError, ValueError, RuntimeError) as error:
                progress['error'] = str(error)
                completed.set()
                self.send_error(400)
                return
            self.send_response(204)
            if message == 'done':
                self.send_header('Connection', 'close')
            self.end_headers()
            if message == 'done':
                completed.set()

    query = {'size':'1080p', 'background':'dark', 'autoplay':'0', 'capture':route, 'action':action_id, 'yaw':yaw}
    if outfit_id is not None:
        query['outfit'] = outfit_id
    preview_route = '/model-preview.html?' + urlencode(query)
    hidden = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
    with TemporaryDirectory(dir=native(destination.parent), prefix='.petgen-video-') as workspace, \
         TemporaryDirectory(prefix='petgen-video-browser-', ignore_cleanup_errors=True) as profile, \
         TemporaryFile() as errors, preview_server(target, handler=VideoHandler) as server:
        partial = Path(workspace)/('capture'+extension)
        encoding = [ffmpeg, '-v', 'error', '-nostdin', '-f', 'image2pipe', '-framerate', str(FPS), '-i', '-']
        if lossless_rgba:
            encoding += ['-an', *VP9_OUTPUT, *_LOSSLESS_RGBA_OUTPUT, native(partial)]
        elif alpha:
            color_capture = Path(workspace)/'color.webm'
            alpha_capture = Path(workspace)/'alpha.webm'
            encoding += ['-filter_complex', _ALPHA_VIDEO_FILTER,
                         '-map', '[packed]', '-an', *VP9_OUTPUT, '-pix_fmt', 'yuva420p', '-crf', '18',
                         native(color_capture), '-map', '[plane]', '-an', *VP9_OUTPUT, *LOSSLESS_PLANE,
                         native(alpha_capture)]
        else:
            encoding += ['-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', native(partial)]
        encoder = subprocess.Popen(encoding,
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors, creationflags=hidden)
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}{preview_route}'
            chrome = subprocess.Popen([executable, '--headless=new', '--no-first-run', '--no-default-browser-check',
                '--disable-background-networking', '--disable-extensions', '--mute-audio', f'--user-data-dir={profile}', url],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=hidden)
            try:
                while not completed.wait(.25):
                    if chrome.poll() is not None:
                        raise RuntimeError('Browser exited before the preview capture completed')
                    if encoder.poll() is not None:
                        errors.seek(0)
                        raise RuntimeError('FFmpeg stopped during video export: '+errors.read().decode(errors='replace').strip())
                    if monotonic() - progress['timestamp'] > 45:
                        raise RuntimeError('Preview video export made no progress for 45 seconds')
            finally:
                _stop(chrome)
            if progress['error']:
                raise RuntimeError('Preview video export failed: '+progress['error'])
            encoder.stdin.close()
            if encoder.wait(timeout=45):
                errors.seek(0)
                raise RuntimeError('FFmpeg video encoding failed: '+errors.read().decode(errors='replace').strip())
            if alpha and not lossless_rgba:
                mux_lossless_alpha(ffmpeg, color_capture, alpha_capture, partial,
                                   frames=progress['frames'], hidden=hidden)
            rendered_seconds = progress['frames']/FPS
            result = dict(path=str(destination), action=action_id, outfit=outfit_id or default_outfit, width=width,
                          height=height, fps=FPS, frames=progress['frames'], seconds=rendered_seconds, yaw=yaw)
            if audio_source is not None:
                muxed = Path(workspace)/'original-audio.mp4'
                mode = _mux_audio(ffmpeg, partial, source, muxed, duration=min(rendered_seconds, source_duration_ms/1000),
                                  offset=offset, end=audio_end, codec=audio_codec, hidden=hidden)
                partial = muxed
                result['audio'] = dict(source=str(source), sourceSha256=audio_hash, sourceStartPtsMs=start_ms, mode=mode)
            if alpha:
                result['alpha'] = True
                if lossless_rgba:
                    result['losslessRGBA'] = True
                if frame_bounds is not None:
                    result['frameBounds'] = list(frame_bounds)
            result['sha256'] = sha256(partial)
            replace(partial, destination)
            return result
        finally:
            _stop(encoder)
            encoder.stdin.close()
            server.shutdown()
            worker.join()
