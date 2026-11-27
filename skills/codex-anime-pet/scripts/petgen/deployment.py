"""Read-only browser preview, temporary native review, and explicit deployment."""
import base64
import copy
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
import webbrowser
from tempfile import TemporaryDirectory

from .compilation import check_build
from .export import export_codex
from .host_binding import read_native_health
from .project import DATA_ROOT, SKILL_ROOT, load_project, sha256, write_json
from .quality import installation_readiness, record_evidence
from .runtime_bridge import NativeHostUnavailable, RuntimeBridge, inspect_host
from .windows_paths import makedirs, native, open_path, read_text, resolve


def _build(project, revision):
    root, document = load_project(project)
    record = next((item for item in document['builds'] if item['revision'] == revision), None)
    if record is None:
        raise ValueError('Unknown build revision: '+str(revision))
    target = resolve(root / record['path'])
    if not target.is_relative_to(root):
        raise ValueError('Build path escapes the private project')
    report = check_build(root, revision=revision)
    if not report['resourceHashesPassed']:
        raise ValueError('Frozen build resources changed: '+', '.join(report['mismatches']))
    return root, document, target


class PreviewHandler(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        self.send_error(403, 'Directory listing disabled')

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *_):
        pass


def preview_server(target, port=0, handler=PreviewHandler):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError('Preview port must be 0..65535')
    return ThreadingHTTPServer(('127.0.0.1', port), partial(handler, directory=native(target, force=True)))


def serve_preview(project, revision, port=0, *, open_browser=False):
    _, _, target = _build(project, revision)
    with preview_server(target, port) as server:
        url = f'http://127.0.0.1:{server.server_port}/model-preview.html'
        print(url, flush=True)
        if open_browser and not webbrowser.open_new_tab(url):
            print('Open the preview URL above in a browser with WebGL 2 support.', file=sys.stderr)
        server.serve_forever()


def package_build(project, revision, host_id):
    root, _, target = _build(project, revision)
    destination = root / 'packages' / (str(revision)+'-'+uuid.uuid4().hex[:10])
    return export_codex(target, destination, SKILL_ROOT / 'assets/runtime', host_id)


def _native_model_visible(snapshot):
    if 'modelVisible' in snapshot:
        return snapshot['modelVisible'] is True
    # Older frozen packages supply the original player status fields.
    return (snapshot.get('visible') and snapshot.get('canvasCount') == 1
            and snapshot.get('frames', 0) > 0 and not snapshot.get('usingFallback'))


def review_native(project, revision, host_id, *, seconds=15, outfit=None, action=None, yaws=(),
                  full_action=False, turn_once=False, port=49305):
    """Temporarily present an exact frozen package on a visible native sprite."""
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Native review seconds must be finite and positive')
    yaws = tuple(yaws)
    if any(not math.isfinite(yaw) for yaw in yaws):
        raise ValueError('Native review yaw must be finite')
    if full_action and (not action or action.startswith('interaction.drag.')):
        raise ValueError('--full-action requires a named --action independent of pointer dragging')
    if turn_once and (not full_action or len(yaws) > 1):
        raise ValueError('--turn-once requires --full-action and at most one starting --yaw')
    root, _, target = _build(project, revision)
    adapter = SKILL_ROOT / 'assets/runtime'
    receipt_path = root / 'evidence' / str(revision) / 'native-review' / (uuid.uuid4().hex + '.json')
    receipt = dict(schema='petgen-native-review-v1', revision=str(revision), hostId=host_id,
                   requestedSeconds=seconds, requestedOutfit=outfit, requestedAction=action,
                   receiptPath=str(receipt_path), state='failed')
    if yaws:
        receipt['requestedYaws'] = yaws
    if full_action:
        receipt.update(requestedFullAction=True, requestedTurnOnce=turn_once, actionRuns=[])
    elif yaws:
        receipt['views'] = []
    failure = None
    try:
        before = inspect_host(adapter, port=port)
        receipt['nativeBefore'] = before
        if before['hostId'] != host_id:
            raise NativeHostUnavailable('Unknown native host; selection retained')
        if before['owner'] != 'native-sprite' or not before['spriteVisible']:
            raise NativeHostUnavailable('Native review requires the original visible Codex sprite. Exit its current player and retry.')
        with TemporaryDirectory(prefix='petgen-native-review-') as temporary:
            package = Path(temporary) / 'package'
            exported = export_codex(target, package, adapter, host_id)
            character = exported['characterId']
            receipt.update(characterId=character, packageFiles=exported['files'])
            bridge = RuntimeBridge(package, host_id, character, runtime_root=package,
                                   package_version=str(revision), port=port)

            def snapshot():
                frame = bridge.pulse()
                if not frame or frame.get('stopped'):
                    raise RuntimeError('Native review lost its player')
                if (frame.get('hostId'), frame.get('characterId'), frame.get('packageVersion')) != (host_id, character, str(revision)):
                    raise RuntimeError('Native review player identity changed')
                return frame

            try:
                bridge.connect(adapter, native_sprite_target=before['targetId'])
                deadline = time.monotonic() + 20
                while True:
                    frame = snapshot()
                    if _native_model_visible(frame) and frame.get('motionReady') is True:
                        break
                    if time.monotonic() >= deadline:
                        raise RuntimeError('Native review did not present a visible model before readiness timed out')
                    time.sleep(.1)
                receipt['initialNativeWindow'] = bridge.native_window_bounds()
                if outfit is not None:
                    bridge.select_outfit(outfit)
                if action is not None and not full_action:
                    bridge.select_action(action)
                receipt['initialSnapshot'] = snapshot()
                receipt['observationSeconds'] = 0
                for index, yaw in enumerate(yaws or (None,)):
                    if full_action:
                        start = time.monotonic()
                        selected = bridge.start_review_action(action, yaw, turn_once)
                        playback = selected['reviewPlayback']
                        deadline = start + playback['durationMs'] / 1000 + seconds
                        while True:
                            frame = snapshot()
                            playback = frame['reviewPlayback']
                            if not _native_model_visible(frame):
                                raise RuntimeError('Native review lost its visible model canvas')
                            if playback['state'] in ('completed', 'failed'):
                                break
                            if time.monotonic() >= deadline:
                                receipt['finalSnapshot'] = frame
                                raise RuntimeError('Native action review did not reach a terminal pose and return to idle before timeout')
                            time.sleep(.1)
                        elapsed = time.monotonic() - start
                        receipt.update(finalSnapshot=frame, observationSeconds=receipt['observationSeconds'] + elapsed)
                        receipt['actionRuns'].append(dict(**playback, elapsedSeconds=elapsed))
                        if playback['state'] == 'failed':
                            raise RuntimeError(playback['error'])
                        continue
                    if yaw is not None:
                        bridge.select_review_yaw(yaw)
                    start = time.monotonic()
                    first = snapshot()
                    frame = first
                    while time.monotonic() < start + seconds:
                        time.sleep(max(0, min(.25, start + seconds - time.monotonic())))
                        frame = snapshot()
                        if not _native_model_visible(frame):
                            raise RuntimeError('Native review lost its visible model canvas')
                    elapsed = time.monotonic() - start
                    receipt.update(finalSnapshot=frame, observationSeconds=receipt['observationSeconds'] + elapsed)
                    if frame['frames'] <= first['frames']:
                        raise RuntimeError('Native review model frames did not advance')
                    if yaw is not None:
                        if frame.get('drawnReviewYaw') != yaw:
                            raise RuntimeError(f'Native model did not draw the requested yaw of {yaw} degrees')
                        _, _, data = bridge.capture_review_view().partition(',')
                        png = base64.b64decode(data, validate=True)
                        if not png.startswith(b'\x89PNG\r\n\x1a\n'):
                            raise RuntimeError('Native review canvas did not return a PNG')
                        capture = receipt_path.with_suffix('') / f'{index:02d}.png'
                        makedirs(capture.parent, exist_ok=True)
                        with open_path(capture, 'wb') as image_file:
                            image_file.write(png)
                        receipt['views'].append(dict(yaw=yaw, elapsedSeconds=elapsed, frames=frame['frames']-first['frames'],
                                                     path=str(capture), sha256=sha256(capture)))
            except (Exception, KeyboardInterrupt) as error:
                failure = error
            finally:
                try:
                    try:
                        bridge.close()
                    finally:
                        after = inspect_host(adapter, port=port)
                        receipt['nativeAfter'] = after
                        if (after['targetId'] != before['targetId'] or after['hostId'] != host_id
                                or after['owner'] != 'native-sprite' or not after['spriteVisible']):
                            raise RuntimeError('Original native sprite could not be verified after review')
                        receipt['originalSpriteRestored'] = True
                except Exception as error:
                    receipt['teardownError'] = str(error)
                    if failure is None:
                        failure = error
    except (Exception, KeyboardInterrupt) as error:
        if failure is None:
            failure = error
    if failure is None:
        receipt['state'] = 'observed'
    else:
        receipt.update(state='interrupted' if isinstance(failure, KeyboardInterrupt) else 'failed',
                       error=str(failure) or type(failure).__name__)
    write_json(receipt_path, receipt)
    if isinstance(failure, KeyboardInterrupt):
        raise failure
    if failure is not None:
        raise RuntimeError(f'{receipt["error"]}. Review receipt: {receipt_path}') from failure
    return receipt


def record_build_evidence(project, revision, gates, status, *, evidence=(), note=''):
    """Attach a reviewed result to the exact registered build."""
    root, _, _ = _build(project, revision)
    path = root / 'evidence' / revision / 'quality.json'
    ledger = record_evidence(_read(path), gates, status, evidence=evidence, revision=revision, note=note)
    write_json(path, ledger)
    records = {gate: ledger['userAccepted'] if gate == 'userAccepted' else ledger['gates'][gate] for gate in gates}
    return dict(revision=revision, records=records, ledgerPath=str(path))


def _read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text('utf8')) if path.is_file() else copy.deepcopy(default)


def _watch_status_io(operation, *args):
    if os.name == 'nt':
        for delay in (.02, .04, .08, .16, .20):
            try:
                return operation(*args)
            except PermissionError as error:
                # Windows readers and an atomic replacement can briefly block each other.
                if getattr(error, 'winerror', None) not in (None, 5, 32, 33):
                    raise
                time.sleep(delay)
    return operation(*args)


def _read_watch_status(session):
    try:
        return json.loads(_watch_status_io(read_text, session / 'status.json'))
    except FileNotFoundError:
        return {}


def _write_watch_status(session, status):
    _watch_status_io(write_json, session / 'status.json', status)


def _stop_watch(session):
    session = Path(session)
    status = _read_watch_status(session)
    if status.get('state') in ('stopped', 'failed'):
        return
    (session / 'stop.request').touch()
    deadline = time.monotonic()+8
    while time.monotonic() < deadline:
        status = _read_watch_status(session)
        if status.get('state') in ('stopped', 'failed'):
            return
        time.sleep(.1)
    raise RuntimeError('Previous native watcher did not stop: '+str(session))


def _start_watch(session, *, initial_target_id=None):
    """Start a hidden independent helper; return only after native readiness."""
    session = Path(session)
    (session / 'stop.request').unlink(missing_ok=True)
    _write_watch_status(session, dict(state='starting'))
    executable = Path(sys.executable)
    pythonw = executable.with_name('pythonw.exe')
    if os.name == 'nt' and pythonw.is_file():
        executable = pythonw
    scripts = str(Path(__file__).resolve().parents[1])
    code = ('import sys,site;from pathlib import Path;'
            'dependencies=Path(sys.argv[3]);'
            'site.addsitedir(str(dependencies)) if dependencies.is_dir() else None;'
            'sys.path.insert(0,str(dependencies)) if dependencies.is_dir() else None;'
            'sys.path.insert(0,sys.argv[1]);'
            'from petgen.deployment import watch;watch(sys.argv[2], initial_target_id=sys.argv[4] or None)')
    args = [str(executable), '-X', 'utf8', '-c', code, scripts, str(session),
            str(DATA_ROOT / 'deps'), initial_target_id or '']
    log = (session / 'helper.log').open('ab')
    try:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0), close_fds=True)
    finally:
        log.close()
    deadline = time.monotonic()+20
    while time.monotonic() < deadline:
        status = _read_watch_status(session)
        if status.get('state') == 'ready':
            return status
        if status.get('state') == 'failed' or process.poll() is not None:
            if status.get('state') != 'failed':
                status = dict(state='failed', error='Helper exited before readiness; see helper.log')
                _write_watch_status(session, status)
            raise RuntimeError('Native watcher failed: '+str(status.get('error', 'see helper.log')))
        time.sleep(.1)
    (session / 'stop.request').touch()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait(timeout=5)
    _write_watch_status(session, dict(state='failed', error='Native readiness timed out'))
    raise RuntimeError('Native watcher readiness timed out')


def _watch_dependencies(session, config):
    if 'dependencyRoot' not in config:
        return SKILL_ROOT / 'assets/runtime'
    package = resolve(config['packageRoot'])
    adapter = resolve(config['dependencyRoot'])
    if not adapter.is_relative_to(package):
        raise ValueError('Installed dependency directory must be inside its package')
    files = _read(session / 'receipt.json')['files']
    for name in ('native_transport.py', 'lazy_assets.py'):
        source = adapter / name
        if not source.is_file() or sha256(source) != files.get(str(source.relative_to(package))):
            raise ValueError('Installed dependency differs from its receipt: '+name)
    return adapter


def watch(session, *, initial_target_id=None):
    """Explicit live worker: connect, retain asset servicing, pulse, and close."""
    from websocket import WebSocketException

    session = Path(session)
    config = _read(session / 'watch.json')
    bridge = None
    state = 'starting'
    native_window = None
    try:
        adapter = _watch_dependencies(session, config)
        bridge = RuntimeBridge(config['packageRoot'], config['hostId'], config['characterId'],
                               runtime_root=config['packageRoot'], package_version=config['revision'])
        bridge.connect(adapter, native_sprite_target=initial_target_id)
        while not (session / 'stop.request').exists():
            if state == 'waiting-host':
                try:
                    bridge.connect(adapter)
                except (NativeHostUnavailable, OSError, WebSocketException) as error:
                    _write_watch_status(session, dict(state=state, pid=os.getpid(), error=str(error)))
                    time.sleep(.5)
                    continue
                state = 'starting'
            try:
                snapshot = bridge.pulse()
                if not isinstance(snapshot, dict) or snapshot.get('stopped'):
                    raise RuntimeError('Native player stopped or did not answer its pulse')
            except (RuntimeError, OSError, WebSocketException) as error:
                # A renderer failure on the same visible target stays a failed
                # installation. A retired target can return on the next open.
                if native_window is None or bridge.target_id in read_native_health(bridge.port).get('petTargetIds', ()):
                    raise
                state = 'waiting-host'
                native_window = None
                reason = str(error)
                try:
                    bridge.close()
                except (RuntimeError, OSError, WebSocketException) as cleanup_error:
                    reason += '; previous connection closed: ' + str(cleanup_error)
                _write_watch_status(session, dict(state=state, pid=os.getpid(), error=reason))
                continue
            identity = (snapshot.get('hostId'), snapshot.get('characterId'), snapshot.get('packageVersion'))
            if identity != (config['hostId'], config['characterId'], config['revision']):
                raise RuntimeError('Native player identity differs from requested binding')
            ready = _native_model_visible(snapshot) and snapshot.get('motionReady') is True
            if ready and native_window is None:
                native_window = bridge.native_window_bounds()
            state = 'ready' if ready else 'starting'
            _write_watch_status(session, dict(state=state, pid=os.getpid(),
                       timestamp=time.time(), snapshot=snapshot, initialNativeWindow=native_window))
            time.sleep(.25)
        state = 'stopped'
    except Exception as error:
        # Persist an actionable failure for the parent installer, then propagate.
        state = 'failed'
        _write_watch_status(session, dict(state=state, pid=os.getpid(), error=str(error)))
        raise
    finally:
        if bridge is not None:
            bridge.close()
        if state == 'stopped':
            _write_watch_status(session, dict(state=state, pid=os.getpid(), timestamp=time.time()))


def _restore_registry(path, before):
    if before is None:
        path.unlink(missing_ok=True)
    else:
        write_json(path, before)


def _reset_installed(root, revision, reason):
    """Retain old observations as history; this deployment needs new review."""
    path = root / 'evidence' / str(revision) / 'quality.json'
    ledger = _read(path)
    changed = False
    for gate in ledger['gates'].values():
        if gate['gate'] != 'installed' or (gate['status'] == 'unrun' and not gate['evidence']):
            continue
        changed = True
        previous = {key:copy.deepcopy(value) for key,value in gate.items() if key != 'history'}
        gate.setdefault('history', []).append(previous)
        gate.update(status='unrun', evidence=[], invalidationReason=reason)
    if changed:
        write_json(path, ledger)


def install_build(project, revision, host_id):
    root, document, target = _build(project, revision)
    readiness = installation_readiness(_read(root / 'evidence' / str(revision) / 'quality.json'))
    if not readiness['installationReady']:
        raise ValueError('Installation coverage/evidence incomplete: '
                         f"{len(readiness['missingItems'])} missing items, "
                         f"{len(readiness['missingGates'])} missing gates, "
                         f"{len(readiness['unavailableRequiredActions'])} unavailable actions, "
                         f"{len(readiness['unavailableRequiredTransitions'])} unavailable transitions, "
                         f"{len(readiness['pendingGates'])} pending structure/visual/native gates")
    registry_path = DATA_ROOT / 'registry.json'
    before = _read(registry_path)
    previous_session = before.get('activeInstallation') if before else None
    host = inspect_host(SKILL_ROOT / 'assets/runtime')
    if host['hostId'] != host_id:
        raise NativeHostUnavailable('Unknown native host; selection retained')
    if not ((host['owner'] == 'native-sprite' and host['spriteVisible'])
            or (host['owner'] == 'local-model' and previous_session)):
        raise NativeHostUnavailable('Exit the current player and show the original Codex sprite before installing')
    exported = package_build(root, revision, host_id)
    package = Path(exported['outputRoot'])
    character = _read(target / 'character.json')['characterId']
    session = root / 'installs' / (str(revision)+'-'+uuid.uuid4().hex[:10])
    session.mkdir(parents=True)
    config = dict(packageRoot=str(package), dependencyRoot=str(package),
                  hostId=host_id, characterId=character, revision=str(revision))
    write_json(session / 'watch.json', config)
    receipt = dict(revision=str(revision), hostId=host_id, characterId=character,
                   registryBefore=before, projectInstalledBefore=document['installedRevision'],
                   packageRoot=str(package), files={str(path.relative_to(package)):sha256(path)
                       for path in package.rglob('*') if path.is_file()},
                   sessionRoot=str(session), state='prepared')
    write_json(session / 'receipt.json', receipt)
    if previous_session:
        _stop_watch(previous_session)
    try:
        ready = _start_watch(session, initial_target_id=host['targetId'])
        registry = copy.deepcopy(before) if before else dict(version=1, characters={})
        registry['characters'][character] = dict(packageRoot=str(package), packageVersion=str(revision),
                                      allowedHostIds=[host_id], manifest='manifest.json')
        registry.update(selectedCharacterId=character, activeInstallation=str(session))
        write_json(registry_path, registry)
        document['installedRevision'] = str(revision)
        write_json(root / 'project.json', document)
        receipt.update(state='installed', ready=ready)
        write_json(session / 'receipt.json', receipt)
        _reset_installed(root, revision, 'New installation requires post-install review')
    except Exception as error:
        # Roll back local selection and restore the prior helper on failed apply.
        _stop_watch(session)
        _restore_registry(registry_path, before)
        document['installedRevision'] = receipt['projectInstalledBefore']
        write_json(root / 'project.json', document)
        receipt.update(state='failed', error=str(error))
        write_json(session / 'receipt.json', receipt)
        if previous_session:
            _start_watch(previous_session)
        raise
    return receipt


def rollback_install(project, revision):
    root, document = load_project(project)
    registry_path = DATA_ROOT / 'registry.json'
    current = _read(registry_path)
    if not current or not current.get('activeInstallation'):
        raise ValueError('No local model installation to roll back')
    session = Path(current['activeInstallation'])
    if not session.resolve().is_relative_to(root / 'installs'):
        raise ValueError('Active installation belongs to another project')
    receipt = _read(session / 'receipt.json')
    if receipt['revision'] != str(revision) or receipt['state'] != 'installed':
        raise ValueError('Revision is not the current installed receipt')
    before = receipt['registryBefore']
    previous_session = before.get('activeInstallation') if before else None
    _stop_watch(session)
    try:
        if previous_session:
            _start_watch(previous_session)
        _restore_registry(registry_path, before)
        document['installedRevision'] = receipt['projectInstalledBefore']
        write_json(root / 'project.json', document)
    except Exception:
        _restore_registry(registry_path, current)
        document['installedRevision'] = receipt['revision']
        write_json(root / 'project.json', document)
        _start_watch(session)
        raise
    receipt['state'] = 'rolled-back'
    _reset_installed(root, revision, 'Installation rolled back; historical evidence retained')
    write_json(session / 'receipt.json', receipt)
    return dict(rolledBackRevision=str(revision), restoredRevision=document['installedRevision'],
                sessionRoot=str(session))
