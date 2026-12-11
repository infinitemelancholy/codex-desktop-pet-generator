"""Mount a versioned VRM library on the selected, visible Codex pet host."""
from contextlib import ExitStack
import json
from pathlib import Path
import time
from uuid import uuid4

from .deployment import _watch_status_io
from .native_resources import NativeResources
from .project import SKILL_ROOT, sha256, write_json
from .runtime_bridge import _HOST_STATE, _native_transport, _single_target
from .vrm_library import verify

RUNTIME = SKILL_ROOT / 'assets/runtime'


def attach(stack, library, revision, host_id, outfit, size, port):
    base, manifest = verify(library, revision)
    # Only execute the locally installed player. Character libraries supply data.
    player = SKILL_ROOT / 'assets/vrm-player/dist/host.js'
    if sha256(player) != manifest['player'].get('host.js'):
        raise ValueError('The installed player differs from the reviewed VRM package')
    native = _native_transport(RUNTIME)
    target = _single_target(native, port)
    transport = native.attach(target, port)
    stack.callback(transport.close)
    state = transport.evaluate(_HOST_STATE)
    if (state['hostId'] != host_id or state['owner'] != 'native-sprite' or
            not state['visible'] or not state['spriteVisible']):
        raise RuntimeError('The selected pet must be visible and free of another player')
    prefix = 'https://petgen.invalid/local-resource/' + uuid4().hex + '/'
    assets = [v['model'] for v in manifest['outfits'].values()] + [v['motion'] for v in manifest['actions'].values()]
    reader = NativeResources({prefix + entry['url']: base / entry['url'] for entry in assets})
    reader.install(transport)
    stack.callback(reader.close)
    for file in ('host-binding.js','action-picker.js','vrm-host.js'):
        transport.evaluate((RUNTIME / file).read_text('utf8') + '\n;true')
    transport.evaluate(player.read_text('utf8') + '\n;true')
    config = dict(hostId=host_id, characterId=library.name, packageVersion=revision)
    opts = dict(manifest=manifest, manifestURL=prefix+'manifest.json', outfit=outfit)
    args = json.dumps(config)+',Object.assign('+json.dumps(opts)+',{fetchResource:'+reader.fetch_expression+'}),'+json.dumps(size)
    previous_timeout = transport.socket.gettimeout()
    try:
        transport.socket.settimeout(45)
        result = transport.evaluate('(async()=>{window.__petVrmSession=await mountVrmPet('+args+');return window.__petVrmSession.pulse()})()', await_promise=True)
    finally:
        transport.socket.settimeout(previous_timeout)
    stack.callback(transport.evaluate, 'window.__petVrmSession?.dispose();delete window.__petVrmSession;true')
    if result.get('revision') != revision or not result.get('modelSha256'):
        raise RuntimeError('The native window did not load the requested VRM model')
    return transport


def watch(library, host_id, outfit, size, port, stop_file=None):
    library = Path(library).resolve()
    pointer = library / 'active.json'
    if size and any(n <= 0 for n in size):
        raise ValueError('Window dimensions must be positive')
    status_path = library / 'host-status.json'
    mounted = None
    last_write = 0.
    transport = None
    with ExitStack() as stack:
        try:
            while not (stop_file and stop_file.is_file()):
                revision = json.loads(pointer.read_bytes())['revision']
                if mounted != revision:
                    stack.close()
                    transport = attach(stack, library, revision, host_id, outfit, size, port)
                    mounted = revision
                    last_write = 0.
                snap = transport.evaluate('window.__petVrmSession?.pulse() || null')
                if not snap or not snap['matches']:
                    raise RuntimeError('Native host closed or switched character')
                outfit = snap['outfitId']
                now = time.monotonic()
                if now-last_write >= .5:
                    _watch_status_io(write_json, status_path, dict(hostId=host_id, **snap))
                    last_write = now
                time.sleep(.04)
        except Exception as error:
            _watch_status_io(write_json, status_path, dict(hostId=host_id, status='error', message=str(error), revision=mounted))
            raise
    _watch_status_io(write_json, status_path, dict(hostId=host_id, status='stopped', revision=mounted))
    return dict(hostId=host_id, stopped=True)
