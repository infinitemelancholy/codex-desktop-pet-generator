"""Build and activate local VRM outfits and a shared VRM Animation catalogue."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import TemporaryDirectory
from uuid import uuid4

from .project import SKILL_ROOT, sha256
from .project_lock import project_write_lock
from .local_preview import _watch_status_io
from .windows_paths import copyfile, native, read_text, rename, resolve

ID = re.compile(r'[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}')
REVISION = re.compile(r'vrm-[0-9a-f]{24}')


def parse_glb(path, extension):
    path = Path(native(path))
    with path.open('rb') as handle:
        header = handle.read(20)
        if len(header) != 20:
            raise ValueError(f'Incomplete model or motion: {path.name}')
        magic, version, size, length, kind = struct.unpack('<4sIII4s', header)
        if (magic != b'glTF' or version != 2 or kind != b'JSON' or
                size != path.stat().st_size or length > size - 20):
            raise ValueError(f'Expected a glTF 2 binary: {path.name}')
        document = json.loads(handle.read(length))
    info = document.get('extensions', {}).get(extension, {})
    if info.get('specVersion') != '1.0':
        raise ValueError(f'{path.name} requires {extension} 1.0')
    if any('uri' in item and not item['uri'].startswith('data:')
           for key in ('buffers', 'images') for item in document.get(key, [])):
        raise ValueError('Embed referenced textures and buffers before importing the asset')
    if extension == 'VRMC_vrm_animation' and not document.get('animations'):
        raise ValueError('The motion contains no animation')
    return document


def revision_for(manifest):
    data = {key: value for key, value in manifest.items() if key != 'revision'}
    canonical = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
    return 'vrm-' + hashlib.sha256(canonical).hexdigest()[:24]


def release(library, revision):
    if not isinstance(revision, str) or not REVISION.fullmatch(revision):
        raise ValueError('Invalid VRM revision')
    base = library / 'releases' / revision
    manifest = json.loads(read_text(base / 'manifest.json'))
    if manifest.get('revision') != revision or revision_for(manifest) != revision:
        raise ValueError('The VRM manifest does not match its revision')
    return base, manifest


def referenced_assets(manifest):
    for outfit in manifest['outfits'].values():
        yield outfit['model']
        if 'expressions' in outfit:
            yield outfit['expressions']
    for action in manifest['actions'].values():
        yield action['motion']
        yield from action.get('fits', {}).values()


def verify(library, revision):
    base, manifest = release(library, revision)
    listed = {a['url']: a['sha256'] for a in referenced_assets(manifest)}
    listed.update(manifest['player'])
    root = resolve(base)
    for relative, expected in listed.items():
        path = resolve(base / relative)
        if not path.is_relative_to(root) or sha256(path) != expected:
            raise ValueError(f'VRM package resource changed: {relative}')
    return base, manifest


def motion_for(action, outfit):
    return action.get('fits', {}).get(outfit, action['motion'])


def freeze_asset(stage, path, suffix, extension):
    # The validation and digest refer to the same immutable input snapshot.
    frozen = stage / 'assets-input' / 'incoming'
    copyfile(path, frozen)
    document = parse_glb(frozen, extension)
    digest = sha256(frozen)
    relative = 'assets-input/' + digest + suffix
    frozen.replace(stage / relative)
    return dict(url=relative, sha256=digest), document


def build(library, models, actions, dist=None, fits=(), faces=None, expressions=None):
    dist = Path(dist or SKILL_ROOT / 'assets/vrm-player/dist')
    if not (dist / 'index.html').is_file() or not (dist / 'host.js').is_file():
        raise ValueError('Build the VRM player with npm ci and npm run build in assets/vrm-player')
    library = resolve(library)
    parent = library / 'releases'
    Path(native(parent)).mkdir(parents=True, exist_ok=True)
    # Digest filenames can cross MAX_PATH even when their staging directory is short.
    # Keep filesystem operations (including temporary cleanup) in the native namespace.
    with project_write_lock(library), TemporaryDirectory(dir=native(library, force=True)) as temp:
        stage = Path(temp) / 'release'
        shutil.copytree(dist, stage)
        player = {p.relative_to(stage).as_posix(): sha256(p) for p in stage.rglob('*') if p.is_file()}
        (stage / 'assets-input').mkdir()
        manifest = dict(version=1, outfits={}, actions={}, player=player)
        for group, rows, key, suffix, extension in (
            ('outfits', models, 'model', '.vrm', 'VRMC_vrm'),
            ('actions', actions, 'motion', '.vrma', 'VRMC_vrm_animation'),
        ):
            for row in rows:
                name, path = row[0], Path(row[-1])
                if not ID.fullmatch(name) or name in manifest[group]:
                    raise ValueError(f'Invalid or duplicate {group} ID: {name}')
                ref, _ = freeze_asset(stage, path, suffix, extension)
                entry = {key: ref}
                if group == 'actions':
                    entry['label'] = row[1]
                manifest[group][name] = entry
        for outfit, landmarks in (faces or {}).items():
            if outfit not in manifest['outfits']:
                raise ValueError(f'Unknown face outfit: {outfit}')
            manifest['outfits'][outfit]['face'] = landmarks
        for outfit, sheet in (expressions or {}).items():
            from PIL import Image
            if outfit not in (faces or {}):
                raise ValueError('An expression sheet needs the matching face landmarks')
            frozen = stage/'assets-input'/'incoming'
            copyfile(sheet, frozen)
            with Image.open(frozen) as image:
                if image.format != 'PNG' or image.width*2 != image.height*3:
                    raise ValueError('Expected three by two square expression tiles in a PNG')
                image.verify()
            digest = sha256(frozen)
            relative = 'assets-input/' + digest + '.png'
            frozen.replace(stage/relative)
            manifest['outfits'][outfit]['expressions'] = dict(url=relative, sha256=digest)
        for outfit, action_id, path in fits:
            if outfit not in manifest['outfits'] or action_id not in manifest['actions']:
                raise ValueError(f'Unknown fitted outfit or action: {outfit}/{action_id}')
            action = manifest['actions'][action_id]
            bound = action.setdefault('fits', {})
            if outfit in bound:
                raise ValueError(f'Duplicate motion fit for {outfit}/{action_id}')
            ref, doc = freeze_asset(stage, path, '.vrma', 'VRMC_vrm_animation')
            basis = doc.get('extras', {}).get('petgenMotionFit', {})
            if (basis.get('sourceSha256') != action['motion']['sha256'] or
                    basis.get('modelSha256') != manifest['outfits'][outfit]['model']['sha256']):
                raise ValueError(f'Motion fit was built for a different model or source clip: {outfit}/{action_id}')
            bound[outfit] = ref
        revision = revision_for(manifest)
        manifest['revision'] = revision
        (stage / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf8')
        if not Path(native(parent / revision)).exists():
            rename(stage, parent / revision)
        base, _ = verify(library, revision)
    return dict(revision=revision, path=str(base))


def select(library, revision=None):
    library = Path(library).resolve()
    pointer = library / 'active.json'
    with project_write_lock(library):
        state = json.loads(pointer.read_bytes()) if pointer.is_file() else {}
        target = revision or state.get('previous')
        if not target:
            raise ValueError('No previous VRM revision')
        verify(library, target)
        if target != state.get('revision'):
            state = dict(revision=target, previous=state.get('revision'))
            pending = library / (uuid4().hex + '.tmp')
            try:
                pending.write_text(json.dumps(state), encoding='utf8')
                _watch_status_io(pending.replace, pointer)
            finally:
                pending.unlink(missing_ok=True)
    return state


def preview(library, revision, port):
    from .local_preview import preview_server
    base, _ = verify(Path(library).resolve(), revision)
    with preview_server(base, port) as server:
        print(f'http://127.0.0.1:{server.server_port}/index.html?manifest=manifest.json', flush=True)
        server.serve_forever()


def window(library, revision, outfit, size):
    from .local_preview import preview_server
    import subprocess
    import sys
    from threading import Thread
    from urllib.parse import urlencode
    if sys.platform != 'win32':
        raise ValueError('The standalone WebView2 window requires Windows x64')
    library = Path(library).resolve()
    if revision is None:
        revision = json.loads((library/'active.json').read_bytes())['revision']
    base, manifest = verify(library, revision)
    params = {'manifest':'manifest.json','embedded':'1'}
    if outfit:
        if outfit not in manifest['outfits']:
            raise ValueError(f'Unknown outfit: {outfit}')
        params['outfit'] = outfit
    with preview_server(base, 0) as server:
        serving = Thread(target=server.serve_forever,daemon=True)
        serving.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/index.html?'+urlencode(params)
            entry = SKILL_ROOT/'assets/webview2-host/launch.ps1'
            result = subprocess.run(['powershell.exe','-NoProfile','-STA','-File',str(entry),
                                     '-Url',url,'-Width',str(size[0]),'-Height',str(size[1])])
            if result.returncode:
                raise RuntimeError(f'The WebView2 host exited with code {result.returncode}')
        finally:
            server.shutdown()
            serving.join()
    return dict(revision=revision,closed=True)
