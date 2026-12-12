"""Render and inventory the material parts of one frozen VRM outfit."""
from base64 import b64decode
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from threading import Thread
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener

from PIL import Image, ImageDraw

from .local_preview import PreviewHandler, preview_server
from .local_preview import _browser_path, _stop
from .vrm_library import motion_for, parse_glb, verify


ANGLES = (0, 45, 90, 180)
CANVAS = (384, 416)
SHEET_ROWS = 10
PAGE_ROUTE = '/__petgen_vrm_part_review__.html'
PAGE = b"""<!doctype html><html lang="en"><meta charset="utf-8"><title>VRM part review</title>
<div id="stage" style="width:384px;height:416px"></div><script src="/host.js"></script></html>"""

OPEN_PLAYER = """async (outfit) => {
  const manifestURL = new URL('/manifest.json', location.href).href;
  const manifest = await (await fetch(manifestURL)).json();
  const player = await PetVrmPlayer.mount(document.querySelector('#stage'), {
    manifest, manifestURL, outfit, clock:'fixed'
  });
  window.reviewPlayer = player;
  const root = player.active?.vrm?.scene;
  if (!root || typeof root.traverse !== 'function') {
    throw new Error('This frozen player does not expose the loaded VRM scene for part review');
  }
  const slots = [];
  const meshes = [];
  root.traverse(mesh => {
    if (!mesh.isMesh || !mesh.geometry.getAttribute('position')) return;
    const entry = {mesh, meshIndex:meshes.length, layerMask:mesh.layers.mask, groups:mesh.geometry.groups};
    const materials = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    const keys = Array.isArray(mesh.material)
      ? [...new Set(entry.groups.map(group => group.materialIndex))]
      : [0];
    for (const materialSlot of keys) {
      const material = materials[materialSlot];
      if (!material) continue;
      const groups = Array.isArray(mesh.material)
        ? entry.groups.filter(group => group.materialIndex === materialSlot)
        : null;
      slots.push({...entry, material, materialSlot, renderGroups:groups});
    }
    meshes.push(entry);
  });
  if (!slots.length) throw new Error('This VRM contains no renderable mesh material slots');
  window.reviewMeshes = meshes;
  window.reviewSlots = slots;
  window.reviewRestore = () => {
    for (const entry of meshes) {
      entry.mesh.layers.mask = entry.layerMask;
      entry.mesh.geometry.groups = entry.groups;
    }
  };
  return player.snapshot();
}"""

PART_METADATA = """(includeBindings) => {
  const root = reviewPlayer.active.vrm.scene;
  root.updateMatrixWorld(true);
  return reviewSlots.map((slot, idx) => {
    const {mesh,material,materialSlot,renderGroups,meshIndex} = slot;
    const {geometry} = mesh;
    const position = geometry.getAttribute('position');
    const joints = geometry.getAttribute('skinIndex');
    const weights = geometry.getAttribute('skinWeight');
    const count = geometry.index?.count ?? position.count;
    const groups = renderGroups ?? [{start:0,count}];
    const drawStart = geometry.drawRange.start;
    const drawEnd = Math.min(count, drawStart + geometry.drawRange.count);
    const seen = new Uint8Array(position.count);
    const localMin = [Infinity,Infinity,Infinity], localMax = [-Infinity,-Infinity,-Infinity];
    const worldMin = [Infinity,Infinity,Infinity], worldMax = [-Infinity,-Infinity,-Infinity];
    const point = mesh.position.clone();
    const binding = new Map();
    let vertices = 0, indices = 0;
    for (const group of groups) {
      const start = Math.max(drawStart, group.start);
      const end = Math.min(drawEnd, group.start + group.count);
      indices += Math.max(0, end - start);
      for (let offset = start; offset < end; offset++) {
        const i = geometry.index ? geometry.index.getX(offset) : offset;
        if (seen[i]) continue;
        seen[i] = 1;
        vertices++;
        const local = [position.getX(i),position.getY(i),position.getZ(i)];
        mesh.getVertexPosition(i, point).applyMatrix4(mesh.matrixWorld);
        const world = [point.x,point.y,point.z];
        for (let axis = 0; axis < 3; axis++) {
          localMin[axis] = Math.min(localMin[axis],local[axis]);
          localMax[axis] = Math.max(localMax[axis],local[axis]);
          worldMin[axis] = Math.min(worldMin[axis],world[axis]);
          worldMax[axis] = Math.max(worldMax[axis],world[axis]);
        }
        if (!(includeBindings && joints && weights && mesh.skeleton)) continue;
        const jointValues = [joints.getX(i),joints.getY(i),joints.getZ(i),joints.getW(i)];
        const weightValues = [weights.getX(i),weights.getY(i),weights.getZ(i),weights.getW(i)];
        weightValues.forEach((weight, lane) => {
          if (weight <= 0) return;
          const jointIndex = jointValues[lane];
          const hit = binding.get(jointIndex) ?? {
            jointIndex, bone:mesh.skeleton.bones[jointIndex]?.name ?? '', weightSum:0, influences:0
          };
          hit.weightSum += weight;
          hit.influences++;
          binding.set(jointIndex,hit);
        });
      }
    }
    const nodePath = [];
    for (let at=mesh; at && at !== root; at=at.parent) nodePath.unshift(at.name || at.type);
    return {
      partIndex:idx, meshIndex, meshName:mesh.name, nodePath, materialSlot,
      material:{
        name:material.name,type:material.type,alphaTest:material.alphaTest,
        transparent:material.transparent,side:material.side,visible:material.visible,
        baseTextureSize:material.map?.image
          ? [material.map.image.width,material.map.image.height] : null
      },
      skinned:Boolean(mesh.isSkinnedMesh),
      vertexCount:vertices,
      drawCount:indices,
      triangleCount:indices / 3,
      localBounds:vertices ? {min:localMin,max:localMax} : null,
      worldBounds:vertices ? {min:worldMin,max:worldMax} : null,
      binding:includeBindings ? [...binding.values()].sort((a,b) => a.jointIndex-b.jointIndex) : null
    };
  });
}"""

RENDER_PART = """({partIndex,angles}) => {
  const slot = partIndex === null ? null : reviewSlots[partIndex];
  try {
    if (slot) {
      for (const entry of reviewMeshes) {
        if (entry.mesh !== slot.mesh) entry.mesh.layers.mask = 0;
      }
      if (slot.renderGroups) slot.mesh.geometry.groups = slot.renderGroups;
    }
    return angles.map(angle => {
      reviewPlayer.setView(angle);
      return reviewPlayer.capture();
    });
  } finally {
    reviewRestore();
  }
}"""

SET_CLOCK = """async ({name, time}) => {
  const player = reviewPlayer;
  if (name !== null) {
    await player.play(name);
    const duration = player.snapshot().duration;
    if (time > duration) throw new Error(`Time ${time}s exceeds clip duration ${duration}s`);
  }
  // Fixed 60 Hz updates keep secondary motion on the same clock as the pose.
  const frames = Math.floor(time*60);
  for (let i=0; i<frames; i++) player.step(1/60);
  const rest = time-frames/60;
  if (rest > 0 && (name === null || player.snapshot().time < time - 1e-9)) player.step(rest);
  return player.snapshot();
}"""


class PartReviewHandler(PreviewHandler):
    def do_GET(self):
        if urlsplit(self.path).path == PAGE_ROUTE:
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(PAGE)))
            self.end_headers()
            self.wfile.write(PAGE)
        else:
            super().do_GET()


class _BrowserPage:
    """The few loopback DevTools operations needed for a frozen render page."""
    def __init__(self, connection):
        self.connection = connection
        self.sequence = 0

    def command(self, name, params):
        self.sequence += 1
        self.connection.send(json.dumps({'id': self.sequence, 'method': name, 'params': params}))
        while True:
            response = json.loads(self.connection.recv())
            if response.get('id') != self.sequence:
                continue
            if 'error' in response:
                raise RuntimeError(response['error']['message'])
            result = response['result']
            if details := result.get('exceptionDetails'):
                raise RuntimeError(details.get('exception', {}).get('description') or details.get('text'))
            return result

    def evaluate(self, function, argument=None):
        result = self.command('Runtime.evaluate', {
            'expression': f'({function})({json.dumps(argument)})',
            'returnByValue': True,
            'awaitPromise': True,
        })
        return result['result'].get('value')


def _debug_target(profile, process):
    http = build_opener(ProxyHandler({}))
    port_file = profile/'DevToolsActivePort'
    wait_until = monotonic()+20
    while monotonic() < wait_until and process.poll() is None:
        try:
            port = int(port_file.read_text().splitlines()[0])
            with http.open(f'http://127.0.0.1:{port}/json/list', timeout=1) as response:
                for target in json.load(response):
                    uri = urlsplit(target.get('webSocketDebuggerUrl', ''))
                    if target['type'] == 'page' and uri.scheme == 'ws' and uri.hostname == '127.0.0.1' and uri.port == port:
                        return target['webSocketDebuggerUrl']
        except (OSError, ValueError, IndexError):
            pass
        sleep(.1)
    raise RuntimeError('The isolated Chrome or Edge review page did not start')


@contextmanager
def _review_page(base):
    try:
        from websocket import WebSocketException, create_connection
    except ImportError as error:
        raise ValueError('Install websocket-client for VRM part review: pip install websocket-client') from error

    with preview_server(base, handler=PartReviewHandler) as server, TemporaryDirectory(
        prefix='vrm-part-review-', ignore_cleanup_errors=True,
    ) as profile_path:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        process = None
        try:
            url = f'http://127.0.0.1:{server.server_port}{PAGE_ROUTE}'
            process = subprocess.Popen([
                _browser_path(None), '--headless=new', '--no-first-run', '--no-default-browser-check',
                '--remote-debugging-port=0', '--enable-unsafe-swiftshader', '--disable-background-networking',
                f'--user-data-dir={profile_path}', url,
            ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            debugger = _debug_target(Path(profile_path), process)
            connection = create_connection(debugger, timeout=120, suppress_origin=True, http_no_proxy=['127.0.0.1'])
            try:
                page = _BrowserPage(connection)
                page.command('Emulation.setDeviceMetricsOverride', {
                    'width': CANVAS[0], 'height': CANVAS[1], 'deviceScaleFactor': 1, 'mobile': False,
                })
                wait_until = monotonic()+20
                while not page.evaluate('() => Boolean(window.PetVrmPlayer)'):
                    if monotonic() >= wait_until:
                        raise RuntimeError('The frozen host.js did not initialize')
                    sleep(.1)
                yield page
            finally:
                # A graceful close lets the browser release files in the isolated profile.
                try:
                    page.command('Browser.close', {})
                except (OSError, WebSocketException):
                    if process.poll() is None:
                        _stop(process)
                finally:
                    connection.close()
        finally:
            if process is not None:
                _stop(process)
            server.shutdown()
            worker.join()


def _catalog(model):
    """Inventory of the frozen glTF mesh primitives before the browser imports them."""
    doc = parse_glb(model, 'VRMC_vrm')
    return {
        'nodes': [{'nodeIndex': index, 'name': node.get('name'), 'meshIndex': node['mesh'], 'skinIndex': node.get('skin')}
                  for index, node in enumerate(doc.get('nodes', [])) if 'mesh' in node],
        'primitives': [{'meshIndex': index, 'meshName': mesh.get('name'), 'primitiveIndex': primitive_index,
                        'materialIndex': primitive.get('material'), 'mode': primitive.get('mode', 4),
                        'attributes': sorted(primitive.get('attributes', {}))}
                       for index, mesh in enumerate(doc.get('meshes', []))
                       for primitive_index, primitive in enumerate(mesh['primitives'])],
        'materials': [{'materialIndex': index, 'name': material.get('name'), 'alphaMode': material.get('alphaMode', 'OPAQUE'),
                       'extensions': sorted(material.get('extensions', {}))}
                      for index, material in enumerate(doc.get('materials', []))],
    }


def _capture(page, output, phase, part_index=None):
    group = 'combined' if part_index is None else f'part-{part_index:03d}'
    target = output / 'frames' / phase / group
    target.mkdir(parents=True, exist_ok=True)
    images = page.evaluate(RENDER_PART, {'partIndex': part_index, 'angles': ANGLES})
    captures = []
    for degrees, data in zip(ANGLES, images, strict=True):
        header, _, encoded = data.partition(',')
        if header != 'data:image/png;base64':
            raise ValueError('Expected a PNG capture from the VRM player')
        payload = b64decode(encoded, validate=True)
        image = Image.open(BytesIO(payload)).convert('RGBA')
        if image.size != CANVAS:
            raise ValueError(f'Unexpected capture size {image.size} for {group}')
        stored = target / f'{degrees:03}.png'
        stored.write_bytes(payload)
        alpha = image.getchannel('A')
        captures.append({
            'yawDegrees': degrees, 'path': stored.relative_to(output).as_posix(),
            'alphaBounds': alpha.getbbox(), 'nonzeroAlphaPixels': CANVAS[0]*CANVAS[1]-alpha.histogram()[0],
            'sha256': sha256(payload).hexdigest(),
        })
    return captures


def _sheet(output, phases, parts):
    rows = [('Combined', None)]
    rows.extend((f"{p['partIndex']:03d} {p['meshName']} [{p['materialSlot']}] {p['material']['name']}", p['partIndex'])
                for p in parts)
    width, height, label_width = 112, 137, 215
    sheets = []
    for start in range(0, len(rows), SHEET_ROWS):
        batch = rows[start:start+SHEET_ROWS]
        image = Image.new('RGB', (label_width+width*len(ANGLES)*len(phases), 25+height*len(batch)), '#e1d9d0')
        draw = ImageDraw.Draw(image)
        for column, (phase, data) in enumerate(phases.items()):
            for view_index, degrees in enumerate(ANGLES):
                x = label_width+width*(column*len(ANGLES)+view_index)
                draw.text((x+4,6),f'{phase} {degrees} deg',fill='#2b2530')
                for row_index, (name, part_index) in enumerate(batch):
                    if column == 0 and view_index == 0:
                        draw.text((7, 33+height*row_index), name[:35], fill='#2b2530')
                    captures = data['combined'] if part_index is None else data['parts'][part_index]['frames']
                    frame = Image.open(output/captures[view_index]['path']).convert('RGBA')
                    frame.thumbnail((width-6, height-6), Image.Resampling.LANCZOS)
                    image.paste(frame,(x+(width-frame.width)//2,25+height*row_index),frame)
        filename = f'review-{len(sheets)+1:02}.jpg'
        image.save(output/filename, quality=91)
        sheets.append(filename)
    return sheets


def _capture_phase(page, output, name, action, time, include_bindings):
    clock = page.evaluate(SET_CLOCK, {'name': action, 'time': time})
    render_time = clock['time'] if action else time
    if action and (clock['actionId'] != action or abs(render_time-time) > 1e-6):
        raise ValueError(f'The player drew {render_time}s instead of {time}s for {action}')
    all_parts = page.evaluate(PART_METADATA, include_bindings)
    combined = _capture(page, output, name)
    if not any(frame['nonzeroAlphaPixels'] for frame in combined):
        raise ValueError('The shared player drew no visible character pixels')
    for part in all_parts:
        part['frames'] = _capture(page, output, name, part['partIndex'])
    return {'clock': clock, 'renderTimeSeconds': render_time, 'combined': combined, 'parts': all_parts}


def review(library, revision, outfit, output, action=None, time=0.0):
    """Review one frozen outfit in the shared player and return its report."""
    if not isfinite(time) or time < 0:
        raise ValueError('VRM review time must be a finite nonnegative number of seconds')
    library, output = Path(library).resolve(), Path(output).resolve()
    if revision is None:
        revision = json.loads((library/'active.json').read_bytes())['revision']
    base, manifest = verify(library, revision)
    if outfit not in manifest['outfits']:
        raise ValueError(f'Unknown outfit: {outfit}')
    if action is not None and action not in manifest['actions']:
        raise ValueError(f'Unknown action: {action}')
    if output.is_relative_to(library):
        raise ValueError('Save VRM review evidence outside the frozen library')
    model = manifest['outfits'][outfit]['model']
    source = _catalog(base/model['url'])
    output.mkdir(parents=True, exist_ok=True)
    with _review_page(base) as page:
        frozen = page.evaluate(OPEN_PLAYER, outfit)
        if frozen['modelSha256'] != model['sha256'] or frozen['revision'] != revision:
            raise ValueError('Browser loaded a different model or revision')
        phases = {'idle': _capture_phase(page, output, 'idle', None, time if action is None else 0, True)}
        if action is not None:
            animated = _capture_phase(page, output, 'action', action, time, False)
            if animated['clock']['motionSha256'] != motion_for(manifest['actions'][action], outfit)['sha256']:
                raise ValueError('Browser loaded a different animation')
            phases['action'] = animated

    report = {
        'schemaVersion': 1, 'revision': revision, 'outfit': outfit, 'action': action,
        'timeSeconds': time, 'modelSha256': model['sha256'], 'hostSha256': manifest['player']['host.js'],
        'imageSize': CANVAS, 'yawDegrees': ANGLES, 'partCount': len(phases['idle']['parts']),
        'sourceCatalog': source, 'phases': phases,
        'sheets': _sheet(output, phases, phases['idle']['parts']),
        'reportPath': str(output/'report.json'),
    }
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')
    return report
