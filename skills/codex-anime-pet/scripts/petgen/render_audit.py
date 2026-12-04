"""Sample frozen action poses and inspect detached, visible alpha components."""
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import secrets
import struct
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

from .coverage_diagnostics import CoverageRays, diagnose_transparent_coverage
from .deployment import _build, PreviewHandler, preview_server
from .project import sha256, write_json
from .video_preview import ALPHA_FRAME_SIZE, _browser_path, _stop
from .windows_paths import makedirs, native, open_path, read_text, resolve


_TRANSPARENT_ENCODING = 'rgb24-face-plus-one-alpha-reject-v1'
_TRANSPARENT_CLASSES = ('confirmedInteriorMatte', 'confirmedOpenBoundaryMatte', 'sourceAlphaZero',
                        'unresolvedRejection', 'coveredRejection', 'noRejectedFragment')
_TRANSPARENT_REASONS = (
    'base-source-alpha-zero', 'lining-coverage', 'pose-palm-alpha-zero',
    'directional-matte-mix-zero', 'directional-matte-final-zero', 'directional-cutout-mask',
    'directional-depth-rejection', 'face-mask', 'occlusion-policy-alpha',
    'authored-directional-cutout', 'opaque-backing-threshold', 'subbyte-coverage',
)


def _transparent_sample(rgba, raw, owners):
    codes = np.frombuffer(raw, np.uint8).reshape(rgba.shape)
    flags = codes[..., 3]
    face = codes[..., 0].astype(np.int32) + 256*codes[..., 1].astype(np.int32) + 65536*codes[..., 2].astype(np.int32)
    geometry = face > 0
    reasons = flags & 15
    if (np.any(geometry != (flags > 0)) or np.any(face > len(owners)) or
            np.any(geometry & ((reasons == 0) | (reasons > len(_TRANSPARENT_REASONS))))):
        raise ValueError('Invalid transparent fragment witness')
    transparent = rgba[..., 3] == 0
    matte = (reasons == 4) | (reasons == 5)
    bound_opaque = (flags & 32) != 0
    source_zero = ((flags & 16) != 0) & ((reasons == 1) | matte)
    diagnosed = transparent & geometry & matte & bound_opaque
    # Only call it a hole if no eight-connected transparent path reaches the exterior.
    interior = cv2.copyMakeBorder(transparent.astype(np.uint8), 1, 1, 1, 1,
                                  cv2.BORDER_CONSTANT, value=1)
    cv2.floodFill(interior, None, (0, 0), 2, flags=8)
    enclosed = interior[1:-1, 1:-1] == 1
    masks = dict(confirmedInteriorMatte=diagnosed & enclosed,
                 confirmedOpenBoundaryMatte=diagnosed & ~enclosed,
                 sourceAlphaZero=transparent & geometry & source_zero,
                 unresolvedRejection=transparent & geometry & ~diagnosed & ~source_zero,
                 coveredRejection=~transparent & geometry,
                 noRejectedFragment=transparent & ~geometry)
    classifications = np.zeros(flags.shape, dtype=np.uint8)
    for code, name in enumerate(_TRANSPARENT_CLASSES):
        classifications[masks[name]] = code
    keys = np.stack([np.asarray(owners, dtype=np.int32)[face[geometry]-1],
                     ((flags[geometry] & 64) != 0).astype(np.int32), reasons[geometry],
                     classifications[geometry]], axis=-1)
    groups = Counter({tuple(map(int, key)): int(count)
                      for key, count in zip(*np.unique(keys, axis=0, return_counts=True), strict=True)})
    totals = Counter({name: int(mask.sum()) for name, mask in masks.items()})
    return totals, groups


def _transparent_summary(totals, groups, affected, captures):
    if not captures:
        return dict(status='unavailable', observedCaptures=0)
    return dict(status='sampled', encoding=_TRANSPARENT_ENCODING, observedCaptures=captures,
                affectedCaptures=affected, pixelCounts=dict(totals),
                byOwner=[dict(owner=owner, side='back' if side else 'front',
                              reason=_TRANSPARENT_REASONS[reason-1], classification=_TRANSPARENT_CLASSES[category],
                              pixels=pixels)
                         for (owner,side,reason,category), pixels in groups.most_common()])


@dataclass
class RenderedSample:
    capture_id: str
    rgba: np.ndarray
    face_ids: np.ndarray | None


def audit_rendered_components(samples, face_owners, *, required_ids=None, body_owners=(),
                              protected_faces=(), detached_owners=()):
    """Report detached visible regions. Callers supply explicitly registered legal separation."""
    required_ids = None if required_ids is None else set(required_ids)
    face_owners = tuple(face_owners)
    body_owners, protected_faces, detached_owners = map(set, (body_owners, protected_faces, detached_owners))
    records = []
    capture_ids = set()
    corpus_faces_in_core = set()
    for sample in samples:
        rgba = sample.rgba
        if sample.capture_id in capture_ids or rgba.ndim != 3 or rgba.shape[2] != 4 or rgba.dtype != np.uint8:
            raise ValueError('Unique capture ID and byte RGBA witness required per frame')
        capture_ids.add(sample.capture_id)
        alpha = rgba[..., 3]
        face_ids = sample.face_ids
        if face_ids is not None and (face_ids.shape != alpha.shape or
                                     not np.issubdtype(face_ids.dtype, np.signedinteger) or
                                     (face_ids.size and (face_ids.min() < -1 or face_ids.max() >= len(face_owners)))):
            raise ValueError('Face IDs must match the frame and its mesh')
        count, labels, stats, _ = cv2.connectedComponentsWithStats((alpha >= 20).astype(np.uint8), 8)
        if count == 1:
            records.append((sample.capture_id, [], False, 0))
            continue
        main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
        _, _, w, h, body_pixels = map(int, stats[main])
        main_mask = labels == main
        dist = cv2.distanceTransform((~main_mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        main_side = math.hypot(w, h)
        core_attributed = False
        if face_ids is not None:
            core_ids = face_ids[main_mask]
            known_core = core_ids[core_ids >= 0]
            core_attributed = len(known_core) >= 0.9*body_pixels
            corpus_faces_in_core.update(map(int, np.unique(known_core)))
        pieces = []
        for i, (x, y, dw, dh, area) in enumerate(stats):
            if i in (0, main):
                continue
            yy, xx = slice(y, y+dh), slice(x,x+dw)
            piece = labels[yy,xx] == i
            min_gap = float(dist[yy,xx][piece].min())
            if min_gap < max(2.0,0.004*main_side) and area <= max(2,0.00005*body_pixels):
                continue
            counts = Counter()
            if face_ids is not None:
                ids = face_ids[yy,xx][piece]
                unique, weights = np.unique(ids[ids >= 0], return_counts=True)
                counts.update({int(face):int(weight) for face,weight in zip(unique,weights)})
            pieces.append({'box':[int(x),int(y),int(dw),int(dh)], 'area':int(area),
                           'areaOverCore':round(area/body_pixels,7),
                           'gapOverCoreDiagonal':round(min_gap/main_side,5),
                           'faceSamples':dict(counts), 'classifiedPixels':sum(counts.values())})
        records.append((sample.capture_id,pieces,core_attributed,body_pixels))

    appearances = Counter()
    for _,pieces,_,_ in records:
        for face in {face for p in pieces for face in p['faceSamples']}:
            appearances[face]+=1
    report=[]
    totals=Counter()
    for key,pieces,source_available,body_pixels in records:
        for p in pieces:
            counts=p['faceSamples']
            known=p['classifiedPixels']
            legal=sum(n for face,n in counts.items() if face_owners[face] in detached_owners)
            anatomy=sum(n for face,n in counts.items() if face in protected_faces)
            support=sum(n for face,n in counts.items() if face in corpus_faces_in_core or face_owners[face] in body_owners)
            dominant=max((appearances[f] for f in counts),default=0)
            owner_counts = Counter()
            for face, weight in counts.items():
                owner_counts[face_owners[face]] += weight
            p['ownerSamples'] = dict(owner_counts)
            protected=legal+sum(n for face,n in counts.items() if face in protected_faces and face_owners[face] not in detached_owners)
            if body_pixels==0 or not source_available or known<0.5*p['area']:
                kind='unattributed'
            elif protected>=.9*known:
                kind='declared_detached' if legal>=anatomy else 'protected_anatomy'
            elif (protected==0 and support>=.7*known and p['areaOverCore']<.012 and
                  (p['area']>=3 or dominant>=2)):
                kind='suspected_body_fragment'
            else:
                kind='uncertain'
            p.update(classification=kind,coreFaceSamples=support,faceRecurrence=dominant)
            totals[kind]+=1
        report.append({'captureId':key,'sourceAttributed':source_available,'corePixels':body_pixels,'pieces':pieces})
    missing_ids = sorted(required_ids-capture_ids) if required_ids is not None else None
    attribution_complete = all(available and body_pixels>0 for _,_,available,body_pixels in records)
    coverage_complete = bool(required_ids and not missing_ids and attribution_complete)
    positive = bool(totals['suspected_body_fragment'] or totals['uncertain'] or totals['unattributed'])
    status = 'review_required' if positive else 'pass' if coverage_complete else 'unassessed'
    return {'status':status,'coverageComplete':coverage_complete,'expectedCaptures':len(required_ids) if required_ids is not None else None,
            'observedCaptures':len(capture_ids),'missingCaptures':missing_ids,
            'unattributedCaptures':sum(not (available and body_pixels>0) for _,_,available,body_pixels in records),
            'totals':dict(totals),'samples':report}


_AUDIT_CAPTURE = r"""
<script>
(async () => {
 const options = AUDIT_OPTIONS;
 const post = async (path, body) => {
  const response = await fetch(options.route + '/' + path, {method:'POST', body});
  if (!response.ok) throw Error('Preview capture HTTP ' + response.status);
 };
 try {
  await previewReady;
  const preview = window.modelPreview;
  const renderer = window.modelRenderer;
  if (typeof preview?.captureFrame !== 'function' || typeof renderer?.render !== 'function') {
   throw Error('This frozen preview does not support timed frame capture');
  }
  let packet;
  const render = renderer.render.bind(renderer);
  renderer.render = current => {packet = current; return render(current);};
  const actor = document.getElementById('model');
  const picture = Object.assign(document.createElement('canvas'), {width:options.width, height:options.height});
  const ctx = picture.getContext('2d');
  const png = (source, smoothing) => {
   ctx.clearRect(0, 0, picture.width, picture.height);
   ctx.imageSmoothingEnabled = smoothing;
   const scale = Math.min(picture.width / source.width, picture.height / source.height);
   const width = source.width * scale, height = source.height * scale;
   ctx.drawImage(source, (picture.width-width)/2, (picture.height-height)/2, width, height);
   return new Promise((resolve, reject) => picture.toBlob(blob => blob ? resolve(blob) : reject(Error('Could not encode preview PNG'))));
  };
  const shape = source => {
   const scale = Math.min(picture.width / source.width, picture.height / source.height);
   return [scale, (picture.width-source.width*scale)/2, (picture.height-source.height*scale)/2];
  };
  const sampleFaceIds = (source, raw) => {
   const [scale, x, y] = shape(source);
   const pixels = new Uint8Array(picture.width*picture.height*4);
   for (let row=0; row<picture.height; row++) {
    const sy = Math.floor((row+0.5-y)/scale);
    if (sy<0 || sy>=source.height) continue;
    for (let col=0; col<picture.width; col++) {
     const sx = Math.floor((col+0.5-x)/scale);
     if (sx<0 || sx>=source.width) continue;
     const offset = (sy*source.width+sx)*4;
     pixels.set(raw.subarray(offset,offset+4),(row*picture.width+col)*4);
    }
   }
   return pixels;
  };
  const initial = preview.captureFrame(0, {actionId:options.action, yawDegrees:options.yaws[0]});
  const durationMs = initial.durationMs;
  if (!Number.isFinite(durationMs) || durationMs <= 0) throw Error('Invalid action duration');
  const lastMs = Math.max(0, durationMs - Math.min(.001, durationMs/2));
  const times = options.times ?? Array.from({length:options.samples}, (_,i) => options.samples===1 ? 0 : lastMs*i/(options.samples-1));
  if (times.some(time => time >= durationMs)) throw Error('A requested action time is outside the clip');
  const plan = options.yaws.flatMap(yaw => times.map(timeMs => ({yaw, timeMs})));
  const scene = window.modelScene;
  const owners = scene?.face_owners;
  const hasFaceIds = window.PetModelRenderer?.faceIdEncoding === 'rgb24-le-plus-one' &&
   (Array.isArray(owners) || ArrayBuffer.isView(owners)) && owners.length>0;
  const hasMaterialIds=hasFaceIds&&owners.length<=0xfffff&&PetModelRenderer.materialIdEncoding==='rgb20-face-plus-one-bit20-side-bit21-state';
  const hasTransparentCoverage=hasFaceIds&&!scene.frontContactFaces&&
     PetModelRenderer.transparentCoverageEncoding==='rgb24-face-plus-one-alpha-reject-v1';
  const coverageCanvas=hasTransparentCoverage?document.createElement('canvas'):null;
  let coverageRenderer;
  if(coverageCanvas){
   coverageCanvas.width=actor.width;coverageCanvas.height=actor.height;
   coverageRenderer=await PetModelRenderer.create(coverageCanvas,scene,{baseURL:new URL(options.resourceBase ?? location.href,location.href).href,coverageWitness:1});
  }
  const clocks=[];
  const faceCanvas = hasFaceIds ? document.createElement('canvas') : null;
  let faceRenderer;
  if (hasFaceIds) {
   faceCanvas.width=actor.width;faceCanvas.height=actor.height;
   faceRenderer = await PetModelRenderer.create(faceCanvas, scene,
    {baseURL:new URL(options.resourceBase ?? location.href,location.href).href,faceIds:true,materialIds:hasMaterialIds});
  }
  const protectedRanges = Object.entries(scene?.frontContactPalmFrom ?? {}).flatMap(([side, start]) => {
   const name = 'replacement' + side[0].toUpperCase() + side.slice(1);
   const span = scene.frontContactFaces?.[name];
   return span ? [[start, span[1]]] : [];
  });
  await post('plan', JSON.stringify({durationMs, plan, hasFaceIds, hasMaterialIds, hasTransparentCoverage,
   ownerCount:hasFaceIds ? owners.length : 0, protectedRanges,
   materialEvidence:hasMaterialIds ? (scene?.materialEvidence ?? {}) : {},
   detachedOwners:scene?.appearanceAuditDetachedOwners ?? []}));
  if (hasFaceIds) {
   const bytes = new ArrayBuffer(4*owners.length);
   const values = new DataView(bytes);
   for (let i=0; i<owners.length; i++) values.setInt32(4*i,owners[i],true);
   await post('owners',bytes);
  }
  for (let i = 0; i < plan.length; i++) {
   const {yaw, timeMs} = plan[i];
   preview.captureFrame(0, {actionId:options.action, yawDegrees:yaw, startMs:timeMs});
   const keys=['sourceFrameId','sourceClockMs','sourcePtsMs','sourceNextFrameId','sourceNextPtsMs','sampleTimeMs','sourceSpanMode'];
   clocks.push(Object.fromEntries(keys.map(key=>[key,packet?.[key]??null])));
   await post('rgba/' + i, await png(actor, true));
   if (hasFaceIds) {
    if (faceCanvas.width !== actor.width || faceCanvas.height !== actor.height) {
     faceCanvas.width=actor.width;faceCanvas.height=actor.height;
    }
    if (!faceRenderer.render(packet)) throw Error('The same pose could not be drawn in the face ID pass');
    await post('ids/' + i, sampleFaceIds(faceCanvas,faceRenderer.readPixels()));
   }
   if(coverageRenderer){
    if(coverageCanvas.width!==actor.width||coverageCanvas.height!==actor.height){
     coverageCanvas.width=actor.width;coverageCanvas.height=actor.height;
    }
    if(!coverageRenderer.render(packet))throw Error('The same pose could not be drawn in the transparent coverage pass');
    await post('coverage/' + i, sampleFaceIds(coverageCanvas,coverageRenderer.readPixels()));
   }
  }
  coverageRenderer?.dispose();
  faceRenderer?.dispose();
  await post('done', JSON.stringify(clocks));
  window.close();
 } catch (error) {
  await post('error', String(error.message ?? error).slice(0, 2000));
 }
})();
</script>
"""


def _capture_samples(target, outfit, action_id, yaws, count, times, destination, executable, resource_base):
    width, height = ALPHA_FRAME_SIZE
    route = '/__petgen_audit_' + secrets.token_hex(16)
    options = dict(route=route, action=action_id, yaws=yaws, samples=count, times=times,
                   width=width, height=height, resourceBase=resource_base)
    preview_route = '/model-preview.html?' + urlencode(dict(outfit=outfit, action=action_id, size='source', autoplay=0))
    preview = read_text(target/'model-preview.html')
    html = (preview + _AUDIT_CAPTURE.replace('AUDIT_OPTIONS', json.dumps(options).replace('<', '\\u003c'))).encode('utf-8')
    state = dict(plan=None, owners_received=False, received=0, error=None, last_update=monotonic())
    complete = Event()
    max_png_size = width*height*5

    class AuditHandler(PreviewHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self):
            if self.path != preview_route:
                return super().do_GET()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self):
            if not self.path.startswith(route+'/') or complete.is_set():
                self.send_error(404)
                return
            method, _, index = self.path[len(route)+1:].partition('/')
            self.connection.settimeout(15)
            try:
                length = int(self.headers.get('Content-Length', '-1'))
                limit = 4*state['plan']['ownerCount'] if method == 'owners' and state['plan'] else max_png_size
                if not 0 <= length <= limit:
                    raise ValueError('Invalid audit response size')
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('Audit response was truncated')
                if method == 'plan':
                    plan = json.loads(body)
                    expected_count = len(yaws)*(count if times is None else len(times))
                    if (state['plan'] is not None or len(plan['plan']) != expected_count or
                            type(plan['hasFaceIds']) is not bool or type(plan['hasMaterialIds']) is not bool or
                            type(plan.get('hasTransparentCoverage', False)) is not bool or
                            (plan.get('hasTransparentCoverage', False) and not plan['hasFaceIds']) or
                            (plan['hasMaterialIds'] and (not plan['hasFaceIds'] or plan['ownerCount'] > 0xfffff)) or
                            type(plan['ownerCount']) is not int or
                            not 0 <= plan['ownerCount'] <= 0xffffff or bool(plan['ownerCount']) != plan['hasFaceIds']):
                        raise ValueError('The preview returned an invalid audit capture plan')
                    plan.setdefault('hasTransparentCoverage', False)
                    state['plan'] = plan
                elif method == 'owners':
                    if (not state['plan'] or not state['plan']['hasFaceIds'] or state['owners_received'] or
                            len(body) != limit):
                        raise ValueError('Face owner table does not match the capture plan')
                    with open_path(destination/'face-owners.i32le', 'wb') as file:
                        file.write(body)
                    state['owners_received'] = True
                elif method in ('rgba', 'ids', 'coverage'):
                    plan = state['plan']
                    if plan is None or (plan['hasFaceIds'] and not state['owners_received']):
                        raise ValueError('The preview has not provided capture metadata')
                    filenames = ('rgba', 'ids') if plan['hasFaceIds'] else ('rgba',)
                    if plan['hasTransparentCoverage']:
                        filenames += ('coverage',)
                    shot, kind = divmod(state['received'], len(filenames))
                    if not index.isdecimal() or int(index) != shot or shot >= len(plan['plan']) or method != filenames[kind]:
                        raise ValueError('Audit sample arrived out of order')
                    label = 'material-ids' if method == 'ids' and plan['hasMaterialIds'] else method
                    raster_path = destination / f'{shot:04d}-{label}.png'
                    if method == 'coverage':
                        if len(body) != width*height*4:
                            raise ValueError('Transparent coverage bytes do not match the capture dimensions')
                        with open_path(destination/f'{shot:04d}-coverage-rgba8', 'wb') as file:
                            file.write(body)
                    elif method == 'ids':
                        if len(body) != width*height*4:
                            raise ValueError('Face ID bytes do not match the capture dimensions')
                        with open_path(raster_path, 'wb') as file:
                            Image.frombytes('RGBA', (width, height), body).save(file, format='PNG')
                    else:
                        if body[:8] != b'\x89PNG\r\n\x1a\n' or body[16:24] != struct.pack('>II', width, height):
                            raise ValueError('Audit sample is not a PNG with the requested dimensions')
                        with open_path(raster_path, 'wb') as file:
                            file.write(body)
                    state['received'] += 1
                elif method == 'done':
                    plan = state['plan']
                    if plan is None or state['received'] != len(plan['plan'])*(1+plan['hasFaceIds']+plan['hasTransparentCoverage']):
                        raise ValueError('Preview ended before every planned sample arrived')
                    clocks = json.loads(body)
                    if not isinstance(clocks, list) or len(clocks) != len(plan['plan']):
                        raise ValueError('Source clock records do not match the capture plan')
                    plan['sourceClocks'] = clocks
                elif method == 'error':
                    raise ValueError(body.decode('utf-8', errors='replace'))
                else:
                    raise ValueError('Unknown audit capture response')
                state['last_update'] = monotonic()
            except (OSError, ValueError, KeyError, TypeError) as exc:
                state['error'] = str(exc)
                complete.set()
                self.send_error(400)
                return
            self.send_response(204)
            self.end_headers()
            if method == 'done':
                complete.set()

    profile = TemporaryDirectory(prefix='pet-audit-')
    try:
        with preview_server(target, handler=AuditHandler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                url = f'http://127.0.0.1:{server.server_port}{preview_route}'
                chrome = subprocess.Popen([executable, '--headless=new', '--no-first-run', '--no-default-browser-check',
                    '--disable-background-networking', '--disable-extensions', '--disable-http-cache', '--mute-audio', f'--user-data-dir={profile.name}', url],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    while not complete.wait(.25):
                        if chrome.poll() is not None:
                            raise RuntimeError('Browser exited before the audit capture completed')
                        if monotonic() - state['last_update'] > 45:
                            raise RuntimeError('Preview audit capture made no progress for 45 seconds')
                    if state['error']:
                        raise RuntimeError(state['error'])
                finally:
                    try:
                        chrome.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        _stop(chrome)
            finally:
                server.shutdown()
    finally:
        # A Chromium child can hold the isolated profile after the parent exits on Windows.
        for attempt in range(10):
            try:
                profile.cleanup()
                break
            except PermissionError as exc:
                if attempt == 9:
                    if state['plan'] is not None:
                        state['plan']['profileCleanupError'] = str(exc)
                    break
                sleep(.2)
    return state['plan']


def _render_coverage_inputs(scene, owners):
    def flags(name):
        values = np.asarray(scene.get(name, np.zeros(len(owners), bool)), dtype=bool)
        if values.shape != owners.shape:
            raise ValueError('Material registration table does not match the captured mesh')
        return values

    front = flags('known_faces') & flags('semantic_known_faces')
    back = flags('backKnownFaces') & (owners > 0)
    registered = np.where(np.stack((front, back)), 'compiled', '')
    inferred = np.stack((flags('inferredMaterialAvailable'), flags('inferredBackMaterialAvailable')))
    proxy_range = (scene.get('frontBackgroundFill') or {}).get('faces')
    return registered, inferred, proxy_range


def _render_coverage_diagnosis(rgba, owners, visible_ids, facing, unbound, raw, inputs):
    registered, inferred, proxy_range = inputs
    if raw is None:
        rejected = np.full(rgba.shape[:2], -1, dtype=np.int32)
        rejected_back = np.zeros(rgba.shape[:2], dtype=bool)
    else:
        codes = np.frombuffer(raw, np.uint8).reshape(rgba.shape)
        rejected = (codes[..., :3].astype(np.int32) @ [1,256,65536]) - 1
        rejected_back = (codes[..., 3] & 64) != 0
    if facing is None:
        ids, back = rejected, rejected_back
    else:
        visible = (visible_ids >= 0) & (rgba[..., 3] > 16)
        ids = np.where(visible, visible_ids, rejected)
        back = np.where(visible, facing != 0, rejected_back)
    proxy = None
    if proxy_range is not None:
        lo, hi = proxy_range
        proxy = (ids >= lo) & (ids < hi)
        ids = np.where(proxy, -1, ids)
    report, _, _, _ = diagnose_transparent_coverage(
        rgba, CoverageRays(ids, back), owners, registered, inferred, proxy=proxy, unbound=unbound)
    return report


class _CoverageDiagnosisCollector:
    _NEXT_EVIDENCE = {
        'visibleUnboundColor': 'registered-visible-source-of-the-same-part',
        'unregisteredBackSurface': 'visible-registered-backing-and-matching-posed-shape',
        'activeSurfaceLowCoverage': 'independent-posed-shape-and-alpha-rejection',
    }

    def __init__(self):
        self.totals = Counter()
        self.regions = {}
        self.captures = 0

    def record(self, diagnosis, yaw, time_ms, source_clock, witnesses):
        self.captures += 1
        self.totals.update(diagnosis['pixelCounts'])
        peaks = []
        for part in diagnosis['byPart']:
            kind = part['classification']
            if kind not in self._NEXT_EVIDENCE:
                continue
            key = kind, part['side'], part['owner'], part['sourceEvidence']
            row = self.regions.setdefault(key, dict(
                classification=kind, side=part['side'], owner=part['owner'],
                sourceEvidence=part['sourceEvidence'], pixels=0, affectedCaptures=0, peak={},
                nextEvidence=self._NEXT_EVIDENCE[kind]))
            row['pixels'] += part['pixels']
            row['affectedCaptures'] += 1
            if part['pixels'] > row['peak'].get('pixels', 0):
                peaks.append((row, part))
        if peaks:
            material = witnesses()
            for row, part in peaks:
                row['peak'] = dict(pixels=part['pixels'], box=part['box'], yaw=yaw,
                                   timeMs=time_ms, sourceClock=source_clock, witnesses=material)

    def summary(self, *, scene_sha, preview_sha, material_ids, rejected_faces):
        return dict(schema='petgen-coverage-diagnostics-v1', status='sampled' if self.captures else 'unavailable',
                    observedCaptures=self.captures,
                    modelSceneSha256=scene_sha, previewSha256=preview_sha,
                    evidence=dict(renderedMaterialIds=material_ids, rejectedFaceIds=rejected_faces,
                                  unoccludedGeometryPass=False, independentPosedShape=False),
                    pixelCounts=dict(self.totals), automaticRepairPixels=0,
                    regions=sorted(self.regions.values(), key=lambda row: -row['pixels']))


def audit_appearance(project, revision, *, outfit=None, action_id='idle', output=None,
                     yaw_degrees=None, samples=9, time_ms=None, browser=None):
    """Capture a finite review of detached visible pieces using the frozen preview."""
    if not isinstance(action_id, str) or not action_id:
        raise ValueError('Audit action must be a nonempty ID')
    if type(samples) is not int or samples < 1:
        raise ValueError('Audit samples must be a positive integer')
    requested = (0, -22.5, 22.5, -90, 90, 180) if yaw_degrees is None else tuple(yaw_degrees)
    if not requested or any(type(yaw) not in (int, float) or not math.isfinite(yaw) for yaw in requested):
        raise ValueError('Audit yaws must be finite angles')
    yaws = tuple(dict.fromkeys((yaw+180)%360-180 for yaw in requested))
    times = None if time_ms is None else tuple(time_ms)
    if times is not None and (not times or any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)):
        raise ValueError('Audit times must be finite nonnegative milliseconds')
    if times is not None:
        times = tuple(sorted(set(times)))

    root, _, target = _build(project, revision)
    scene_path = target/'model-scene.json'
    scene = json.loads(read_text(scene_path))
    manifest = json.loads(read_text(target/'character.json'))
    outfits = scene.get('outfitScenes') or manifest.get('outfits', {})
    default = scene.get('defaultOutfit') or manifest.get('defaultOutfit') or scene.get('outfitId') or next(iter(outfits), None)
    chosen = outfit if outfit is not None else default
    if chosen is None or chosen not in (outfits or {default: None}):
        raise ValueError('Unknown audit outfit: '+str(chosen))
    if chosen != default and isinstance(outfits.get(chosen), str):
        scene_path = target/outfits[chosen]
        scene = json.loads(read_text(scene_path))
    resource_base = None
    if performance := scene.get('performances', {}).get(action_id):
        scene_path = target/performance['sceneURL']
        scene = json.loads(read_text(scene_path))
        if scene.get('sceneResourceBase') != 'package-root':
            resource_base = performance['sceneURL']
    executable = _browser_path(browser)
    destination = (resolve(Path(output).expanduser()) if output else
                   root/'evidence'/revision/'render-audit'/secrets.token_hex(8))
    if destination.is_relative_to(root/'builds') or destination.is_relative_to(target):
        raise ValueError('Audit output must be outside frozen builds')
    makedirs(destination, exist_ok=False)
    path = destination/'report.json'
    result = dict(
        schema='petgen-render-audit-v1', revision=revision, outfit=chosen, action=action_id,
        buildManifestSha256=sha256(target/'character.json'), previewSha256=sha256(target/'model-preview.html'),
        coverage='sampled', completeActionCoverage=False, completeViewCoverage=False,
        assessment='detached-alpha-components', report=str(path),
    )
    try:
        capture = _capture_samples(target, chosen, action_id, yaws, samples, times, destination, executable, resource_base)
        owners = ()
        if capture['hasFaceIds']:
            with open_path(destination/'face-owners.i32le', 'rb') as file:
                owners = np.frombuffer(file.read(), dtype='<i4').tolist()
        transparent_samples = []
        palms = {face for first, last in capture['protectedRanges'] for face in range(first, last)}

        material_samples = []
        front_hits = Counter()
        back_pixels = 0
        owner_array = np.asarray(owners, dtype=np.int32)
        coverage_samples = []
        coverage_collector = _CoverageDiagnosisCollector()
        coverage_available = bool(owners and (capture['hasMaterialIds'] or capture['hasTransparentCoverage']))
        diagnostic_inputs = _render_coverage_inputs(scene, owner_array) if coverage_available else None

        def witnessed_frames():
            nonlocal back_pixels
            for i, _ in enumerate(capture['plan']):
                with Image.open(native(destination/f'{i:04d}-rgba.png')) as picture:
                    rgba = np.asarray(picture.convert('RGBA'))
                ids = facing = failures = raw_coverage = None
                if capture['hasFaceIds'] and owners:
                    suffix = 'material-ids' if capture['hasMaterialIds'] else 'ids'
                    with Image.open(native(destination/f'{i:04d}-{suffix}.png')) as labels:
                        codes = np.asarray(labels.convert('RGBA'), dtype=np.int32)
                        packed = codes[..., :3] @ np.array([1, 256, 65536])
                        if capture['hasMaterialIds']:
                            raster = codes.astype(np.uint8)
                            raster[..., 2] &= 15
                            with open_path(destination/f'{i:04d}-ids.png', 'wb') as out:
                                Image.fromarray(raster).save(out, format='PNG')
                            ids = (packed & 0xfffff) - 1
                            facing = (packed >> 20) & 1
                            states = packed >> 21
                            visible = codes[..., 3] > 20
                            if np.any(visible & ((ids < 0) | (ids >= len(owner_array)) | (states > 4))):
                                raise ValueError('Material audit returned a visible pixel without a valid face and state')
                            present_ids = ids[visible]
                            rows = np.column_stack((facing[visible], owner_array[present_ids], states[visible]))
                            ordered, counts = np.unique(rows, axis=0, return_counts=True)
                            grouped = [dict(side=('front','back')[side], owner=int(owner),
                                            status=('evidence-unavailable','unbound','unknown-texel','source-bound','intentional-layer')[state],
                                            pixels=int(n)) for (side,owner,state),n in zip(ordered,counts)]
                            failures = visible & np.isin(states, (1,2))
                            faces, hits = np.unique(ids[failures], return_counts=True)
                            front, counts = np.unique(ids[failures & (facing == 0)], return_counts=True)
                            front_hits.update({int(face): int(n) for face, n in zip(front, counts, strict=True)})
                            back_pixels += int(np.count_nonzero(failures & (facing == 1)))
                            material_samples.append(dict(alphaThreshold=20, validVisiblePixels=int(visible.sum()),
                                groups=grouped, unboundPixels=int((visible & (states==1)).sum()),
                                unknownTexelPixels=int((visible & (states==2)).sum()),
                                evidenceUnavailablePixels=int((visible & (states==0)).sum()),
                                missingFaces=[dict(face=int(face), pixels=int(n)) for face,n in zip(faces,hits)]))
                        else:
                            ids = packed - 1
                        ids[codes[..., 3] == 0] = -1
                if capture['hasTransparentCoverage']:
                    path = destination/f'{i:04d}-coverage-rgba8'
                    with open_path(path, 'rb') as source:
                        raw_coverage = source.read()
                    counts, grouped = _transparent_sample(rgba, raw_coverage, owner_array)
                    transparent_samples.append((counts, grouped, path))
                if diagnostic_inputs is not None:
                    coverage_samples.append(_render_coverage_diagnosis(
                        rgba, owner_array, ids, facing, failures, raw_coverage, diagnostic_inputs))
                yield RenderedSample(str(i), rgba, ids)

        audit = audit_rendered_components(witnessed_frames(), owners, protected_faces=palms,
                                          required_ids=(str(i) for i in range(len(capture['plan']))),
                                          detached_owners=capture['detachedOwners'])
        action_duration_ms = capture['durationMs']
        for i, (sample, clock) in enumerate(zip(audit['samples'], capture['plan'], strict=True)):
            sample.update(clock)
            sample['sourceClock'] = capture['sourceClocks'][i]
            if capture['hasMaterialIds']:
                sample['materialAudit'] = material_samples[i]
                sample['materialIds'] = f'{i:04d}-material-ids.png'
            sample['rgba'] = f'{i:04d}-rgba.png'
            if transparent_samples:
                counts, _, witness = transparent_samples[i]
                sample['transparentCoverage'] = dict(pixelCounts=dict(counts), witness=witness.name,
                                                     witnessSha256=sha256(witness))
            if capture['hasFaceIds'] and owners:
                sample['faceIds'] = f'{i:04d}-ids.png'
            if coverage_samples:
                diagnosis = coverage_samples[i]
                files = [sample['rgba']]
                if capture['hasMaterialIds']:
                    files.append(sample['materialIds'])
                if transparent_samples:
                    files.append(sample['transparentCoverage']['witness'])
                diagnosis['witnesses'] = [dict(path=name, sha256=sha256(destination/name)) for name in files]
                sample['coverageDiagnosis'] = diagnosis
                coverage_collector.record(diagnosis, sample['yaw'], sample['timeMs'],
                                          sample['sourceClock'], lambda: diagnosis['witnesses'])
        result["sampleCoverageComplete"] = audit.pop("coverageComplete")
        result.update(audit)
        detached_status = result['status']
        result.update(durationMs=action_duration_ms, yawDegrees=list(yaws),
                      requestedCaptures=len(capture['plan']),
                      sourceAttribution='face-ids' if capture['hasFaceIds'] and owners else 'unavailable')
        available = capture['hasMaterialIds']
        atlas_evidence = capture['materialEvidence'] if available else {}
        unresolved = {}
        for sample in audit['samples']:
            for record in sample.get('materialAudit', {}).get('groups', []):
                if record['status'] not in ('unbound', 'unknown-texel'):
                    continue
                key = record['side'], record['owner'], record['status']
                row = unresolved.setdefault(key, dict(record, pixels=0, affectedCaptures=0, peak={}))
                row['pixels'] += record['pixels']
                row['affectedCaptures'] += 1
                if record['pixels'] > row['peak'].get('pixels', 0):
                    row['peak'] = dict(pixels=record['pixels'], yaw=sample['yaw'], timeMs=sample['timeMs'],
                                       sourceClock=sample['sourceClock'], materialIds=sample['materialIds'])
            if available and not atlas_evidence:
                sample['materialAudit']['unknownTexelPixels'] = None
        unbound_pixels = sum(w['unboundPixels'] for w in material_samples)
        unknown_texels = sum(w['unknownTexelPixels'] or 0 for w in material_samples)
        unavailable_pixels = sum(w['evidenceUnavailablePixels'] for w in material_samples)
        visible_pixels = sum(w['validVisiblePixels'] for w in material_samples)
        material_status = (
            'fail' if unbound_pixels or unknown_texels else
            'unassessed' if not available or not atlas_evidence or not visible_pixels or unavailable_pixels else 'pass')
        transparent_totals = Counter()
        transparent_groups = Counter()
        for counts, grouped, _ in transparent_samples:
            transparent_totals.update(counts)
            transparent_groups.update(grouped)
        result['transparentCoverage'] = _transparent_summary(
            transparent_totals, transparent_groups,
            sum(bool(counts['confirmedInteriorMatte']) for counts, _, _ in transparent_samples),
            len(transparent_samples))
        result['coverageDiagnosis'] = coverage_collector.summary(
            scene_sha=sha256(scene_path), preview_sha=result['previewSha256'],
            material_ids=capture['hasMaterialIds'], rejected_faces=capture['hasTransparentCoverage'])
        result['materialCoverage'] = dict(status=material_status)
        result['detachedComponents'] = dict(status='fail' if detached_status == 'review_required' else detached_status)
        if material_status == 'fail':
            result['status'] = 'fail'
        elif transparent_totals['confirmedInteriorMatte']:
            result['status'] = 'review_required'
        elif detached_status == 'pass' and material_status == 'unassessed':
            result['status'] = 'unassessed'
        result['materialAudit'] = dict(
            assessment='visible-material-branches',
            pixelsAboveAlpha=20,
            status='sampled' if available else 'unavailable',
            colorHeuristic=False,
            pixelEncoding='rgb20-face-plus-one-bit20-side-bit21-state' if available else None,
            atlasEvidence=atlas_evidence or 'unavailable',
            sourceClockCaptures=sum(row.get('sourceFrameId') is not None and row.get('sourceClockMs') is not None
                                    for row in capture['sourceClocks']),
            unboundPixels=unbound_pixels if available else None,
            unknownTexelPixels=unknown_texels if atlas_evidence else None,
            evidenceUnavailablePixels=unavailable_pixels if available else None,
            missingByOwner=sorted(unresolved.values(), key=lambda row: (-row['pixels'], row['side'], row['owner'])),
        )
        if not performance:
            from .reference_views import record_reference_view_plan
            record_reference_view_plan(result, target, manifest.get('outfits', {}).get(chosen, {}).get('model'),
                                       scene, front_hits, back_pixels)
        if owners:
            result.update(faceOwners='face-owners.i32le', faceOwnerCount=len(owners),
                          faceOwnersSha256=sha256(destination/'face-owners.i32le'))
        if 'profileCleanupError' in capture:
            result['profileCleanupError'] = capture['profileCleanupError']
    except (OSError, ValueError, RuntimeError) as exc:
        result.update(status='unassessed', materialCoverage={'status':'unassessed'},
                      detachedComponents={'status':'unassessed'}, error=str(exc))
        write_json(path, result)
        raise RuntimeError(f'Appearance audit failed; see {path}: {exc}') from exc
    write_json(path, result)
    return result
