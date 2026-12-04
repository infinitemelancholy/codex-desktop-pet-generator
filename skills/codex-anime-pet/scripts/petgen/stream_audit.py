"""Audit every frozen source exposure at the requested discrete view angles."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
from queue import Empty, Full, Queue
import secrets
import subprocess
from tempfile import TemporaryDirectory
from threading import Lock, Thread
from time import monotonic
from urllib.parse import urlencode

import cv2
import numpy as np
from PIL import Image

from .deployment import _build, PreviewHandler, preview_server
from .project import SKILL_ROOT, sha256, write_json
from .render_audit import (RenderedSample, _CoverageDiagnosisCollector, _render_coverage_diagnosis,
                           _render_coverage_inputs, _transparent_sample, _transparent_summary,
                           audit_rendered_components)
from .video_preview import _browser_path, _stop
from .windows_paths import makedirs, open_path, read_text, resolve


_MAX_BATCH_FRAMES = 8
_MAX_EDGE = 228
_RAW_BATCH_LIMIT = _MAX_BATCH_FRAMES*_MAX_EDGE**2*4*3
_MATERIAL_STATES = ('evidenceUnavailable', 'unbound', 'unknownTexel', 'sourceBound', 'intentionalLayer')


@contextmanager
def _capture(target, outfit, action, yaws, executable, resource_base, motion_path):
    route = '/__petgen_exposures_' + secrets.token_hex(16)
    preview_route = '/model-preview.html?' + urlencode(dict(outfit=outfit, action=action, size='source', autoplay=0))
    options = dict(route=route, action=action, yaws=yaws, resourceBase=resource_base, motionPath=motion_path)
    source = read_text(SKILL_ROOT/'assets/audit/stream_appearance.js')
    script = source.replace('STREAM_OPTIONS', json.dumps(options).replace('<', '\\u003c'))
    html = (read_text(target/'model-preview.html')+'\n<script>\n'+script+'\n</script>\n').encode('utf-8')
    incoming = Queue(maxsize=2)
    posted = set()
    lock = Lock()

    class Handler(PreviewHandler):
        protocol_version = 'HTTP/1.1'

        def handle(self):
            try:
                super().handle()
            except ConnectionResetError:
                self.close_connection = True

        def do_GET(self):
            if self.path != preview_route:
                return super().do_GET()
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)

        def do_POST(self):
            if not self.path.startswith(route+'/'):
                return self.send_error(404)
            name = self.path[len(route)+1:]
            self.connection.settimeout(15)
            try:
                size = int(self.headers.get('Content-Length', '-1'))
                limit = 32*1024*1024 if name == 'plan' else _RAW_BATCH_LIMIT
                if not 0 <= size <= limit:
                    raise ValueError('Invalid exposure audit payload length')
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError('Truncated exposure audit payload')
                with lock:
                    if name not in posted:
                        incoming.put((name, body), timeout=15)
                        posted.add(name)
            except (Full, OSError, ValueError) as error:
                return self.send_error(400, str(error))
            self.send_response(204)
            self.end_headers()

    with preview_server(target, handler=Handler) as server, TemporaryDirectory(
            prefix='pet-exposures-', ignore_cleanup_errors=True) as profile:
        Thread(target=server.serve_forever, daemon=True).start()
        url = f'http://127.0.0.1:{server.server_port}{preview_route}'
        with subprocess.Popen([executable, '--headless=new', '--no-first-run', '--no-default-browser-check',
                '--disable-background-networking', '--disable-extensions', '--disable-http-cache', '--mute-audio',
                f'--user-data-dir={profile}', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as chrome:
            def receive():
                deadline = monotonic()+90
                while monotonic() < deadline:
                    try:
                        name, body = incoming.get(timeout=.25)
                    except Empty:
                        if chrome.poll() is not None:
                            raise RuntimeError('Browser exited before the exposure audit completed')
                        continue
                    if name == 'error':
                        raise RuntimeError(body.decode('utf-8', errors='replace'))
                    return name, body
                raise RuntimeError('Exposure audit browser made no progress for 90 seconds')
            try:
                yield receive
            finally:
                _stop(chrome)
                server.shutdown()


def _check_source(target, action, plan):
    records = plan['plan']
    result = dict(status='unassessed', expectedExposures=None, matchedExposures=None,
                  frozenKeys=len(records), uniqueFrozenSourceIds=len({r['sourceFrameId'] for r in records
                                                                    if r['sourceFrameId'] is not None}),
                  runtimeClocksVerified=plan['clocked'], first=records[0], last=records[-1])
    if not plan['clocked']:
        return dict(result, reason='frozen-runtime-source-clock-unavailable')
    descriptor = target/'motion-reference-report.json'
    if not descriptor.is_file():
        return dict(result, reason='frozen-source-descriptor-unavailable')
    bindings = json.loads(read_text(descriptor)).get('motionOverrideReport', [])
    binding = next((item for item in bindings if item['actionId'] == action), None)
    if not binding:
        return dict(result, reason='source-action-registration-unavailable')
    reference = target/'recipe/motion-references'/(binding['observationReferenceId']+'.json')
    if not reference.is_file():
        return dict(result, reason='frozen-source-record-unavailable')
    source = json.loads(read_text(reference))
    frames = source['frames']
    if binding['sourceFrameCount'] != len(frames):
        segments = binding.get('actorSelection', {}).get('sourceSegments', [])
        if not segments:
            return dict(result, reason='source-selection-range-unavailable')
        frames = [frame for frame in frames if any(piece['firstFrame'] <= frame['index'] <= piece['lastFrame']
                                                   for piece in segments)]
        if binding['sourceFrameCount'] != len(frames):
            return dict(result, reason='source-selection-range-unavailable')
    origin = frames[0]['ptsMs']
    matched = sum(record['sourceFrameId'] == frame['sourceFrameId']
                  and abs(record['sourcePtsMs']-frame['ptsMs']) <= 1e-6
                  and abs(record['timeMs']-(frame['ptsMs']-origin)) <= 1e-6
                  for record, frame in zip(records, frames))
    terminal = not plan['loop'] and len(records) == len(frames)+1
    terminal_ok = (terminal and abs(records[-1]['timeMs']-plan['durationMs']) <= 1e-6
                   and records[-1]['sourceFrameId'] == records[-2]['sourceFrameId']
                   and abs(records[-1]['sourcePtsMs']-records[-2]['sourcePtsMs']) <= 1e-6)
    if plan['loop']:
        sequence_ok = len(records) == len(frames)
    else:
        sequence_ok = terminal_ok or (len(records) == len(frames)
                                      and abs(records[-1]['timeMs']-plan['durationMs']) <= 1e-6)
    holds = [(piece['firstFrame'], piece['lastFrame']) for piece in
             binding.get('actorSelection', {}).get('sourceSegments', []) if piece.get('mode') == 'hold-last']
    expected_end = frames[-1]['ptsMs']-origin+frames[-1]['durationMs']
    duration_ok = abs(plan['durationMs']-expected_end) <= 1e-6
    return dict(result, status='verified' if matched == len(frames) and sequence_ok and duration_ok else 'mismatch',
                matchedExposures=matched, expectedExposures=len(frames), distinctTerminalKey=terminal_ok,
                expectedDurationMs=expected_end,
                sourceRecordSha256=sha256(reference), declaredPoseHoldRanges=holds,
                declaredHeldExposures=sum(end-start+1 for start,end in holds))


def _decode_labels(raw, shape, plan):
    codes = np.frombuffer(raw, np.uint8).reshape(shape)
    packed = codes[..., 0].astype(np.int32) | (codes[..., 1].astype(np.int32)<<8) | (codes[..., 2].astype(np.int32)<<16)
    if plan['hasMaterialIds']:
        ids = (packed & 0xfffff)-1
        states = packed >> 21
        visible = codes[..., 3] > 20
        if np.any(visible & ((ids < 0) | (ids >= len(plan['owners'])) | (states > 4))):
            raise ValueError('Exposure audit returned invalid visible material IDs')
        facing = (packed >> 20) & 1
        counts = np.bincount(states[visible], minlength=len(_MATERIAL_STATES))
        failed = visible & ((states == 1) | (states == 2))
        failures, frequency = np.unique(packed[failed], return_counts=True)
    else:
        ids = packed-1
        counts = facing = failed = None
        failures, frequency = (), ()
    ids[codes[..., 3] == 0] = -1
    return ids, counts, zip(failures, frequency), facing, failed


def _fragment_scores(rgba, ids, protected):
    count, labels, stats, _ = cv2.connectedComponentsWithStats((rgba[..., 3] >= 20).astype(np.uint8), connectivity=8)
    if count < 3:
        return {}
    core = 1+int(stats[1:, cv2.CC_STAT_AREA].argmax())
    core_mask = labels == core
    core_area = int(stats[core, cv2.CC_STAT_AREA])
    core_diagonal = math.hypot(*stats[core, 2:4])
    distance = cv2.distanceTransform((~core_mask).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    core_attributed = ids is not None and np.count_nonzero(ids[core_mask] >= 0) >= .9*core_area
    sizes, gaps = [], []
    for index in range(1, count):
        if index == core:
            continue
        x, y, width, height, area = map(int, stats[index])
        region = (slice(y,y+height), slice(x,x+width))
        mask = labels[region] == index
        gap = float(distance[region][mask].min())
        if gap < max(2,.004*core_diagonal) and area <= max(2,.00005*core_area):
            continue
        if core_attributed and protected.any():
            faces = ids[region][mask]
            known = faces[faces >= 0]
            if len(known) >= .5*area and np.count_nonzero(protected[known]) >= .9*len(known):
                continue
        sizes.append(area)
        gaps.append(gap)
    return {'largestDetached':max(sizes), 'mostDistantDetached':max(gaps)} if sizes else {}

def _write_witnesses(output, angle, retained, plan):
    witnesses, files = {}, {}
    for category, (score, index, rgba, raw, coverage) in retained.items():
        if index not in files:
            stem = f'{angle:02d}-{index:05d}'
            path = output/(stem+'.png')
            with open_path(path, 'wb') as handle:
                Image.fromarray(rgba).save(handle, format='PNG')
            linked = dict(rgba=path.name, rgbaSha256=sha256(path))
            if raw is not None:
                labels = output/(stem+'.ids-rgba8')
                with open_path(labels, 'wb') as handle:
                    handle.write(raw)
                linked.update(ids=labels.name, idsSha256=sha256(labels))
            if coverage is not None:
                probe = output/(stem+'.coverage-rgba8')
                with open_path(probe, 'wb') as handle:
                    handle.write(coverage)
                linked.update(coverage=probe.name, coverageSha256=sha256(probe))
            files[index] = linked
        witnesses[category] = dict(kind=category, score=score, key=index,
                                   clock=plan['plan'][index], **files[index])
    return witnesses

def _analyze(receive, plan, yaws, output, *, front_hits=None, diagnostics=None, scene=None):
    width, height = plan['width'], plan['height']
    shape = (height, width, 4)
    raster_bytes = width*height*4
    has_coverage = plan.get('hasTransparentCoverage', False)
    label_end = raster_bytes*(1+plan['hasFaceIds'])
    capture_bytes = label_end+raster_bytes*has_coverage
    frames = len(plan['plan'])
    angles = []
    staged = []
    owners = plan['owners']
    owner_array = np.asarray(owners, dtype=np.int32)
    diagnostic_inputs = (_render_coverage_inputs(scene, owner_array)
                         if diagnostics is not None and owners and (plan['hasMaterialIds'] or has_coverage)
                         else None)
    protected = {face for start,end in plan['protectedRanges'] for face in range(start,end)}
    legal_owners = set(plan['detachedOwners'])
    protected_labels = np.asarray([i in protected or owner in legal_owners for i, owner in enumerate(owners)], dtype=bool)

    def samples():
        for angle,yaw in enumerate(yaws):
            digest = hashlib.sha256()
            transparent_digest = hashlib.sha256()
            transparent_totals = Counter()
            transparent_groups = Counter()
            transparent_affected = 0
            index = batch = 0
            material = Counter()
            affected = Counter()
            peaks = Counter()
            retained = {}
            while True:
                name, data = receive()
                if name == f'angle/{angle}':
                    if index != frames:
                        raise RuntimeError(f'Angle {yaw} captured {index} of {frames} planned frames')
                    break
                if (index >= frames or name != f'batch/{angle}/{batch}'
                        or len(data) != capture_bytes*min(frames-index,_MAX_BATCH_FRAMES)):
                    raise RuntimeError(f'Unexpected exposure batch {name}')
                batch += 1
                if not has_coverage:
                    digest.update(data)
                for offset in range(0,len(data),capture_bytes):
                    rgba = np.frombuffer(data,np.uint8,count=raster_bytes,offset=offset).reshape(shape)
                    raw = data[offset+raster_bytes:offset+label_end] if plan['hasFaceIds'] else None
                    coverage = data[offset+label_end:offset+capture_bytes] if has_coverage else None
                    if coverage is not None:
                        digest.update(data[offset:offset+label_end])
                        transparent_digest.update(coverage)
                    ids = facing = unbound = None
                    scores = {}
                    if raw is not None:
                        ids, counts, failures, facing, unbound = _decode_labels(raw,shape,plan)
                        if counts is not None:
                            for key,value in zip(_MATERIAL_STATES, counts, strict=True):
                                material[key] += int(value)
                                affected[key] += int(bool(value))
                            for code, count in failures:
                                face = (int(code)&0xfffff)-1
                                side = 'back' if code & 0x100000 else 'front'
                                if front_hits is not None and side == 'front':
                                    front_hits[face] += int(count)
                                state = _MATERIAL_STATES[int(code)>>21]
                                peaks[(owners[face],side,state)] += int(count)
                            if counts[1] or counts[2]:
                                scores['largestMissingMaterial'] = int(counts[1]+counts[2])
                    if coverage is not None:
                        counts, grouped = _transparent_sample(rgba, coverage, owner_array)
                        transparent_totals.update(counts)
                        transparent_groups.update(grouped)
                        if counts['confirmedInteriorMatte']:
                            transparent_affected += 1
                            scores['largestTransparentMatteHole'] = counts['confirmedInteriorMatte']
                    if diagnostic_inputs is not None:
                        diagnosis = _render_coverage_diagnosis(
                            rgba, owner_array, ids, facing, unbound, coverage, diagnostic_inputs)
                        clock = plan['plan'][index]

                        def witness_digests():
                            return {name: hashlib.sha256(blob).hexdigest() for name, blob in (
                                ('rgba8', rgba), ('materialIdsRgba8', raw), ('rejectedFacesRgba8', coverage))
                                    if blob is not None}

                        diagnostics.record(diagnosis, yaw, clock['timeMs'], clock, witness_digests)
                        ranked = diagnosis['pixelCounts']
                        for category in ('unregisteredBackSurface', 'activeSurfaceLowCoverage'):
                            if ranked[category]:
                                scores[category] = ranked[category]
                    scores.update(_fragment_scores(rgba,ids,protected_labels))
                    for category, score in scores.items():
                        if category not in retained or score > retained[category][0]:
                            retained[category] = (score,index,rgba.copy(),raw,coverage)
                    yield RenderedSample(f'{angle}/{index}',rgba,ids)
                    index += 1
            staged.append(retained)
            angles.append(dict(yaw=yaw, observedCaptures=index, rgbaThenIdsSha256=digest.hexdigest(),
                               timings=json.loads(data),
                               transparentCoverage=_transparent_summary(transparent_totals, transparent_groups,
                                   transparent_affected, index if has_coverage else 0),
                               transparentCoverageSha256=transparent_digest.hexdigest() if has_coverage else None,
                               materialPixels=dict(material) if plan['hasMaterialIds'] else None,
                               materialAffectedCaptures=dict(affected) if plan['hasMaterialIds'] else None,
                               materialByOwner=[dict(owner=owner,side=side,state=state,pixels=n)
                                                for (owner,side,state),n in peaks.most_common()]))
        if receive() != ('done', b''):
            raise RuntimeError('Exposure audit did not finish normally')

    audit = audit_rendered_components(samples(),owners,protected_faces=protected,
        detached_owners=plan['detachedOwners'],required_ids=(f'{angle}/{index}' for angle in range(len(yaws))
                                                            for index in range(frames)))
    for angle, result in enumerate(angles):
        start = angle*frames
        affected = Counter()
        pieces = Counter()
        for sample in audit['samples'][start:start+frames]:
            counts = Counter(piece['classification'] for piece in sample['pieces'])
            affected.update(counts.keys())
            pieces.update(counts)
        candidate_frames = staged[angle]
        review = {'suspected_body_fragment', 'uncertain', 'unattributed'}
        details = {}
        for category, (_, key, _, _, _) in candidate_frames.items():
            unresolved = [piece for piece in audit['samples'][start+key]['pieces']
                          if piece['classification'] in review]
            if unresolved or category in ('largestMissingMaterial', 'largestTransparentMatteHole',
                                          'unregisteredBackSurface', 'activeSurfaceLowCoverage'):
                details[category] = unresolved
        selected = {name: candidate_frames[name] for name in details}
        result['witnesses'] = _write_witnesses(output,angle,selected,plan)
        for name, capture in result['witnesses'].items():
            pieces_at_key = sorted(details[name],key=lambda piece: (-piece['area'],piece['box']))
            capture['unresolvedComponentCount'] = len(pieces_at_key)
            capture['components'] = [dict(box=piece['box'],area=piece['area'],
                classification=piece['classification'],classifiedPixels=piece['classifiedPixels'],
                topFaces=Counter(piece['faceSamples']).most_common(8),
                topOwners=Counter(piece['ownerSamples']).most_common(8)) for piece in pieces_at_key[:8]]
        result.update(componentAffectedCaptures=dict(affected), componentCounts=dict(pieces))
    audit.pop('samples')
    return angles,audit


def audit_source_exposures(project, revision, *, outfit=None, action_id='idle', output=None,
                           yaw_degrees=None, browser=None):
    """Read every frozen source exposure and retain bounded diagnostic witnesses."""
    if not yaw_degrees or any(type(yaw) not in (int,float) or not math.isfinite(yaw) for yaw in yaw_degrees):
        raise ValueError('Exposure audit needs explicit finite --yaw angles')
    yaws = tuple(dict.fromkeys((yaw+180)%360-180 for yaw in yaw_degrees))
    root, _, target = _build(project,revision)
    model_scene_path = target/'model-scene.json'
    scene = json.loads(read_text(model_scene_path))
    manifest = json.loads(read_text(target/'character.json'))
    outfits = scene.get('outfitScenes') or manifest.get('outfits',{})
    default = scene.get('defaultOutfit') or manifest.get('defaultOutfit') or scene.get('outfitId') or next(iter(outfits),None)
    chosen = outfit or default
    if chosen is None or chosen not in (outfits or {default:None}):
        raise ValueError('Unknown audit outfit: '+str(chosen))
    scene_path = outfits.get(chosen)
    source_target = target
    if isinstance(scene_path,str):
        relative = Path(scene_path)
        if len(relative.parts) > 2 and relative.parts[0] == 'appearances':
            source_target = target.joinpath(*relative.parts[:2])
        if chosen != default:
            model_scene_path = target/relative
            scene = json.loads(read_text(model_scene_path))
    resource_base = motion_path = None
    if performance := scene.get('performances',{}).get(action_id):
        model_scene_path = target/performance['sceneURL']
        scene = json.loads(read_text(model_scene_path))
        if scene.get('sceneResourceBase') != 'package-root':
            resource_base = performance['sceneURL']
        motion_path = performance.get('motionURL')
    destination = resolve(Path(output).expanduser()) if output else root/'evidence'/revision/'stream-audit'/secrets.token_hex(8)
    if destination.is_relative_to(root/'builds') or destination.is_relative_to(target):
        raise ValueError('Audit output must be outside frozen builds')
    executable = _browser_path(browser)
    makedirs(destination,exist_ok=False)
    path = destination/'report.json'
    result = dict(schema='petgen-source-exposure-audit-v1', revision=revision, outfit=chosen, action=action_id,
                  coverage='selected-yaws-frozen-source-exposures', completeActionCoverage=False,
                  completeViewCoverage=False, transitionCoverage=False, interpolationCoverage=False,
                  nativeCompositorCoverage=False, buildManifestSha256=sha256(target/'character.json'),
                  previewSha256=sha256(target/'model-preview.html'),
                  yawDegrees=list(yaws), report=str(path))
    began = monotonic()
    try:
        with _capture(target,chosen,action_id,yaws,executable,resource_base,motion_path) as receive:
            name, data = receive()
            if name != 'plan':
                raise RuntimeError('Missing frozen exposure plan')
            plan = json.loads(data)
            if not (plan['plan'] and 1 <= plan['width'] <= _MAX_EDGE and 1 <= plan['height'] <= _MAX_EDGE):
                raise ValueError('Invalid frozen exposure plan')
            if (type(plan.get('hasTransparentCoverage', False)) is not bool or
                    (plan.get('hasTransparentCoverage', False) and not plan['hasFaceIds'])):
                raise ValueError('Invalid transparent coverage capability in exposure plan')
            source = _check_source(source_target,action_id,plan)
            front_hits = Counter()
            coverage_collector = _CoverageDiagnosisCollector()
            angles, audit = _analyze(receive,plan,yaws,destination,front_hits=front_hits,
                                     diagnostics=coverage_collector, scene=scene)
        material_counts = Counter()
        for angle in angles:
            material_counts.update(angle['materialPixels'] or {})
        material_status = ('fail' if material_counts['unbound'] or material_counts['unknownTexel'] else
            'pass' if material_counts and sum(material_counts.values()) and plan['materialEvidence']
            and not material_counts['evidenceUnavailable'] else 'unassessed')
        transparent = Counter()
        transparent_holes = transparent_captures = 0
        for angle in angles:
            coverage = angle['transparentCoverage']
            transparent.update(coverage.get('pixelCounts', {}))
            transparent_holes += coverage.get('affectedCaptures', 0)
            transparent_captures += coverage['observedCaptures']
        status = ('fail' if material_status == 'fail' else 'review_required'
                  if audit['status'] == 'review_required' or transparent_holes
                  else 'pass' if material_status == audit['status'] == 'pass' and source['status'] == 'verified'
                  else 'unassessed')
        result.update(status=status, sourceExposureCoverage=source, sourceExposureCoverageComplete=source['status']=='verified',
                      clockPlanSha256=hashlib.sha256(json.dumps(plan['plan'],sort_keys=True,separators=(',',':')).encode()).hexdigest(),
                      rasterSize=[plan['width'],plan['height']], durationMs=plan['durationMs'], angles=angles,
                      requestedCaptures=len(plan['plan'])*len(yaws), observedCaptures=audit['observedCaptures'],
                      transparentCoverage=dict(status='sampled' if plan.get('hasTransparentCoverage') else 'unavailable',
                          affectedCaptures=transparent_holes, observedCaptures=transparent_captures,
                          pixelCounts=dict(transparent) if transparent_captures else None),
                      detachedComponents=audit, materialCoverage=dict(status=material_status,
                          atlasEvidence=plan['materialEvidence'] or None,
                          pixelCounts=dict(material_counts) if material_counts else None),
                      labelEncoding=('rgb20-face-plus-one-bit20-side-bit21-state' if plan['hasMaterialIds']
                          else 'rgb24-le-plus-one' if plan['hasFaceIds'] else None),
                      elapsedMs=round((monotonic()-began)*1000))
        result['coverageDiagnosis'] = coverage_collector.summary(
            scene_sha=sha256(model_scene_path), preview_sha=result['previewSha256'],
            material_ids=plan['hasMaterialIds'], rejected_faces=plan.get('hasTransparentCoverage', False))
        if not performance:
            from .reference_views import record_reference_view_plan
            back_pixels = sum(row['pixels'] for angle in angles for row in angle['materialByOwner']
                              if row['side'] == 'back')
            record_reference_view_plan(result, target, manifest.get('outfits', {}).get(chosen, {}).get('model'),
                                       scene, front_hits, back_pixels)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        result.update(status='unassessed',error=str(error))
        write_json(path,result)
        raise RuntimeError(f'Source exposure audit failed; see {path}: {error}') from error
    write_json(path,result)
    return result
