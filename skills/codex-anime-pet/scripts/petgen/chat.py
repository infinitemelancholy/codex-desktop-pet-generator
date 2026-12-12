"""Run the two-attachment chat workflow. Codex supplies intermediate art locally."""
from collections import Counter
import json
from math import hypot
from pathlib import Path
from tempfile import TemporaryDirectory

from . import project, vrm_library
from .project_lock import project_write_lock
from .windows_paths import native, plain


def _foreground_track(frames):
    """Follow one uninterrupted, central full-body subject past edge detections."""
    if len({row['shotId'] for row in frames}) != 1:
        return None
    # Score all visible people together. Several visitors must not look like
    # a single unobstructed solo just because the tracker changed their IDs.
    coverage = Counter()
    candidates = {}
    for row in frames:
        width, height = row['width'], row['height']
        for index, person in enumerate(row['observations']):
            if person.get('inferenceKind') != 'detected-person':
                continue
            joints = {j['name']: j for j in person['joints']
                      if j['score'] >= .3 and 0 <= j['x'] < width and 0 <= j['y'] < height}
            torso = [joints[k] for k in ('left_hip', 'right_hip', 'left_shoulder', 'right_shoulder')
                     if k in joints]
            if len(torso) < 3:
                continue
            x = sum(j['x'] for j in torso)/len(torso)
            y = sum(j['y'] for j in torso)/len(torso)
            track = person['actorTrackId']
            box = person['bbox']
            size = box[3] - box[1]
            candidates.setdefault(track, []).append((index, x, y, size))
            if (.2*width < x < .8*width and size >= .35*height
                    and ('left_ankle' in joints or 'right_ankle' in joints)
                    and ('left_knee' in joints or 'right_knee' in joints)):
                coverage[track] += 1
    if not coverage:
        return None
    track, hits = coverage.most_common(1)[0]
    path = candidates[track]
    count = len(frames)
    if len(path) != count or hits < .9*count or sum(coverage.values())-hits > .1*count:
        return None
    # The box tracker flags near ties when people enter from the edge.
    # Require a continuous torso even at those frames and reject close passes.
    for i, (index, x, y, size) in enumerate(path):
        if i:
            _, px, py, prev_size = path[i-1]
            if hypot(x-px, y-py) > .12*min(size, prev_size):
                return None
        for j, other in enumerate(frames[i]['observations']):
            if j == index or other.get('inferenceKind') != 'detected-person':
                continue
            a, b, c, d = other['bbox']
            if a <= x <= c and b <= y <= d:
                return None
    return track, {row['sourceFrameId']: point[0] for row, point in zip(frames, path, strict=True)}


def _previous_artwork(projects, image_id, body):
    """Find a single consistent design for this exact image across completed dance projects."""
    design = None
    for settings in sorted(projects.glob(image_id[:16] + '-*/chat.json')):
        folder = settings.parent
        saved = json.loads(settings.read_bytes())
        if 'revision' not in saved or (body and body != saved['body']):
            continue
        receipt = folder/'renders'/saved['revision']/'render.json'
        if not receipt.is_file() or json.loads(receipt.read_bytes())['checks']['needsReview']:
            continue
        _, doc = project.load_project(folder)
        refs = {r['id']: r for r in doc['references']}
        sheet = refs[saved['sheet']]
        if sheet['toolReceipt'] != 'chat-cutouts-v1' or len(sheet['references']) != 1:
            continue
        source = refs[sheet['references'][0]]
        if source['role'] != 'character' or source['sha256'] != image_id:
            continue
        paint = refs[saved['paint']] if saved['paint'] else None
        if paint and paint['references'] != [sheet['id']]:
            continue
        identity = dict(sheet=sheet['sha256'], paint=paint and paint['sha256'], body=saved['body'],
                        face=saved['face'], proportions=saved['proportions'])
        if design and design[0] != identity:
            return None
        design = identity, folder, folder/sheet['path'], paint and folder/paint['path']
    return design


def run(image, video, *, workspace=None, sheet=None, body=None, face=None, expressions=None,
        proportions=None, actor=None, selection=None):
    from .motion_reference import analyze_project_motion

    image_id = project.sha256(image)
    video_id = project.sha256(video)
    key = image_id[:16] + '-' + video_id[:16]
    root = Path(workspace or project.DATA_ROOT/'projects'/key).resolve()
    if not (root/'project.json').exists():
        project.create_project(root, name=Path(image).stem)
    with project_write_lock(root):
        _, doc = project.load_project(root)
        for kind, digest in (('character', image_id), ('motion', video_id)):
            if any(r['role'] == kind and r['origin'] in ('uploaded', 'linked') and r['sha256'] != digest
                   for r in doc['references']):
                raise ValueError('This workspace belongs to another pair of attachments')
        art = project.import_reference(root, image, role='character')
        clip = project.import_reference(root, video, role='motion')
        context = dict(workspace=str(root), image=str(root/art['path']), video=str(root/clip['path']))
        analysis = root/'motion'/video_id
        result = analysis/'observations.json'
        record = analysis/'analysis.json'
        if not (record.is_file() and result.is_file() and
                json.loads(record.read_bytes())['digest'] == project.sha256(result)):
            analysis.mkdir(parents=True, exist_ok=True)
            info = analyze_project_motion(root, clip['id'], result)
            project.write_json(record, dict(digest=project.sha256(result), **info))
        report = json.loads(result.read_bytes())
        if report['sourceSha256'] != clip['sha256']:
            raise ValueError('Motion observations belong to another video')
        tracks = Counter(person['actorTrackId'] for row in report['frames'] for person in row['observations']
                         if person.get('inferenceKind') == 'detected-person')
        context.update(observations=str(result), tracks=dict(tracks), frames=report['frameCount'])
        if not tracks:
            raise ValueError('No tracked dancer in this video. Inspect the input and detection report')
        settings = root/'chat.json'
        saved = json.loads(settings.read_bytes()) if settings.is_file() else {}
        face_source = 'explicit' if face is not None else None
        if workspace is None and not saved and not sheet:
            previous = _previous_artwork(root.parent, image_id, body)
            if previous:
                artwork, folder, sheet, paint = previous
                body = artwork['body']
                if face is None and artwork['face']:
                    face, face_source = artwork['face'], 'reused'
                proportions = proportions if proportions is not None else artwork['proportions']
                expressions = expressions or paint
                context['artworkFrom'] = str(folder)
        body = body or saved.get('body', 'humanoid')
        context['body'] = body
        if saved.get('analysis') == project.sha256(result) and actor is None and selection is None:
            actor = saved.get('actor')
            if saved.get('selection'):
                selection = root/'renders'/saved['revision']/'selection.json'
        auto = None
        if not actor and not selection and len(tracks) > 1:
            auto = _foreground_track(report['frames'])
            context['foregroundTrack'] = auto[0] if auto else None
        if sheet:
            texture = project.import_reference(root, sheet, role='surface', origin='generated',
                                               references=(art['id'],), receipt='chat-cutouts-v1')
        else:
            texture = next((entry for entry in doc['references']
                            if entry['id'] == saved.get('sheet') and entry.get('references') == [art['id']]
                            and body == saved.get('body', 'humanoid')), None)
        if not texture:
            template = 'chat-compact.md' if body == 'compact' else 'chat-sheet.md'
            instruction = project.SKILL_ROOT/'references'/template
            return dict(status='needs_artwork', prompt=instruction.read_text('utf8'), **context)
        context['sheet'] = str(root/texture['path'])
        if face is None and saved.get('sheet') == texture['id'] and body == saved.get('body') and saved.get('face'):
            face, face_source = saved['face'], 'saved'
        context.update(face=face, faceSource=face_source)
        if expressions:
            paint = project.import_reference(root, expressions, role='surface', origin='generated',
                                             references=(texture['id'],), receipt='chat-expressions-v1')
        else:
            paint = next((entry for entry in doc['references'] if entry['id'] == saved.get('paint')
                          and entry.get('references') == [texture['id']]), None)
        context['expressions'] = str(root/paint['path']) if paint else None
        if proportions is None and saved.get('sheet') == texture['id'] and saved.get('body', 'humanoid') == body:
            proportions = saved['proportions']
        prefs = dict(sheet=texture['id'], proportions=proportions, body=body, face=face,
                     paint=paint['id'] if paint else None)
        if not actor and not selection and not auto and len(tracks) > 1:
            project.write_json(settings, prefs)
            return dict(status='needs_subject_review', **context)
        mapping = json.loads(selection.read_bytes()) if selection else None
        if selection and not isinstance(mapping, dict):
            raise ValueError('Select the dancer using a source-frame to observation-index object')
        receipt = render(root, result, context, proportions, actor, auto[1] if auto else mapping)
        prefs['face'] = receipt['face']
        project.write_json(settings, dict(**prefs, revision=receipt['revision'],
                           analysis=receipt['motion']['observationSha256'], actor=actor, selection=mapping is not None))
        return receipt


def render(root, observations, context, proportions, actor, mapping):
    from . import chat_review, face_landmarks, image_model, sheet_model
    from .vrm_reference_motion import build_motion
    from .vrm_fit_motion import fit_motion
    from .vrm_export import export_video

    library = root/'library'
    with TemporaryDirectory(dir=native(root, force=True)) as tmp:
        work = Path(plain(tmp))
        recipe, model = work/'parts.json', work/'outfit.vrm'
        raw, fitted = work/'dance.vrma', work/'fitted.vrma'
        compact = context['body'] == 'compact'
        if compact:
            parts = sheet_model.register_compact(context['sheet'], recipe, *(proportions or ()))
        else:
            parts = sheet_model.register(context['sheet'], recipe, **dict(zip(('chin','hem','hair'), proportions or ())))
        if context['face'] is None:
            face = face_landmarks.locate(parts, compact)
            context = dict(context, face=face, faceSource='detected' if face else 'unresolved')
            if not face and context['expressions']:
                raise ValueError('Could not place the expression sheet. Measure --face on the front cutout')
        image_model.build(recipe, model)
        motion = build_motion(observations, model, raw, actor_track_id=actor, selection=mapping,
                              broad_feet=True, weight_shift=True)
        models, actions = [('default', model)], [('dance','Dance',raw)]
        stage = vrm_library.build(work/'source', models, actions)
        fit = fit_motion(work/'source', stage['revision'], 'default', 'dance', fitted, front_contact=True)
        release = vrm_library.build(library, models, actions, fits=[('default','dance',fitted)],
                                    faces={'default': context['face']} if context['face'] else None,
                                    expressions={'default': context['expressions']} if context['expressions'] else None)
        revision = release['revision']
        destination = root/'renders'/revision
        destination.mkdir(parents=True, exist_ok=True)
        recipe.replace(destination/'parts.json')
        if mapping is not None:
            project.write_json(destination/'selection.json', mapping)
    video = export_video(library, revision, 'default', 'dance', destination/'dance.webm')
    checks = chat_review.inspect(library/'releases'/revision, video)
    if context['face'] is None:
        checks.update(needsReview=True, faceReview='Check for a visible face and supply --face if present')
    receipt = dict(status='rendered', library=str(library), revision=revision, output=video, checks=checks,
                   recipe=str(destination/'parts.json'), fitSha256=fit['fitSha256'],
                   motion={k:v for k,v in motion.items() if k != 'output'}, **context)
    project.write_json(destination/'render.json', receipt)
    return receipt
