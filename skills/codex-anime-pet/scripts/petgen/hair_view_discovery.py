"""Discover ordinary hair volume recipes from named multi-view segmentations."""

from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .hair_layer_sources import load_hair_volumes
from .windows_paths import copyfile, is_file, read_text, resolve


def _head_attachment(parts, mesh, rig):
    """Identify the common head joint from the rigid, registered face surface."""
    owners = {part['owner'] for part in parts if part['kind'] in ('face', 'head')}
    faces = mesh['known_faces'] & np.isin(mesh['face_owners'], list(owners))
    indices = np.unique(mesh['triangles'][faces])
    if not len(indices):
        return None
    joints = rig['skin_joints'][indices]
    weights = rig['skin_weights'][indices]
    candidates = []
    for joint in np.unique(joints[weights > 0.]):
        rigid = weights * (joints == joint)
        if (rig['joint_parents'][joint] >= 0 and
                np.count_nonzero(np.isclose(rigid.sum(axis=1), 1., atol=1e-8, rtol=0.)) > len(indices) / 2):
            candidates.append(str(rig['joint_names'][joint]))
    return candidates[0] if len(candidates) == 1 else None


def _segmented_strands(view, registration, directory):
    mask = resolve(directory / view['ownersPath'], strict=True)
    provenance = mask.with_suffix('.json')
    if not is_file(provenance):
        return mask, {}
    report = json.loads(read_text(provenance))
    if (not isinstance(report, dict) or report.get('schema') != 'petgen-owner-proposal-v1'
            or report.get('sourceReferenceId') != registration['referenceId']
            or report.get('sourceSha256') != registration['sourceSha256']
            or report.get('maskSha256') != registration['ownersSha256']):
        return mask, {}
    parts = [part for part in report['parts'] if part['kind'] == 'hair'
             and part.get('strandId') and part['assignedPixels'] > 0]
    unique = Counter(part['strandId'] for part in parts)
    remap = view.get('ownersRemap', {})
    return mask, {part['strandId']: (part['owner'], int(remap.get(str(part['owner']), part['owner'])))
                  for part in parts if unique[part['strandId']] == 1}


def discover_hair_volumes(root, project, source, view_specification, parts, mesh, rig, view_report,
                          *, front_only_from=None, protected_faces=()):
    """Use verified per-strand source masks with the existing volume compiler."""
    empty = None, None, {}, None
    hair_owners = {part['owner'] for part in parts if part['kind'] == 'hair'}
    if not hair_owners:
        return empty
    head = _head_attachment(parts, mesh, rig)
    if head is None:
        return empty
    specification = resolve(view_specification, strict=True)
    entries = json.loads(read_text(specification))['views']
    registered = view_report['views'][:len(entries)]
    matches = [_segmented_strands(entry, record, specification.parent)
               for entry, record in zip(entries, registered, strict=True)]
    front = view_report['frontSourceIndex']
    order = [front, *(index for index in range(len(entries)) if index != front)]
    candidate_strands = []
    for strand, (_, owner) in sorted(matches[front][1].items()):
        if owner not in hair_owners:
            continue
        views = []
        seen_sources = set()
        for index in order:
            mask, local = matches[index]
            record = registered[index]
            if (strand not in local or local[strand][1] != owner
                    or record['sourceSha256'] in seen_sources):
                continue
            seen_sources.add(record['sourceSha256'])
            views.append(dict(referenceId=record['referenceId'], sourceSha256=record['sourceSha256'],
                              chartIndex=index, maskOwner=local[strand][0],
                              maskPath=record['ownersSha256'] + '.npy', maskSha256=record['ownersSha256']))
        if len(views) >= 2:
            candidate_strands.append(dict(name=strand, rootJoint=head, owner=owner, views=views))
    if not candidate_strands:
        return empty
    with TemporaryDirectory(prefix='petgen-hair-views-') as directory:
        staging = Path(directory)
        staged = set()
        for strand in candidate_strands:
            for view in strand['views']:
                name = view['maskPath']
                if name not in staged:
                    copyfile(matches[view['chartIndex']][0], staging / name)
                    staged.add(name)
        recipe = dict(schema='petgen-hair-volume-v1', strands=candidate_strands)
        return load_hair_volumes(root, project, source, staging / 'descriptor.json', recipe, mesh, rig,
                                 view_report=view_report, front_only_from=front_only_from,
                                 protected_faces=protected_faces)
