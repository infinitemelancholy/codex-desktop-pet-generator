"""Bind a projected appearance's coverage to independently registered surface UV."""
from pathlib import Path

import numpy as np

from .mesh import fingerprint
from .project import sha256


_SCHEMA = 'petgen-registered-surface-alpha-v1'
_ARRAYS = ('positions', 'triangles', 'uv', 'face_owners', 'known_faces', 'face_source_index',
           'material_atlas')


def _material_binding(mesh, view_count):
    if any(name not in mesh for name in _ARRAYS):
        return None
    known, donors = mesh['known_faces'], mesh['face_source_index']
    if (not known.any() or known.shape != donors.shape or not np.array_equal(known, donors >= 0)
            or np.any(donors[known] >= view_count)):
        return None
    return fingerprint({name: mesh[name] for name in _ARRAYS})


def registered_surface_alpha(mesh, source, view_report, frozen_header, project, root):
    """Return a verified source ledger for builds and bound frozen-model replay."""
    if view_report:
        views = [{key: row[key] for key in ('referenceId','sourceSha256','ownersSha256')}
                 for row in view_report['views']]
        if len({row['sourceSha256'] for row in views}) < 2:
            return None
        binding = _material_binding(mesh, len(views))
        return (dict(schema=_SCHEMA, sourceSha256=source['sha256'], views=views, materialBindingSha256=binding)
                if binding else None)
    ledger = (frozen_header or {}).get('registeredSurfaceAlpha')
    if (not isinstance(ledger, dict) or ledger.get('schema') != _SCHEMA
            or ledger.get('sourceSha256') != source['sha256']):
        return None
    views = ledger.get('views')
    if not isinstance(views, list) or len(views) < 2:
        return None
    binding = _material_binding(mesh, len(views))
    if binding is None or ledger.get('materialBindingSha256') != binding:
        return None
    references = {row['id']: row for row in project['references']}
    registered_hashes = set()
    includes_front = False
    for view in views:
        if not isinstance(view, dict):
            return None
        ref = references.get(view.get('referenceId'))
        owners_hash = view.get('ownersSha256')
        if (ref is None or view.get('sourceSha256') != ref['sha256']
                or ref.get('characterId') != source['characterId'] or ref.get('outfitId') != source['outfitId']
                or ref.get('review') == 'failed' or not ref.get('mayBeReference', True)
                or not isinstance(owners_hash, str) or len(owners_hash) != 64):
            return None
        path = (Path(root) / ref['path']).resolve()
        if not path.is_relative_to(root) or not path.is_file() or sha256(path) != ref['sha256']:
            return None
        registered_hashes.add(ref['sha256'])
        includes_front |= ref['id'] == source['id']
    return ledger if includes_front and len(registered_hashes) >= 2 else None
