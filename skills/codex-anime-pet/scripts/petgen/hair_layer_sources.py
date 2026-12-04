"""Read and freeze source-registered hair mattes from ordinary build recipes."""

from hashlib import sha256 as digest
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .hair_binding import hair_geometry_fingerprint
from .hair_volume_registration import derive_hair_volume
from .project import sha256
from .windows_paths import copyfile, is_file, makedirs, open_path, resolve


def _relative_file(base, value):
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError('Hair layer files must be relative to the build descriptor')
    path = resolve(base / value, strict=True)
    if not path.is_relative_to(base) or not is_file(path):
        raise ValueError('Hair layer files must be inside the descriptor directory')
    return path


def _model_projection(front, target):
    """Compose the registered world camera with the front pixel-rig coordinates."""
    basis = np.array([target['right'], target['down']], dtype=float) * target['pixelsPerUnit']
    model_origin = np.array(front['center'], dtype=float) - np.r_[front['principalPoint'], 0.] / front['pixelsPerUnit']
    offset = basis @ (model_origin - target['center']) + target['principalPoint']
    return np.column_stack([basis / front['pixelsPerUnit'], offset])


def load_hair_volumes(root, project, source, descriptor_path, document, mesh, rig, *, view_report=None,
                      front_only_from=None, protected_faces=()):
    """Read imported sources and return the inferred binding, portable recipe, and dependencies."""
    if not isinstance(document, dict) or document.get('schema') != 'petgen-hair-volume-v1':
        raise ValueError('Expected petgen-hair-volume-v1 registered hair layers')
    strands = document.get('strands')
    if not isinstance(strands, list) or not strands:
        raise ValueError('Hair volume recipe needs a nonempty strands array')
    geometry = {'positions', 'triangles', 'face_owners', 'known_faces', 'face_source_index'}
    if not geometry <= mesh.keys():
        raise ValueError('Hair volumes require a registered multi-view or native source model')
    fingerprint = hair_geometry_fingerprint(mesh)
    if document.get('geometryFingerprint', fingerprint) != fingerprint:
        raise ValueError('Hair volume recipe belongs to a different registered geometry')

    records = {row['id']: row for row in project['references']}
    descriptor_root = resolve(Path(descriptor_path).parent, strict=True)
    dependencies = {}
    recipe = dict(schema='petgen-hair-volume-v1', geometryFingerprint=fingerprint, strands=[])
    registration = dict(schema='petgen-hair-strands-v1', geometryFingerprint=fingerprint, strands=[])
    report = []
    names = set()
    if view_report:
        cams = view_report['views']
        canonical = cams[view_report['frontSourceIndex']]['camera']
    for strand in strands:
        name, joint, owner, views = (strand[key] for key in ('name', 'rootJoint', 'owner', 'views'))
        if (not isinstance(name, str) or not name.strip() or name in names
                or joint not in rig['joint_names'] or type(owner) is not int or owner <= 0
                or not isinstance(views, list) or len(views) < 2 or views[0].get('referenceId') != source['id']):
            raise ValueError('A hair strand needs a unique name, root joint, owner, and the canonical image first')
        names.add(name)
        frozen_views, inputs = [], []
        for view in views:
            ref = records.get(view.get('referenceId'))
            if (ref is None or ref['role'] not in ('character', 'surface') or 'imageSize' not in ref
                    or ref['characterId'] != source['characterId'] or ref['outfitId'] != source['outfitId']
                    or ref.get('review') == 'failed' or not ref.get('mayBeReference', True)
                    or view.get('sourceSha256') != ref['sha256']):
                raise ValueError('Hair view must match an eligible imported image of this character and outfit')
            index = view.get('chartIndex')
            if type(index) is not int or index < 0:
                raise ValueError('Hair view requires the original nonnegative chart index')
            if view_report:
                if index >= len(cams) or cams[index]['referenceId'] != ref['id'] or cams[index].get('use'):
                    raise ValueError('Hair view source does not match the registered geometry chart')
                matrix = _model_projection(canonical, cams[index]['camera'])
            else:
                if 'geometryFingerprint' not in document or 'projection' not in view:
                    raise ValueError('A frozen model needs its geometry fingerprint and calibrated hair projections')
                matrix = np.asarray(view['projection'], dtype=float)

            width, height = ref['imageSize']
            rect = view.get('sourceRect', [0, 0, width, height])
            if (not isinstance(rect, list) or len(rect) != 4 or any(type(x) is not int for x in rect)
                    or not (0 <= rect[0] < rect[2] <= width and 0 <= rect[1] < rect[3] <= height)):
                raise ValueError('Hair sourceRect must be a half-open rectangle in original image pixels')
            mask_path = _relative_file(descriptor_root, view.get('maskPath'))
            with open_path(mask_path, 'rb') as mask_file:
                raw_mask = mask_file.read()
            mask_hash = digest(raw_mask).hexdigest()
            if mask_hash != view.get('maskSha256'):
                raise ValueError('Hair source matte hash changed')
            shape = rect[3] - rect[1], rect[2] - rect[0]
            suffix = mask_path.suffix.lower()
            mask_owner = view.get('maskOwner')
            if suffix == '.npy':
                labels = np.load(BytesIO(raw_mask), allow_pickle=False)
                if (type(mask_owner) is not int or mask_owner <= 0 or not isinstance(labels, np.ndarray)
                        or labels.dtype.kind not in 'ui' or labels.shape != shape):
                    raise ValueError('Hair source segmentation needs a positive maskOwner and matching integer owner map')
                mask = labels == mask_owner
            elif suffix == '.png' and mask_owner is None:
                with Image.open(BytesIO(raw_mask)) as image:
                    if image.format != 'PNG' or image.mode not in ('L', '1') or image.size != shape[::-1]:
                        raise ValueError('Hair source matte must be a grayscale PNG matching its source rectangle')
                    raw_pixels = np.asarray(image)
                    if image.mode == 'L' and np.any((raw_pixels != 0) & (raw_pixels != 255)):
                        raise ValueError('Hair source matte must be binary')
                    mask = raw_pixels > 0
            else:
                raise ValueError('Hair source mask must be a binary PNG or a segmented NPY owner map')
            if (matrix.shape != (2, 4) or not np.isfinite(matrix).all()
                    or np.linalg.matrix_rank(matrix[:, :3]) != 2):
                raise ValueError('Hair source projection must be a finite orthographic 2 by 4 matrix')

            original = _relative_file(descriptor_root, view['sourcePath']) if 'sourcePath' in view else root / ref['path']
            with open_path(original, 'rb') as original_bytes, Image.open(original_bytes) as original_image:
                alpha = np.asarray(original_image.crop(rect).convert('RGBA'))[..., 3]
            if np.any(mask & (alpha == 0)):
                raise ValueError('Hair matte marks transparent pixels outside its original source')
            mask_name = 'hair-volume/masks/' + mask_hash + suffix
            source_name = 'hair-volume/sources/' + ref['sha256'] + original.suffix.lower()
            dependencies[mask_name] = (raw_mask, mask_hash)
            dependencies[source_name] = (original, ref['sha256'])
            frozen_views.append(dict(referenceId=ref['id'], sourceSha256=ref['sha256'], sourcePath=source_name,
                                     chartIndex=index, sourceRect=rect, maskPath=mask_name,
                                     maskSha256=mask_hash, projection=matrix.tolist()))
            if mask_owner is not None:
                frozen_views[-1]['maskOwner'] = mask_owner
            crop_matrix = matrix.copy()
            crop_matrix[:, 3] -= rect[:2]
            inputs.append(dict(sourceId=ref['sha256'], chartIndex=index, projection=crop_matrix, mask=mask))
        recipe['strands'].append(dict(name=name, rootJoint=joint, owner=owner, views=frozen_views))
        fitted = derive_hair_volume(mesh, rig, name, joint, owner, inputs, front_only_from=front_only_from,
                                    protected_faces=protected_faces)
        if fitted:
            registration['strands'].extend(fitted['strands'])
        report.append(dict(name=name, sourceViews=len(frozen_views), fitted=fitted is not None,
                           sourceFaces=len(fitted['strands'][0]['sourceFaces']) if fitted else 0,
                           movingVertices=len(fitted['strands'][0]['vertexInfluences']) if fitted else 0))
    return (registration if registration['strands'] else None), recipe, dependencies, report


def freeze_hair_volumes(directory, dependencies):
    """Copy already read masks and make each original source independently hash-checkable."""
    for name, (data, expected) in dependencies.items():
        target = directory / name
        makedirs(target.parent, exist_ok=True)
        if isinstance(data, bytes):
            with open_path(target, 'wb') as output:
                output.write(data)
        else:
            copyfile(data, target)
            if sha256(target) != expected:
                raise ValueError('Hair original image hash changed while freezing')
