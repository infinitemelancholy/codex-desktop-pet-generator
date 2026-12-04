"""Parse Codex visual observations into SAM prompts and a rig descriptor.

This module performs coordinate conversion, not visual recognition or image
segmentation. Boxes and clicks are proposals; only the SAM stage emits masks.
"""
import copy
import json
import math
from pathlib import Path


def parse_descriptor(descriptor, *, image_size=None, owner_mask=None, source_alpha=None):
    """Validate one observation boundary and return JSON-serializable inputs.

    ``imageSize`` is [width,height]. Normalized XY uses image edges: normalized
    coordinates map to pixel-center space as n*size-0.5, matching build_rig.
    SAM click coordinates are clamped to valid pixel centers. Bounding boxes
    are continuous image-edge xyxy (n*size), not segmentation masks. Joint Z
    is measured in min(width,height) units and may be negative.

    Parts accept arbitrary names/kinds, positive integer owners and optional
    JSON metadata such as color; no character-specific anatomy is imposed.
    Joints resolve to normalized coordinates for rig.build_rig. A part-relative
    joint uses visible pixel centers when the owner mask is supplied and the
    part's prompt box for a pre-segmentation proposal. A joint may explicitly
    include owner 0 to bind unassigned visible pixels.
    """
    if not isinstance(descriptor, dict):
        raise ValueError('Semantic descriptor must be an object')
    size = descriptor.get('imageSize')
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(value) is not int or value < 1 for value in size)):
        raise ValueError('imageSize must contain positive integer width,height')
    width, height = size
    if image_size is not None and tuple(image_size) != tuple(size):
        raise ValueError('Descriptor imageSize differs from the actual source image')

    def vector(value, count, label, *, normalized_xy=True):
        if (not isinstance(value, (list, tuple)) or len(value) != count
                or any(type(item) not in (int, float) or not math.isfinite(item)
                       for item in value)):
            raise ValueError(f'{label} requires {count} finite numeric coordinates')
        result = list(value)
        if normalized_xy and any(item < 0 or item > 1 for item in result[:2]):
            raise ValueError(f'{label} XY must be normalized to [0,1]')
        return result

    def pixel(point):
        return [point[0]*width-0.5, point[1]*height-0.5]

    def sam_prompt(observation, label):
        box = vector(observation.get('box'), 4, f'{label}.box', normalized_xy=False)
        if (any(value < 0 or value > 1 for value in box)
                or box[0] >= box[2] or box[1] >= box[3]):
            raise ValueError(f'{label}.box requires normalized ordered xyxy')
        positive = observation.get('positivePoints')
        negative = observation.get('negativePoints', [])
        if not isinstance(positive, list) or not positive or not isinstance(negative, list):
            raise ValueError(f'{label} requires positivePoints and optional negativePoints lists')
        positive = [vector(point, 2, f'{label}.positivePoints') for point in positive]
        negative = [vector(point, 2, f'{label}.negativePoints') for point in negative]
        if any(tuple(point) in {tuple(item) for item in positive} for point in negative):
            raise ValueError(f'{label} has contradictory positive and negative points')
        click_pixels = [pixel(point) for point in positive+negative]
        click_pixels = [[min(width-1., max(0., x)), min(height-1., max(0., y))]
                        for x, y in click_pixels]
        pixel_box = [box[0]*width, box[1]*height, box[2]*width, box[3]*height]
        prompt = dict(box=pixel_box, points=click_pixels, labels=[1]*len(positive)+[0]*len(negative))
        return box, positive, negative, prompt

    parts = descriptor.get('parts')
    joints = descriptor.get('joints')
    if not isinstance(parts, list) or not parts:
        raise ValueError('Nonempty parts required')
    if not isinstance(joints, list) or not joints:
        raise ValueError('Nonempty joints required')
    ids, owners, prompts, parsed_parts = set(), set(), [], []
    contact_prompts = []
    strand_ids = set()
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError('Each part must be an object')
        identity, owner = part.get('id'), part.get('owner')
        if not isinstance(identity, str) or not identity or identity in ids:
            raise ValueError('Parts require unique nonempty string IDs')
        if type(owner) is not int or owner <= 0 or owner > 2147483647 or owner in owners:
            raise ValueError('Parts require unique positive signed-32-bit owner IDs')
        for key in ('name', 'kind'):
            if not isinstance(part.get(key), str) or not part[key]:
                raise ValueError(f'Part {identity} requires a nonempty {key}')
        box, positive, negative, prompt = sam_prompt(part, identity)
        ids.add(identity)
        owners.add(owner)
        parsed = copy.deepcopy(part)
        parsed.update(box=box, positivePoints=positive, negativePoints=negative,
                      boxPixels=prompt['box'])
        parsed_parts.append(parsed)
        prompts.append(dict(id=identity, owner=owner, **prompt))
        if 'strandId' in part:
            strand_id = part['strandId']
            if (part['kind'] != 'hair' or not isinstance(strand_id, str)
                    or not strand_id.strip() or strand_id in strand_ids):
                raise ValueError(f'{identity}.strandId must uniquely identify a visible hair strand')
            strand_ids.add(strand_id)
        layers = part.get('contactLayerPrompts', [])
        if not isinstance(layers, list):
            raise ValueError(f'{identity}.contactLayerPrompts must be an array')
        if layers and part['kind'] != 'hair':
            raise ValueError(f'{identity}.contactLayerPrompts requires part kind hair')
        for index, layer in enumerate(layers):
            label = f'{identity}.contactLayerPrompts[{index}]'
            if not isinstance(layer, dict):
                raise ValueError(f'{label} must be an object')
            _, _, _, layer_prompt = sam_prompt(layer, label)
            contact_prompts.append(dict(id=label, owner=owner, **layer_prompt))

    part_by_id = {part['id']: part for part in parsed_parts}
    occupied_rows = {}

    def fit_joint(name, anchor):
        part_id = anchor.get('part')
        if not isinstance(part_id, str) or part_id not in part_by_id:
            raise ValueError(f'{name}.position.part needs a declared part ID')
        x, y, depth = vector(anchor.get('at'), 3, f'{name}.position.at')
        part = part_by_id[part_id]
        if owner_mask is None:
            left, top, right, bottom = part['box']
            return [left+x*(right-left), top+y*(bottom-top), depth], 'prompt-box'
        import numpy as np

        if not occupied_rows:
            if owner_mask.shape != (height, width) or owner_mask.dtype.kind not in 'ui':
                raise ValueError('Joint fitting requires source-sized integer owners')
            if source_alpha is not None and source_alpha.shape != owner_mask.shape:
                raise ValueError('Joint fitting requires source-sized alpha')
        owner = part['owner']
        if owner not in occupied_rows:
            selected = owner_mask == owner
            if source_alpha is not None:
                selected &= source_alpha > 0
            occupied_rows[owner] = np.flatnonzero(selected.any(axis=1))
        rows = occupied_rows[owner]
        if not len(rows):
            raise ValueError(f'{name}: no visible pixels for part {part_id}')
        row = int(round(rows[0] + y * (rows[-1] - rows[0])))
        selected_row = owner_mask[row] == owner
        if source_alpha is not None:
            selected_row &= source_alpha[row] > 0
        cols = np.flatnonzero(selected_row)
        if not len(cols) or np.any(np.diff(cols) != 1):
            raise ValueError(f'{name}: ambiguous or occluded row of {part_id}; '
                             'use a reviewed image-space joint position')
        col = cols[0] + x * (cols[-1] - cols[0])
        return [float((col + .5)/width), (row + .5)/height, depth], 'visible-part-row'

    names, parsed_joints, joint_pixels = set(), [], []
    for joint in joints:
        if not isinstance(joint, dict):
            raise ValueError('Each joint must be an object')
        name, parent = joint.get('name'), joint.get('parent')
        if not isinstance(name, str) or not name or name in names:
            raise ValueError('Joints require unique nonempty names')
        if parent is not None and (not isinstance(parent, str) or parent not in names):
            raise ValueError('Joint parents must precede their children')
        position = joint.get('position')
        basis = None
        if isinstance(position, dict):
            position, basis = fit_joint(name, position)
        else:
            position = vector(position, 3, f'{name}.position')
        allowed = joint.get('owners')
        if allowed is not None and (not isinstance(allowed, list) or not allowed
                or any(type(owner) is not int or (owner != 0 and owner not in owners) for owner in allowed)
                or len(set(allowed)) != len(allowed)):
            raise ValueError(f'{name}.owners must reference distinct known part owners or 0 for unassigned pixels')
        parsed = copy.deepcopy(joint)
        parsed.update(parent=parent, position=position)
        parsed_joints.append(parsed)
        joint_pixels.append(dict(name=name, parent=parent,
                                 position=pixel(position)+[position[2]*min(width, height)]))
        if basis:
            joint_pixels[-1].update(part=joint['position']['part'], basis=basis)
        names.add(name)

    result = dict(imageSize=list(size), parts=parsed_parts, samPrompts=prompts,
                  rigDescriptor=dict(joints=parsed_joints), jointPixels=joint_pixels,
                  coordinateConvention='normalized-image-edges; pixel-centers=n*size-0.5; SAM-clicks-clamped',
                  observationSource='Codex-session-semantic-observation',
                  segmentationPerformed=False, masksRequired=True)
    if contact_prompts:
        result['contactLayerSamPrompts'] = contact_prompts
    for key in ('features', 'occlusion'):
        if key in descriptor:
            result[key] = copy.deepcopy(descriptor[key])
    # Descriptors cross a JSON boundary; reject nonportable metadata here.
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError('Semantic metadata must be finite JSON data') from error
    return result


def load_descriptor(path, *, image_size=None):
    """Read a UTF-8 observation JSON and apply the same entry validation."""
    return parse_descriptor(json.loads(Path(path).read_text(encoding='utf-8')),
                            image_size=image_size)


def observation_request(image_size):
    """Return instructions for Codex to observe a source; infer no coordinates."""
    width, height = image_size
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError('Positive integer source size required')
    return dict(imageSize=[width, height], requestedBy='local-semantic-descriptor',
                task='Inspect the actual source image in Codex. Describe visible semantic parts and their joint chains, including any ears, tail, or wings. Return normalized image-edge XY coordinates. Preserve visible colors and outfit identity. Mark inferred hidden geometry explicitly. Supply interior positive clicks and optional negative clicks for SAM; boxes are prompts, not masks.',
                requiredFields=['imageSize', 'parts', 'joints'],
                partFields=['id', 'name', 'owner', 'box', 'positivePoints', 'negativePoints', 'kind'],
                jointFields=['name', 'parent', 'position', 'owners'],
                automaticVisualRecognitionPerformed=False)
