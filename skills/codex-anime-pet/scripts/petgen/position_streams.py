"""Validate authored snapshot/action geometry at the fixed-model build boundary."""
import json
import numpy as np

from .windows_paths import read_text


ACTION_SCHEMA = 'pet-action-position-streams-v1'


def _samples(document, vertex_count, joint_count):
    if (document.get('schema') != 'pet-position-stream-v1'
            or document.get('clock') != 'actor' or document.get('sampleMode') not in ('hold', 'linear')
            or document.get('vertexCount') != vertex_count
            or not isinstance(document.get('samples'), list) or not document['samples']):
        raise ValueError('Invalid actor-clock position stream contract')
    if 'morphMode' in document and document['morphMode'] != 'skinned-rest-delta-v1':
        raise ValueError('Unsupported position stream morph mode')
    world_morph = document.get('morphMode') == 'skinned-rest-delta-v1'
    previous = -1
    for index, sample in enumerate(document['samples']):
        time = sample.get('timeMs') if isinstance(sample, dict) else None
        points = sample.get('worldPositions') if isinstance(sample, dict) else None
        if (type(time) not in (int, float) or not np.isfinite(time)
                or (time != 0 if index == 0 else time <= previous)
                or not isinstance(points, list) or len(points) != vertex_count*3
                or any(type(value) not in (int, float) or not np.isfinite(value) for value in points)):
            raise ValueError('Invalid position stream sample: '+str(index))
        if world_morph:
            matrices = sample.get('jointMatrices')
            if (not isinstance(matrices, list) or len(matrices) != joint_count
                    or any(not isinstance(row, list) or len(row) != 16
                           or any(type(value) not in (int, float) or not np.isfinite(value) for value in row)
                           for row in matrices)):
                raise ValueError('World morph sample requires same-clock jointMatrices: '+str(index))
        if 'expression' in sample:
            expression = sample['expression']
            if (not isinstance(expression, dict)
                    or any(not isinstance(name, str) or not name
                           or type(value) not in (int, float) or not np.isfinite(value)
                           or not (-1 if name.rsplit('.', 1)[-1] in ('eyeYaw', 'eyePitch') else 0) <= value <= 1
                           for name,value in expression.items())):
                raise ValueError('Position stream expression needs normalized named weights: '+str(index))
        previous = time


def load_position_stream(path, *, vertex_count, joint_count, frozen_model_sha256, allowed_action):
    stream = json.loads(read_text(path))
    if not isinstance(stream, dict):
        raise ValueError('Position stream must be an object')
    if stream.get('schema') != ACTION_SCHEMA:
        _samples(stream, vertex_count, joint_count)
        return stream
    actions = stream.get('actions')
    transition = stream.get('transitionMs')
    default = stream.get('defaultAction')
    if (stream.get('clock') != 'actor' or stream.get('vertexCount') != vertex_count
            or stream.get('frozenModelSha256') != frozen_model_sha256
            or not isinstance(actions, dict) or not actions
            or any(not allowed_action(action) for action in actions)
            or not isinstance(default, str) or default not in actions or default.startswith('interaction.drag.')
            or type(transition) not in (int, float) or not np.isfinite(transition) or transition <= 0):
        raise ValueError('Invalid action-position stream identity, actions or transition contract')
    if ('interaction.drag.hold' in actions) != ('interaction.drag.release' in actions):
        raise ValueError('Drag hold and release clips must be authored together')
    for action,clip in actions.items():
        duration = clip.get('durationMs') if isinstance(clip, dict) else None
        if (type(duration) not in (int, float) or not np.isfinite(duration) or duration <= 0
                or type(clip.get('loop')) is not bool):
            raise ValueError('Invalid action-position clip: '+action)
        packet = dict(schema='pet-position-stream-v1', clock='actor', vertexCount=vertex_count,
                      sampleMode=clip.get('sampleMode'), samples=clip.get('samples'))
        if 'morphMode' in stream:
            packet['morphMode'] = stream['morphMode']
        _samples(packet, vertex_count, joint_count)
        if clip['samples'][-1]['timeMs'] != duration:
            raise ValueError('Action stream final sample must equal durationMs: '+action)
        if 'morphMode' not in stream and any('jointMatrices' in sample for sample in clip['samples']):
            raise ValueError('Same-clock matrices require skinned-rest-delta-v1: '+action)
        if clip['loop']:
            first,last = clip['samples'][0],clip['samples'][-1]
            names = set(first.get('expression',{})) | set(last.get('expression',{}))
            if (first['worldPositions'] != last['worldPositions']
                    or first.get('jointMatrices') != last.get('jointMatrices')
                    or any(first.get('expression',{}).get(name,0) != last.get('expression',{}).get(name,0) for name in names)):
                raise ValueError('Loop requires exact C0 packet closure: '+action)
    return stream
