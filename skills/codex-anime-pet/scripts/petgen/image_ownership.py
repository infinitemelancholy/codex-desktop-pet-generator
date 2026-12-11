"""Check visible pigment ownership against independently reviewed reference pixels."""
from pathlib import Path

import numpy as np
from PIL import Image


def check_views(source, root, size):
    counts = []
    parts = {part['id']: part for part in source['parts']}
    for view, spec in source.get('reviewedOwners', {}).items():
        path = root / spec['map']
        if path.suffix.lower() == '.npy':
            labels = np.load(path, allow_pickle=False)
        else:
            with Image.open(path) as image:
                labels = np.array(image)
        if labels.shape != size or labels.dtype.kind not in 'ui':
            raise ValueError(f'{view}: expected an integer reference map on the registered canvas')
        for key, entry in spec['visible'].items():
            if key not in parts:
                raise ValueError(f'{view}: unknown visible part {key}')
            own = entry['labels']
            if not own or any(type(label) is not int or label <= 0 for label in own):
                raise ValueError(f'{view}/{key}: specify positive reviewed owner IDs')
            with Image.open(root / entry['mask']) as image:
                if image.size[::-1] != size:
                    raise ValueError(f'{view}/{key}: visible mask is outside the registered canvas')
                if image.mode == 'L':
                    visible = np.asarray(image) >= 192
                elif 'A' in image.getbands():
                    visible = np.asarray(image.getchannel('A')) >= 192
                else:
                    raise ValueError(f'{view}/{key}: use a grayscale mask or a picture with alpha')
            claimed = visible & (labels != 0)
            conflict = claimed & ~np.isin(labels, own)
            if conflict.any():
                y, x = np.nonzero(conflict)
                ids, totals = np.unique(labels[conflict], return_counts=True)
                owner = int(ids[np.argmax(totals)])
                raise ValueError(f'{view}/{key}: {len(x)} visible pixels belong to another part '
                                 f'(most common owner {owner}, first pixel {x[0]},{y[0]})')
            counts.append(dict(view=view, part=key, reviewedPixels=int(claimed.sum())))
    return counts
