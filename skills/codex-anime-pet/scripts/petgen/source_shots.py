"""Detect hard source edits on the native exposure sequence."""

from collections import deque
from itertools import chain

import cv2
import numpy as np


def _frame_deltas(frames):
    previous = None
    for frame in frames:
        thumbnail = cv2.resize(frame.rgb, (64, 64)).astype(np.float32)
        delta = None if previous is None else float(np.abs(thumbnail - previous).mean())
        yield frame, delta
        previous = thumbnail


def assign_source_shots(frames):
    """Number shots without changing, dropping, or resampling source exposures."""
    # Compare weaker changes to the two neighboring transitions on either side,
    # as in PySceneDetect's AdaptiveDetector. Keep the existing strong-cut rule.
    window = deque((None, None), maxlen=5)
    shot_id = 0
    for entry in chain(_frame_deltas(frames), (None, None)):
        window.append(entry)
        if len(window) < window.maxlen:
            continue
        frame, delta = window[2]
        if delta is not None:
            if delta > .32 * 255:
                shot_id += 1
            elif delta >= 12:
                nearby = [item[1] for i, item in enumerate(window)
                          if i != 2 and item is not None and item[1] is not None]
                if nearby and delta >= 3 * (sum(nearby) / len(nearby)):
                    shot_id += 1
        frame.shot_id = shot_id
        window[2] = (None, delta)
        yield frame
