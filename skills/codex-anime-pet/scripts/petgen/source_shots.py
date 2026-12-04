"""Detect hard source edits on the native exposure sequence."""

from collections import deque
from itertools import chain

import cv2
import numpy as np

_STRONG_CUT_DELTA = .32 * 255


def _has_rolling_exposure_band(before, after):
    # A partial-frame flash changes brightness along scanlines while much of
    # the horizontal image structure within each line survives.
    first, second = (cv2.cvtColor(cv2.resize(rgb, (128, 96), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_RGB2GRAY).astype(np.float32)
                     for rgb in (before, after))
    delta = second - first
    low, high = np.percentile(delta.mean(axis=1), (10, 90))
    if high - low < 140:
        return False
    first -= first.mean(axis=1, keepdims=True)
    second -= second.mean(axis=1, keepdims=True)
    energy = np.maximum(1, (first ** 2).sum(axis=1, keepdims=True))
    gain = (first * second).sum(axis=1, keepdims=True) / energy
    residual = np.abs(second - gain * first).mean()
    return residual <= .30 * np.abs(delta).mean()


def _frame_deltas(frames):
    previous = None
    previous_thumbnail = None
    for frame in frames:
        thumbnail = cv2.resize(frame.rgb, (64, 64)).astype(np.float32)
        delta = None if previous is None else float(np.abs(thumbnail - previous_thumbnail).mean())
        strong_cut = (delta is not None and delta > _STRONG_CUT_DELTA
                      and not _has_rolling_exposure_band(previous.rgb, frame.rgb))
        yield frame, delta, strong_cut
        previous = frame
        previous_thumbnail = thumbnail


def assign_source_shots(frames):
    """Number shots without changing, dropping, or resampling source exposures."""
    # Compare weaker changes to the two neighboring transitions on either side,
    # as in PySceneDetect's AdaptiveDetector.
    window = deque((None, None), maxlen=5)
    shot_id = 0
    for entry in chain(_frame_deltas(frames), (None, None)):
        window.append(entry)
        if len(window) < window.maxlen:
            continue
        frame, delta, strong_cut = window[2]
        if strong_cut:
            shot_id += 1
        elif delta is not None and 12 <= delta <= _STRONG_CUT_DELTA:
            nearby = [item[1] for i, item in enumerate(window)
                      if i != 2 and item is not None and item[1] is not None]
            if nearby and delta >= 3 * (sum(nearby) / len(nearby)):
                shot_id += 1
        frame.shot_id = shot_id
        window[2] = (None, delta, False)
        yield frame
