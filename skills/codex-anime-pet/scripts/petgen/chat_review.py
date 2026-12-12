"""Check the generated mesh in desktop-sized playback before offering installation."""
from statistics import median

from .project import SKILL_ROOT
from .vrm_part_review import OPEN_PLAYER, _review_page


def inspect(base, video):
    script = (SKILL_ROOT/'assets/audit/hand_visibility.js').read_text('utf-8')
    with _review_page(base) as page:
        page.evaluate(OPEN_PLAYER, video['outfit'])
        size = page.evaluate(script)
        result = dict(size=size, needsReview=False)
        for mode, action, count, fps in [('idle', None, 300, 15),
                                         ('dance', video['action'], video['frames'], video['fps'])]:
            missing = [0, 0]
            small = [0, 0]
            forearms = []
            overlaps = 0
            peak = 0.
            clipped = 0
            drift = 0.
            first = None
            for start in range(0, count, 24):
                times = [i/fps for i in range(start, min(start+24, count))]
                if action and start+len(times) == count:
                    times[-1] = video['terminalSampleSeconds']
                rows = page.evaluate('q=>reviewHands(q)', dict(action=action, start=start, times=times))
                for t, sample in zip(times, rows, strict=True):
                    left, right, mask_l, mask_r, edge, delta, overlap, sleeves = sample
                    if sleeves is not None:
                        forearms.append(sleeves)
                    for j, (visible, full) in enumerate(((left, mask_l), (right, mask_r))):
                        missing[j] += visible == 0
                        small[j] += visible < .2*full
                    clipped += edge
                    drift = max(drift, delta)
                    overlaps += overlap > .2
                    peak = max(peak, overlap)
                    if first is None and (edge or overlaps or any(missing) or any(small) or drift > 1e-5):
                        first = t
            result[mode] = dict(samples=count, fps=fps, missingHands=missing, below20Percent=small,
                                footOverlapFrames=overlaps, maxFootBoxOverlap=peak,
                                edgeFrames=clipped, maxLimbLengthChange=drift, firstReviewSeconds=first)
            if forearms:
                fractions = [median(side) for side in zip(*forearms)]
                result[mode]['medianForearmVisibility'] = fractions
                if min(fractions) < .2 and first is None:
                    first = next(i/fps for i, values in enumerate(forearms) if min(values) < .2)
                    result[mode]['firstReviewSeconds'] = first
            result['needsReview'] |= first is not None
    return result
