"""Check the generated mesh in desktop-sized playback before offering installation."""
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
            clipped = 0
            drift = 0.
            first = None
            for start in range(0, count, 24):
                times = [i/fps for i in range(start, min(start+24, count))]
                if action and start+len(times) == count:
                    times[-1] = video['terminalSampleSeconds']
                rows = page.evaluate('q=>reviewHands(q)', dict(action=action, start=start, times=times))
                for t, (left, right, mask_l, mask_r, edge, delta) in zip(times, rows, strict=True):
                    for j, (visible, full) in enumerate(((left, mask_l), (right, mask_r))):
                        missing[j] += visible == 0
                        small[j] += visible < .2*full
                    clipped += edge
                    drift = max(drift, delta)
                    if first is None and (edge or any(missing) or any(small) or drift > 1e-5):
                        first = t
            result[mode] = dict(samples=count, fps=fps, missingHands=missing, below20Percent=small,
                                edgeFrames=clipped, maxLimbLengthChange=drift, firstReviewSeconds=first)
            result['needsReview'] |= first is not None
    return result
