from copy import deepcopy
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'skills/codex-anime-pet/scripts'))
from petgen.source_depth import MODEL_SHA256
from petgen.torso_pair_2d import COORDINATES, LANDMARKS, SCHEMA, collect_torso_pair_support, match_torso_pair


def frame(index, score=.4):
    xy = [[45, 30], [67, 30], [49, 71], [63, 71]]
    actor = dict(actorTrackId='fixed-actor', inferenceKind='detected-person', joints=[
        dict(name=name,x=x,y=y,score=score) for name,(x,y) in zip(LANDMARKS,xy,strict=True)])
    proposal = dict(schema=SCHEMA,coordinateSpace=COORDINATES,modelSha256=MODEL_SHA256,
                    landmarkOrder=list(LANDMARKS),xy=xy,scores=[.9]*4)
    return dict(index=index, sourceFrameId=f'exposure:{index}',ptsMs=index*32,durationMs=32,shotId=0,
                detectionState='detected',observations=[actor],poseDepth=dict(torsoPair2DProposal=proposal))


def test_known_short_run_preserves_detector_points_and_scores():
    rows = [frame(0,.9), frame(1), frame(2), frame(3,.9)]
    before = deepcopy(rows)
    supported, review = collect_torso_pair_support(rows)
    assert rows == before
    assert set(supported) == {1,2}
    assert supported[1]['sourceScore'] == .4
    assert supported[1]['anchorFrameIds'] == ['exposure:0','exposure:3']
    assert review['supportedFrames'] == 2


def test_same_actor_and_same_centers_are_insufficient_for_wrong_body_parts():
    row = frame(1)
    proposal = row['poseDepth']['torsoPair2DProposal']
    # These could be the equally spaced elbows and knees. Both midpoints and
    # axis agree exactly, but the two local endpoint pairs cannot be matched.
    proposal['xy'] = [[31, 30], [81, 30], [35, 71], [77, 71]]
    assert match_torso_pair(row['observations'][0],proposal) is None


def test_reversed_or_unanchored_direction_is_not_observed():
    row = frame(1)
    proposal = row['poseDepth']['torsoPair2DProposal']
    proposal['xy'] = proposal['xy'][2:] + proposal['xy'][:2]
    assert match_torso_pair(row['observations'][0],proposal) is None
    rows = [frame(0,.9), frame(1), frame(2), frame(3,.9)]
    rows[3]['shotId'] = 1
    assert collect_torso_pair_support(rows)[0] == {}
    rows[3]['shotId'] = 0
    rows[0]['observations'] = []
    assert collect_torso_pair_support(rows)[0] == {}


def test_old_source_and_low_confidence_corroborator_do_not_supply_support():
    rows = [frame(0,.9),frame(1),frame(2),frame(3,.9)]
    rows[1].pop('poseDepth')
    rows[2]['poseDepth']['torsoPair2DProposal']['scores'][2]=.31
    assert collect_torso_pair_support(rows)[0] == {}
