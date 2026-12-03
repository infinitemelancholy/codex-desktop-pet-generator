"""Optional hip-centred depth estimates registered against existing 2D body observations."""
from __future__ import annotations

from importlib import import_module
from importlib.metadata import version
import math
from pathlib import Path
import sys

from .project import DATA_ROOT, sha256


MEDIAPIPE_VERSION = '0.10.32'
MODEL_FILENAME = 'pose_landmarker_full.task'
MODEL_SHA256 = '4eaa5eb7a98365221087693fcc286334cf0858e2eb6e15b506aa4a7ecdcec4ad'
MODEL_REVISION = 'e356612f3ba14ec42a14f14d0d7d0a14d450de59'
MODEL_URL = (
    'https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Full/resolve/'
    + MODEL_REVISION + '/' + MODEL_FILENAME
)
COORDINATES = 'estimated-world-meters-x-right-y-down-z-away-hip-origin'
BODY_LANDMARKS = {
    'left_shoulder': 11, 'right_shoulder': 12, 'left_elbow': 13, 'right_elbow': 14,
    'left_wrist': 15, 'right_wrist': 16, 'left_hip': 23, 'right_hip': 24,
    'left_knee': 25, 'right_knee': 26, 'left_ankle': 27, 'right_ankle': 28,
    'left_heel': 29, 'right_heel': 30,
}
TORSO = {'left_shoulder', 'right_shoulder', 'left_hip', 'right_hip'}
ARMS = {'left_elbow', 'right_elbow', 'left_wrist', 'right_wrist'}
LEGS = {'left_knee', 'right_knee', 'left_ankle', 'right_ankle'}
MIN_SCORE = .45


def import_estimator(root):
    """Use the pinned optional cache while reusing already loaded numeric packages."""
    path = str(root/'models'/'pose-depth'/'deps')
    if Path(path).is_dir() and path not in sys.path:
        sys.path.insert(0, path)
    installed_version = version('mediapipe')
    if installed_version != MEDIAPIPE_VERSION:
        raise ImportError(f'MediaPipe {MEDIAPIPE_VERSION} is required, found {installed_version}')
    mp = import_module('mediapipe')
    if getattr(mp, '__version__', None) != MEDIAPIPE_VERSION:
        raise ImportError(f'MediaPipe {MEDIAPIPE_VERSION} is required, found {getattr(mp, "__version__", "unknown")}')
    return mp


def _confidence(landmark):
    values = (landmark.visibility, landmark.presence)
    return min(*values, 1.) if all(value is not None and math.isfinite(value) for value in values) else 0.


class PoseDepth:
    """Match at most one full body per frame. Coordinates are model estimates in metres."""

    def __init__(self, mp, model):
        self._mp = mp
        self._model = model
        self._detector = None
        self._timestamp = None
        self._shot = None
        self.provenance = dict(
            estimator='mediapipe-pose-landmarker-full', estimatorVersion=MEDIAPIPE_VERSION,
            modelSha256=MODEL_SHA256, modelUrl=MODEL_URL, coordinateSpace=COORDINATES,
            measuredDepth=False,
        )

    @classmethod
    def from_cache(cls, required=False, root=None):
        root = Path(root) if root is not None else DATA_ROOT
        model = root/'models'/'pose-depth'/MODEL_FILENAME
        if not model.is_file():
            if required:
                raise RuntimeError('Pose depth is unavailable. Run setup_models.py --pose-depth.')
            return None
        if sha256(model) != MODEL_SHA256:
            raise ValueError('Pose depth model SHA256 does not match the pinned Full model.')
        try:
            mp = import_estimator(root)
        except (ImportError, OSError) as exc:
            if required:
                raise RuntimeError('Pose depth runtime unavailable. Run setup_models.py --pose-depth: '+str(exc)) from exc
            return None
        return cls(mp, model)

    def close(self):
        """Release the current shot's detector and clear its frame clock."""
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        self._timestamp = None
        self._shot = None

    def attach(self, rgb, timestamp_ms, observations, *, shot_id=None):
        """Add worldXYZ/worldScore to aligned body joints and return frame evidence."""
        if type(timestamp_ms) is not int:
            raise ValueError('Pose depth needs the original integer milliseconds.')
        import numpy as np

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8 or not image.size:
            raise ValueError('Pose depth requires a nonempty HxWx3 uint8 RGB frame.')
        if self._shot != shot_id:
            self.close()
            self._shot = shot_id
        evidence = dict(timestampMs=timestamp_ms, observationCount=len(observations),
                        measuredDepth=False, coordinateSpace=COORDINATES)
        if timestamp_ms < 0:
            return {**evidence, 'state': 'timestamp-negative'}
        if not observations:
            return {**evidence, 'state': 'no-observations'}
        if len(observations) != 1:
            return {**evidence, 'state': 'ambiguous-observations'}
        if self._timestamp is not None and timestamp_ms <= self._timestamp:
            return {**evidence, 'state': 'timestamp-not-increasing'}
        person = observations[0]
        joints = {row['name']: row for row in person['joints'] if row['name'] in BODY_LANDMARKS}
        if not joints:
            return {**evidence, 'state': 'insufficient-body-overlap'}
        if self._detector is None:
            vision = self._mp.tasks.vision
            self._detector = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_path=str(self._model)),
                running_mode=vision.RunningMode.VIDEO, num_poses=2, output_segmentation_masks=False,
            ))
        frame = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        result = self._detector.detect_for_video(frame, timestamp_ms)
        self._timestamp = timestamp_ms
        candidate_count = len(result.pose_landmarks)
        evidence['landmarkerCount'] = candidate_count
        if candidate_count != 1 or len(result.pose_world_landmarks) != 1:
            return {**evidence, 'state': 'ambiguous-landmark-poses' if candidate_count > 1 else 'no-landmark-pose'}

        landmarks, world = result.pose_landmarks[0], result.pose_world_landmarks[0]
        height, width = image.shape[:2]
        from .torso_pair_2d import COORDINATES as TORSO_COORDINATES, LANDMARKS, SCHEMA as TORSO_SCHEMA
        if all(name in joints for name in LANDMARKS) and .28 <= min(joints[name]['score'] for name in LANDMARKS) < .45:
            torso = [landmarks[BODY_LANDMARKS[name]] for name in LANDMARKS]
            screen_confidence = [_confidence(point) for point in torso]
            if min(screen_confidence) >= .65 and all(math.isfinite(point.x) and math.isfinite(point.y) for point in torso):
                evidence['torsoPair2DProposal'] = dict(schema=TORSO_SCHEMA, coordinateSpace=TORSO_COORDINATES,
                    modelSha256=MODEL_SHA256, landmarkOrder=list(LANDMARKS), scores=screen_confidence,
                    xy=[[float(point.x)*width, float(point.y)*height] for point in torso])
        matches = {}
        for name, row in joints.items():
            index = BODY_LANDMARKS[name]
            screen, point = landmarks[index], world[index]
            xyz = [float(point.x), float(point.y), float(point.z)]
            values = [row['x'], row['y'], row['score'], screen.x, screen.y, *xyz]
            if not all(math.isfinite(value) for value in values):
                continue
            confidence = min(row['score'], _confidence(screen), _confidence(point))
            if confidence >= MIN_SCORE:
                error_px = math.hypot(row['x']-width*screen.x, row['y']-height*screen.y)
                matches[name] = (row, xyz, confidence, error_px)
        names = matches.keys()
        if len(names) < 7 or len(names & TORSO) < 3 or len(names & ARMS) < 2 or len(names & LEGS) < 2:
            return {**evidence, 'state': 'insufficient-body-overlap', 'matchedAnchorCount': len(names)}
        span = np.ptp([(row['x'], row['y']) for row, _, _, _ in matches.values()], axis=0)
        scale = math.hypot(*span)
        if scale <= 1:
            return {**evidence, 'state': 'insufficient-body-overlap', 'matchedAnchorCount': len(names)}
        residuals = {name: match[3]/scale for name, match in matches.items()}
        rms = math.sqrt(sum(value**2 for value in residuals.values())/len(residuals))
        worst = max(residuals.values())
        evidence.update(matchedAnchorCount=len(matches), bodySpanPx=scale, rmsBodyFraction=rms,
                        maxBodyFraction=worst)
        if rms > .10 or worst > .20:
            return {**evidence, 'state': 'body-alignment-failed'}
        accepted = []
        for name, (row, xyz, confidence, _) in matches.items():
            if residuals[name] <= .14 and 'worldXYZ' not in row:
                row.update(worldXYZ=xyz, worldScore=confidence)
                accepted.append(name)
        evidence.update(state='estimated' if accepted else 'existing-estimates',
                        acceptedJoints=accepted, estimator=self.provenance['estimator'],
                        modelSha256=MODEL_SHA256)
        if accepted:
            person['worldDepthEvidence'] = evidence
        return evidence
