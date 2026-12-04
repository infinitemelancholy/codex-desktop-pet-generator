"""Local reference decoding and numeric DWPose observations.

RGB image coordinates use x-right/y-down pixels. DWPose supplies 2D estimates,
not measured depth, contact, identity, or an accessory skeleton. Model/source
files live in LOCALAPPDATA/CodexPetGenerator/models/dwpose, never the pet bundle.
"""
from __future__ import annotations

from contextlib import closing, ExitStack
from dataclasses import dataclass
from fractions import Fraction
import hashlib
import importlib.util
from itertools import groupby
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryFile
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageSequence

from .planar_root import MODE as PLANAR_ROOT_MODE, apply_planar_root, background_pair
from .rig_motion import audit_observed_wrist_reach, observed_wrist_anchors, observed_wrist_bindings
from .source_shots import assign_source_shots
from .windows_paths import native, open_path, resolve


MODEL_HASHES = {
    "yolox_l.onnx": "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411",
    "dw-ll_ucoco_384.onnx": "724f4ff2439ed61afb86fb8a1951ec39c6220682803b4a8bd4f598cd913b1843",
}
UPSTREAM = "https://github.com/IDEA-Research/DWPose/tree/opencv_onnx"
MODEL_SOURCE = "https://huggingface.co/yzd-v/DWPose"
UPSTREAM_COMMIT = "d1d465662312911017d76ad05380dc0cb69a1e3d"
SOURCE_HASHES = {
    "cv_ox_det.py": "b1933540dbb564794ad2930b4d227cc97240b9f7295a3688e4e81328d7b8079b",
    "cv_ox_pose.py": "055ea6ccb3be891733d2985b32a8c5a3236c68a1ec939fd1306d6f580981937f",
}
BODY_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
              "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
              "right_knee", "left_ankle", "right_ankle")
FOOT_NAMES = ("left_big_toe", "left_small_toe", "left_heel", "right_big_toe",
              "right_small_toe", "right_heel")
JOINT_NAMES = BODY_NAMES + FOOT_NAMES + tuple(f"face_{i}" for i in range(68)) + tuple(
    f"{side}_hand_{i}" for side in ("left", "right") for i in range(21))
MAX_ROTATION_BRIDGE_MS = 100.


def sha256_file(path):
    with open_path(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provision_dwpose(cache_dir=None):
    """Explicitly fetch pinned public assets, retaining Apache notices externally."""
    cache = Path(cache_dir) if cache_dir else Path(os.environ["LOCALAPPDATA"]) / "CodexPetGenerator/models/dwpose"
    cache.mkdir(parents=True, exist_ok=True)
    base = f"https://raw.githubusercontent.com/IDEA-Research/DWPose/{UPSTREAM_COMMIT}/"
    sources = {name: dict(url=base+"ControlNet-v1-1-nightly/annotator/dwpose/"+name,sha256=value)
               for name,value in SOURCE_HASHES.items()}
    models = {name: dict(url=f"https://huggingface.co/yzd-v/DWPose/resolve/f7c16a3/{name}",
                         sha256=value,license="Apache-2.0") for name,value in MODEL_HASHES.items()}
    for name, record in {**sources, **models}.items():
        path = cache / name
        if path.exists() and sha256_file(path) == record["sha256"]:
            continue
        temporary = path.with_suffix(path.suffix+".part")
        urllib.request.urlretrieve(record["url"], temporary)
        if sha256_file(temporary) != record["sha256"]:
            raise ValueError("Downloaded asset SHA mismatch: " + name)
        temporary.replace(path)
    notices = {
        "DWPose-LICENSE.txt": base+"LICENSE",
        "YOLOX-LICENSE.txt": "https://raw.githubusercontent.com/Megvii-BaseDetection/YOLOX/main/LICENSE",
        "model-card.txt": "https://huggingface.co/yzd-v/DWPose/raw/f7c16a3/README.md",
    }
    for name,url in notices.items():
        if not (cache/name).exists():
            urllib.request.urlretrieve(url,cache/name)
    record = dict(upstreamCommit=UPSTREAM_COMMIT,sourceLicense="Apache-2.0",sources=sources,
                  models=models,modelCard=MODEL_SOURCE+"/blob/main/README.md")
    (cache/"provenance.json").write_text(json.dumps(record,indent=2),encoding="utf8")
    return record


@dataclass
class MediaFrame:
    index: int
    pts_ms: float
    duration_ms: float
    rgb: np.ndarray
    source_frame_id: str
    shot_id: int = 0
    pts_ticks: int | None = None
    pts_time_base: str | None = None
    pts_kind: str | None = None

    def metadata(self):
        result = dict(index=self.index, ptsMs=self.pts_ms, durationMs=self.duration_ms,
                      sourceFrameId=self.source_frame_id, shotId=self.shot_id,
                      width=int(self.rgb.shape[1]), height=int(self.rgb.shape[0]))
        if self.pts_ticks is not None:
            result.update(ptsTicks=self.pts_ticks, ptsTimeBase=self.pts_time_base, ptsKind=self.pts_kind)
        return result


def decode_media(path, frame_durations_ms=None, *, first_frame=None, last_frame=None):
    """Decode native frames without FPS conversion; directories need durations.

    Video timestamps remain source PTS (including a nonzero start). GIF uses
    composited Pillow frames and individual delays. Directory order is natural
    filename order. A sequence.json list may specify {file,durationMs} instead.
    """
    return list(_iter_media(path, frame_durations_ms, first_frame, last_frame))


def _frame_bounds(first_frame, last_frame):
    first = 0 if first_frame is None else first_frame
    if (type(first) is not int or first < 0 or last_frame is not None
            and (type(last_frame) is not int or last_frame < first)):
        raise ValueError("Expected an inclusive, nonnegative native frame range")
    return first, last_frame


def _iter_media(path, frame_durations_ms, first_frame, last_frame):
    first, last = _frame_bounds(first_frame, last_frame)
    source = resolve(path, strict=True)
    frames = _iter_selected_frames(source, frame_durations_ms, first, last)
    count = 0
    with closing(frames):
        for frame in assign_source_shots(frames):
            count += 1
            yield frame
    if not count or last is not None and first + count - 1 < last:
        raise ValueError("Requested native frame range exceeds the available frames")


def _iter_selected_frames(source, frame_durations_ms, first, last):
    if source.is_dir() or source.suffix.lower() == ".json":
        if source.is_dir():
            files = sorted((p for p in source.iterdir() if p.suffix.lower() in
                            (".png", ".jpg", ".jpeg", ".webp")),
                           key=lambda p: [int(s) if s.isdigit() else s.lower()
                                          for s in re.split(r"(\d+)", p.name)])
            durations = frame_durations_ms
        else:
            with open_path(source, encoding="utf8") as stream:
                sequence = json.load(stream)
            files = [(source.parent / row["file"]).resolve() for row in sequence]
            durations = [row["durationMs"] for row in sequence]
        if not files or durations is None or len(durations) != len(files):
            raise ValueError("Image sequences require one duration per naturally ordered image")
        pts = 0.0
        for index, (file, duration) in enumerate(zip(files, durations)):
            if last is not None and index > last:
                break
            duration = float(duration)
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError("Frame duration must be finite and positive")
            if index >= first:
                with Image.open(native(file)) as image:
                    rgba = image.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    rgb = np.array(Image.alpha_composite(background, rgba).convert("RGB"))
                yield MediaFrame(index, pts, duration, rgb, sha256_file(file))
            pts += duration
    elif source.suffix.lower() == ".gif":
        source_hash = sha256_file(source)
        with Image.open(native(source)) as image:
            pts = 0.0
            for index, frame in enumerate(ImageSequence.Iterator(image)):
                if last is not None and index > last:
                    break
                duration = float(frame.info.get("duration", 0))
                if duration <= 0:
                    raise ValueError("GIF contains a missing/zero delay; supply an explicit image sequence timeline")
                if index >= first:
                    rgba = frame.convert("RGBA")
                    background = Image.new("RGBA", rgba.size, "white")
                    rgb = np.array(Image.alpha_composite(background, rgba).convert("RGB"))
                    yield MediaFrame(index, pts, duration, rgb, f"{source_hash}:{index}")
                pts += duration
    elif source.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
        if first == 0:
            yield from decode_media_sequence_image(source, frame_durations_ms)
    else:
        yield from _iter_video_frames(source, first, last)


def _iter_video_frames(source, first, last):
    filename = native(source)
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "V:0",
                            "-show_frames", "-show_streams", "-show_entries",
                            "frame=pts,best_effort_timestamp,duration,pkt_duration:"
                            "stream=width,height,time_base:stream_side_data=rotation",
                            "-of", "json", filename], capture_output=True)
    if probe.returncode:
        raise ValueError("ffprobe could not read motion reference: " + probe.stderr.decode(errors="replace").strip())
    data = json.loads(probe.stdout)
    if not data.get("streams"):
        raise ValueError("Motion reference contains no video stream")
    timestamps = data.get("frames", [])
    stop = len(timestamps) if last is None else last + 1
    if not first < stop <= len(timestamps):
        raise ValueError(f"Requested native frame range exceeds the {len(timestamps)} video frames")
    stream = data["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    rotation = next((row["rotation"] for row in stream.get("side_data_list", []) if "rotation" in row), 0)
    if rotation % 180 == 90:
        width, height = height, width
    time_base = stream["time_base"]
    ms_per_tick = Fraction(time_base) * 1000
    bytes_per_frame = width * height * 3
    source_hash = sha256_file(source)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", filename, "-map", "0:V:0"]
    if first or last is not None:
        command += ["-vf", f"select='between(n,{first},{stop-1})'"]
    if stop < len(timestamps):
        command += ["-frames:v", str(stop-first)]
    command += ["-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]

    def pts(index):
        stamp = timestamps[index]
        if "pts" in stamp:
            return int(stamp["pts"]), "source"
        if "best_effort_timestamp" not in stamp:
            raise ValueError(f"Video frame {index} has no presentation timestamp")
        return int(stamp["best_effort_timestamp"]), "best-effort"

    with TemporaryFile() as errors, subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as decoded:
        short_frame = False
        for index in range(first, stop):
            raw = decoded.stdout.read(bytes_per_frame)
            if len(raw) != bytes_per_frame:
                short_frame = True
                break
            tick, kind = pts(index)
            stamp = timestamps[index]
            duration = stamp.get("duration", stamp.get("pkt_duration"))
            if index + 1 < len(timestamps):
                ticks = pts(index + 1)[0] - tick
            elif duration is not None:
                ticks = int(duration)
            elif index > 0:
                ticks = tick - pts(index - 1)[0]
            else:
                raise ValueError("Video has no recoverable frame duration")
            if ticks <= 0:
                raise ValueError("Non-increasing or invalid video PTS cannot define a motion timeline")
            image = np.frombuffer(raw, np.uint8).reshape(height, width, 3).copy()
            yield MediaFrame(index, float(tick * ms_per_tick), float(ticks * ms_per_tick), image,
                             f"{source_hash}:{index}", pts_ticks=tick, pts_time_base=time_base, pts_kind=kind)
        extra = decoded.stdout.read(1)
        decoded.stdout.close()
        if decoded.wait() and not extra:
            errors.seek(0)
            raise ValueError("ffmpeg could not decode motion reference: " + errors.read().decode(errors="replace").strip())
        if short_frame or extra:
            raise ValueError("Decoded frame count differs from probed presentation timestamps")


def decode_media_sequence_image(path, durations):
    if durations is None or len(durations) != 1 or not math.isfinite(float(durations[0])) or float(durations[0]) <= 0:
        raise ValueError("A still reference requires an explicit positive duration")
    with Image.open(native(path)) as image:
        rgba = image.convert("RGBA")
        rgb = np.array(Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB"))
    return [MediaFrame(0, 0., float(durations[0]), rgb, sha256_file(path))]


class DWPoseOpenCV:
    """The fixed DWPose/YOLOX CPU adapter; no automatic network access.

    Upstream numeric kernels are loaded from the external cache after hashes
    are verified against its provenance record. Observations retain all 133
    COCO-WholeBody points/scores; no visualizer threshold or synthetic neck.
    """
    def __init__(self, cache_dir=None):
        if cache_dir is None:
            from .project import DATA_ROOT
            cache_dir = DATA_ROOT / "models/dwpose"
            if os.name == "nt" and not (cache_dir / "provenance.json").is_file():
                app_cache = (DATA_ROOT.parent / "Packages/OpenAI.Codex_2p2nqsd0c76g0"
                             / "LocalCache/Local/CodexPetGenerator/models/dwpose")
                if (app_cache / "provenance.json").is_file():
                    cache_dir = app_cache
        self.cache = Path(cache_dir)
        self.provenance = json.loads((self.cache / "provenance.json").read_text(encoding="utf8"))
        for name, expected in MODEL_HASHES.items():
            if sha256_file(self.cache / name) != expected:
                raise ValueError("DWPose model SHA mismatch: " + name)
        modules = []
        for name in ("cv_ox_det.py", "cv_ox_pose.py"):
            if sha256_file(self.cache / name) != SOURCE_HASHES[name]:
                raise ValueError("Upstream inference source SHA mismatch: " + name)
            spec = importlib.util.spec_from_file_location("petgen_dwpose_" + name[:-3], self.cache / name)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
        self.detector, self.pose = modules
        self.det_net = cv2.dnn.readNetFromONNX(str(self.cache / "yolox_l.onnx"))
        self.pose_net = cv2.dnn.readNetFromONNX(str(self.cache / "dw-ll_ucoco_384.onnx"))
        for net in (self.det_net, self.pose_net):
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def infer(self, rgb, *, allow_full_frame_inference=False):
        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("DWPose requires an HxWx3 uint8 RGB frame")
        boxes = self.detector.inference_detector(self.det_net, image)
        detected = len(boxes) > 0
        inference_kind = "detected-person" if detected else "full-frame-inferred" if allow_full_frame_inference else "not-run"
        observations = []
        if detected or allow_full_frame_inference:
            keypoints, scores = self.pose.inference_pose(self.pose_net, boxes, image)
            if keypoints.shape[1] != len(JOINT_NAMES):
                raise ValueError("Unexpected whole-body landmark layout")
            for index, (points, confidence) in enumerate(zip(keypoints, scores)):
                box = boxes[index].tolist() if detected else [0, 0, image.shape[1], image.shape[0]]
                observations.append(dict(detectionId=index, bbox=box, inferenceKind=inference_kind,
                                         joints=[dict(name=name, x=float(p[0]), y=float(p[1]), score=float(s))
                                                 for name, p, s in zip(JOINT_NAMES, points, confidence)]))
        return dict(schema="petgen-pose-observation-v1", estimator="dwpose-opencv-cpu",
                    detectionState="detected" if detected else "no-person-detected",
                    inferenceKind=inference_kind, observations=observations,
                    coordinateSpace="image-pixels-rgb-x-right-y-down", dimensions=[image.shape[1], image.shape[0]],
                    modelHashes=MODEL_HASHES, sourceLicense="Apache-2.0", source=UPSTREAM,
                    measuredDepth=False, trackedIdentity=False, contactPassed=False)


def estimate_camera_motion(first_rgb, second_rgb, person_boxes=()):
    """Background-only affine estimate; unrecoverable motion stays explicit."""
    gray_a = cv2.cvtColor(first_rgb, cv2.COLOR_RGB2GRAY)
    gray_b = cv2.cvtColor(second_rgb, cv2.COLOR_RGB2GRAY)
    if gray_a.shape != gray_b.shape:
        return dict(reliable=False, reason="frame-size-change", matrix=None)
    mask = np.full(gray_a.shape, 255, np.uint8)
    for x0, y0, x1, y1 in person_boxes:
        cv2.rectangle(mask, (max(0, int(x0)), max(0, int(y0))), (int(x1), int(y1)), 0, -1)
    points = cv2.goodFeaturesToTrack(gray_a, 200, .01, 8, mask=mask)
    if points is None or len(points) < 8:
        return dict(reliable=False, reason="insufficient-background", matrix=None)
    following, status, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, points, None)
    valid = status[:, 0].astype(bool)
    if valid.sum() < 8:
        return dict(reliable=False, reason="background-track-loss", matrix=None)
    matrix, inliers = cv2.estimateAffinePartial2D(points[valid], following[valid], method=cv2.RANSAC)
    if matrix is None:
        return dict(reliable=False, reason="affine-fit-failed", matrix=None)
    ratio = float(inliers.mean())
    return dict(reliable=ratio >= .7, reason="background-affine" if ratio >= .7 else "low-inlier-ratio",
                matrix=matrix.tolist(), inlierRatio=ratio, depthMeasured=False)


def associate_tracks(frames, max_center_distance=.7):
    """Associate detections within a shot; mark near-ties instead of hiding them.

    Input rows carry shotId/ptsMs/observations. When supplied, durationMs
    distinguishes a displayed hold from time without a detection.
    This lightweight nearest-motion tracker reports ambiguity and does not
    claim to solve identity through long occlusion or crossing similar people.
    """
    active, output, next_id, last_shot = {}, [], 0, None
    for frame in frames:
        if frame["shotId"] != last_shot:
            active = {}
        candidates, matched, records = [], set(), []
        for index, obs in enumerate(frame["observations"]):
            box = np.array(obs["bbox"], float)
            center = (box[:2] + box[2:]) / 2
            scale = max(1., float(np.linalg.norm(box[2:] - box[:2])))
            costs = []
            for track, state in active.items():
                elapsed = frame["ptsMs"] - state["ptsMs"]
                if elapsed - state["durationMs"] > 500:
                    continue
                predicted = state["center"] + state["velocity"] * min(elapsed, 500)
                cost = float(np.linalg.norm(center - predicted) / scale)
                if cost <= max_center_distance:
                    candidates.append((cost, index, track))
                    costs.append(cost)
            costs.sort()
            records.append(dict(observation=obs, center=center, ambiguous=len(costs) > 1 and costs[1] - costs[0] < .12))
        assignments = {}
        for _, index, track in sorted(candidates):
            if index not in assignments and track not in matched:
                assignments[index] = track
                matched.add(track)
        result = []
        for index, record in enumerate(records):
            track = assignments.get(index)
            if track is None:
                track = f"actor-{next_id}"
                next_id += 1
            previous = active.get(track)
            elapsed = frame["ptsMs"] - previous["ptsMs"] if previous else 0
            velocity = (record["center"] - previous["center"]) / elapsed if elapsed > 0 else np.zeros(2)
            active[track] = dict(center=record["center"], velocity=velocity, ptsMs=frame["ptsMs"],
                                 durationMs=frame.get("durationMs", 0))
            result.append(dict(**record["observation"], actorTrackId=track,
                               identityAmbiguous=record["ambiguous"], associationMethod="constant-velocity-nearest"))
        output.append(dict(shotId=frame["shotId"], ptsMs=frame["ptsMs"], observations=result))
        last_shot = frame["shotId"]
    return output


def retarget_fixed_lengths(observed, rest_joints, bones, root_name, score_threshold=.3):
    """Project observed directions onto target rest lengths in tree order.

    This is a 2D direction retarget foundation, not depth recovery or contact IK.
    Missing/low-score directions retain the target rest direction and are marked
    inferred. The caller supplies scale/root placement in its scene contract.
    """
    rest = {name: np.asarray(point, float) for name, point in rest_joints.items()}
    if root_name not in rest or any(p.shape != (2,) or not np.isfinite(p).all() for p in rest.values()):
        raise ValueError("Finite 2D target rest joints and a valid root are required")
    known = {row["name"]: row for row in observed}
    result = {root_name: rest[root_name].copy()}
    inferred, lengths = [], {}
    for parent, child in bones:
        if parent not in result or child not in rest:
            raise ValueError("Bones must be a rooted tree in parent-first order")
        baseline = rest[child] - rest[parent]
        length = float(np.linalg.norm(baseline))
        if length <= 0:
            raise ValueError("Target bones must have positive rest lengths")
        a, b = known.get(parent), known.get(child)
        direction = np.array([b["x"] - a["x"], b["y"] - a["y"]]) if a and b and min(a["score"], b["score"]) >= score_threshold else baseline
        magnitude = float(np.linalg.norm(direction))
        if a is None or b is None or min(a["score"], b["score"]) < score_threshold or magnitude < 1e-9:
            direction, magnitude = baseline, length
            inferred.append(child)
        result[child] = result[parent] + direction / magnitude * length
        lengths[f"{parent}->{child}"] = length
    residual = max((abs(np.linalg.norm(result[c] - result[p]) - lengths[f"{p}->{c}"]) for p, c in bones), default=0.)
    return dict(schema="petgen-retarget-2d-v1", joints={k: v.tolist() for k, v in result.items()},
                inferredJoints=inferred, fixedBoneLengths=lengths, maxBoneLengthError=float(residual),
                depthMeasured=False, contactPassed=False, source="observed-directions-with-target-rest-fallback")


def analyze_reference(path, *, adapter=None, frame_durations_ms=None,
                      first_frame=None, last_frame=None, subject_region=None, pose_depth="off"):
    """Run the real default adapter on native frames and retain the source map.

    A camera fit describes consecutive frames only and is never applied across
    shot cuts. Foot contact remains a request for the target rig's support/IK
    stage, since a 2D landmark detector does not observe physical contact.
    """
    if subject_region is not None:
        x0, y0, x1, y1 = subject_region
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            raise ValueError("Subject region must have increasing nonnegative pixel bounds")
    estimator = adapter
    from .arm_identity import ArmIdentity
    from .source_arm_flow import SourceArmFlow
    from .leg_pair_tracking import SourceLegPairTracking
    from .source_pose_diagnostics import SOURCE_POSE_PIXELS, inspect_source_pose_pixels, review_source_pose
    from .torso_pair_2d import TORSO_FLOW_KEY, check_torso_flow, collect_torso_flow_support
    arm_identity = ArmIdentity()
    arm_flow = SourceArmFlow()
    leg_pairs = SourceLegPairTracking()
    rows, previous, previous_boxes = [], None, []
    if pose_depth not in ("auto", "required", "off"):
        raise ValueError("pose_depth must be auto, required, or off")
    with ExitStack() as resources:
        depth = None
        if pose_depth != "off":
            from .source_depth import PoseDepth
            depth = PoseDepth.from_cache(required=pose_depth == "required")
            if depth is not None:
                resources.callback(depth.close)
        frames = resources.enter_context(closing(_iter_media(path, frame_durations_ms, first_frame, last_frame)))
        for frame in frames:
            if estimator is None:
                estimator = DWPoseOpenCV()
            if subject_region is None:
                observation = estimator.infer(frame.rgb)
            else:
                height, width = frame.rgb.shape[:2]
                if x1 > width or y1 > height:
                    raise ValueError(f"Subject region exceeds decoded frame {frame.index} ({width} 脳 {height})")
                observation = estimator.infer(frame.rgb[y0:y1, x0:x1], allow_full_frame_inference=True)
                observation["dimensions"] = [width, height]
                for person in observation["observations"]:
                    left, top, right, bottom = person["bbox"]
                    person["bbox"] = [left + x0, top + y0, right + x0, bottom + y0]
                    for joint in person["joints"]:
                        joint["x"] += x0
                        joint["y"] += y0
            row = dict(**frame.metadata(), **observation)
            arm_identity.observe(frame.rgb, row)
            arm_flow.observe(frame.rgb, row)
            leg_pairs.observe(frame.rgb, row)
            if depth is not None:
                row["poseDepth"] = depth.attach(frame.rgb, round(frame.pts_ms), row["observations"],
                                                shot_id=frame.shot_id)
            boxes = [person["bbox"] for person in observation["observations"]]
            if previous is not None and previous.shot_id == frame.shot_id:
                pose_pixels = inspect_source_pose_pixels(rows[-1], row, previous.rgb, frame.rgb)
                if pose_pixels is not None:
                    row[SOURCE_POSE_PIXELS] = pose_pixels
                torso_link = check_torso_flow(rows[-1], row, previous.rgb, frame.rgb)
                if torso_link is not None:
                    rows[-1][TORSO_FLOW_KEY] = torso_link
                row["camera"] = estimate_camera_motion(previous.rgb, frame.rgb, previous_boxes)
                row["stationaryBackground"] = background_pair(previous.rgb, frame.rgb, previous_boxes + boxes)
            else:
                row["camera"] = dict(reliable=False,reason="shot-start",matrix=None)
            row["support"] = dict(state="unresolved",contactPassed=False)
            previous_boxes = boxes
            rows.append(row)
            previous = frame
    associated = associate_tracks(rows)
    for row, tracks in zip(rows, associated):
        row["observations"] = tracks["observations"]
    arm_sides = arm_identity.finish(rows)
    arm_flow_review = arm_flow.finish(rows, excluded_frame_ids=arm_sides['candidateSourceFrameIds'])
    leg_pair_review = leg_pairs.finish(rows)
    torso_flow_support = collect_torso_flow_support(rows)
    start = rows[0]["ptsMs"]
    duration = rows[-1]["ptsMs"] + rows[-1]["durationMs"] - start
    depth_summary = dict(mode=pose_depth, available=depth is not None,
                         matchedFrames=sum(any("worldDepthEvidence" in actor for actor in row["observations"])
                                           for row in rows))
    torso_review = dict(pixelTrackedFrames=len(torso_flow_support))
    if depth is not None:
        depth_summary["estimator"] = depth.provenance
        from .torso_pair_2d import collect_torso_pair_support
        _, cross_model_review = collect_torso_pair_support(rows)
        torso_review.update(cross_model_review)
    return dict(schema="petgen-motion-reference-v1", source="uploaded-reference",
                retargetDefaults={"wristClearance": "from-character", "planarRoot": PLANAR_ROOT_MODE},
                poseDepth=depth_summary, armSideReview=arm_sides, sourceArmFlowReview=arm_flow_review,
                sourceLegPairTrackingReview=leg_pair_review,
                sourcePoseReview=review_source_pose(rows),
                **({"sourceTorsoDirectionReview": torso_review} if torso_review else {}),
                frames=rows,frameCount=len(rows),sourceDurationMs=duration,
                sourceStartPtsMs=start,modelHashes=MODEL_HASHES,
                **({"subjectRegion": list(subject_region)} if subject_region is not None else {}),
                animeQualityPassed=False,contactPassed=False,fullActionPassed=False)


def analyze_project_motion(directory, reference_id, output, *, first_frame=None, last_frame=None, subject_region=None,
                           pose_depth="off"):
    """Analyze a hash-verified original registered motion into a numeric artifact."""
    from .project import load_project, write_json

    root, project = load_project(directory)
    reference = next((item for item in project["references"] if item["id"] == reference_id), None)
    if reference is None or reference["role"] != "motion" or reference["origin"] not in ("uploaded", "linked"):
        raise ValueError("Motion analysis requires an original uploaded or linked motion reference")
    source = root / reference["path"]
    if source.suffix.lower() == ".json":
        raise ValueError("Motion analysis requires registered media with its own frame timing")
    destination = resolve(output)
    if destination == root / "project.json" or any(
            destination == resolve(root / item["path"]) for item in project["references"]):
        raise ValueError("Motion analysis output must not replace the project manifest or a registered input")
    observation = analyze_reference(source, first_frame=first_frame, last_frame=last_frame,
                                    subject_region=subject_region, pose_depth=pose_depth)
    rows = observation["frames"]
    first, last = rows[0]["index"], rows[-1]["index"]
    observation.update(source=reference["origin"] + "-reference", sourceReferenceId=reference_id,
                       sourceSha256=reference["sha256"], firstFrame=first, lastFrame=last)
    write_json(destination, observation)
    shot_starts = [row['index'] for before, row in zip(rows, rows[1:]) if before['shotId'] != row['shotId']]
    return dict(output=str(destination), referenceId=reference_id, sourceSha256=reference["sha256"],
                firstFrame=first, lastFrame=last, frameCount=observation["frameCount"],
                sourceStartPtsMs=observation["sourceStartPtsMs"], sourceDurationMs=observation["sourceDurationMs"],
                sourceShotStarts=[first, *shot_starts],
                detectedFrames=sum(row["detectionState"] == "detected" for row in rows), poseDepth=observation["poseDepth"],
                armSideReviewFrames=observation["armSideReview"]["candidateFrames"],
                correctedArmFrames=observation['sourceArmFlowReview']['changedFrames'],
                correctedLegFrames=observation['sourceLegPairTrackingReview']['changedFrames'],
                sourcePoseReview=observation['sourcePoseReview'],
                actorTrackIds=sorted({person["actorTrackId"] for row in rows for person in row["observations"]}),
                **({"sourceTorsoDirectionReview": observation["sourceTorsoDirectionReview"]}
                   if "sourceTorsoDirectionReview" in observation else {}))


def _maximum_bone_length_error(positions, parents, offsets):
    children = np.flatnonzero(parents >= 0)
    posed = np.linalg.norm(positions[children] - positions[parents[children]], axis=1)
    rest = np.linalg.norm(offsets[children], axis=1)
    return float(np.max(np.abs(posed - rest), initial=0.))


def retarget_observation_to_rig(observation,rig,joint_map,*,score_threshold=.45,
                                previous_local_rotations=None,root_translation=(0.,0.,0.),
                                aim_children=None,aim_spans=None,torso_pair_support=None):
    """Fit observed planar directions to a real branching fixed-length rig.

    joint_map explicitly maps target names to one source landmark name or a
    list whose midpoint is requested (derived, not a measured anatomical joint).
    One proper in-plane world rotation is fitted per parent across all usable
    child directions. Unobservable branches retain previous/rest local rotation;
    they never receive a default behavior waveform. An explicit joint span
    takes precedence when both endpoints are observable. Depth/facing remain unknown.
    """
    from .rig import forward_kinematics

    names=list(rig['joint_names']);parents=np.asarray(rig['joint_parents'],int)
    offsets=np.asarray(rig['joint_offsets'],float)
    rest_joints=np.asarray(rig['joint_rest'],float)
    if not math.isfinite(score_threshold) or not 0<=score_threshold<=1:
        raise ValueError('Score threshold must be in [0,1]')
    unknown=set(joint_map)-set(names)
    if unknown:raise ValueError('Joint map contains unknown target names: '+','.join(sorted(unknown)))
    landmarks={row['name']:row for row in observation['joints']}
    mapped,uncertainty={},[]
    for name in names:
        request=joint_map.get(name)
        source_names=[request] if isinstance(request,str) else request
        if not source_names or any(source not in landmarks for source in source_names):
            uncertainty.append(dict(joint=name,state='unobservable',reason='missing-source-landmark-map'))
            continue
        source=[landmarks[value] for value in source_names]
        score=min(float(row['score']) for row in source)
        point=np.mean([[row['x'],row['y']] for row in source],axis=0)
        usable=score>=score_threshold and np.isfinite(point).all() and np.all(point>=0)
        mapped[name]=dict(point=point,score=score,usable=bool(usable),sourceNames=list(source_names))
        inferred_person=observation.get('inferenceKind')=='full-frame-inferred'
        state=('derived-unverified-person' if len(source)>1 else 'estimated-unverified-person') if inferred_person else ('derived-midpoint' if len(source)>1 else 'observed-2d')
        uncertainty.append(dict(joint=name,state=state if usable else 'low-confidence',
                                sourceNames=list(source_names),score=score,usable=bool(usable)))
    local=np.broadcast_to(np.eye(3),(len(names),3,3)).copy() if previous_local_rotations is None else np.asarray(previous_local_rotations,float).copy()
    positions,world=forward_kinematics(rig,local,root_translation=root_translation)
    fitted=[];residuals=[];span_residuals=[]
    used_torso_support = False
    for parent,name in enumerate(names):
        source_parent=mapped.get(name)
        pairs=[]
        for child in np.flatnonzero(parents==parent):
            if aim_children and name in aim_children and names[child] != aim_children[name]:
                continue
            source_child=mapped.get(names[child])
            if not source_parent or not source_child:continue
            pair_support = (torso_pair_support is not None and aim_children and aim_children.get(name)==names[child]
                and set(source_parent['sourceNames'])=={'left_hip','right_hip'}
                and set(source_child['sourceNames'])=={'left_shoulder','right_shoulder'})
            if not pair_support and (not source_parent['usable'] or not source_child['usable']):continue
            direction=source_child['point']-source_parent['point'];rest=offsets[child,:2]
            if min(np.linalg.norm(direction),np.linalg.norm(rest))<1e-8:continue
            if pair_support:
                used_torso_support = True
            pairs.append((rest/np.linalg.norm(rest),direction/np.linalg.norm(direction),
                          min(source_parent['score'],source_child['score']),names[child]))
        span_angle = None
        if aim_spans and name in aim_spans:
            first, second = aim_spans[name]
            a, b = mapped.get(first), mapped.get(second)
            if a and b and a['usable'] and b['usable']:
                observed = b['point'] - a['point']
                first_index, second_index = names.index(first), names.index(second)
                rest_span = rest_joints[second_index, :2] - rest_joints[first_index, :2]
                if min(np.linalg.norm(observed), np.linalg.norm(rest_span)) >= 1e-8:
                    observed_angle = math.atan2(observed[1], observed[0])
                    span_angle = observed_angle - math.atan2(rest_span[1], rest_span[0])
        if not pairs and span_angle is None:
            continue
        if pairs:
            dot=sum(weight*(a@b) for a,b,weight,_ in pairs)
            cross=sum(weight*(a[0]*b[1]-a[1]*b[0]) for a,b,weight,_ in pairs)
            angle=math.atan2(cross,dot)
        else:
            angle = math.atan2(world[parent, 1, 0], world[parent, 0, 0])
        if span_angle is not None:
            # A projected span constrains roll modulo a half turn. Keep the
            # solution closest to the branch fit or the inherited orientation.
            angle += math.remainder(span_angle - angle, math.pi)
        c,s=math.cos(angle),math.sin(angle)
        desired=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        local[parent]=desired if parents[parent]<0 else world[parents[parent]].T@desired
        positions,world=forward_kinematics(rig,local,root_translation=root_translation)
        fitted.append(name)
        if span_angle is not None:
            actual_span = positions[second_index, :2] - positions[first_index, :2]
            error = abs(math.remainder(math.atan2(actual_span[1], actual_span[0]) - observed_angle, math.pi))
            span_residuals.append(dict(parent=name, joints=[first, second], projectedLineErrorRadians=error))
        for _,wanted,_,child_name in pairs:
            child=names.index(child_name);actual=positions[child,:2]-positions[parent,:2]
            actual/=np.linalg.norm(actual)
            residuals.append(dict(parent=name,child=child_name,projectedDirectionErrorRadians=float(np.arccos(np.clip(actual@wanted,-1.,1.)))))
    bone_error = _maximum_bone_length_error(positions, parents, offsets)
    return dict(local_rotations=local,joint_positions=positions,joint_rotations=world,
                root_translation=np.asarray(root_translation,float),
                evidence=dict(method='observed-planar-directions-branch-constrained-fk',jointObservations=uncertainty,
                    fittedParentRotations=fitted,directionResiduals=residuals,maximumBoneLengthError=bone_error,
                    **({'sourceTorsoDirectionSupport':torso_pair_support} if used_torso_support else {}),
                    **({'spanResiduals': span_residuals} if aim_spans else {}),
                    fallback='previous-local-rotation' if previous_local_rotations is not None else 'rest-local-rotation',
                    depthState='unobservable',palmFacingState='unobservable',rootMotionState='not-transferred-without-camera-ground-solution',
                    observedTrajectory=True,defaultBehaviorSubstitution=False,contactPassed=False,collisionPassed=False,fullActionPassed=False))


def _bridge_unobserved_rotations(samples, rig, times):
    """Bridge short gaps bounded by two observed fits of the same joint."""
    from .rig import forward_kinematics

    names = list(rig['joint_names'])
    fitted = [set(sample['evidence']['fittedParentRotations']) for sample in samples]
    bridges = [{} for _ in samples]
    for joint, name in enumerate(names):
        anchors = [i for i, fitted_names in enumerate(fitted) if name in fitted_names]
        for first, last in zip(anchors, anchors[1:]):
            span = times[last] - times[first]
            if last == first + 1 or not 0 < span <= MAX_ROTATION_BRIDGE_MS + 1e-9:
                continue
            start = samples[first]['local_rotations'][joint]
            end = samples[last]['local_rotations'][joint]
            first_angle = math.atan2(start[1, 0], start[0, 0])
            delta = start.T @ end
            arc = math.atan2(delta[1, 0], delta[0, 0])
            for i in range(first + 1, last):
                angle = first_angle + arc * (times[i] - times[first]) / span
                c, s = math.cos(angle), math.sin(angle)
                bridges[i][name] = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

    parents = np.asarray(rig['joint_parents'])
    offsets = np.asarray(rig['joint_offsets'], float)
    for sample, fitted_names, bridge in zip(samples, fitted, bridges):
        if not bridge:
            continue
        local = sample['local_rotations']
        world = sample['joint_rotations'].copy()
        for joint, (name, parent) in enumerate(zip(names, parents)):
            if name in fitted_names:
                # Keep each independently observed world direction after its parent changes.
                if parent >= 0:
                    local[joint] = world[parent].T @ world[joint]
                continue
            local[joint] = bridge.get(name, local[joint])
            world[joint] = local[joint] if parent < 0 else world[parent] @ local[joint]
        sample['joint_positions'], sample['joint_rotations'] = forward_kinematics(
            rig, local, root_translation=sample['root_translation'])
        sample['evidence']['interpolatedParentRotations'] = list(bridge)
        sample['evidence']['maximumBoneLengthError'] = _maximum_bone_length_error(
            sample['joint_positions'], parents, offsets)


def _bridge_lower_limb_reacquisition(samples, actors, rig, joint_map, times, threshold, aim_children, aim_spans):
    """Use locally corroborated directions just before a lower limb is visible again."""
    from .rig import forward_kinematics

    def angle(vector):
        return math.atan2(vector[1], vector[0])

    def separation(a, b):
        return math.remainder(b - a, math.tau)

    def coherent(earlier, later):
        if earlier is None or later is None:
            return False
        a, b = sorted((earlier[1], later[1]))
        return (a >= 3. and b <= 1.45 * a
                and abs(separation(earlier[2], later[2])) <= math.radians(25.)
                and np.linalg.norm(later[0] - earlier[0], axis=1).max() <= .4 * a)

    names = list(rig['joint_names'])
    parents = np.asarray(rig['joint_parents'])
    offsets = np.asarray(rig['joint_offsets'], float)
    observed = [set(row['evidence']['fittedParentRotations']) for row in samples]
    patches = [{} for _ in samples]
    landmarks = [{joint['name']: joint for joint in actor['joints']}
                 if actor.get('inferenceKind') == 'detected-person' else {} for actor in actors]
    for joint, name in enumerate(names):
        start = joint_map.get(name)
        if start not in ('left_hip', 'right_hip', 'left_knee', 'right_knee') or name in (aim_spans or {}):
            continue
        children = [index for index in np.flatnonzero(parents == joint) if names[index] in joint_map]
        if name in (aim_children or {}):
            children = [index for index in children if names[index] == aim_children[name]]
        if len(children) != 1:
            continue
        child = children[0]
        end = start.replace('_hip', '_knee') if start.endswith('_hip') else start.replace('_knee', '_ankle')
        if joint_map[names[child]] != end or np.linalg.norm(offsets[child, :2]) < 1e-8:
            continue
        rest = angle(offsets[child])
        source = []
        for points in landmarks:
            cue = None
            if start in points and end in points:
                pair = [points[start], points[end]]
                xy = np.array([[point['x'], point['y']] for point in pair], dtype=float)
                if np.isfinite(xy).all() and np.all(xy >= 0):
                    delta = xy[1] - xy[0]
                    cue = (xy, np.linalg.norm(delta), angle(delta), min(point['score'] for point in pair))
            source.append(cue)
        for anchor in range(2, len(samples) - 1):
            if (times[anchor + 1] - times[anchor] > MAX_ROTATION_BRIDGE_MS + 1e-9
                    or name not in observed[anchor] or name not in observed[anchor + 1]
                    or name in observed[anchor - 1] or not coherent(source[anchor], source[anchor + 1])):
                continue
            first = anchor
            while first > 1 and times[anchor] - times[first - 2] <= MAX_ROTATION_BRIDGE_MS + 1e-9:
                cue = source[first - 1]
                if (name in observed[first - 1] or not coherent(cue, source[first])
                        or cue[3] < .75 * threshold):
                    break
                first -= 1
            if first == anchor:
                continue
            before = angle(samples[first - 1]['joint_rotations'][joint, :, 0])
            span = times[anchor] - times[first - 1]
            for index in range(first, anchor):
                fraction = (times[index] - times[first - 1]) / span
                wanted = source[index][2] - rest
                corrected = before + fraction * separation(before, wanted)
                original = angle(samples[index]['joint_rotations'][joint, :, 0])
                if abs(separation(corrected, wanted)) >= abs(separation(original, wanted)) - 1e-9:
                    continue
                c, s = math.cos(corrected), math.sin(corrected)
                rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                proof = dict(joint=name, childJoint=names[child], originalScore=float(source[index][3]),
                             anchorTimeMs=times[anchor], nextAnchorTimeMs=times[anchor + 1])
                patches[index][joint] = rotation, proof

    for row, fitted, patch in zip(samples, observed, patches):
        if not patch:
            continue
        world = row['joint_rotations'].copy()
        local = row['local_rotations']
        for index, (name, parent) in enumerate(zip(names, parents)):
            if index in patch:
                world[index] = patch[index][0]
            if index in patch or name in fitted:
                local[index] = world[index] if parent < 0 else world[parent].T @ world[index]
            elif parent >= 0:
                world[index] = world[parent] @ local[index]
        row['joint_positions'], row['joint_rotations'] = forward_kinematics(
            rig, local, root_translation=row['root_translation'])
        evidence = row['evidence']
        evidence['sourceLimbConfidenceSupport'] = [proof for _, proof in patch.values()]
        if 'interpolatedParentRotations' in evidence:
            interpolated = [name for name in evidence.pop('interpolatedParentRotations') if names.index(name) not in patch]
            if interpolated:
                evidence['interpolatedParentRotations'] = interpolated
        evidence['maximumBoneLengthError'] = _maximum_bone_length_error(row['joint_positions'], parents, offsets)


def _complete_projected_segments(deltas, confidence, references, times, threshold):
    """Recover aim through occlusion and foreshortening inside one source shot.

    A short segment gives depth evidence but its planar azimuth is ill
    conditioned. A lower-confidence azimuth can still corroborate nearby
    measurements. Keep clear observations, interpolate unsupported azimuths
    between local anchors, and carry an observed pose through longer gaps.
    """
    measure = np.linalg.norm(deltas, axis=-1)
    anchor = np.zeros_like(confidence, dtype=bool)
    fitted = deltas.copy()
    for side, segment in np.ndindex(deltas.shape[1:3]):
        reference = references[segment]
        if not np.isfinite(reference):
            continue
        candidates = ((measure[:, side, segment] >= .22 * reference)
                      & (confidence[:, side, segment] >= max(.28, threshold - .14)))
        indexes = np.flatnonzero(candidates)
        if not len(indexes):
            continue
        planar = deltas[:, side, segment]
        angles = np.arctan2(planar[:, 1], planar[:, 0])
        directions = np.column_stack((np.cos(angles), np.sin(angles)))
        selected = []
        for index in indexes:
            nearby = indexes[(indexes != index) & (np.abs(times[indexes] - times[index]) <= 112.)]
            before = nearby[nearby < index]
            after = nearby[nearby > index]
            before_cos = directions[before] @ directions[index]
            after_cos = directions[after] @ directions[index]
            reliable = confidence[index, side, segment] >= threshold
            corroborated = np.count_nonzero(np.r_[before_cos, after_cos] > .75) >= 2
            # An isolated opposite direction between agreeing observations is
            # possible at a fully visible fast turn. Keep it where the segment
            # has enough projected length and all its joints are confident.
            ambiguous = False
            if len(before) and len(after):
                strong_before = before[confidence[before, side, segment] >= max(.60, threshold)]
                strong_after = after[confidence[after, side, segment] >= max(.60, threshold)]
                last = strong_before[-1] if len(strong_before) else before[-1]
                following = strong_after[0] if len(strong_after) else after[0]
                ambiguous = (directions[last] @ directions[following] > .68
                             and max(directions[last] @ directions[index], directions[following] @ directions[index]) < .25
                             and (measure[index, side, segment] < .52 * reference
                                  or confidence[index, side, segment] < .65))
            if (reliable or corroborated) and not ambiguous:
                selected.append(index)
        if not selected:
            continue
        first, last = selected[0], selected[-1]
        # A missing observation is not evidence for an instantaneous release
        # of a fixed-length segment. Keep its nearest resolved pose.
        fitted[:first, side, segment] = planar[first]
        fitted[last + 1:, side, segment] = planar[last]
        anchor[:, side, segment] = True
        for left, right in zip(selected, selected[1:]):
            if right == left + 1:
                continue
            clock = times[left + 1:right]
            span = times[right] - times[left]
            phase = np.clip((clock - max(times[left], times[right] - 260.)) / min(span, 260.), 0., 1.)
            arc = math.remainder(angles[right] - angles[left], 2. * math.pi)
            bearing = angles[left] + phase * arc
            length = (1. - phase) * measure[left, side, segment] + phase * measure[right, side, segment]
            available = np.isfinite(measure[left + 1:right, side, segment])
            short = available & (confidence[left + 1:right, side, segment] >= threshold)
            length[short] = np.minimum(length[short], measure[left + 1:right, side, segment][short])
            fitted[left + 1:right, side, segment] = length[:, None] * np.column_stack(
                (np.cos(bearing), np.sin(bearing)))
    return fitted, anchor


def _stabilize_limb_axes(samples, rig, chains, times):
    """Guide unresolved axial roll while leaving tracked bone aims intact."""
    from scipy.spatial.transform import Rotation, Slerp
    from .rig import forward_kinematics, rotation_between

    names = rig['joint_names']
    parents = rig['joint_parents']
    positions = np.asarray([sample['joint_positions'] for sample in samples])
    world = np.asarray([sample['joint_rotations'] for sample in samples])
    stabilized = world.copy()
    changed = set()
    for chain in chains:
        for joint, child in zip(chain, chain[1:]):
            if np.count_nonzero(parents == joint) != 1:
                continue
            bone = positions[:, child] - positions[:, joint]
            bone /= np.linalg.norm(bone, axis=1, keepdims=True)
            for index in range(1, len(samples)):
                # Transport the previous solved orientation along the observed
                # bone direction. Any difference left is unmeasured axial roll.
                transported = rotation_between(bone[index - 1], bone[index]) @ stabilized[index - 1, joint]
                relative = Rotation.from_matrix(world[index, joint] @ transported.T).as_rotvec()
                roll = relative @ bone[index]
                budget = np.deg2rad(780.) * (times[index] - times[index - 1]) / 1000.
                if abs(roll) > budget:
                    stabilized[index, joint] = (
                        Rotation.from_rotvec(bone[index] * math.copysign(budget, roll)).as_matrix() @ transported)
                    changed.add(index)
                    samples[index]['evidence'].setdefault('guidedBoneRolls', []).append(str(names[joint]))
        joint, parent = chain[-1], chain[-2]
        rotations = world[:, joint]
        measured = np.array([names[joint] in sample['evidence']['fittedParentRotations'] for sample in samples])
        axis = positions[:, joint] - positions[:, parent]
        axis /= np.linalg.norm(axis, axis=1, keepdims=True)
        aim = np.arccos(np.clip(np.sum(axis[:-1] * axis[1:], axis=1), -1., 1.))
        turn = Rotation.from_matrix(rotations[:-1].transpose(0, 2, 1) @ rotations[1:]).magnitude()
        budget = np.maximum(np.deg2rad(48.), 1.2 * aim + np.deg2rad(26.))
        leaps = np.flatnonzero((turn > budget) & ~(measured[:-1] | measured[1:])) + 1
        active = np.zeros(len(samples), bool)
        for index in leaps:
            active[max(1, index - 2):min(len(active) - 1, index + 2)] = True
        active &= ~measured
        fences = np.flatnonzero(np.diff(np.r_[False, active, False]))
        for first, end in zip(fences[::2], fences[1::2]):
            guide = Slerp(times[[first - 1, end]], Rotation.from_matrix(rotations[[first - 1, end]]))
            repaired = guide(times[first:end]).as_matrix()
            for index, target in zip(range(first, end), repaired):
                stabilized[index, joint] = target
                samples[index]['evidence'].setdefault('bridgedTerminalAxes', []).append(str(names[joint]))
                changed.add(index)
    for index in changed:
        sample = samples[index]
        children = parents >= 0
        local = stabilized[index].copy()
        local[children] = np.swapaxes(local[parents[children]], 1, 2) @ local[children]
        sample['local_rotations'] = local
        sample['joint_positions'], sample['joint_rotations'] = forward_kinematics(
            rig, sample['local_rotations'], root_translation=sample['root_translation'])


def _fit_forward_limb_chains(frames, observations, samples, rig, joint_map, chains, threshold):
    from .limb_projection import (apply_limb_directions, calibrate_segment_lengths,
                                  limit_inferred_elevation, weak_perspective_directions)
    from .rig import forward_kinematics

    names = list(rig['joint_names'])
    indices = np.array([[names.index(name) for name in chain] for chain in chains])
    source = [[joint_map[name] for name in chain] for chain in chains]
    points = np.full((len(frames), len(chains), len(source[0]), 2), np.nan)
    scores = np.zeros(points.shape[:-1])
    for index, (frame, person) in enumerate(zip(frames, observations)):
        if frame['detectionState'] != 'detected' or person.get('identityAmbiguous'):
            continue
        joints = {joint['name']: joint for joint in person['joints']}
        for side, chain in enumerate(source):
            for part, name in enumerate(chain):
                joint = joints.get(name)
                if joint and 0 <= joint['x'] < frame['width'] and 0 <= joint['y'] < frame['height']:
                    points[index, side, part] = joint['x'], joint['y']
                    scores[index, side, part] = joint['score']
    deltas = np.diff(points, axis=2)
    confidence = np.minimum(scores[:, :, 1:], scores[:, :, :-1])
    shots = [row['shotId'] for row in frames]
    lengths = calibrate_segment_lengths(deltas, confidence, shots, minimum_score=max(.6, threshold))
    times = np.asarray([row['ptsMs'] for row in frames])
    completed, resolved = _complete_projected_segments(deltas, confidence, lengths[shots[0]], times, threshold)
    directions, usable = weak_perspective_directions(completed, resolved.astype(float), shots, lengths,
                                                      minimum_score=threshold)
    directions = limit_inferred_elevation(directions, usable, shots, times,
                                          radians_per_second=6.)
    for sample, direction, visible in zip(samples, directions, usable):
        if visible.any():
            local = apply_limb_directions(sample['joint_rotations'], rig['joint_offsets'], rig['joint_parents'],
                                          indices, direction, visible)
            positions, world = forward_kinematics(rig, local, root_translation=sample['root_translation'])
            sample.update(local_rotations=local, joint_positions=positions, joint_rotations=world)
            sample['evidence'].update(depthState='inferred-forward-weak-perspective',
                                      projectedJoints=[chains[side][part+1] for side, part in zip(*np.nonzero(visible))])
    if len(samples) > 2:
        _stabilize_limb_axes(samples, rig, indices, times)


def compile_observed_motion(frames,rig,joint_map,*,actor_track_id=None,observation_indices=None,
                            score_threshold=.45,sample_mode='hold',aim_children=None,forward_limb_chains=None,
                            aim_spans=None, use_world_depth=True, selected_out=None):
    """Bind selected real reference observations into standard runtime frames.

    frames are analyzer rows with PTS/duration/observations. Selection is either
    an explicit stable actor ID or per-frame indices; multi-person ambiguity is
    never silently resolved by choosing the highest score. Shot cuts stop the
    clip: joining independently filmed poses requires a separate transition.
    Brief gaps between observed directions are estimated at the source times.
    Source-continuous playback keeps those keys and marks disconnected spans.
    """
    if not frames:raise ValueError('Observed motion needs decoded frames')
    if len({row['shotId'] for row in frames})!=1:raise ValueError('Compile each shot separately before authoring a bridge')
    if observation_indices is not None and len(observation_indices)!=len(frames):
        raise ValueError('Explicit observation selection needs one index per frame')
    if sample_mode not in ('hold', 'source-continuous'):
        raise ValueError('Observed motion sampleMode must be hold or source-continuous')
    continuous = sample_mode == 'source-continuous'
    torso_support = {}
    if continuous and score_threshold == .45:
        from .torso_pair_2d import collect_torso_flow_support, collect_torso_pair_support
        torso_support = collect_torso_flow_support(frames)
        if any(row.get('poseDepth', {}).get('torsoPair2DProposal') for row in frames):
            cross_model_support, _ = collect_torso_pair_support(frames)
            torso_support.update(cross_model_support)
    wrist_chains = observed_wrist_bindings(rig, joint_map)
    previous=None;output=[];evidence=[];samples=[]
    breaks = {}
    previous_track = None
    selected = []
    start=float(frames[0]['ptsMs'])
    for index,frame in enumerate(frames):
        candidates=frame['observations']
        if actor_track_id is not None:
            candidates=[row for row in candidates if row.get('actorTrackId')==actor_track_id]
            if len(candidates)!=1:raise ValueError('Selected actor is missing or ambiguous in reference frame')
            observation=candidates[0]
        elif observation_indices is not None:
            observation=candidates[observation_indices[index]]
        elif len(candidates)==1:observation=candidates[0]
        else:raise ValueError('Multiple/no people require explicit selection, not silent actor substitution')
        identity_ambiguous = bool(observation.get('identityAmbiguous'))
        if identity_ambiguous and observation_indices is None:
            raise ValueError('Resolve reference identity ambiguity with explicit per-frame observation indices')
        if observation.get('inferenceKind')=='full-frame-inferred' and observation_indices is None and actor_track_id is None:
            raise ValueError('An undetected full-frame pose requires explicit reference actor selection')
        track = observation.get('actorTrackId')
        explicit_break = frame.get('interpolationBreakBefore', False)
        if continuous and type(explicit_break) is not bool:
            raise ValueError('interpolationBreakBefore must be a boolean')
        actor_changed = index > 0 and track != previous_track
        if continuous and (explicit_break or actor_changed):
            previous = None
        solved=retarget_observation_to_rig(observation,rig,joint_map,score_threshold=score_threshold,
                                           previous_local_rotations=previous,aim_children=aim_children,aim_spans=aim_spans,
                                           torso_pair_support=torso_support.get(index))
        previous=solved['local_rotations']
        previous_track = track
        samples.append(solved)
        selected.append(observation)
        evidence.append(dict(sourceFrameId=frame['sourceFrameId'],sourcePtsMs=frame['ptsMs'],
                             detectionState=frame['detectionState'],inferenceKind=observation['inferenceKind'],
                             identityAmbiguous=identity_ambiguous))
        if wrist_chains:
            anchors = observed_wrist_anchors(frame, observation, wrist_chains, score_threshold)
            if anchors:
                evidence[-1]['observedWristAnchors'] = anchors
        if continuous and index:
            before = frames[index-1]
            disconnected = frame['ptsMs'] - before['ptsMs'] > before['durationMs'] + 1e-6
            uncertain = any(row['detectionState'] != 'detected' or row['identityAmbiguous']
                            for row in evidence[-2:]) or any(not sample['evidence']['fittedParentRotations']
                                                           for sample in samples[-2:])
            if explicit_break or actor_changed or disconnected or uncertain:
                breaks[index] = ('explicit-source-break' if explicit_break else 'actor-track-change' if actor_changed
                                 else 'source-time-gap' if disconnected else 'uncertain-tracking')
    times = [float(frame['ptsMs']) for frame in frames]
    starts = [0, *breaks]
    ends = [*breaks, len(samples)]
    for first, end in zip(starts, ends):
        _bridge_unobserved_rotations(samples[first:end], rig, times[first:end])
        if continuous and not forward_limb_chains:
            _bridge_lower_limb_reacquisition(
                samples[first:end], selected[first:end], rig, joint_map, times[first:end],
                score_threshold, aim_children, aim_spans)
    if forward_limb_chains:
        # A detector confidence dip inside a continuously decoded, identified
        # shot can interrupt planar fallback without changing the camera or
        # source actor. The forward directions may use the nearby observations.
        hard_breaks = [index for index, reason in breaks.items()
                       if reason != 'uncertain-tracking' or any(
                           item['detectionState'] != 'detected' or item['identityAmbiguous']
                           for item in evidence[index - 1:index + 1])]
        for first, end in zip([0, *hard_breaks], [*hard_breaks, len(samples)]):
            _fit_forward_limb_chains(frames[first:end], selected[first:end], samples[first:end],
                                     rig, joint_map, forward_limb_chains, score_threshold)
    depth_report = None
    if selected_out is not None:
        selected_out.extend(selected)
    if use_world_depth and any(actor.get('worldDepthEvidence') for actor in selected):
        from .limb_depth import refine_arm_depth
        depth_report = refine_arm_depth(frames, selected, samples, rig, joint_map, score_threshold)
    for index, (frame, solved, sample_evidence) in enumerate(zip(frames, samples, evidence)):
        matrices=np.broadcast_to(np.eye(4),(len(rig['joint_names']),4,4)).copy()
        matrices[:,:3,:3]=solved['joint_rotations'];matrices[:,:3,3]=solved['joint_positions']
        time=float(frame['ptsMs'])-start
        output.append(dict(timeMs=time,clockMs=float(frame['ptsMs']),sourcePtsMs=float(frame['ptsMs']),
                           sourceFrameId=frame['sourceFrameId'],
                           localRotations=solved['local_rotations'].tolist(),jointMatrices=matrices.transpose(0,2,1).reshape(-1,16).tolist(),
                           expression={},support=dict(left='unresolved',right='unresolved')))
        sample_evidence.update(solved['evidence'])
        if index in breaks:
            output[-1]['interpolationBreakBefore'] = True
            sample_evidence['interpolationBreakBefore'] = breaks[index]
    duration=float(frames[-1]['ptsMs'])-start+float(frames[-1]['durationMs'])
    last=dict(output[-1]);last['timeMs']=duration;last['clockMs']=start+duration;output.append(last)
    if continuous:
        last['interpolationBreakBefore'] = True
    return dict(durationMs=duration,loop=False,frames=output,source='observed-reference',sampleMode=sample_mode,
                sourceStartPtsMs=start,observationEvidence=evidence,scoreThreshold=score_threshold,
                **({'worldArmDepth': depth_report} if depth_report is not None else {}),
                sourceDefaultBehaviorSubstitution=False,fullActionPassed=False,contactPassed=False)


def _select_segment_actor(segment, frames):
    actor = segment.get('actorTrackId')
    indices = segment.get('observationIndices')
    if actor is None and indices is None:
        raise ValueError('Select the reference actor in every observed segment')
    if actor is not None and (not isinstance(actor, str) or not actor):
        raise ValueError('actorTrackId must be nonempty text')
    if indices is not None:
        if not isinstance(indices, list) or len(indices) != len(frames):
            raise ValueError('Select one observation index for each segment frame')
        for index, frame in zip(indices, frames):
            if type(index) is not int or not 0 <= index < len(frame['observations']):
                raise ValueError('Invalid segment observation index')
            if actor is not None and frame['observations'][index].get('actorTrackId') != actor:
                raise ValueError('Selected segment observation belongs to a different actor')
        return None, indices
    return actor, None


def _compile_source_segments(frames, segments, rig, mapping, **options):
    if not isinstance(segments, list) or not segments:
        raise ValueError('sourceSegments needs an ordered list covering the selected reference')
    cursor = 0
    start_pts = frames[0]['ptsMs']
    output, evidence, depth_reports = [], [], []
    held = []
    clip = None
    for segment in segments:
        first, last = segment['firstFrame'], segment['lastFrame']
        if type(first) is not int or type(last) is not int or last < first:
            raise ValueError('Segment bounds must be inclusive source frame indices')
        rows = frames[cursor:cursor + last - first + 1]
        if (len(rows) != last - first + 1
                or any(row.get('index', cursor + i) != first + i for i, row in enumerate(rows))):
            raise ValueError('sourceSegments must cover the source in order without gaps or overlaps')
        mode = segment.get('mode', 'observed')
        if mode == 'hold-last':
            if any(row['observations'] for row in rows) or 'actorTrackId' in segment or 'observationIndices' in segment:
                raise ValueError('A held source span must be empty of subject observations and actor selections')
            # Use the preceding observed pose inside the action, or the first
            # observed pose for an empty lead-in. Resolve both on the full clock.
            source = None if clip is None else output[-1].get('sourceFrameId')
            if source is not None:
                source = evidence[-1].get('heldFromSourceFrameId', source)
            if options.get('selected_out') is not None:
                options['selected_out'].extend([None] * len(rows))
            for row in rows:
                held.append(len(output))
                output.append({'clockMs': row['ptsMs'], 'sourcePtsMs': row['ptsMs'],
                               'timeMs': row['ptsMs'] - start_pts, 'sourceFrameId': row['sourceFrameId'],
                               'interpolationBreakBefore': True})
                evidence.append(dict(sourceFrameId=row['sourceFrameId'], sourcePtsMs=row['ptsMs'],
                    detectionState=row['detectionState'], inferenceKind='held-first-pose' if source is None else 'held-last-pose',
                    jointObservations=[], heldFromSourceFrameId=source, interpolationBreakBefore='no-subject'))
        elif mode == 'observed':
            actor, indices = _select_segment_actor(segment, rows)
            clip = compile_observed_motion(rows, rig, mapping, actor_track_id=actor, observation_indices=indices, **options)
            if 'worldArmDepth' in clip:
                depth_reports.append(clip['worldArmDepth'])
            observed = clip['frames'][:-1]
            for pose in observed:
                pose['timeMs'] = pose['sourcePtsMs'] - start_pts
            if cursor:
                observed[0]['interpolationBreakBefore'] = True
                boundary = ('source-shot-boundary' if rows[0]['shotId'] != frames[cursor-1]['shotId']
                            else 'reviewed-source-cut')
                clip['observationEvidence'][0]['interpolationBreakBefore'] = boundary
            output.extend(observed)
            evidence.extend(clip['observationEvidence'])
        else:
            raise ValueError('Unknown source segment mode')
        cursor += len(rows)
    if cursor != len(frames):
        raise ValueError('sourceSegments must cover the final source exposure')
    if clip is None:
        raise ValueError('A motion needs an observed actor pose to use for held exposures')
    if held:
        observed = {row['sourceFrameId']: (pose, row) for pose, row in zip(output, evidence, strict=True)
                    if 'heldFromSourceFrameId' not in row}
        first_pose = next(iter(observed))
        for index in held:
            row = evidence[index]
            source = row['heldFromSourceFrameId'] or first_pose
            pose, source_evidence = observed[source]
            output[index] = {**pose, **output[index]}
            row.update(heldFromSourceFrameId=source, maximumBoneLengthError=source_evidence['maximumBoneLengthError'])
    end_pts = frames[-1]['ptsMs'] + frames[-1]['durationMs']
    duration = end_pts - start_pts
    output.append({**output[-1], 'timeMs': duration, 'clockMs': end_pts, 'interpolationBreakBefore': True})
    if depth_reports:
        totals = {key: sum(row[key] for row in depth_reports)
                  for key in ('observedArmSegments', 'appliedArmSegments', 'poseFrames', 'suspectedSideSwapFrames')}
        clip['worldArmDepth'] = dict(estimatedWorldArmDepth=totals['appliedArmSegments'] > 0, **totals)
    return {**clip, 'frames': output, 'observationEvidence': evidence, 'sourceStartPtsMs': start_pts,
            'durationMs': duration, 'sourceSegments': segments}


def _apply_reference_translation(clip, translations):
    if not isinstance(translations, list) or not translations:
        raise ValueError('rootTranslations needs measured XY offsets associated with source frame IDs')
    evidence_by_frame = {row['sourceFrameId']: row for row in clip['observationEvidence']}
    offsets = {}
    for row in translations:
        frame_id, xy = row['sourceFrameId'], row['xy']
        if (frame_id not in evidence_by_frame or frame_id in offsets or not isinstance(xy, list) or len(xy) != 2
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in xy)):
            raise ValueError('Root translations require a unique observed frame ID and two finite scene coordinates')
        if 'heldFromSourceFrameId' in evidence_by_frame[frame_id]:
            raise ValueError('A held source exposure inherits its last observed root position')
        offsets[frame_id] = xy
        evidence_by_frame[frame_id].update(rootMotionState='registered-planar-offset', rootTranslationXY=xy)
    # The matrices are in world space. A planar root displacement translates
    # every joint equally, including the duplicated terminal exposure.
    for frame in clip['frames']:
        evidence = evidence_by_frame[frame['sourceFrameId']]
        xy = offsets.get(evidence.get('heldFromSourceFrameId', frame['sourceFrameId']))
        if xy is not None:
            matrices = np.array(frame['jointMatrices'], dtype=float)
            matrices[:, 12:14] += xy
            frame['jointMatrices'] = matrices.tolist()


def compile_project_motion_overrides(project_root,project_document,overrides,rig,*,
                                     character_id,outfit_id,allowed_action_ids=None,model=None,descriptor=None):
    """Consume imported role=motion numeric observations for explicit actions.

    ``overrides`` is descriptor.motionOverrides. Each row requires actionId,
    observationReferenceId, jointMap and exactly one of actorTrackId or
    observationIndices. scoreThreshold defaults to .45. The referenced JSON
    must be a petgen-motion-reference-v1 analyzer payload with ``frames``.
    aimSpans optionally maps a joint to two mapped descendant endpoints for
    projected roll. Low-confidence spans fall back to the normal branch fit.
    This function does not decode new media, create actors, or substitute an
    authored template. It returns only explicitly requested actions, suitable
    for ``motions['actions'].update(payload['actions'])`` after root review.
    """
    root=Path(project_root).resolve(strict=True)
    if not isinstance(overrides,list):raise ValueError('descriptor.motionOverrides must be a list')
    references={row['id']:row for row in project_document['references']}
    actions,reports,sources={},{},{}
    allowed = allowed_action_ids if callable(allowed_action_ids) else (
        frozenset(allowed_action_ids).__contains__ if allowed_action_ids is not None else None)
    rig_identity={name:np.asarray(rig[name]).tolist() for name in ('joint_names','joint_parents','joint_rest','joint_offsets')}
    rig_hash=hashlib.sha256(json.dumps(rig_identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    for request in overrides:
        action=request['actionId'];reference_id=request['observationReferenceId']
        if not isinstance(action,str) or not action or action.startswith('duo.'):
            raise ValueError('Single-actor motion override requires an explicit non-duet actionId')
        if action in actions:raise ValueError('Duplicate motion override actionId: '+action)
        if allowed is not None and not allowed(action):raise ValueError('Override action is not in the target action set: '+action)
        reference=references.get(reference_id)
        if reference is None or reference['role']!='motion':
            raise ValueError('Observation reference must be an imported role=motion input: '+str(reference_id))
        if reference.get('characterId')!=character_id or reference.get('outfitId')!=outfit_id:
            raise ValueError('Observation reference belongs to another target character/outfit: '+reference_id)
        if reference.get('review')=='failed' or reference.get('mayBeReference') is False:
            raise ValueError('Rejected observation reference cannot drive an override: '+reference_id)
        filename=(root/reference['path']).resolve(strict=True)
        if not filename.is_relative_to(root) or sha256_file(filename)!=reference['sha256']:
            raise ValueError('Observation reference path/hash changed: '+reference_id)
        document=json.loads(filename.read_text(encoding='utf8'))
        if document.get('schema')!='petgen-motion-reference-v1' or not isinstance(document.get('frames'),list) or not document['frames']:
            raise ValueError('Imported observation must be a numeric petgen-motion-reference-v1 payload')
        frames=document['frames'];previous_pts=None
        for frame in frames:
            pts,duration=frame['ptsMs'],frame['durationMs']
            if (type(pts) not in (int,float) or not math.isfinite(pts)
                    or type(duration) not in (int,float) or not math.isfinite(duration) or duration<=0
                    or previous_pts is not None and pts<=previous_pts
                    or not isinstance(frame.get('sourceFrameId'),str) or not frame['sourceFrameId']
                    or not isinstance(frame.get('observations'),list)):
                raise ValueError('Observation frames require finite increasing PTS, positive delay and source IDs')
            previous_pts=pts
            for observation in frame['observations']:
                if observation.get('inferenceKind') not in ('detected-person','full-frame-inferred'):
                    raise ValueError('Observation must declare detected-person or full-frame-inferred')
                joints=observation.get('joints')
                if not isinstance(joints,list) or not joints or len({row['name'] for row in joints})!=len(joints):
                    raise ValueError('Observation needs unique named numeric joints')
                if any(not isinstance(row['name'],str) or not row['name'] or any(type(row.get(key)) not in (int,float) or not math.isfinite(row[key]) for key in ('x','y','score')) for row in joints):
                    raise ValueError('Observation coordinates/scores must be finite numeric values')
        actor=request.get('actorTrackId');indices=request.get('observationIndices')
        segmented = 'sourceSegments' in request
        if segmented and (actor is not None or indices is not None):
            raise ValueError('A segmented performance selects its actor inside each source segment')
        if not segmented and (actor is None)==(indices is None):
            raise ValueError('Choose exactly one actorTrackId or observationIndices; no implicit actor substitution')
        if actor is not None and (not isinstance(actor,str) or not actor):raise ValueError('actorTrackId must be nonempty text')
        if indices is not None and (not isinstance(indices,list) or len(indices)!=len(frames)
                or any(type(index) is not int or index<0 or index>=len(frame['observations']) for index,frame in zip(indices,frames))):
            raise ValueError('observationIndices must explicitly select one valid nonnegative index per frame')
        segments = request.get('sourceSegments')
        if not segmented and indices is not None and len({row['shotId'] for row in frames}) > 1:
            segments = []
            for _, group in groupby(enumerate(frames), key=lambda item: item[1]['shotId']):
                rows = list(group)
                lo, hi = rows[0][0], rows[-1][0]
                segments.append(dict(firstFrame=frames[lo].get('index', lo), lastFrame=frames[hi].get('index', hi),
                                     observationIndices=indices[lo:hi + 1]))
        if not segmented and actor is not None and any(not row['observations'] for row in frames):
            if len({row['shotId'] for row in frames}) != 1:
                raise ValueError('Select the performer independently in sourceSegments for a multi-shot reference')
            segments = []
            for present, group in groupby(enumerate(frames), key=lambda item: bool(item[1]['observations'])):
                rows = list(group)
                first, last = (row.get('index', i) for i, row in (rows[0], rows[-1]))
                selection = dict(actorTrackId=actor) if present else dict(mode='hold-last')
                segments.append(dict(firstFrame=first, lastFrame=last, **selection))
        mapping=request['jointMap']
        if not isinstance(mapping,dict) or not mapping or any(not isinstance(value,(str,list)) or isinstance(value,str) and not value or isinstance(value,list) and (not value or any(not isinstance(name,str) or not name for name in value)) for value in mapping.values()):
            raise ValueError('jointMap requires explicit target-to-source names or midpoint name lists')
        options = dict(score_threshold=request.get('scoreThreshold', .45), sample_mode=request.get('sampleMode', 'hold'))
        names = list(rig['joint_names'])
        parents = rig['joint_parents']
        if 'aimChildren' in request:
            aims = request['aimChildren']
            branches = {(names[parent], names[i]) for i, parent in enumerate(parents) if parent >= 0}
            if (not isinstance(aims, dict) or any(not isinstance(child, str) or (parent, child) not in branches
                                                 or parent not in mapping or child not in mapping
                                                 for parent, child in aims.items())):
                raise ValueError('aimChildren must select a mapped direct child for each named joint')
            options['aim_children'] = aims
        if 'aimSpans' in request:
            spans = request['aimSpans']
            if (not isinstance(spans, dict) or any(parent not in names or
                    not isinstance(span, list) or len(span) != 2 or span[0] == span[1] or
                    any(not isinstance(joint, str) or joint not in names or joint not in mapping for joint in span)
                    for parent, span in spans.items())):
                raise ValueError('aimSpans must select two distinct mapped descendant joints for each named joint')
            for parent, span in spans.items():
                owner = names.index(parent)
                for joint in span:
                    ancestor = parents[names.index(joint)]
                    while (ancestor >= 0 and ancestor != owner and
                           names[ancestor] not in mapping and names[ancestor] not in spans):
                        ancestor = parents[ancestor]
                    if ancestor != owner:
                        raise ValueError('aimSpans endpoints must inherit from their named joint through unmapped joints')
            options['aim_spans'] = spans
        if 'forwardLimbChains' in request:
            chains = request['forwardLimbChains']
            if (not isinstance(chains, list) or not chains or
                    any(not isinstance(chain, list) or len(chain) < 2 or len(chain) != len(chains[0])
                        or any(not isinstance(name, str) or name not in names or not isinstance(mapping.get(name), str)
                               for name in chain)
                        or any(parents[names.index(child)] != names.index(parent) for parent, child in zip(chain, chain[1:]))
                        for chain in chains) or len({name for chain in chains for name in chain}) != sum(map(len, chains))):
                raise ValueError('forwardLimbChains needs disjoint, equally long rig chains mapped to observed landmarks')
            options['forward_limb_chains'] = chains
        from .hand_targets import apply_pose_corrections
        wrist_report = None
        authored_pose = any(field in request for field in ('faceRelativeHands', 'sourcePoseCorrections'))
        defaults = document.get('retargetDefaults', {})
        if not isinstance(defaults, dict):
            raise ValueError('Observation retargetDefaults must be an object')
        default_clearance = False if authored_pose else defaults.get('wristClearance', False)
        binding = request.get('wristClearance', default_clearance)
        if binding == 'from-character':
            from .wrist_binding import derive_wrist_binding
            binding, wrist_report = derive_wrist_binding(model, rig, mapping, descriptor)
        elif binding is not False and not isinstance(binding, dict):
            raise ValueError('wristClearance requires a binding, "from-character", or false')
        wrist_spec = None
        if isinstance(binding, dict):
            from .wrist_clearance import compile_source_pose_corrections
            if model is None:
                raise ValueError('wristClearance needs a target model and a binding')
            wrist_segments = (segments if segments is not None else
                        [dict(firstFrame=frames[0].get('index', 0),
                              lastFrame=frames[-1].get('index', len(frames)-1), **(
                            {'actorTrackId': actor} if actor is not None else {'observationIndices': indices}))])
            wrist_spec = dict(binding, sourceSegments=wrist_segments)

        def solve(use_world_depth, selected_out=None):
            settings = dict(options, use_world_depth=use_world_depth, selected_out=selected_out)
            solved = (_compile_source_segments(frames, segments, rig, mapping, **settings)
                      if segmented or segments is not None else compile_observed_motion(frames, rig, mapping, actor_track_id=actor,
                                                                observation_indices=indices, **settings))
            if 'rootTranslations' in request:
                _apply_reference_translation(solved, request['rootTranslations'])
            if 'faceRelativeHands' in request:
                from .hand_targets import apply_hand_targets
                apply_hand_targets(solved, rig, request['faceRelativeHands'])
            wrist_counts = {}
            if wrist_spec is not None:
                corrections, audit = compile_source_pose_corrections(
                    model, solved, frames, wrist_spec,
                    raster_depth=wrist_report is not None and wrist_report['status'] == 'derived')
                apply_pose_corrections(solved, rig, corrections)
                wrist_counts = dict(testedArms=audit['testedArms'], changedSourceFrames=len(corrections))
            if 'sourcePoseCorrections' in request:
                apply_pose_corrections(solved, rig, request['sourcePoseCorrections'])
            return solved, wrist_counts

        actors_used = []
        clip, wrist_counts = solve(not authored_pose, actors_used)
        if clip.get('worldArmDepth', {}).get('estimatedWorldArmDepth'):
            from .motion_continuity import guard_motion_continuity
            attempted = clip['worldArmDepth']
            baseline, baseline_counts = solve(False)
            clip, continuity = guard_motion_continuity(baseline, clip, frames, actors_used, rig, model,
                                                       mapping, descriptor)
            if not continuity.get('changedSourceFrames'):
                wrist_counts = baseline_counts
            accepted = [len(row.get('worldEstimatedDepthJoints', ())) for row in clip['observationEvidence']]
            clip['worldArmDepth'] = dict(
                observedArmSegments=attempted['observedArmSegments'],
                suspectedSideSwapFrames=attempted['suspectedSideSwapFrames'],
                attempted=dict(poseFrames=attempted['poseFrames'], appliedArmSegments=attempted['appliedArmSegments']),
                poseFrames=sum(count > 0 for count in accepted), appliedArmSegments=sum(accepted),
                estimatedWorldArmDepth=any(accepted), continuity=continuity)
        planar_root = request.get('planarRoot', False if authored_pose else defaults.get('planarRoot', False))
        if planar_root is not False and planar_root != PLANAR_ROOT_MODE:
            raise ValueError(f'planarRoot must be false or {PLANAR_ROOT_MODE}')
        if 'rootTranslations' not in request and planar_root == PLANAR_ROOT_MODE:
            apply_planar_root(clip, frames, actors_used, rig, mapping)
        if wrist_report is not None:
            wrist_report.update(wrist_counts)
        adjusted_frames = {frame['sourceFrameId']: np.asarray(frame['localPositionDeltas'], dtype=float)
                           for frame in clip['frames'] if 'localPositionDeltas' in frame}
        if 'sourcePoseStretchChildren' in request:
            stretch = request['sourcePoseStretchChildren']
            if (not isinstance(stretch, dict) or not stretch
                    or any(parent not in names or not isinstance(child, str) or child not in names
                           or parents[names.index(child)] != names.index(parent) for parent, child in stretch.items())):
                raise ValueError('sourcePoseStretchChildren must map each skinned joint to its direct rig child')
            pairs = [[names.index(parent), names.index(child)] for parent, child in stretch.items()]
            if not adjusted_frames:
                raise ValueError('sourcePoseStretchChildren needs source pose position deltas')
            for _, child in pairs:
                axis = rig['joint_offsets'][child]
                if any((axis + row[child]) @ axis <= 0 for row in adjusted_frames.values()):
                    raise ValueError('A source pose stretch must keep positive axial length: '+names[child])
            clip['skinStretchChildren'] = pairs
        from .source_pose_diagnostics import review_retargeted_pose, review_source_pose
        from .torso_direction import summarize_torso_direction
        clip['torsoDirectionCoverage'] = summarize_torso_direction(
            clip, frames, rig, mapping, aim_children=options.get('aim_children'),
            aim_spans=options.get('aim_spans'))
        source_pose_review = review_source_pose(
            frames, actors_used, score_threshold=options['score_threshold'],
            break_before=[i for i, row in enumerate(clip['observationEvidence']) if
                          row.get('interpolationBreakBefore') in ('explicit-source-break', 'reviewed-source-cut')])
        retarget_pose_review = review_retargeted_pose(
            frames, actors_used, clip, rig, clip['torsoDirectionCoverage'], source_pose_review)
        clip.update(observationReferenceId=reference_id,observationSha256=reference['sha256'],
                    targetCharacterId=character_id,targetOutfitId=outfit_id,targetRigSha256=rig_hash)
        actions[action]=clip
        counts={};uncertain=[];derived=[]
        for evidence in clip['observationEvidence']:
            for joint in evidence['jointObservations']:
                counts[joint['state']]=counts.get(joint['state'],0)+1
                if joint['state'].startswith('derived'):
                    derived.append(dict(sourceFrameId=evidence['sourceFrameId'],**joint))
                if joint['state'] not in ('observed-2d','derived-midpoint'):
                    uncertain.append(dict(sourceFrameId=evidence['sourceFrameId'],**joint))
        selection = dict(actorTrackId=actor, observationIndices=indices) if not segmented else {}
        if segments is not None:
            selection['sourceSegments'] = segments
        root_transferred = 'rootTranslations' in request or bool(clip.get('planarRoot', {}).get('movedFrames'))
        reports[action]=dict(actionId=action,observationReferenceId=reference_id,observationSha256=reference['sha256'],
            torsoDirectionCoverage=clip['torsoDirectionCoverage'], sourcePoseReview=source_pose_review,
            retargetPoseReview=retarget_pose_review,
            targetCharacterId=character_id,targetOutfitId=outfit_id,targetRigSha256=rig_hash,
            actorSelection=selection,
            sourceFrameCount=len(frames),compiledFrameCount=len(clip['frames']),durationMs=clip['durationMs'],
            sampleMode=clip['sampleMode'],
            interpolationBreakCount=sum('interpolationBreakBefore' in row for row in clip['observationEvidence']),
            jointObservationStateCounts=counts,uncertainJoints=uncertain,derivedJoints=derived,
            maximumBoneLengthError=max(row['maximumBoneLengthError'] for row in clip['observationEvidence']),
            depthState=('inferred-forward-weak-perspective' if any(row.get('projectedJoints') for row in clip['observationEvidence'])
                        else 'unobservable'),palmFacingState='unobservable',rootMotionTransferred=root_transferred,
            registeredRootFrameCount=len(request.get('rootTranslations', [])),
            correctedPoseFrameCount=sum('correctedJointNames' in row for row in clip['observationEvidence']),
            unobservableChannels=['depth','palm-facing','ground-contact'] + (
                [] if root_transferred else ['camera-separated-root-motion']),
            referenceInputHashPassed=True,observedMotionCompiled=True,defaultBehaviorSubstitution=False,
            supportPassed=False,collisionPassed=False,fullActionPassed=False)
        if wrist_report is not None:
            reports[action]['wristAutoBinding'] = wrist_report
        if 'planarRoot' in clip:
            reports[action]['planarRoot'] = clip['planarRoot']
        if 'worldArmDepth' in clip:
            reports[action]['worldArmDepth'] = clip['worldArmDepth']
            if clip['worldArmDepth']['estimatedWorldArmDepth']:
                reports[action]['depthState'] = 'estimated-world-arm-elevation'
        wrist_reach = audit_observed_wrist_reach(clip, rig, mapping, model)
        if wrist_reach is not None:
            reports[action]['wristReachPreflight'] = wrist_reach
        if adjusted_frames:
            offsets = rig['joint_offsets']
            rest_lengths = np.linalg.norm(offsets, axis=1)
            adjustments = {}
            stage = 'fixed-length-fit-before-source-pose-corrections'
            reports[action]['maximumBoneLengthErrorStage'] = stage
            for evidence in clip['observationEvidence']:
                evidence['maximumBoneLengthErrorStage'] = stage
                deltas = adjusted_frames.get(evidence['sourceFrameId'])
                if deltas is None:
                    continue
                joints = np.flatnonzero(np.any(deltas != 0, axis=1))
                length_changes = np.linalg.norm(offsets[joints] + deltas[joints], axis=1) - rest_lengths[joints]
                evidence['authoredBoneLengthChanges'] = {names[joint]: float(change)
                                                        for joint, change in zip(joints, length_changes)}
                for joint, change in zip(joints, length_changes):
                    record = adjustments.setdefault(names[joint], dict(sourceFrameCount=0, maximumExtension=0.,
                                                                         maximumContraction=0.))
                    record['sourceFrameCount'] += 1
                    record['maximumExtension'] = max(record['maximumExtension'], float(change))
                    record['maximumContraction'] = max(record['maximumContraction'], float(-change))
            reports[action]['authoredBoneLengthAdjustments'] = adjustments
        sources[reference_id]={key:reference[key] for key in ('id','role','path','sha256','characterId','outfitId')}
        sources[reference_id]['sourceAncestors']=list(reference.get('references',[]))
    return dict(schema='petgen-motion-overrides-v1',actions=actions,motionOverrideReport=list(reports.values()),
                observationSources=list(sources.values()),targetRigSha256=rig_hash,
                explicitOverrideOnly=True,defaultBehaviorSubstitution=False,fullActionPassed=False)
