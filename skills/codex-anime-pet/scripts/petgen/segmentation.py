"""Local SAM 2.1 Tiny masks; semantic part names come from session prompts."""
from colorsys import hsv_to_rgb
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
from PIL import Image

from .project import DATA_ROOT, load_project, primary_character, sha256, write_json
from .project_lock import project_write_lock
from .semantics import parse_descriptor
from .windows_paths import exists, makedirs, native, open_path, replace, resolve


class Sam2Segmenter:
    """One local model, automatic candidates and explicit point/box prompts.

    Dependencies and weights live outside the skill. No network is used here.
    """

    def __init__(self, external_root=None, device="cuda"):
        root = Path(external_root or DATA_ROOT)
        source = root / "vendor" / "sam2"
        checkpoint = root / "models" / "sam2.1_hiera_tiny.pt"
        if not (source / "sam2" / "build_sam.py").is_file() or not checkpoint.is_file():
            raise FileNotFoundError("Install external SAM2 source and Tiny checkpoint; see references/segmentation.md")
        for directory in (root / "deps", source):
            sys.path.insert(0, str(directory))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("Requested CUDA device is unavailable")
        self.torch = torch
        self.device = device
        self.checkpoint_sha256 = sha256(checkpoint)
        self.model = build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", str(checkpoint), device=device)
        self.predictor = SAM2ImagePredictor(self.model, max_hole_area=0, max_sprinkle_area=0)
        self.automatic = SAM2AutomaticMaskGenerator(
            self.model, points_per_side=16, points_per_batch=16,
            crop_n_layers=0, min_mask_region_area=0, output_mode="binary_mask")

    def segment(self, image_path, parts=(), automatic=True, *, refine=False):
        """Return candidate records and named parts without changing source RGBA.

        parts: [{name, points:[[x,y],...], labels:[1|0,...], box:[x0,y0,x1,y1]}].
        Coordinates are original-image pixels. Each part needs points or a box.
        Records contain boolean mask and RGBA cutout retaining original alpha.
        """
        with Image.open(native(image_path)) as image:
            rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
        result = self._segment_rgba(rgba, parts, automatic=automatic, cutouts=True, refine=refine)
        return dict(source_sha256=sha256(image_path), **result)

    def _segment_rgba(self, rgba, parts, *, automatic, cutouts, refine):
        height, width = rgba.shape[:2]
        prompts = []
        names = set()
        for part in parts:
            name = part["name"]
            points = np.asarray(part.get("points", []), dtype=np.float32).reshape(-1, 2)
            labels = np.asarray(part.get("labels", []), dtype=np.int32)
            box = np.asarray(part["box"], dtype=np.float32) if "box" in part else None
            if not name or name in names or len(points) != len(labels) or not np.isin(labels, [0, 1]).all():
                raise ValueError("Parts need unique names and one foreground/background label per point")
            if not len(points) and box is None:
                raise ValueError("Each semantic part needs point or box prompts")
            if not np.isfinite(points).all() or (len(points) and ((points < 0).any() or (points[:, 0] >= width).any() or (points[:, 1] >= height).any())):
                raise ValueError("Point coordinates must lie inside the source image")
            if box is not None and (box.shape != (4,) or not np.isfinite(box).all() or not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)):
                raise ValueError("Box must be source-image XYXY")
            names.add(name)
            prompts.append((name, points, labels, box))
        torch = self.torch
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        results = []
        foreground = rgba[:, :, 3] > 0
        with torch.inference_mode():
            if automatic:
                for index, record in enumerate(self.automatic.generate(rgba[:, :, :3])):
                    results.append(dict(name=f"candidate-{index:03d}", semantic=False,
                                        mask=record["segmentation"], score=float(record["predicted_iou"]),
                                        stability=float(record["stability_score"])))
            if prompts:
                self.predictor.set_image(rgba[:, :, :3])
                for name, points, labels, box in prompts:
                    inputs = dict(point_coords=points if len(points) else None,
                                  point_labels=labels if len(points) else None, box=box)
                    masks, scores, logits = self.predictor.predict(**inputs, multimask_output=True)
                    chosen = int(np.argmax(scores))
                    refinement = {}
                    if refine:
                        if len(points):
                            x, y = np.clip(np.rint(points).astype(np.intp), (0, 0), (width - 1, height - 1)).T
                            occupied = masks[:, y, x].astype(bool) & foreground[y, x]
                            point_errors = np.count_nonzero(occupied != (labels == 1), axis=1)
                            chosen = int(np.lexsort((-scores, point_errors))[0])
                        refinement = dict(seedCandidate=chosen, seedModelScore=float(scores[chosen]))
                        masks, scores, _ = self.predictor.predict(
                            **inputs, mask_input=logits[chosen:chosen+1], multimask_output=False)
                        chosen = 0
                    results.append(dict(name=name, semantic=True, mask=masks[chosen], score=float(scores[chosen]),
                                        **refinement))
        if self.device == "cuda":
            torch.cuda.synchronize()
        for record in results:
            record["mask"] = np.asarray(record["mask"], dtype=bool) & foreground
            if cutouts:
                cutout = rgba.copy()
                cutout[:, :, 3] = np.where(record["mask"], rgba[:, :, 3], 0)
                record["rgba"] = cutout
            record["area"] = int(record["mask"].sum())
        return dict(checkpoint_sha256=self.checkpoint_sha256, device=self.device,
                    elapsed_seconds=time.perf_counter() - started,
                    peak_cuda_bytes=int(torch.cuda.max_memory_allocated()) if self.device == "cuda" else 0,
                    width=width, height=height, masks=results)


def _load_owner_corrections(filename, source_sha256, parts, foreground):
    path = resolve(filename, strict=True)
    with open_path(path, "rb") as handle:
        contents = handle.read()
    document = json.loads(contents.decode("utf-8"))
    if (not isinstance(document, dict) or document.get("schema") != "petgen-owner-corrections-v1"
            or document.get("sourceSha256") != source_sha256):
        raise ValueError("Corrections must specify petgen-owner-corrections-v1 and the selected source SHA-256")
    patches = document.get("patches")
    if not isinstance(patches, list) or not patches:
        raise ValueError("Corrections require a nonempty patches list")

    height, width = foreground.shape
    owner_ids = {part["id"]: part["owner"] for part in parts}
    edited = np.full((height, width), -1, dtype=np.int32)
    records = []
    for index, patch in enumerate(patches, start=1):
        if not isinstance(patch, dict) or "partId" not in patch:
            raise ValueError(f"Correction {index} needs partId or null to clear ownership")
        part_id = patch["partId"]
        if part_id is not None and (not isinstance(part_id, str) or part_id not in owner_ids):
            raise ValueError(f"Correction {index} must select a known partId")
        owner = owner_ids[part_id] if part_id is not None else 0
        filename = patch.get("mask")
        if not isinstance(filename, str) or not filename:
            raise ValueError(f"Correction {index} needs a PNG mask path")
        relative = Path(filename)
        mask_path = resolve(path.parent / relative)
        if relative.anchor or not mask_path.is_relative_to(path.parent):
            raise ValueError(f"Correction {index} mask must be relative to the corrections file")

        offset = patch.get("offset", [0, 0])
        if (not isinstance(offset, list) or len(offset) != 2
                or any(type(coordinate) is not int or coordinate < 0 for coordinate in offset)):
            raise ValueError(f"Correction {index} offset must be nonnegative integer [left, top]")
        left, top = offset
        with open_path(mask_path, "rb") as handle:
            mask_contents = handle.read()
        with Image.open(BytesIO(mask_contents)) as image:
            right, bottom = left + image.width, top + image.height
            if right > width or bottom > height:
                raise ValueError(f"Correction {index} mask rectangle must fit the source image")
            if image.format != "PNG" or image.mode not in ("1", "L"):
                raise ValueError(f"Correction {index} mask must be a binary grayscale PNG")
            pixels = np.asarray(image.convert("L"))
        if not np.isin(pixels, (0, 255)).all():
            raise ValueError(f"Correction {index} mask may contain only 0 and 255")
        selected = pixels == 255
        visible = selected & foreground[top:bottom, left:right]
        if not visible.any():
            raise ValueError(f"Correction {index} must select at least one visible source pixel")
        region = edited[top:bottom, left:right]
        if (region[visible] >= 0).any():
            raise ValueError(f"Correction {index} overlaps another correction on visible pixels")
        region[visible] = owner
        visible_count = int(visible.sum())
        records.append(dict(partId=part_id, owner=owner, mask=relative.as_posix(), offset=offset,
                            maskSha256=hashlib.sha256(mask_contents).hexdigest(), visiblePixels=visible_count,
                            ignoredTransparentPixels=int(selected.sum()) - visible_count))
    return edited, dict(sha256=hashlib.sha256(contents).hexdigest(), patches=records)


def _owner_panel(rgba, foreground, owners, unclaimed, overlap, cleared, colors):
    painted = np.zeros_like(rgba)
    palette = painted[:, :, :3]
    palette[unclaimed] = (255, 202, 58)
    palette[overlap] = (255, 0, 142)
    palette[cleared] = (89, 180, 255)
    for owner, rgb in colors.items():
        palette[owners == owner] = rgb
    painted[:, :, 3] = np.where(foreground, 167, 0)
    return Image.alpha_composite(Image.fromarray(rgba), Image.fromarray(painted))


def _compose_owners(rgba, parts, masks, corrections=None):
    foreground = rgba[:, :, 3] > 0
    claims = np.zeros(foreground.shape, dtype=np.uint32)
    owners = np.zeros(foreground.shape, dtype=np.int32)
    for part, record in zip(parts, masks, strict=True):
        mask = record["mask"]
        claims[mask] += 1
        owners[mask] = part["owner"]

    raw_overlap = claims > 1
    raw_unknown = foreground & (claims == 0)
    owners[raw_overlap] = 0
    colors = {}
    for index, part in enumerate(parts):
        # Alternate sides of the hue wheel so nearby owners stay easy to distinguish.
        colors[part["owner"]] = tuple(round(channel * 255) for channel in hsv_to_rgb((.44 + index * .618) % 1, .66, .91))
    cleared = np.zeros_like(foreground)
    raw_panel = _owner_panel(rgba, foreground, owners, raw_unknown, raw_overlap, cleared, colors)
    counts = dict(backgroundPixels=int((~foreground).sum()), foregroundPixels=int(foreground.sum()),
                  assignedPixels=int((owners > 0).sum()), unclaimedPixels=int(raw_unknown.sum()),
                  overlapPixels=int(raw_overlap.sum()))
    overlap, unknown = raw_overlap, raw_unknown
    raw_assigned = {}
    if corrections is not None:
        raw_assigned = {owner: int((owners == owner).sum()) for owner in colors}
        edited = corrections >= 0
        changed = int((edited & (owners != corrections)).sum())
        before = counts.copy()
        owners[edited] = corrections[edited]
        overlap = raw_overlap & ~edited
        unknown = raw_unknown & ~edited
        cleared = corrections == 0
        counts.update(assignedPixels=int((owners > 0).sum()), unclaimedPixels=int(unknown.sum()),
                      overlapPixels=int(overlap.sum()), clearedPixels=int(cleared.sum()),
                      rawPrediction=before, editedPixels=int(edited.sum()), changedOwnerPixels=changed)

    details = []
    for part, record in zip(parts, masks, strict=True):
        owner = part["owner"]
        detail = dict(id=part["id"], name=part["name"], kind=part["kind"], owner=owner,
                      overlayColor="#%02x%02x%02x" % colors[owner], modelScore=record["score"],
                      predictedPixels=record["area"], assignedPixels=int((owners == owner).sum()),
                      overlapPixels=int((record["mask"] & overlap).sum()))
        if "strandId" in part:
            detail["strandId"] = part["strandId"]
        if "seedCandidate" in record:
            detail.update(seedCandidate=record["seedCandidate"], seedModelScore=record["seedModelScore"])
        if corrections is not None:
            detail.update(rawAssignedPixels=raw_assigned[owner],
                          rawOverlapPixels=int((record["mask"] & raw_overlap).sum()))
        details.append(detail)

    source_image = Image.fromarray(rgba)
    width, height = source_image.size
    panels = 3 if corrections is not None else 2
    review = Image.new("RGBA", (panels * width, height), "#26303b")
    review.alpha_composite(source_image, (0, 0))
    review.alpha_composite(raw_panel, (width, 0))
    if corrections is not None:
        corrected_panel = _owner_panel(rgba, foreground, owners, unknown, overlap, cleared, colors)
        review.alpha_composite(corrected_panel, (2 * width, 0))
    return owners, review, counts, details


def segment_project(directory, image_id, descriptor_path, output, *,
                    outfit_id="default", device="cuda", external_root=None, corrections_path=None, refine=False):
    """Export a source-sized visible owner proposal and review artifacts."""
    root, project = load_project(directory)
    source = next((item for item in project["references"] if item["id"] == image_id), None)
    if source is None or "imageSize" not in source:
        raise ValueError("Select an imported character image")
    primary_character(project, source["characterId"])
    if source["outfitId"] != outfit_id:
        raise ValueError(f"Source belongs to outfit {source['outfitId']}; select it with --outfit")
    if source.get("review") == "failed" or not source.get("mayBeReference", True):
        raise ValueError("Select reviewed character art eligible for use as a source")
    destination = resolve(output)
    if destination.suffix != ".npy":
        raise ValueError("Choose an .npy path for --output")
    report_path, review_path = destination.with_suffix(".json"), destination.with_suffix(".png")
    outputs = [destination, report_path, review_path]

    with open_path(descriptor_path, "rb") as descriptor_file:
        descriptor_bytes = descriptor_file.read()
    with open_path(root / source["path"], "rb") as source_file:
        with Image.open(source_file) as image:
            descriptor = parse_descriptor(json.loads(descriptor_bytes.decode("utf-8")), image_size=image.size)
            contact_prompts = descriptor.get("contactLayerSamPrompts", [])
            if contact_prompts:
                source_file.seek(0)
                source_digest = hashlib.file_digest(source_file, "sha256").hexdigest()
                if source_digest != source["sha256"]:
                    raise ValueError("Source image SHA-256 differs from the imported reference")
            rgba = np.array(image.convert("RGBA"), dtype=np.uint8)
    foreground = rgba[:, :, 3] > 0
    if not foreground.any():
        raise ValueError("Source has no visible alpha support")
    if contact_prompts:
        contact_path = destination.with_name(f"{destination.stem}-contact-layers.npz")
        outputs.append(contact_path)
    if any(exists(path) for path in outputs):
        raise FileExistsError("Choose a new output basename for the segmentation artifacts")
    corrections, correction_report = None, {}
    if corrections_path is not None:
        corrections, correction_report = _load_owner_corrections(
            corrections_path, source["sha256"], descriptor["parts"], foreground)
    base_prompts = descriptor["samPrompts"]
    prompts = [dict(name=f"{prefix}:{prompt['id']}", box=prompt["box"], points=prompt["points"],
                    labels=prompt["labels"])
               for prefix, group in (("owner", base_prompts), ("contact", contact_prompts)) for prompt in group]
    segmenter = Sam2Segmenter(external_root=external_root, device=device)
    result = segmenter._segment_rgba(rgba, prompts, automatic=False, cutouts=False, refine=refine)
    base_masks = result["masks"][:len(base_prompts)]
    owners, review, counts, details = _compose_owners(rgba, descriptor["parts"], base_masks, corrections)
    allowed_owners = [joint.get("owners") for joint in descriptor["rigDescriptor"]["joints"]]
    unbound = []
    if None not in allowed_owners:
        eligible = {owner for choices in allowed_owners for owner in choices}
        present_owners = {part["owner"] for part in details if part["assignedPixels"]}
        if counts["unclaimedPixels"] or counts["overlapPixels"] or counts.get("clearedPixels"):
            present_owners.add(0)
        unbound = sorted(present_owners - eligible)

    makedirs(destination.parent, exist_ok=True)
    with TemporaryDirectory(prefix=".segment-", dir=native(destination.parent)) as temporary:
        stage = Path(temporary)
        mask_staged, review_staged = stage / "owners.npy", stage / "review.png"
        with open_path(mask_staged, "wb") as mask_file:
            np.save(mask_file, owners, allow_pickle=False)
        review.save(native(review_staged))
        report = dict(schema="petgen-owner-proposal-v1", sourceReferenceId=image_id, outfitId=outfit_id,
                      sourceSha256=source["sha256"], descriptorSha256=hashlib.sha256(descriptor_bytes).hexdigest(),
                      checkpointSha256=result["checkpoint_sha256"], device=result["device"],
                      predictionMethod="sam-prompt-logit-refinement" if refine else "sam-multimask-score",
                      elapsedSeconds=result["elapsed_seconds"], peakCudaBytes=result["peak_cuda_bytes"],
                      imageSize=[result["width"], result["height"]], maskDtype="int32",
                      maskPath=str(destination), maskSha256=sha256(mask_staged),
                      reportPath=str(report_path), reviewPath=str(review_path), reviewSha256=sha256(review_staged),
                      **counts, rigUnboundOwners=unbound, parts=details)
        if correction_report:
            report["corrections"] = correction_report
        publications = [(mask_staged, destination), (review_staged, review_path)]
        if contact_prompts:
            contact_masks = result["masks"][len(base_prompts):]
            layer_owners = np.array([prompt["owner"] for prompt in contact_prompts], dtype=np.int32)
            layers = np.stack([record["mask"] & (owners == owner)
                               for record, owner in zip(contact_masks, layer_owners, strict=True)])
            contact_staged = stage / "contact-layers.npz"
            with open_path(contact_staged, "wb") as contact_file:
                np.savez_compressed(contact_file, owners=layer_owners, masks=layers)
            report["frontContactLayer"] = dict(sourceSha256=source_digest, maskPath=contact_path.name,
                                               maskSha256=sha256(contact_staged))
            publications.append((contact_staged, contact_path))
        report_staged = stage / "report.json"
        write_json(report_staged, report)
        publications.append((report_staged, report_path))
        with project_write_lock(destination.parent, lock_name=f".{destination.stem}.segment.lock",
                                activity="this segmentation output"):
            if any(exists(path) for path in outputs):
                raise FileExistsError("Choose a new output basename for the segmentation artifacts")
            published = []
            try:
                for pending, final in publications:
                    replace(pending, final)
                    published.append(final)
            except OSError:
                for final in published:
                    os.unlink(native(final))
                raise
    return report
