"""Private projects and image-tool handoffs; no model API calls."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import uuid

from .project_lock import project_write_lock
from .windows_paths import makedirs, open_path, read_text, replace, resolve, write_text, copyfile, native


STYLES = ("chibi25d", "original")
DATA_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CodexPetGenerator"
SKILL_ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    digest = hashlib.sha256()
    with open_path(path, "rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value, *, compact=False):
    path = Path(path)
    makedirs(path.parent, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    layout = dict(separators=(',', ':')) if compact else dict(indent=2)
    write_text(temporary, json.dumps(value, ensure_ascii=False, allow_nan=False, **layout) + "\n")
    replace(temporary, path)


def load_project(directory):
    root = resolve(directory, strict=True)
    document = json.loads(read_text(root / "project.json"))
    if document.get("schemaVersion") != 1 or document.get("style") not in STYLES:
        raise ValueError("Expected a version 1 project with an explicit visual style")
    for record in document["references"]:
        path = resolve(root / record["path"], strict=True)
        if not path.is_relative_to(root) or sha256(path) != record["sha256"]:
            raise ValueError("Project input changed: " + record["id"])
    return root, document


def create_project(directory, style="chibi25d", name="Anime pet"):
    root = Path(directory).resolve()
    if style not in STYLES:
        raise ValueError("Choose chibi25d or original before creating a project")
    if root.is_relative_to(SKILL_ROOT) or any((parent / ".git").exists() for parent in (root, *root.parents)):
        raise ValueError("Keep private character projects outside source repositories")
    makedirs(root, exist_ok=True)
    with project_write_lock(root):
        if (root / "project.json").exists():
            raise FileExistsError("Project already exists; use status to resume it")
        document = dict(schemaVersion=1, projectId=uuid.uuid4().hex, displayName=name,
                        style=style, targetRuntime="codex", createdAt=datetime.now(timezone.utc).isoformat(),
                        revision=0, characters=[dict(id="main", displayName=name,
                            outfits=[dict(id="default", referenceIds=[])])],
                        references=[], requests=[], builds=[], installedRevision=None,
                        generateMissingSurfaces=True, directionalViewInterpolation='bidirectional-flow')
        write_json(root / "project.json", document)
    return root, document


def primary_character(document, requested=None):
    referenced = {item['characterId'] for item in document['references']}
    characters = document['characters']
    character = next((item for item in characters if item['id'] in referenced), characters[0])
    if requested is not None and requested != character['id']:
        raise ValueError('This project builds one character: '+character['id'])
    return character


def import_reference(directory, filename, *, role="character", character_id=None,
                     outfit_id="default", origin="uploaded", references=(), receipt=None, source_url=None,
                     review=None):
    root, document = load_project(directory)
    if (character_id and len(document['characters']) == 1 and not document['references']
            and not document['requests'] and not document['builds']):
        document['characters'][0]['id'] = character_id
    character = primary_character(document, character_id)
    character_id = character['id']
    source = resolve(filename, strict=True)
    if role not in ("character", "motion", "surface", "underlayer", "descriptor", "source") or origin not in ("uploaded", "generated", "derived", "linked"):
        raise ValueError("Unsupported reference role or origin")
    if role in ("character", "surface", "underlayer"):
        from PIL import Image
    references = tuple(references)
    if origin == "derived" and not references:
        raise ValueError("Derived inputs must identify their imported source ancestors")
    ancestors = set(references)
    source_origins = ("uploaded", "linked") if origin in ("uploaded", "linked") else (origin,)
    digest = sha256(source)
    matching = next((item for item in document["references"]
                     if item["role"] == role and item["sha256"] == digest
                     and item["characterId"] == character_id and item["outfitId"] == outfit_id
                     and item["origin"] in source_origins and set(item.get("references", ())) == ancestors), None)
    review_fields = {} if review is None else dict(review=review, mayBeReference=review == "passed")
    if matching is not None:
        url_added = source_url is not None and source_url not in matching.get("sourceUrls", [])
        review_changed = any(matching.get(key) != value for key, value in review_fields.items())
        if url_added:
            matching.setdefault("sourceUrls", []).append(source_url)
        if review_changed:
            matching.update(review_fields)
        if url_added:
            document["revision"] += 1
        if url_added or review_changed:
            write_json(root / "project.json", document)
        return matching
    reference_id = role + "-" + digest[:16]
    if any(item["id"] == reference_id for item in document["references"]):
        scope = json.dumps([character_id, outfit_id, origin, sorted(ancestors)],
                           ensure_ascii=False, separators=(",", ":"))
        reference_id += "-" + hashlib.sha256(scope.encode("utf8")).hexdigest()[:16]
    known = {item["id"] for item in document["references"]}
    if not ancestors.issubset(known):
        raise ValueError("All source ancestors must be imported first")
    target = root / "inputs" / (digest + source.suffix.lower())
    makedirs(target.parent, exist_ok=True)
    target_relative = target.relative_to(root).as_posix()
    if not any(item["path"] == target_relative for item in document["references"]):
        copyfile(source, target)
    record = dict(id=reference_id, role=role, path=target_relative,
                  sha256=digest, origin=origin, references=list(references),
                  characterId=character_id, outfitId=outfit_id, toolReceipt=receipt, **review_fields)
    if source_url is not None:
        record["sourceUrls"] = [source_url]
    if role in ("character", "surface", "underlayer"):
        with Image.open(native(target)) as image:
            image.verify()
        with Image.open(native(target)) as image:
            record["imageSize"] = list(image.size)
    document["references"].append(record)
    outfit = next((item for item in character["outfits"] if item["id"] == outfit_id), None)
    if outfit is None:
        outfit = dict(id=outfit_id, referenceIds=[])
        if len(document["references"]) == 1 and character["outfits"] == [dict(id="default", referenceIds=[])]:
            character["outfits"].clear()
        character["outfits"].append(outfit)
    if role in ("character", "surface"):
        outfit["referenceIds"].append(reference_id)
    document["revision"] += 1
    write_json(root / "project.json", document)
    return record


def prepare_request(directory, *, kind="missing-surfaces", character_id=None, outfit_id="default",
                    motion_reference_id=None, image_reference_ids=(), heads_tall=None, surface_target=None):
    root, document = load_project(directory)
    character_id = primary_character(document, character_id)['id']
    if kind not in ("canonical", "missing-surfaces", "underlayer", "semantics", "motion"):
        raise ValueError("Unknown preparation stage")
    if motion_reference_id is not None and kind != "motion":
        raise ValueError("A motion reference ID applies only to motion preparation")
    if surface_target is not None:
        if kind not in ("missing-surfaces", "underlayer") or not isinstance(surface_target, str) or not surface_target.strip():
            raise ValueError("--surface-target needs a named view, isolated part or occluding layer")
        surface_target = surface_target.strip()
    if kind == "underlayer" and surface_target is None:
        raise ValueError("Name the occluding part to remove with --surface-target")
    if heads_tall is not None:
        if kind != "canonical":
            raise ValueError("--heads-tall applies only to canonical art preparation")
        if not math.isfinite(heads_tall) or heads_tall <= 1:
            raise ValueError("--heads-tall must be a finite number greater than 1")
        heads_tall = float(heads_tall)
    sources = [item for item in document["references"] if item["characterId"] == character_id
               and item["outfitId"] == outfit_id and item["role"] in (("character", "surface", "motion") if kind == "motion" else ("character", "surface"))
               and not (kind == "motion" and item["role"] == "motion" and item["origin"] == "derived")
               and item.get("mayBeReference", True) and item.get("review") != "failed"]
    image_reference_ids = list(image_reference_ids)
    if image_reference_ids:
        available_images = {item["id"]: item for item in sources if item["role"] != "motion"}
        if len(set(image_reference_ids)) != len(image_reference_ids):
            raise ValueError("Each selected image reference must be unique")
        unavailable = [reference for reference in image_reference_ids if reference not in available_images]
        if unavailable:
            raise ValueError("Image references must be eligible art for this character and outfit: " + ", ".join(unavailable))
        sources = [available_images[reference] for reference in image_reference_ids] + [
            item for item in sources if item["role"] == "motion"]
    if not any(item["role"] in ("character", "surface") for item in sources):
        raise ValueError("Import a character reference before preparing a request")
    if kind == "motion":
        motion_sources = [item for item in sources if item["role"] == "motion"]
        if motion_reference_id is not None:
            motion_sources = [item for item in motion_sources if item["id"] == motion_reference_id]
        if not motion_sources:
            raise ValueError("Select an imported motion file or video link for this character and outfit")
        if len(motion_sources) > 1:
            raise ValueError("Select one motion source with --motion-reference")
        motion_source = motion_sources[0]
        sources = [item for item in sources if item["role"] != "motion"] + [motion_source]
    dependencies = {item["id"]: item["sha256"] for item in sources}
    options = {}
    if image_reference_ids:
        options["imageReferenceIds"] = image_reference_ids
    if heads_tall is not None:
        options["headsTall"] = heads_tall
    if surface_target is not None:
        options["surfaceTarget"] = surface_target
    request_key = [kind, character_id, outfit_id, document["style"], dependencies]
    if options:
        request_key.append(options)
    request_hash = hashlib.sha256(json.dumps(request_key, sort_keys=True).encode()).hexdigest()
    existing = next((item for item in document["requests"] if item["inputSha256"] == request_hash), None)
    if existing is not None:
        return json.loads(read_text(root / existing["path"]))
    instructions = {
        "canonical": "Create one complete identity reference in the selected style. Keep the supplied face, hair, clothing and accessories. Do not reuse rejected art.",
        "underlayer": ("Prepare a registered material plate for the area hidden by the named occluding part. "
                       "Keep the source pose, scale, pixel registration and canvas. Remove that part alone and "
                       "reconstruct the surface or transparency behind it. The complete reference retains the "
                       "original part, its attachment, length and silhouette for the final character and every action."),
        "missing-surfaces": ("Use this exact character and outfit. Match the source rest pose, head size, joint heights "
                             "and floor line. For a requested external view, draw an orthographic view at the specified "
                             "yaw and elevation, with a transparent margin on all sides. Positive elevation looks down "
                             "from above the character. Keep the body in its registered rest pose. Preserve accessories at their actual attachment "
                             "points through the turn. Show the features visible from that camera. For a requested inner "
                             "surface, draw the named part in isolation, including its opening, reverse face, seams and "
                             "transparent cutouts. Keep each source view or inner material on a separate image."),
        "semantics": ("Inspect the actual reference. Describe semantic part masks, joint hierarchy and accessory chains. "
                      "When a hanging lock is identifiable in multiple views of this outfit, give it a separate hair "
                      "part and the same strandId in those views. Give distinct front bangs that can cross the hand "
                      "their own contactLayerPrompts. Keep hair ornaments with their visible part. "
                      "For joints on a clearly visible, separately segmented part, reuse a part-relative position "
                      "{part: partId, at: [fractionAcrossRow, fractionDownPart, normalizedDepth]}. "
                      "Use reviewed image-space XYZ for hidden joints or parts without a clear cross-section. "
                      "For visible eyes, register eye apertures and sample the surrounding skin from this outfit "
                      "so blink can close the existing eye paint. Record uncertainty and review the eye closure."),
        "motion": "Reproduce the user-selected subject and action in the imported reference, keeping source frame timing and noting cuts, occlusions and uncertain poses. Return petgen-motion-reference-v1 observations or a petgen-rig-motion-clip-v1 fixed-rig clip. Bind the attached result through descriptor.motionOverrides or descriptor.rigMotionOverrides using the user-selected action. Review continuous playback, contact and collision against the reference before installation.",
    }
    instruction = instructions[kind]
    if surface_target is not None:
        instruction += " Requested subject and camera: " + surface_target
    if image_reference_ids:
        instruction += (" Use the selected images in order. The first sets the character and outfit design. "
                        "Use additional images only to clarify features and hidden surfaces.")
    if heads_tall is not None:
        instruction += (f" Aim for a standing figure about {heads_tall:g} heads tall. "
                        "Measure the head from skull crown to chin, without hair volume or headwear, "
                        "and the standing figure from crown to the floor at the soles. "
                        "Keep the character's face design, outfit and accessories recognizable.")
    request_id = kind + "-" + request_hash[:12]
    request = dict(id=request_id, kind=kind, characterId=character_id, outfitId=outfit_id,
                   style=document["style"], inputSha256=request_hash, references=list(dependencies),
                   sourceFiles=[dict(id=item["id"], path=str(root / item["path"]), sha256=item["sha256"]) for item in sources],
                   instructions=instruction, status="pending", outputs=[], review="unrun", **options)
    if kind == "motion":
        request["motionReferenceId"] = motion_source["id"]
    relative = "requests/" + request_id + ".json"
    write_json(root / relative, request)
    document["requests"].append(dict(id=request_id, inputSha256=request_hash, path=relative))
    write_json(root / "project.json", document)
    return request


def attach_artifact(directory, request_id, filename, *, review="unrun", receipt=None):
    root, document = load_project(directory)
    if review not in ("unrun", "passed", "failed"):
        raise ValueError("Review must be unrun, passed or failed")
    index = next(item for item in document["requests"] if item["id"] == request_id)
    request = json.loads(read_text(root / index["path"]))
    primary_character(document, request['characterId'])
    role = {"semantics": "descriptor", "motion": "motion", "underlayer": "underlayer"}.get(request["kind"], "surface")
    if role in ("descriptor", "motion"):
        artifact = json.loads(read_text(filename))
        if role == "motion":
            payload_key = {"petgen-motion-reference-v1": "frames", "petgen-rig-motion-clip-v1": "timeSeconds"}.get(artifact.get("schema")) if isinstance(artifact, dict) else None
            if payload_key is None or not isinstance(artifact.get(payload_key), list) or not artifact[payload_key]:
                raise ValueError("Motion artifact requires numeric observations or a fixed-rig motion clip")
            source_id = artifact.get("sourceReferenceId")
            if source_id is not None:
                reference = next((item for item in document["references"] if item["id"] == source_id), None)
                if (source_id != request.get("motionReferenceId") or reference is None
                        or artifact.get("sourceSha256") != reference["sha256"]):
                    raise ValueError("Motion analysis must match the source selected by this request")
    record = import_reference(root, filename, role=role, character_id=request["characterId"],
                              outfit_id=request["outfitId"], origin="derived" if role in ("descriptor", "motion") else "generated",
                              references=request["references"], receipt=receipt, review=review)
    output = dict(referenceId=record["id"], sha256=record["sha256"], review=review, toolReceipt=receipt)
    if output not in request["outputs"]:
        request["outputs"].append(output)
    request.update(status="received", review=review)
    write_json(root / index["path"], request)
    return request


def project_status(directory):
    root, document = load_project(directory)
    character_id = primary_character(document)['id']
    requests = [json.loads(read_text(root / item["path"])) for item in document["requests"]]
    for request in requests:
        for output in request["outputs"]:
            record = next(item for item in document["references"] if item["id"] == output["referenceId"])
            if sha256(root / record["path"]) != output["sha256"]:
                raise ValueError("Received artifact changed: " + request["id"])
    requests = [request for request in requests if request['characterId'] == character_id]
    return dict(projectRoot=str(root), projectId=document["projectId"], characterId=character_id, style=document["style"],
                revision=document["revision"], references=len(document["references"]), requests=requests,
                builds=document["builds"], installedRevision=document["installedRevision"],
                nextAction="resolve pending or failed requests" if any(item["status"] == "pending" or item["review"] != "passed" for item in requests) else "build or inspect existing revision")
