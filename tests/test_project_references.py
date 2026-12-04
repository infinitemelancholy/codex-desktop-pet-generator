import json
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "skills/codex-anime-pet/scripts"))
from petgen.project import attach_artifact, create_project, import_reference, load_project, prepare_request
from petgen.cli import main


def test_rejected_generated_surface_preserves_identical_uploaded_source(tmp_path):
    project, _ = create_project(tmp_path / "project")
    image = tmp_path / "source.png"
    Image.new("RGBA", (36, 48), (65, 120, 180, 255)).save(image)

    original = import_reference(project, image, role="surface")
    request = prepare_request(project, kind="canonical")
    result = attach_artifact(project, request["id"], image, review="failed")
    _, document = load_project(project)
    uploaded, generated = document["references"]

    assert uploaded == original
    assert generated["id"] == result["outputs"][0]["referenceId"] != uploaded["id"]
    assert generated["path"] == uploaded["path"]
    assert not generated["mayBeReference"]
    assert prepare_request(project, kind="semantics")["references"] == [original["id"]]
    assert attach_artifact(project, request["id"], image, review="failed") == result
    assert import_reference(project, image, role="surface") == original


def test_original_video_file_and_url_keep_one_reference(tmp_path):
    project, _ = create_project(tmp_path / "project")
    video = tmp_path / "reference.mp4"
    video.write_bytes(b"same downloaded video")
    source_url = "https://example.com/reference"

    uploaded = import_reference(project, video, role="motion")
    linked = import_reference(project, video, role="motion", origin="linked", source_url=source_url)

    assert linked["id"] == uploaded["id"]
    assert linked["sourceUrls"] == [source_url]
    assert len(load_project(project)[1]["references"]) == 1


def test_reviewed_underlayer_stays_out_of_complete_character_inputs(tmp_path, capsys):
    project, _ = create_project(tmp_path / "project")
    full = tmp_path / "full.png"
    body = tmp_path / "body.png"
    Image.new("RGBA", (20, 30), (65, 120, 180, 255)).save(full)
    Image.new("RGBA", (20, 30), (65, 120, 180, 0)).save(body)
    hero = import_reference(project, full)["id"]
    request = prepare_request(project, kind="underlayer", image_reference_ids=[hero],
                              surface_target="curl covering the left sleeve")
    received = attach_artifact(project, request["id"], body, review="passed")
    plate_id = received["outputs"][0]["referenceId"]
    _, document = load_project(project)
    plate = next(item for item in document["references"] if item["id"] == plate_id)
    assert plate["role"] == "underlayer" and plate["references"] == [hero]
    assert plate["imageSize"] == [20, 30] and plate["review"] == "passed"
    assert prepare_request(project, kind="canonical")["references"] == [hero]
    assert main(["build", "--project", str(project), "--image", plate_id,
                 "--descriptor", "unused.json", "--owner-mask", "unused.npy"]) == 1
    assert "complete character image" in capsys.readouterr().err


def test_cli_import_registers_all_ancestors_of_derived_art(tmp_path, capsys):
    project, _ = create_project(tmp_path / "project")
    source = tmp_path / "source.png"
    processed = tmp_path / "processed.png"
    Image.new("RGBA", (20, 30), (65, 120, 180, 255)).save(source)
    Image.new("RGBA", (16, 24), (65, 120, 180, 255)).save(processed)
    original = import_reference(project, source)["id"]
    sheet = import_reference(project, source, role="surface")["id"]

    assert main(["import", "--project", str(project), "--file", str(processed),
                 "--role", "surface", "--origin", "derived",
                 "--source-reference", original, "--source-reference", sheet]) == 0
    derived = json.loads(capsys.readouterr().out)
    assert derived["origin"] == "derived"
    assert derived["references"] == [original, sheet]
    assert load_project(project)[1]["references"][-1] == derived


def test_revised_proportions_and_selected_images_create_distinct_requests(tmp_path, capsys):
    project, _ = create_project(tmp_path / "project")
    source = tmp_path / "source.png"
    revised = tmp_path / "revised.png"
    Image.new("RGBA", (20, 30), (65, 120, 180, 255)).save(source)
    Image.new("RGBA", (24, 36), (65, 120, 180, 255)).save(revised)
    original = import_reference(project, source)["id"]
    legacy = prepare_request(project, kind="canonical")

    args = ["prepare", "--project", str(project), "--kind", "canonical",
            "--image-reference", original, "--heads-tall"]
    assert main([*args, "3"]) == 0
    request = json.loads(capsys.readouterr().out)
    assert request["id"] != legacy["id"]
    assert request["headsTall"] == 3
    assert "about 3 heads tall" in request["instructions"]
    assert main([*args, "3.0"]) == 0
    assert json.loads(capsys.readouterr().out) == request
    assert main([*args, "3.5"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] != request["id"]

    output = attach_artifact(project, request["id"], revised, review="passed")["outputs"][0]
    canonical = output["referenceId"]
    views = prepare_request(project, image_reference_ids=[canonical])
    assert views["references"] == [canonical]
    assert [source["sha256"] for source in views["sourceFiles"]] == [output["sha256"]]
    first = prepare_request(project, image_reference_ids=[canonical, original])
    second = prepare_request(project, image_reference_ids=[original, canonical])
    assert first["references"] == [canonical, original]
    assert first["id"] != second["id"]

    args = ["prepare", "--project", str(project), "--image-reference", canonical, "--surface-target"]
    assert main([*args, "right profile at 90 degrees"]) == 0
    profile = json.loads(capsys.readouterr().out)
    assert main([*args, "reverse of the left cuff, looking into its opening"]) == 0
    lining = json.loads(capsys.readouterr().out)
    assert profile["id"] != lining["id"] and lining["references"] == [canonical]
    assert lining["surfaceTarget"] in lining["instructions"]
