"""Build, preview and export the bundled Whale Maid example via the public CLI."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import site
import subprocess
import sys
from tempfile import mkdtemp

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
CLI = HERE.parents[1] / "skills/codex-anime-pet/scripts/pet.py"
OUTFIT = "maid"


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def pet(*arguments, foreground=False):
    command = [sys.executable, "-B", "-X", "utf8", str(CLI), *map(str, arguments)]
    if foreground:
        subprocess.run(command, check=True)
        return
    print(arguments[0], flush=True)
    result = subprocess.run(command, check=True, stdout=subprocess.PIPE, encoding="utf-8")
    return json.loads(result.stdout)


def save_owner_mask(path):
    dependencies = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CodexPetGenerator/deps"
    if dependencies.is_dir():
        site.addsitedir(str(dependencies))
        sys.path.insert(0, str(dependencies))
    import numpy as np
    from PIL import Image

    with Image.open(ASSETS / "front-owners.png") as mask:
        np.save(path, np.asarray(mask), allow_pickle=False)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory outside the repository")
    parser.add_argument("--browser", type=Path, help="Optional Chrome or Edge executable")
    parser.add_argument("--preview", action="store_true", help="Serve the exact build after exporting")
    args = parser.parse_args()
    output = args.output.resolve()
    if any((parent / ".git").exists() for parent in (output, *output.parents)):
        parser.error("--output must stay outside source repositories")

    output.mkdir(exist_ok=True, parents=True)
    run = Path(mkdtemp(prefix="whale-maid-", dir=output))
    print(f"Run directory: {run}", flush=True)
    project = run / "project"
    descriptor = ASSETS / "descriptor.json"

    pet("init", "--workspace", project, "--name", "Whale Maid")
    source = pet("import", "--project", project, "--file", ASSETS / "front.png",
                 "--role", "character", "--character", "whale-maid", "--outfit", OUTFIT,
                 "--origin", "generated")
    front = source["id"]
    mask = run / "owners.npy"
    save_owner_mask(mask)
    request = pet("prepare", "--project", project, "--kind", "semantics",
                  "--image-reference", front, "--outfit", OUTFIT)
    pet("attach", "--project", project, "--request", request["id"], "--artifact", descriptor)
    build = pet("build", "--project", project, "--image", front, "--outfit", OUTFIT,
                "--descriptor", descriptor, "--owner-mask", mask, "--max-cell-size", 8)
    revision = build["revision"]
    check = pet("check", "--project", project, "--revision", revision)
    if not check["resourceHashesPassed"]:
        raise RuntimeError("Frozen build resources did not pass hash verification")

    browser = ["--browser", args.browser] if args.browser else []
    render = pet("render-video", "--project", project, "--revision", revision,
                 "--outfit", OUTFIT, "--output", run / "idle.mp4", "--seconds", 4, *browser)
    write_json(run / "run.json", {"build": build, "check": check, "video": render})
    print(f"Revision: {revision}\nVideo: {run / 'idle.mp4'}", flush=True)
    if args.preview:
        pet("preview", "--project", project, "--revision", revision, foreground=True)
    else:
        print(f'Preview: python "{CLI}" preview --project "{project}" --revision {revision}')


if __name__ == "__main__":
    main()
