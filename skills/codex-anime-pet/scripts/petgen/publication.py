"""Export the portable source allowlist without private character projects.

This command copies files only. It never edits the source tree or Git refs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import uuid

if __package__:
    from . import windows_paths as fs
else:
    import windows_paths as fs


ROOT_FILES = frozenset({"README.md", "LICENSE", "NOTICE", ".gitignore", ".github/workflows/verify.yml"})
SHOWCASE_FILES = frozenset("examples/quickstart/" + name for name in (
    "README.md", "run.py", "showcase.html", "assets/front.png", "assets/front-owners.png",
    "assets/eyelids.png", "assets/descriptor.json", "assets/showcase-angles.mp4",
    "assets/showcase-turn.mp4", "assets/showcase-poster.png",
))
SOURCE_ROOTS = ("skills/codex-anime-pet/", "generic-runtime/", "tests/")
SYNTHETIC_ROOT = "tests/fixtures/synthetic/"
TEXT_SUFFIXES = frozenset({".py", ".js", ".cjs", ".mjs", ".json", ".yaml", ".yml", ".md", ".txt", ".html", ".css", ".vbs", ".toml"})
PRIVATE_NAMES = ("ceci" + "lia", "law" + "rence", "haz" + "elita", "塞西" + "莉亚", "劳" + "伦斯", "海泽" + "丽塔")
CHECKS = (
    ("personal_absolute_path", re.compile(r"(?:[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+|/(?:Users|home)/[^/\s\"']+)", re.I)),
    ("embedded_image", re.compile(r"data:" + r"image/[^;,\s]+(?:;[^,\s]*)?,", re.I)),
    ("private_host_id", re.compile(r"pet_[0-9a-f]{24,}", re.I)),
    ("private_source_identifier", re.compile(r"original_" + r"style_|canonical25" + r"-v[0-9]+", re.I)),
)


def selected(relative: str) -> bool:
    """Select source, tests, named showcase assets and synthetic fixtures."""
    path = Path(relative)
    if any(part in {".git", "__pycache__", "node_modules", ".venv"} for part in path.parts):
        return False
    if relative.startswith("skills/codex-anime-pet/assets/vrm-player/"):
        return 'dist' not in path.parts and (path.suffix in {'.ts', '.json', '.md', '.html', '.css'} or path.name == '.gitignore')
    if relative.startswith("skills/codex-anime-pet/assets/webview2-host/"):
        return path.suffix.lower() in {'.cs', '.ps1', '.md'}
    if relative in ROOT_FILES or relative in SHOWCASE_FILES:
        return True
    if relative.startswith(SYNTHETIC_ROOT):
        return path.suffix.lower() in TEXT_SUFFIXES | {".png", ".svg"}
    return relative.startswith(SOURCE_ROOTS) and (path.suffix.lower() in TEXT_SUFFIXES or path.name in {"LICENSE", "NOTICE"})


def inspect_text(relative: str, text: str) -> list[dict]:
    findings = []
    for number, line in enumerate(text.splitlines(), 1):
        kinds = [kind for kind, pattern in CHECKS if pattern.search(line)]
        if any(name in line.casefold() for name in PRIVATE_NAMES):
            kinds.append("private_character_identifier")
        for kind in kinds:
            findings.append({"path": relative, "line": number, "kind": kind})
    if Path(relative).suffix.lower() == ".json":
        # Decode JSON scalars too: escaped Unicode must not conceal private names.
        value = json.loads(text)
        pending = [("$", value)]
        while pending:
            location, item = pending.pop()
            if isinstance(item, dict):
                pending.extend((location + "." + key, child) for key, child in item.items())
                pending.extend((location + ".<key>", key) for key in item)
            elif isinstance(item, list):
                pending.extend((f"{location}[{index}]", child) for index, child in enumerate(item))
            elif isinstance(item, str):
                kinds = [kind for kind, pattern in CHECKS if pattern.search(item)]
                if any(name in item.casefold() for name in PRIVATE_NAMES):
                    kinds.append("private_character_identifier")
                for kind in kinds:
                    if not any(found["kind"] == kind for found in findings):
                        findings.append({"path": relative, "location": location, "kind": kind})
    return findings


def export_tree(source: Path, destination: Path, report_path: Path) -> dict:
    """Scan first, then copy a clean allowlist into a new destination.

    Findings contain locations and categories, never private matching values.
    A rejected tree produces its report and no output directory.
    """
    source, destination, report_path = map(fs.resolve, (source, destination, report_path))
    if not fs.is_dir(source):
        raise ValueError("Source must be an existing directory")
    if fs.exists(destination):
        raise ValueError("Output must be a new directory")
    if destination == source or source.is_relative_to(destination):
        raise ValueError("Output cannot contain the source tree")
    if report_path.is_relative_to(destination):
        raise ValueError("Keep the audit report outside the exported tree")
    files, excluded, findings, scanned = [], 0, [], {}
    # Walk only allowlisted roots; private assets and Git objects are never read.
    candidates = [source / name for name in ROOT_FILES | SHOWCASE_FILES if fs.is_file(source / name)]
    for relative in SOURCE_ROOTS:
        root = source / relative
        if fs.is_dir(root):
            candidates.extend(path for path in fs.walk_files(root) if fs.is_file(path))
    for path in sorted(set(candidates)):
        relative = path.relative_to(source).as_posix()
        if not selected(relative):
            excluded += 1
            continue
        if Path(fs.native(path)).is_symlink() or not fs.resolve(path).is_relative_to(source):
            findings.append({"path": relative, "kind": "source_link"})
            continue
        raw = Path(fs.native(path)).read_bytes()
        if path.suffix.lower() in TEXT_SUFFIXES | {'.cs', '.ps1'} or path.name in ROOT_FILES:
            try:
                content = raw.decode("utf-8-sig")
            except UnicodeDecodeError:
                findings.append({"path": relative, "kind": "non_utf8_source"})
                continue
            findings.extend(inspect_text(relative, content))
        files.append({"path": relative, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        scanned[relative] = raw
    if not files:
        findings.append({"kind": "empty_allowlist"})
    report = {"version": 1, "passed": not findings, "copied": False, "files": files,
              "findings": findings, "excluded_within_source_roots": excluded,
              "allowlist": {"roots": list(SOURCE_ROOTS), "synthetic": SYNTHETIC_ROOT, "root_files": sorted(ROOT_FILES),
                            "showcase_files": sorted(SHOWCASE_FILES)}}
    if not findings:
        stage = destination.with_name("." + destination.name + "-" + uuid.uuid4().hex[:8])
        fs.makedirs(stage)
        try:
            for relative, raw in scanned.items():
                target = stage / relative
                fs.makedirs(target.parent, exist_ok=True)
                Path(fs.native(target)).write_bytes(raw)
            fs.rename(stage, destination)
        finally:
            if fs.is_dir(stage):
                fs.remove_tree(stage)
        report["copied"] = True
    fs.makedirs(report_path.parent, exist_ok=True)
    fs.write_text(report_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = export_tree(args.source, args.output, args.report)
    print(json.dumps({"passed": report["passed"], "copied": report["copied"], "files": len(report["files"]), "findings": len(report["findings"])}))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
