"""Install or upgrade this local skill with a verified backup and directory swap."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import uuid

sys.dont_write_bytecode = True
from petgen import windows_paths as fs
from petgen.export import MODEL_RUNTIME_FILES
from petgen.project_lock import project_write_lock
from petgen.publication import inspect_text, selected

NAME = "codex-anime-pet"
SOURCE_DIRS = ("agents/", "references/", "scripts/", "assets/runtime/", "assets/audit/", "assets/vrm-player/", "assets/vrm-fit/", "assets/webview2-host/")


def inventory(root):
    records = []
    for path in sorted(fs.walk_files(root)):
        if fs.is_file(path):
            with fs.open_path(path, "rb") as stream:
                size = os.fstat(stream.fileno()).st_size
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            records.append({"path": path.relative_to(root).as_posix(), "bytes": size, "sha256": digest})
    return records


def install(source: Path, codex_home: Path, backup_root: Path) -> dict:
    if not all(path.is_absolute() for path in (source, codex_home, backup_root)):
        raise ValueError("Source, CODEX_HOME and backup root must be absolute paths")
    source, codex_home, backup_root = map(fs.resolve, (source, codex_home, backup_root))
    skill_parent = fs.resolve(codex_home / "skills")
    target = fs.resolve(skill_parent / NAME)
    if not skill_parent.is_relative_to(codex_home) or target.parent != skill_parent or target.name != NAME:
        raise ValueError("Target must be CODEX_HOME/skills/codex-anime-pet")
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Source and installed target must be separate trees")
    if backup_root.is_relative_to(skill_parent) or backup_root.is_relative_to(source):
        raise ValueError("Backup must be outside skills and the source package")
    header = fs.read_text(source / "SKILL.md", encoding="utf-8-sig")
    if not re.search(r"^name:\s*codex-anime-pet\s*$", header, re.M):
        raise ValueError("Source SKILL.md must declare the fixed skill name")
    files, findings = [], []
    for path in sorted(fs.walk_files(source)):
        relative = path.relative_to(source).as_posix()
        if any(part in {"models", "deps", "projects", ".git", "__pycache__"} for part in Path(relative).parts):
            continue
        if relative != "SKILL.md" and not relative.startswith(SOURCE_DIRS):
            continue
        if not selected("skills/" + NAME + "/" + relative):
            continue
        if Path(fs.native(path)).is_symlink() or not fs.resolve(path).is_relative_to(source):
            raise ValueError("Source package cannot contain links: " + relative)
        text = fs.read_text(path, encoding="utf-8-sig")
        findings.extend(inspect_text(relative, text))
        files.append(relative)
    if findings:
        raise ValueError("Source publication scan failed: " + json.dumps(findings))
    required = {"SKILL.md", "agents/openai.yaml", "scripts/pet.py", "assets/audit/stream_appearance.js"}
    required.update("assets/runtime/" + name for name in MODEL_RUNTIME_FILES)
    if missing := sorted(required.difference(files)):
        raise ValueError("Source lacks required skill files: " + ", ".join(missing))
    transaction = codex_home / ".skill-install" / uuid.uuid4().hex
    candidate = transaction / "candidate"
    fs.makedirs(candidate)
    for relative in files:
        output = candidate / relative
        fs.makedirs(output.parent, exist_ok=True)
        fs.copyfile(source / relative, output)
    expected = inventory(candidate)
    backup = None
    previous = transaction / "previous"
    with project_write_lock(codex_home, lock_name=".skill-install.lock", activity=NAME):
        target_exists = fs.exists(target)
        if target_exists:
            backup = backup_root / transaction.name
            fs.makedirs(backup.parent, exist_ok=True)
            original = inventory(target)
            shutil.copytree(fs.native(target, force=True), fs.native(backup, force=True))
            if inventory(backup) != original:
                raise RuntimeError("Backup inventory differs; installed skill was left in place")
        fs.makedirs(skill_parent, exist_ok=True)
        try:
            if target_exists:
                fs.rename(target, previous)
            fs.rename(candidate, target)
            if inventory(target) != expected:
                raise RuntimeError("Installed inventory differs from staged files")
        except (Exception, KeyboardInterrupt):
            # The interrupt can arrive immediately after either rename.
            if not fs.exists(candidate) and fs.exists(target):
                fs.rename(target, transaction / "failed-candidate")
            if fs.exists(previous):
                fs.rename(previous, target)
            raise
    return {"installed": True, "target": str(target), "backup": str(backup) if backup else None,
            "retained_previous": str(previous) if target_exists else None, "inventory": expected,
            "file_count": len(expected), "findings": [], "global_config_changed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Absolute local skill directory")
    parser.add_argument("--codex-home", type=Path, default=Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")))
    parser.add_argument("--backup-root", type=Path, default=Path(os.environ["LOCALAPPDATA"]) / "CodexPetGenerator/skill-backups")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = install(args.source, args.codex_home, args.backup_root)
    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        fs.makedirs(args.report.parent, exist_ok=True)
        fs.write_text(args.report, encoded)
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
