"""Codex pet generation entrypoint. Private projects stay outside this skill."""
import os
from pathlib import Path
import site
import sys

dependencies = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "CodexPetGenerator" / "deps"
if dependencies.is_dir():
    site.addsitedir(str(dependencies))
    sys.path.insert(0, str(dependencies))

from petgen.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
