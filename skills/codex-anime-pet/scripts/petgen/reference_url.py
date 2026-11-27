"""Import a user's public video link into their private project."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from importlib.util import find_spec

from .project import import_reference, load_project, primary_character


def import_motion_url(directory, url, *, character_id=None, outfit_id="default"):
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None:
        raise ValueError("A motion link must be a public HTTP or HTTPS video URL")
    root, document = load_project(directory)
    if document["references"] or document["requests"] or document["builds"]:
        primary_character(document, character_id)
    downloader = shutil.which("yt-dlp")
    with TemporaryDirectory(prefix="petgen-motion-") as scratch:
        from .bilibili_reference import is_bilibili_video_url, download_bilibili_reference
        if is_bilibili_video_url(url) and find_spec('playwright') is not None:
            filename = download_bilibili_reference(url, scratch)
        else:
            if downloader is None:
                raise RuntimeError("Video link import requires yt-dlp on PATH or Playwright for Bilibili")
            stream_format = "bv*+ba/b/bv" if shutil.which("ffmpeg") else "b/bv"
            result = subprocess.run([downloader, "--ignore-config", "--no-playlist", "--no-progress",
                "--format", stream_format, "--no-simulate", "--print", "after_move:filepath",
                "--output", str(Path(scratch) / "motion.%(ext)s"), "--", url],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            if result.returncode:
                raise RuntimeError("Video link could not be imported. " + result.stderr.strip())
            filename = Path(result.stdout.strip())
        filename = filename.resolve(strict=True)
        if not filename.is_relative_to(Path(scratch).resolve()) or not filename.is_file():
            raise ValueError("The link must resolve to one downloadable video file")
        return import_reference(root, filename, role="motion", character_id=character_id,
            outfit_id=outfit_id, origin="linked", source_url=url)
