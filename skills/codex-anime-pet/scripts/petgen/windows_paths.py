"""Filesystem access for private projects beyond the Windows MAX_PATH limit.

Windows rejects file paths of 260 characters and directory paths of 248
characters unless the absolute path uses the extended-length prefix. Normal
paths and non-Windows platforms keep their existing short-path access.
"""
import os
from pathlib import Path
import shutil


LONG_PATH_THRESHOLD = 248


def native(path, force=False):
    """Return an absolute path string that Windows file APIs can open."""
    text = os.fspath(path)
    if os.name != 'nt':
        return text
    if text.startswith('\\\\?\\'):
        return text
    absolute = os.path.abspath(text)
    if not force and len(absolute) < LONG_PATH_THRESHOLD:
        return absolute
    if absolute.startswith('\\\\'):
        return '\\\\?\\UNC\\' + absolute[2:]
    return '\\\\?\\' + absolute


def plain(path):
    """Remove an extended-length prefix from an OS-returned path."""
    text = os.fspath(path)
    if text.startswith('\\\\?\\UNC\\'):
        return '\\\\' + text[8:]
    if text.startswith('\\\\?\\'):
        return text[4:]
    return text


def open_path(path, mode='r', **kwargs):
    return open(native(path), mode, **kwargs)


def read_text(path, encoding='utf8'):
    with open_path(path, 'r', encoding=encoding) as handle:
        return handle.read()


def write_text(path, text, encoding='utf8'):
    with open_path(path, 'w', encoding=encoding) as handle:
        handle.write(text)


def makedirs(path, exist_ok=False):
    os.makedirs(native(path), exist_ok=exist_ok)


def copyfile(source, destination):
    shutil.copyfile(native(source), native(destination))


def replace(source, destination):
    os.replace(native(source), native(destination))


def rename(source, destination):
    os.rename(native(source), native(destination))


def exists(path):
    return os.path.exists(native(path))


def is_file(path):
    return os.path.isfile(native(path))


def is_dir(path):
    return os.path.isdir(native(path))


def remove_tree(path):
    for directory, _, names in os.walk(native(path, force=True), topdown=False):
        directory = Path(plain(directory))
        for name in names:
            os.unlink(native(directory / name))
        os.rmdir(native(directory))


def walk_files(root):
    """Yield plain-path files below root, matching Path.rglob file order input."""
    for directory, _, names in os.walk(native(root, force=True)):
        directory = Path(plain(directory))
        for name in names:
            yield directory / name


def resolve(path, strict=False):
    """Resolve symlinks while keeping the returned path in plain form."""
    text = os.fspath(path)
    if os.name != 'nt':
        return Path(text).resolve(strict=strict)
    absolute = os.path.abspath(text)
    if len(absolute) < LONG_PATH_THRESHOLD:
        return Path(absolute).resolve(strict=strict)
    return Path(plain(os.path.realpath(native(absolute), strict=strict)))
