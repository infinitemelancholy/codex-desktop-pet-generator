"""Loopback previews, browser process management and Windows file replacement retries."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import subprocess
import time

from .windows_paths import native, resolve


class PreviewHandler(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        self.send_error(403, 'Directory listing disabled')

    def end_headers(self):
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def log_message(self, *_):
        pass


def preview_server(target, port=0, handler=PreviewHandler):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError('Preview port must be 0..65535')
    return ThreadingHTTPServer(('127.0.0.1', port), partial(handler, directory=native(target, force=True)))


def _watch_status_io(operation, *args):
    if os.name == 'nt':
        for delay in (.02, .04, .08, .16, .20):
            try:
                return operation(*args)
            except PermissionError as error:
                # Windows readers and an atomic replacement can briefly block each other.
                if getattr(error, 'winerror', None) not in (None, 5, 32, 33):
                    raise
                time.sleep(delay)
    return operation(*args)


def _browser_path(browser):
    if browser is not None:
        path = resolve(Path(browser).expanduser(), strict=True)
        if not path.is_file():
            raise ValueError('Browser must be a Chrome or Edge executable file')
        return str(path)
    for name in ('chrome', 'chromium', 'chromium-browser', 'google-chrome', 'msedge', 'microsoft-edge'):
        if executable := shutil.which(name):
            return executable
    for variable in ('ProgramFiles', 'ProgramFiles(x86)', 'LOCALAPPDATA'):
        if base := os.environ.get(variable):
            for relative in ('Google/Chrome/Application/chrome.exe', 'Microsoft/Edge/Application/msedge.exe'):
                path = Path(base) / relative
                if path.is_file():
                    return str(path)
    raise ValueError('Chrome or Edge is required. Pass --browser with its executable path.')


def _stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=8)
