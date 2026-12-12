"""Position an owned WebView2 pet alongside the visible desktop mini bar."""
from contextlib import closing
import ctypes
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Event
from time import sleep

from .project import SKILL_ROOT
from .runtime_bridge import _native_transport, _single_target


BAR_GEOMETRY = """(() => {
    if (document.hidden || document.querySelector('[data-testid="avatar-mascot-button"]')) return null
    const bar = document.querySelector('[data-avatar-overlay-material-variant="quick-chat"][data-avatar-overlay-hit-region="notification-composer"]')
    const r = bar?.getBoundingClientRect()
    if (!r?.width || !r.height) return null
    return [r.left, r.top, r.right, r.bottom].map(x => Math.round(x * devicePixelRatio))
})()"""


def place(bar, size, work, gap=4):
    """Use physical pixels on the bar's monitor. Prefer above, then below, then beside."""
    x0, y0, x1, y1 = bar
    w, h = size
    left, top, right, bottom = work
    x = (x0 + x1 - w) // 2
    if y0 - h - gap >= top:
        y = y0 - h - gap
    elif y1 + h + gap <= bottom:
        y = y1 + gap
    else:
        x = x1 + gap if right-x1 >= x0-left else x0-w-gap
        y = (y0+y1-h)//2
    return max(left, min(x, right-w)), max(top, min(y, bottom-h))


def follow(transport, overlay, pet, stop, *, report=None):
    """Move only the pet window created by this launcher. Never move or focus the bar."""
    import win32api
    import win32con
    import win32gui

    user = ctypes.windll.user32
    user.SetThreadDpiAwarenessContext.restype = ctypes.c_void_p
    previous = user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
    last = None
    interval = .12
    try:
        while win32gui.IsWindow(pet) and not stop.is_set():
            local = transport.evaluate(BAR_GEOMETRY)
            if not local:
                return
            origin = win32gui.ClientToScreen(overlay, (0, 0))
            bar = tuple(pos + offset for pos, offset in zip(local, origin*2))
            if bar != last:
                area = win32api.GetMonitorInfo(win32api.MonitorFromRect(bar, 2))['Work']
                l, t, r, b = win32gui.GetWindowRect(pet)
                x, y = place(bar, (r-l, b-t), area)
                flags = win32con.SWP_NOSIZE | win32con.SWP_NOACTIVATE | win32con.SWP_NOZORDER
                win32gui.SetWindowPos(pet, 0, x, y, 0, 0, flags)
                last = bar
                interval = 1/30
                if report:
                    report(dict(bar=bar, work=area, pet=win32gui.GetWindowRect(pet)))
            else:
                interval = min(.12, interval * 1.4)
            stop.wait(interval)
    finally:
        user.SetThreadDpiAwarenessContext(ctypes.c_void_p(previous))


def launch(command, port):
    """Follow a visible bar until its mascot returns, the bar hides or the user closes the pet."""
    import psutil
    import win32con
    import win32gui
    import win32process

    native = _native_transport(SKILL_ROOT/'assets/runtime')
    target = _single_target(native, port)
    with closing(native.attach(target, port)) as transport, TemporaryDirectory() as temp:
        if not transport.evaluate(BAR_GEOMETRY):
            raise RuntimeError('Show the mini bar without a mascot before using --follow-mini')
        overlay = transport.window_bounds(target['id'])['hwnd']
        status = Path(temp)/'window.jsonl'
        with subprocess.Popen([*command, '-StatusFile', str(status)],
                              creationflags=subprocess.CREATE_NO_WINDOW) as host:
            while host.poll() is None:
                if status.exists():
                    first = status.read_bytes().partition(b'\n')
                    if first[1]:
                        event = json.loads(first[0])
                        if event['type'] == 'error':
                            raise RuntimeError(event['data'])
                        pet = event['data']['hwnd']
                        pid = win32process.GetWindowThreadProcessId(pet)[1]
                        if psutil.Process(pid).ppid() != host.pid:
                            raise RuntimeError('Unexpected WebView2 window owner')
                        try:
                            follow(transport, overlay, pet, Event())
                        finally:
                            if win32gui.IsWindow(pet) and win32process.GetWindowThreadProcessId(pet)[1] == pid:
                                win32gui.PostMessage(pet, win32con.WM_CLOSE, 0, 0)
                        break
                sleep(.1)
            return host.wait()
