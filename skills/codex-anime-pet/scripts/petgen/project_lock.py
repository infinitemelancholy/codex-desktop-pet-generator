"""Serialize command-line writers of the private project index."""
from contextlib import contextmanager
from errno import EACCES, EAGAIN, EWOULDBLOCK
import os

from .windows_paths import open_path, resolve


@contextmanager
def project_write_lock(directory, *, lock_name='.project-write.lock', activity='this project'):
    root = resolve(directory, strict=True)
    # Keep the file after releasing the lock so all writers open the same
    # inode. Closing the descriptor also releases the lock after a crash.
    with open_path(root / lock_name, 'a+b') as lock:
        try:
            if os.name == 'nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            if error.errno in (EACCES, EAGAIN, EWOULDBLOCK):
                raise RuntimeError(f'Another command is updating {activity}. Retry when it finishes.') from error
            raise
        yield
