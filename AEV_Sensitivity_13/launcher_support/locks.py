"""Nonblocking OS locks released automatically on process exit."""
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def exclusive(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not stream.tell():
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            raise BlockingIOError(f"无法独占 {path.name}，请确认没有其他窗口或后台实验仍在运行。") from e
        # Closing the handle releases the lock, including after exceptions.
        yield
