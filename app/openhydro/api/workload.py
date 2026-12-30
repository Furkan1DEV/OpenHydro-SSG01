"""Process-local admission control; no claim of force-cancelling worker threads."""
from contextlib import contextmanager
from threading import BoundedSemaphore

from fastapi import HTTPException

_slots = BoundedSemaphore(2)


@contextmanager
def simulation_slot():
    if not _slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Hesap kapasitesi dolu; çalışan işler bitince yeniden deneyin.")
    try:
        yield
    finally:
        _slots.release()


def run_admitted(function, *args, **kwargs):
    with simulation_slot():
        return function(*args, **kwargs)
