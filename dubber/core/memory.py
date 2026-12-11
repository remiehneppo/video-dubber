"""Process memory reclamation helpers for long-running worker and web processes."""
from __future__ import annotations

import ctypes
import gc
import sys

_LIBC_NOT_LOADED = object()
_libc_cache: object = _LIBC_NOT_LOADED


def _get_libc():
    global _libc_cache
    if _libc_cache is not _LIBC_NOT_LOADED:
        return _libc_cache
    if not sys.platform.startswith("linux"):
        _libc_cache = None
        return None
    try:
        libc = ctypes.CDLL("libc.so.6")
        malloc_trim = getattr(libc, "malloc_trim", None)
        if malloc_trim is None:
            _libc_cache = None
            return None
        malloc_trim.argtypes = [ctypes.c_size_t]
        malloc_trim.restype = ctypes.c_int
        _libc_cache = libc
    except OSError:
        _libc_cache = None
    return _libc_cache


def reclaim_memory() -> bool:
    """Run Python GC and ask glibc to release free heap pages back to the OS."""
    gc.collect()
    libc = _get_libc()
    if libc is None:
        return False
    try:
        return bool(libc.malloc_trim(0))
    except Exception:
        return False
