"""Zero-dependency in-process ``libtesseract`` C-API wrapper via stdlib ``ctypes``.

Eliminates ~50 ms/crop subprocess fork overhead in ``verifier.py`` while keeping
cold ``import superextract`` free of shared-library discovery.  Falls back to
``None`` cleanly whenever ``libtesseract`` is unavailable so callers use CLI.
"""

from __future__ import annotations

import atexit
import ctypes
import ctypes.util
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any

_LIB_LOCK = threading.Lock()
_SHARED_LOCK = threading.Lock()
_LIB_PROBED = False
_LIB: ctypes.CDLL | None = None
_SHARED_HANDLE: int | None = None
_SHARED_FAILED = False

_MACOS_CANDIDATES = (
    "/opt/homebrew/lib/libtesseract.dylib",
    "/usr/local/lib/libtesseract.dylib",
)
_LINUX_CANDIDATES = (
    "libtesseract.so.5",
    "libtesseract.so.4",
    "libtesseract.so",
)


def _find_libtesseract() -> str | None:
    found = ctypes.util.find_library("tesseract")
    if found:
        return found
    for cand in _MACOS_CANDIDATES:
        if Path(cand).is_file():
            return cand
    tess_bin = shutil.which("tesseract")
    if tess_bin and shutil.which("otool"):
        try:
            out = subprocess.check_output(["otool", "-L", tess_bin], text=True, timeout=3)
            for line in out.splitlines():
                if "libtesseract" in line:
                    path = line.strip().split()[0]
                    if Path(path).is_file():
                        return path
        except Exception:
            pass
    for cand in _LINUX_CANDIDATES:
        try:
            ctypes.CDLL(cand)
            return cand
        except OSError:
            continue
    return None


def _bind_lib() -> ctypes.CDLL | None:
    global _LIB_PROBED, _LIB
    if _LIB_PROBED:
        return _LIB
    with _LIB_LOCK:
        if _LIB_PROBED:
            return _LIB
        _LIB_PROBED = True
        lib_path = _find_libtesseract()
        if not lib_path:
            return None
        try:
            lib = ctypes.CDLL(lib_path)
            lib.TessBaseAPICreate.restype = ctypes.c_void_p
            lib.TessBaseAPIInit3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPIInit3.restype = ctypes.c_int
            lib.TessBaseAPISetVariable.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
            lib.TessBaseAPISetVariable.restype = ctypes.c_int
            lib.TessBaseAPISetPageSegMode.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPISetImage.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
            ]
            lib.TessBaseAPISetSourceResolution.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPIGetTsvText.argtypes = [ctypes.c_void_p, ctypes.c_int]
            lib.TessBaseAPIGetTsvText.restype = ctypes.c_void_p
            lib.TessBaseAPIClear.argtypes = [ctypes.c_void_p]
            lib.TessDeleteText.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIEnd.argtypes = [ctypes.c_void_p]
            lib.TessBaseAPIDelete.argtypes = [ctypes.c_void_p]
            _LIB = lib
        except Exception:
            _LIB = None
        return _LIB


def release_capi_handles() -> None:
    """End and free the shared ``TessBaseAPI`` handle to reclaim LSTM memory."""
    global _SHARED_HANDLE, _SHARED_FAILED
    lib = _LIB
    if lib is None:
        return
    with _SHARED_LOCK:
        if _SHARED_HANDLE is not None:
            try:
                lib.TessBaseAPIEnd(ctypes.c_void_p(_SHARED_HANDLE))
                lib.TessBaseAPIDelete(ctypes.c_void_p(_SHARED_HANDLE))
            except Exception:
                pass
            _SHARED_HANDLE = None
        _SHARED_FAILED = False


atexit.register(release_capi_handles)


def _get_shared_handle(lib: ctypes.CDLL) -> int | None:
    global _SHARED_HANDLE, _SHARED_FAILED
    if _SHARED_HANDLE is not None:
        return _SHARED_HANDLE
    if _SHARED_FAILED:
        return None
    raw = lib.TessBaseAPICreate()
    if not raw:
        _SHARED_FAILED = True
        return None
    rc = lib.TessBaseAPIInit3(ctypes.c_void_p(raw), None, b"eng")
    if rc != 0:
        try:
            lib.TessBaseAPIDelete(ctypes.c_void_p(raw))
        except Exception:
            pass
        _SHARED_FAILED = True
        return None
    lib.TessBaseAPISetVariable(ctypes.c_void_p(raw), b"tessedit_do_invert", b"0")
    _SHARED_HANDLE = int(raw)
    return _SHARED_HANDLE


def is_capi_loaded() -> bool:
    """Return True if ``libtesseract`` has already been loaded in this process."""
    return _LIB is not None


def run_tsv_in_process(img: Any, *, psm: int = 6, dpi: int = 350) -> str | None:
    """Run Tesseract TSV recognition on an in-memory PIL image; return ``None`` if unavailable."""
    lib = _bind_lib()
    if lib is None:
        return None
    try:
        gray = img if getattr(img, "mode", None) == "L" else img.convert("L")
        w, h = gray.size
        if w <= 0 or h <= 0:
            return None
        buf = gray.tobytes()
        with _SHARED_LOCK:
            handle = _get_shared_handle(lib)
            if handle is None:
                return None
            h_ptr = ctypes.c_void_p(handle)
            lib.TessBaseAPISetPageSegMode(h_ptr, int(psm))
            lib.TessBaseAPISetImage(h_ptr, buf, int(w), int(h), 1, int(w))
            lib.TessBaseAPISetSourceResolution(h_ptr, max(70, int(dpi)))
            txt_ptr = lib.TessBaseAPIGetTsvText(h_ptr, 0)
            try:
                if not txt_ptr:
                    return ""
                tsv = ctypes.string_at(txt_ptr).decode("utf-8", errors="replace")
                if tsv and not tsv.startswith("level\t"):
                    tsv = (
                        "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\t"
                        "left\ttop\twidth\theight\tconf\ttext\n"
                        + tsv
                    )
                return tsv
            finally:
                if txt_ptr:
                    lib.TessDeleteText(ctypes.c_void_p(txt_ptr))
                lib.TessBaseAPIClear(h_ptr)
    except Exception:
        return None


__all__ = ["is_capi_loaded", "release_capi_handles", "run_tsv_in_process"]
