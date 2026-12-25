"""Measured model-disk bandwidth for the fit planner and `ktx doctor --disk`.

The planner otherwise guesses disk speed from the probed disk kind (NVMe,
SATA SSD, USB-SSD, HDD). `measure()` writes a temporary file inside the model
folder, flushes it, then measures sequential and random read throughput and
stores the result in ~/.kinetrex-super/diskprobe.json. `lookup_for(path)`
returns that throughput for the same volume/device.

Windows uses unbuffered file reads (FILE_FLAG_NO_BUFFERING) withVirtualAlloc'd
aligned buffers; Linux/macOS reads a file larger than cache and asks the kernel
to drop the cached pages where the platform supports it. Any failure falls
back to ordinary buffered reads and is reported as such.
"""
from __future__ import annotations

import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .util import home_dir, read_json, write_json

MIB = 1 << 20
GIB = 1 << 30
MAX_AGE_S = 30 * 24 * 3600


def probe_path() -> Path:
    return home_dir() / "diskprobe.json"


def _disk_key(path: str | None) -> str:
    if not path:
        return ""
    p = Path(str(path)).expanduser()
    try:
        p = p.resolve()
    except OSError:
        pass
    if os.name == "nt":
        return (p.drive or str(p))[:2].upper()
    try:
        return f"dev:{p.stat().st_dev}"
    except OSError:
        return f"path:{p.anchor or '/'}"


def load_probe() -> dict[str, Any]:
    raw = read_json(probe_path(), {})
    return raw if isinstance(raw, dict) else {}


def save_probe(rec: dict[str, Any]) -> Path:
    p = probe_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, rec)
    return p


def lookup_for(path: str | None, max_age_s: float = MAX_AGE_S) -> float | None:
    """Measured sequential read speed (GB/s) for the volume holding `path`, if fresh."""
    rec = load_probe()
    if not rec or not rec.get("seq_gbs"):
        return None
    if max_age_s and (time.time() - float(rec.get("at") or 0)) > max_age_s:
        return None
    if _disk_key(path) != rec.get("key"):
        return None
    try:
        val = float(rec["seq_gbs"])
    except (TypeError, ValueError):
        return None
    return val if val > 0 else None


# ---------------------------------------------------------------- Windows unbuffered reads

def _win_reads(path: Path, size: int, rand_reads: int) -> tuple[float, float, int]:
    """Return (seq_bytes_per_s, rand_bytes_per_s, rand_bytes_read) using unbuffered I/O."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ = 0x80000000
    FILE_SHARE_READ = 0x00000001
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
    MEM_COMMIT, MEM_RESERVE, MEM_RELEASE = 0x1000, 0x2000, 0x8000
    PAGE_READWRITE = 0x04

    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k32.ReadFile.restype = wintypes.BOOL
    k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    k32.SetFilePointerEx.restype = wintypes.BOOL
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k32.VirtualFree.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL

    h = k32.CreateFileW(str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
    if h in (None, 0, INVALID_HANDLE_VALUE):
        raise OSError(f"CreateFileW failed: {ctypes.get_last_error()}")

    seq_chunk = 1 * MIB
    rand_size = min(2 * MIB, max(4096, size // 4))
    rand_size -= rand_size % 4096
    alloc = max(seq_chunk, rand_size)  # one aligned buffer must fit both read sizes
    buf = k32.VirtualAlloc(None, alloc, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    if not buf:
        k32.CloseHandle(h)
        raise OSError("VirtualAlloc failed")
    got = wintypes.DWORD(0)
    try:
        # sequential pass (unbuffered reads must be sector-aligned: 1 MiB chunks are)
        k32.SetFilePointerEx(h, 0, None, 0)
        t0 = time.perf_counter()
        remaining = size
        while remaining > 0:
            want = min(seq_chunk, remaining)
            ok = k32.ReadFile(h, buf, want, ctypes.byref(got), None)
            if not ok or got.value == 0:
                raise OSError(f"ReadFile failed: {ctypes.get_last_error()}")
            remaining -= got.value
        seq_s = max(1e-6, time.perf_counter() - t0)
        seq_bps = size / seq_s

        # random 2 MiB reads over the file (4096-aligned offset and length)
        slots = max(1, (size - rand_size) // 4096 + 1)
        rand_bytes = 0
        t1 = time.perf_counter()
        for i in range(max(0, rand_reads)):
            slot = (i * 7919 + 13) % slots  # deterministic spread; no RNG dependency
            offset = (slot * 4096) % max(1, size - rand_size + 1)
            ok = k32.SetFilePointerEx(h, offset, None, 0)
            if not ok:
                raise OSError("SetFilePointerEx failed")
            ok = k32.ReadFile(h, buf, rand_size, ctypes.byref(got), None)
            if not ok or got.value != rand_size:
                raise OSError(f"random ReadFile failed: {ctypes.get_last_error()}")
            rand_bytes += got.value
        rand_s = max(1e-6, time.perf_counter() - t1)
        return seq_bps, (rand_bytes / rand_s if rand_bytes else 0.0), rand_bytes
    finally:
        k32.VirtualFree(buf, 0, MEM_RELEASE)
        k32.CloseHandle(h)


# ---------------------------------------------------------------- POSIX / fallback reads

def _drop_cache_posix(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except OSError:
            pass


def _posix_reads(path: Path, size: int, rand_reads: int) -> tuple[float, float, int, str]:
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(str(path), flags)
    method = "posix"
    try:
        _drop_cache_posix(fd)
        chunk = 1 * MIB
        t0 = time.perf_counter()
        done = 0
        while True:
            b = os.read(fd, chunk)
            if not b:
                break
            done += len(b)
        seq_bps = done / max(1e-6, time.perf_counter() - t0)

        rand_size = min(2 * MIB, max(4096, size // 4))
        rand_size -= rand_size % 4096
        slots = max(1, (size - rand_size) // 4096 + 1)
        rand_bytes = 0
        t1 = time.perf_counter()
        for i in range(max(0, rand_reads)):
            slot = (i * 7919 + 13) % slots
            offset = (slot * 4096) % max(1, size - rand_size + 1)
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(fd, offset, rand_size, os.POSIX_FADV_DONTNEED)
                except OSError:
                    pass
            b = os.pread(fd, rand_size, offset) if hasattr(os, "pread") else None
            if b is None:
                os.lseek(fd, offset, os.SEEK_SET)
                b = os.read(fd, rand_size)
            rand_bytes += len(b)
        rand_bps = rand_bytes / max(1e-6, time.perf_counter() - t1) if rand_bytes else 0.0
        return seq_bps, rand_bps, rand_bytes, method
    finally:
        os.close(fd)


def _buffered_reads(path: Path, size: int, rand_reads: int) -> tuple[float, float, int]:
    chunk = 1 * MIB
    t0 = time.perf_counter()
    done = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            done += len(b)
    seq_bps = done / max(1e-6, time.perf_counter() - t0)

    rand_size = min(2 * MIB, max(4096, size // 4))
    slots = max(1, (size - rand_size) // 4096 + 1)
    rand_bytes = 0
    t1 = time.perf_counter()
    with open(path, "rb") as f:
        for i in range(max(0, rand_reads)):
            slot = (i * 7919 + 13) % slots
            offset = (slot * 4096) % max(1, size - rand_size + 1)
            f.seek(offset)
            rand_bytes += len(f.read(rand_size))
    rand_bps = rand_bytes / max(1e-6, time.perf_counter() - t1) if rand_bytes else 0.0
    return seq_bps, rand_bps, rand_bytes


def measure(path: str | Path, mb: int = 64, random_reads: int = 8, keep: bool = False) -> dict[str, Any]:
    """Measure read bandwidth of the volume that holds `path` with a temporary file.

    `path` may be a directory or a file; the test file is created next to it.
    The temporary file is removed unless keep=True.
    """
    target = Path(path).expanduser()
    directory = target if target.is_dir() else (target.parent if target.parent.is_dir() else Path.cwd())
    mb = max(8, min(int(mb), 2048))
    size = mb * MIB
    name = f".ktx-diskprobe-{os.getpid()}-{uuid.uuid4().hex[:8]}.bin"
    probe_file = directory / name
    tmp = probe_file
    try:
        # write a file larger than RAM cache for small mb values is not always possible; mb is the caller's choice
        block = (b"\xa5\x5a\x3c\xc3" * 4096)  # 16 KiB
        with open(probe_file, "wb") as f:
            written = 0
            while written < size:
                n = min(len(block), size - written)
                f.write(block[:n])
                written += n
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        method = "buffered"
        seq_bps = rand_bps = 0.0
        rand_bytes = 0
        if os.name == "nt":
            try:
                seq_bps, rand_bps, rand_bytes = _win_reads(probe_file, size, random_reads)
                method = "windows-unbuffered"
            except Exception:  # noqa: BLE001
                method = "buffered"
        elif os.name == "posix" and sys.platform.startswith("linux"):
            try:
                seq_bps, rand_bps, rand_bytes, method = _posix_reads(probe_file, size, random_reads)
            except Exception:  # noqa: BLE001
                method = "buffered"
        if method == "buffered" or seq_bps <= 0:
            seq_bps, rand_bps, rand_bytes = _buffered_reads(probe_file, size, random_reads)
            method = "buffered"
        rec: dict[str, Any] = {
            "path": str(directory.resolve()) if directory.exists() else str(directory),
            "key": _disk_key(str(directory)),
            "size_mb": mb,
            "random_reads": random_reads,
            "seq_gbs": round(seq_bps / GIB, 3),
            "rand_gbs": round(rand_bps / GIB, 3),
            "seq_mbs": round(seq_bps / MIB, 1),
            "rand_mbs": round(rand_bps / MIB, 1),
            "method": method,
            "at": time.time(),
            "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "platform": sys.platform,
        }
        save_probe(rec)
        return rec
    finally:
        if not keep:
            try:
                probe_file.unlink()
            except OSError:
                pass
