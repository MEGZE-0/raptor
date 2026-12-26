"""Auto-updater for RAPTOR (GitHub Releases check + atomic binary/git self-update)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from . import __version__
from .util import home_dir

GITHUB_REPO = "MEGZE-0/raptor"
RELEASES_LATEST_URL = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
CACHE_TTL_S = 6 * 3600  # 6 hours

_BG_LOCK = threading.Lock()
_BG_THREAD: threading.Thread | None = None


def parse_version(ver: str) -> tuple[int, ...]:
    """Parse a semver-like version string (e.g. 'v2.5.1') into an integer tuple."""
    s = str(ver or "").strip().lstrip("vV")
    core = re.split(r"[-+]", s, maxsplit=1)[0]
    parts: list[int] = []
    for tok in core.split("."):
        m = re.match(r"(\d+)", tok.strip())
        parts.append(int(m.group(1)) if m else 0)
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_newer(latest: str, current: str = __version__) -> bool:
    """Return True if *latest* is strictly newer than *current*."""
    if not latest:
        return False
    return parse_version(latest) > parse_version(current)


def install_mode() -> str:
    """Return 'frozen', 'git', or 'source'."""
    if getattr(sys, "frozen", False):
        return "frozen"
    repo_root = Path(__file__).resolve().parent.parent
    if (repo_root / ".git").exists():
        return "git"
    return "source"


def expected_asset_name() -> str:
    """Return the expected GitHub release asset filename for this OS."""
    if os.name == "nt" or sys.platform.startswith("win"):
        return "raptor-windows-x64.exe"
    return "raptor-linux-x64"


def _cache_path() -> Path:
    return home_dir() / "update_check.json"


def _read_cache() -> dict[str, Any] | None:
    p = _cache_path()
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _write_cache(data: dict[str, Any]) -> None:
    try:
        p = _cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    except OSError:
        pass


def _refresh_fields(res: dict[str, Any]) -> dict[str, Any]:
    out = dict(res)
    out["current_version"] = __version__
    out["install_mode"] = install_mode()
    latest = str(out.get("latest_version") or "")
    out["update_available"] = bool(out.get("ok") and latest and is_newer(latest, __version__))
    return out


def _fetch_latest(timeout: float = 2.5) -> dict[str, Any]:
    mode = install_mode()
    asset_target = expected_asset_name()
    now = time.time()
    base: dict[str, Any] = {
        "ok": False,
        "current_version": __version__,
        "latest_version": "",
        "update_available": False,
        "tag": "",
        "url": "",
        "notes": "",
        "install_mode": mode,
        "asset_name": asset_target,
        "asset_url": "",
        "asset_size": 0,
        "error": None,
        "checked_at": now,
    }
    req = urllib.request.Request(
        RELEASES_LATEST_URL,
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": f"raptor-updater/{__version__}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        if not isinstance(data, dict):
            base["error"] = "invalid GitHub API response"
            return base
        tag = str(data.get("tag_name") or "").strip()
        latest = tag.lstrip("vV")
        asset_url = ""
        asset_size = 0
        candidates = (
            [asset_target, "raptor.exe"]
            if (os.name == "nt" or sys.platform.startswith("win"))
            else [asset_target, "raptor"]
        )
        assets = [a for a in (data.get("assets") or []) if isinstance(a, dict)]
        for cand in candidates:
            match = next((a for a in assets if str(a.get("name") or "") == cand), None)
            if match is not None:
                asset_target = cand
                asset_url = str(match.get("browser_download_url") or "")
                asset_size = int(match.get("size") or 0)
                break
        base.update({
            "ok": bool(latest),
            "latest_version": latest,
            "update_available": is_newer(latest, __version__) if latest else False,
            "tag": tag,
            "url": str(data.get("html_url") or ""),
            "notes": str(data.get("body") or "")[:2000],
            "asset_url": asset_url,
            "asset_size": asset_size,
            "error": None if latest else "missing tag_name in release",
        })
        if base["ok"]:
            _write_cache(base)
        return base
    except urllib.error.HTTPError as e:
        base["error"] = f"HTTP {e.code}: {e.reason}"
        return base
    except Exception as e:  # noqa: BLE001
        base["error"] = f"{type(e).__name__}: {e}"
        return base


def _trigger_bg_refresh(timeout: float = 2.5) -> None:
    global _BG_THREAD
    with _BG_LOCK:
        if _BG_THREAD is not None and _BG_THREAD.is_alive():
            return
        t = threading.Thread(target=_fetch_latest, args=(timeout,), daemon=True, name="raptor-update-check")
        _BG_THREAD = t
        t.start()


def get_cached_update(*, refresh_if_stale: bool = True, timeout: float = 2.5) -> dict[str, Any] | None:
    """Return cached update info without blocking; optionally refresh in background if stale."""
    cached = _read_cache()
    if cached is None:
        if refresh_if_stale:
            _trigger_bg_refresh(timeout=timeout)
        return None
    age = time.time() - float(cached.get("checked_at") or 0)
    if refresh_if_stale and age >= CACHE_TTL_S:
        _trigger_bg_refresh(timeout=timeout)
    return _refresh_fields(cached)


def check_for_update(force: bool = False, timeout: float = 2.5) -> dict[str, Any]:
    """Check GitHub Releases for a newer RAPTOR version (6h cache; never raises offline)."""
    if not force:
        cached = _read_cache()
        if cached and cached.get("ok"):
            age = time.time() - float(cached.get("checked_at") or 0)
            if age < CACHE_TTL_S:
                return _refresh_fields(cached)
            # Stale cache on passive check: return stale immediately and refresh in background
            _trigger_bg_refresh(timeout=timeout)
            return _refresh_fields(cached)
    return _fetch_latest(timeout=timeout)


def _verify_binary(path: Path, expected_size: int = 0) -> tuple[bool, str]:
    try:
        st = path.stat()
    except OSError as e:
        return False, f"stat failed: {e}"
    if st.st_size <= 0:
        return False, "downloaded binary is empty"
    if expected_size > 0 and st.st_size != expected_size:
        return False, f"size mismatch: got {st.st_size}, expected {expected_size}"
    try:
        with open(path, "rb") as f:
            magic = f.read(4)
    except OSError as e:
        return False, f"read failed: {e}"
    if os.name == "nt" or sys.platform.startswith("win"):
        if not magic.startswith(b"MZ"):
            return False, f"invalid Windows PE magic bytes: {magic!r}"
    else:
        if magic != b"\x7fELF":
            return False, f"invalid ELF magic bytes: {magic!r}"
        try:
            os.chmod(path, 0o755)
        except OSError as e:
            return False, f"chmod failed: {e}"
    try:
        proc = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=10.0)
        if proc.returncode != 0:
            return False, f"binary --version exited with {proc.returncode}"
    except Exception as e:  # noqa: BLE001
        return False, f"binary verification run failed: {e}"
    return True, ""


def _atomic_replace_binary(tmp_path: Path, exe_path: Path) -> None:
    if os.name == "nt" or sys.platform.startswith("win"):
        old_path = exe_path.with_name(exe_path.name + ".old")
        try:
            old_path.unlink(missing_ok=True)
        except OSError:
            pass
        if exe_path.exists():
            os.replace(exe_path, old_path)
        os.replace(tmp_path, exe_path)
    else:
        os.replace(tmp_path, exe_path)


def apply_update(yes: bool = False, timeout: float = 60.0) -> dict[str, Any]:
    """Download and atomically apply an available update (frozen binary or git pull)."""
    info = check_for_update(force=True, timeout=min(float(timeout), 10.0))
    if not info.get("ok"):
        return {"ok": False, "updated": False, "error": info.get("error") or "update check failed", **info}
    if not info.get("update_available"):
        return {
            "ok": True,
            "updated": False,
            "reason": "already up to date",
            "current_version": __version__,
            "latest_version": info.get("latest_version"),
            "install_mode": info.get("install_mode"),
        }
    if not yes:
        return {
            "ok": False,
            "updated": False,
            "needs_confirm": True,
            "current_version": __version__,
            "latest_version": info.get("latest_version"),
            "install_mode": info.get("install_mode"),
            "error": "confirmation required (pass yes=True / --yes)",
        }

    mode = install_mode()
    if mode == "frozen":
        asset_url = str(info.get("asset_url") or "")
        if not asset_url:
            return {"ok": False, "updated": False, "error": f"release asset {info.get('asset_name')} not found"}
        exe_path = Path(sys.executable).resolve()
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(dir=str(exe_path.parent), prefix=".raptor-update-")
            os.close(fd)
            tmp_path = Path(tmp_name)
            req = urllib.request.Request(asset_url, headers={"User-Agent": f"raptor-updater/{__version__}"})
            with urllib.request.urlopen(req, timeout=float(timeout)) as resp, open(tmp_path, "wb") as out_f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
            ok, err = _verify_binary(tmp_path, expected_size=int(info.get("asset_size") or 0))
            if not ok:
                return {"ok": False, "updated": False, "error": err}
            _atomic_replace_binary(tmp_path, exe_path)
            tmp_path = None
            return {
                "ok": True,
                "updated": True,
                "install_mode": "frozen",
                "current_version": __version__,
                "latest_version": info.get("latest_version"),
                "executable": str(exe_path),
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "updated": False, "error": f"{type(e).__name__}: {e}"}
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    if mode == "git":
        repo_root = Path(__file__).resolve().parent.parent
        try:
            st = subprocess.run(["git", "status", "--porcelain"], cwd=str(repo_root),
                                capture_output=True, text=True, timeout=10.0)
            if st.returncode != 0:
                return {"ok": False, "updated": False, "error": st.stderr.strip() or "git status failed"}
            if st.stdout.strip():
                return {"ok": False, "updated": False, "error": "git working tree is dirty; commit or stash changes first"}
            pull = subprocess.run(["git", "pull", "--ff-only"], cwd=str(repo_root),
                                  capture_output=True, text=True, timeout=float(timeout))
            if pull.returncode != 0:
                return {"ok": False, "updated": False, "error": pull.stderr.strip() or pull.stdout.strip() or "git pull failed"}
            return {
                "ok": True,
                "updated": True,
                "install_mode": "git",
                "current_version": __version__,
                "latest_version": info.get("latest_version"),
                "output": pull.stdout.strip(),
            }
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "updated": False, "error": f"{type(e).__name__}: {e}"}

    return {"ok": False, "updated": False, "install_mode": mode, "error": "source install without git; update manually"}


def cleanup_old_binary() -> bool:
    """Remove stale .exe.old / .old binary left by a previous Windows self-update."""
    if not getattr(sys, "frozen", False):
        return False
    try:
        exe_path = Path(sys.executable)
        old_path = exe_path.with_name(exe_path.name + ".old")
        if old_path.is_file():
            old_path.unlink(missing_ok=True)
            return True
    except OSError:
        pass
    return False
