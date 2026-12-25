"""Cross-platform RAM tooling for RAPTOR (raptor).

Windows: wraps the upstream `tools/kinetrex/kt_ram.py` (Apache-2.0) - the same
"Empty" menu as Sysinternals RAMMap (trim working sets, flush modified list,
purge standby), plus safe/dry-run planning and a JSONL log of every clean.

Linux: kernel page-cache reclaim is automatic, so "safe" flushes dirty pages
(`sync`) and reports candidate processes; "deep" (root) drops page caches via
/proc/sys/vm/drop_caches. macOS: advisory purge + process list.

Every mode records what happened with before/after availability so the RAM
effect is measured rather than guessed.
"""
from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .util import MIB, home_dir, read_json, run_capture, write_json, human_bytes

IS_WIN = os.name == "nt"
IS_LINUX = sys.platform.startswith("linux")
IS_MAC = sys.platform == "darwin"

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

_kt_ram = None


def _upstream_ram():
    """Import tools/kinetrex/kt_ram.py (lazy, Windows-only functionality)."""
    global _kt_ram
    if _kt_ram is not None:
        return _kt_ram
    tools_dir = Path(__file__).resolve().parent.parent / "tools" / "kinetrex"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import kt_ram  # type: ignore  # noqa: PLC0415
    _kt_ram = kt_ram
    return _kt_ram


# ---------------------------------------------------------------- status

def _linux_meminfo() -> dict[str, int]:
    out: dict[str, int] = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, _, v = line.partition(":")
            parts = v.split()
            if parts:
                out[k] = int(parts[0]) * 1024
    except OSError:
        pass
    return out


def status() -> dict[str, Any]:
    """Current memory state in MiB."""
    now = time.time()
    if IS_WIN:
        try:
            kr = _upstream_ram()
            snap = dict(kr.snapshot())
            snap.update(platform="windows", ts=now, admin=bool(kr.is_admin()))
            return snap
        except Exception:  # noqa: BLE001
            pass
    if IS_LINUX:
        mi = _linux_meminfo()
        total = mi.get("MemTotal", 0) // MIB
        avail = mi.get("MemAvailable", mi.get("MemFree", 0) + mi.get("Cached", 0)) // MIB
        free = mi.get("MemFree", 0) // MIB
        cached = (mi.get("Buffers", 0) + mi.get("Cached", 0) + mi.get("SReclaimable", 0)) // MIB
        dirty = mi.get("Dirty", 0) // MIB
        swap_total = mi.get("SwapTotal", 0) // MIB
        swap_free = mi.get("SwapFree", 0) // MIB
        s = {
            "platform": "linux", "ts": now, "total": total, "avail": avail,
            "free": free, "modified": dirty, "standby": cached, "in_use": max(0, total - free - cached),
            "swap_total": swap_total, "swap_used": max(0, swap_total - swap_free),
            "admin": bool(hasattr(os, "geteuid") and os.geteuid() == 0),
        }
        return s
    if IS_MAC:
        rc, out, _ = run_capture(["sysctl", "-n", "hw.memsize"], 2)
        total = int(out.strip()) // MIB if rc == 0 and out.strip().isdigit() else 0
        avail = total
        if psutil is not None:
            vm = psutil.virtual_memory()
            avail = vm.available // MIB
        return {"platform": "macos", "ts": now, "total": total, "avail": avail, "free": avail,
                "modified": 0, "standby": 0, "in_use": max(0, total - avail), "admin": False}
    if psutil is not None:
        vm = psutil.virtual_memory()
        return {"platform": platform.system().lower(), "ts": now, "total": vm.total // MIB,
                "avail": vm.available // MIB, "free": vm.free // MIB, "modified": 0, "standby": 0,
                "in_use": (vm.total - vm.available) // MIB}
    return {"platform": platform.system().lower(), "ts": now, "total": 0, "avail": 0}


# ---------------------------------------------------------------- processes

def _llama_pids() -> list[int]:
    """PIDs of running model servers (never trimmed)."""
    out: list[int] = []
    if psutil is None:
        return out
    for p in psutil.process_iter(["name"]):
        n = (p.info.get("name") or "").lower()
        if n.startswith("llama-") or n.startswith("ggml-"):
            out.append(p.info["pid"])
    return out


def _keep_pids(server_pids: tuple[int, ...] | list[int] | None = None) -> set[int]:
    """This process + parents, model servers + their children, foreground app (best effort)."""
    keep: set[int] = set()
    if psutil is not None:
        try:
            p = psutil.Process()
            while p is not None:
                keep.add(p.pid)
                p = p.parent()
        except Exception:  # noqa: BLE001
            pass
        servers = set(server_pids or ()) | set(_llama_pids())
        for pid in servers:
            keep.add(pid)
            try:
                keep.update(c.pid for c in psutil.Process(pid).children(recursive=True))
            except Exception:  # noqa: BLE001
                pass
    if IS_WIN:
        try:
            import ctypes
            from ctypes import wintypes
            u = ctypes.windll.user32
            u.GetForegroundWindow.restype = ctypes.c_void_p
            pid = wintypes.DWORD()
            u.GetWindowThreadProcessId(ctypes.c_void_p(u.GetForegroundWindow()), ctypes.byref(pid))
            if pid.value:
                keep.add(pid.value)
        except Exception:  # noqa: BLE001
            pass
    return keep


def _user_processes() -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if psutil is None:
        return out
    it = psutil.process_iter(["pid", "name", "username", "memory_info"])
    for p in it:
        try:
            mi = p.info.get("memory_info")
            out.append({
                "pid": p.info["pid"],
                "name": p.info.get("name") or "",
                "ws_mib": int(mi.rss >> 20) if mi else 0,
                "user": p.info.get("username"),
            })
        except Exception:  # noqa: BLE001
            continue
    return out


def _my_user() -> str | None:
    if psutil is None:
        return None
    try:
        return psutil.Process().username()
    except Exception:  # noqa: BLE001
        return None


def top_processes(n: int = 8) -> list[tuple[str, int, int]]:
    """Biggest processes by RSS: [(name, count, total_mib)]."""
    groups: dict[str, list[int]] = {}
    for p in _user_processes():
        g = groups.setdefault(p["name"] or f"pid{p['pid']}", [0, 0])
        g[0] += 1
        g[1] += p["ws_mib"]
    rows = sorted(((k, v[0], v[1]) for k, v in groups.items()), key=lambda r: -r[2])
    return rows[:n]


def plan_clean(dry_run: bool = False, allow: tuple[str, ...] | list[str] = (), min_mib: int = 16,
               server_pids: tuple[int, ...] | list[int] | None = None) -> dict[str, Any]:
    """Which processes a safe clean would trim and which are declined, with reasons."""
    kr = None
    if IS_WIN:
        try:
            kr = _upstream_ram()
        except Exception:  # noqa: BLE001
            kr = None
    procs = []
    for p in _user_processes():
        procs.append({"pid": p["pid"], "name": p["name"], "ws_mib": p["ws_mib"], "user": p["user"]})
    if kr is not None:
        keep = kr.keep_pids(server_pids or ())
        trim, skipped = kr.plan_clean(procs, keep, allow, kr.my_user(), min_mib)
    else:
        keep = _keep_pids(server_pids)
        my_user = _my_user()
        never = {"systemd", "init", "kthreadd", "kworker", "dbus-daemon", "sshd", "xorg", "gnome-shell",
                 "kwin", "wayland", "pipewire", "pulseaudio", "llama-server", "llama-cli", "llama-bench"}
        trim, skipped = [], []
        for p in procs:
            name = (p["name"] or "").lower()
            reason = None
            if p["pid"] in keep:
                reason = "this tool, the model server or the foreground app"
            elif name in never or name.startswith("llama-"):
                reason = "system or model process"
            elif name in {a.lower() for a in allow}:
                reason = "on the allow list (config ram.allow)"
            elif my_user is not None and p.get("user") != my_user:
                reason = "not your program (system or another user)"
            elif p.get("ws_mib", 0) < min_mib:
                reason = "small"
            if reason:
                skipped.append((p, reason))
            else:
                trim.append(p)
    planned_mib = sum(p["ws_mib"] for p in trim)
    return {
        "platform": status().get("platform"),
        "dry_run": dry_run,
        "trim": [{"name": p["name"], "pid": p["pid"], "ws_mib": p["ws_mib"]} for p in trim],
        "skipped": [{"name": p["name"], "reason": r} for p, r in skipped if r != "small"],
        "planned_mib": planned_mib,
        "min_mib": min_mib,
    }


# ---------------------------------------------------------------- clean

def _log(rep: dict[str, Any]) -> None:
    """Append one JSONL record to <results_dir>/ram-clean.jsonl (never raises)."""
    try:
        rd = Path(os.environ.get("RAPTOR_RESULTS_DIR") or str(home_dir() / "results"))
        rd.mkdir(parents=True, exist_ok=True)
        rec = {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": rep.get("platform"),
            "mode": rep.get("mode"),
            "deep": rep.get("deep", False),
            "dry_run": rep.get("dry_run", False),
            "avail_before_mib": rep.get("before", {}).get("avail"),
            "avail_after_mib": rep.get("after", {}).get("avail"),
            "gain_mib": rep.get("gain_mib"),
            "trimmed": rep.get("trimmed", []),
            "steps": rep.get("steps", []),
        }
        if rep.get("fallback"):
            rec["fallback"] = rep["fallback"]
        with open(rd / "ram-clean.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:  # noqa: BLE001
        pass


def last_clean_log(n: int = 1) -> list[dict[str, Any]]:
    path = Path(os.environ.get("RAPTOR_RESULTS_DIR") or str(home_dir() / "results")) / "ram-clean.jsonl"
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-n:]
        return [json.loads(l) for l in lines if l.strip()]
    except Exception:  # noqa: BLE001
        return []


def _summarize(rep: dict[str, Any], mode: str) -> dict[str, Any]:
    """Normalise the many upstream report shapes into one flat record."""
    before = rep.get("before", {}) if isinstance(rep.get("before"), dict) else {}
    after = rep.get("after", {}) if isinstance(rep.get("after"), dict) else {}
    trimmed_raw = rep.get("trimmed", [])
    trimmed = []
    for item in trimmed_raw:
        if isinstance(item, dict):
            trimmed.append({"name": item.get("name"), "pid": item.get("pid"), "ws_mib": item.get("ws_mib")})
        elif isinstance(item, (list, tuple)) and len(item) >= 3:
            trimmed.append({"name": item[0], "pid": item[1], "ws_mib": item[2]})
    steps = []
    for st in rep.get("steps", []) or []:
        if isinstance(st, dict):
            steps.append({"name": st.get("name"), "ok": st.get("ok"), "detail": st.get("detail", "")})
        elif isinstance(st, (list, tuple)) and len(st) >= 3:
            steps.append({"name": st[0], "ok": bool(st[1]), "detail": str(st[2])})
    out = {
        "ok": bool(rep["ok"]) if "ok" in rep else (not rep.get("why")),
        "mode": mode,
        "deep": bool(rep.get("deep", False)),
        "dry_run": bool(rep.get("dry_run", False)),
        "platform": "windows" if IS_WIN else ("linux" if IS_LINUX else "macos" if IS_MAC else "other"),
        "before": before,
        "after": after,
        "gain_mib": rep.get("gain_mib"),
        "trimmed": trimmed,
        "steps": steps,
        "why": rep.get("why", ""),
        "fallback": rep.get("fallback", ""),
        "small": bool(rep.get("small", False)),
        "admin": bool(rep.get("admin", False)),
    }
    if out["gain_mib"] is None and before and after:
        out["gain_mib"] = after.get("avail", 0) - before.get("avail", 0)
    return out


def _windows_clean(mode: str, dry_run: bool, allow: tuple[str, ...] | list[str], min_mib: int,
                   deep: bool, protect_model: bool) -> dict[str, Any]:
    kr = _upstream_ram()
    if dry_run:
        rep = kr.safe_clean(allow=allow, min_mib=min_mib, dry_run=True)
        rep.setdefault("ok", True)
        rep.setdefault("mode", "safe")
        return rep
    if mode == "safe":
        return kr.safe_clean(allow=allow, min_mib=min_mib)
    if mode == "full":
        # smart_clean: elevated full clean when possible, else safe fallback
        return kr.smart_clean(deep=deep, allow=allow, min_mib=min_mib, protect_model=protect_model)
    if mode == "deep":
        if kr.is_admin():
            return kr.full_clean(deep=True, protect_model=protect_model, allow=allow, min_mib=min_mib)
        return kr.smart_clean(deep=True, allow=allow, min_mib=min_mib, protect_model=protect_model)
    raise ValueError(f"unknown mode {mode}")


def _linux_clean(mode: str, dry_run: bool, allow: tuple[str, ...] | list[str], min_mib: int) -> dict[str, Any]:
    before = status()
    rep: dict[str, Any] = {"before": before, "steps": [], "trimmed": [], "dry_run": dry_run,
                           "admin": before.get("admin", False), "mode": mode}
    if dry_run:
        plan = plan_clean(dry_run=True, allow=allow, min_mib=min_mib)
        rep["ok"] = True
        rep["plan"] = plan
        rep["trimmed"] = [(p["name"], p["pid"], p["ws_mib"]) for p in plan["trim"]]
        rep["after"] = before
        rep["gain_mib"] = 0
        return rep
    # 1. flush dirty pages (always allowed, analogous to flushing the modified list)
    try:
        r = subprocess.run(["sync"], timeout=30, capture_output=True)
        rep["steps"].append(("sync dirty pages", r.returncode == 0, "" if r.returncode == 0 else f"exit {r.returncode}"))
    except Exception as e:  # noqa: BLE001
        rep["steps"].append(("sync dirty pages", False, str(e)))
    if mode == "deep":
        if before.get("admin"):
            try:
                val = "1" if False else "3"
                Path("/proc/sys/vm/drop_caches").write_text(val + "\n")
                rep["steps"].append(("drop_caches", True, f"wrote {val} to /proc/sys/vm/drop_caches"))
            except Exception as e:  # noqa: BLE001
                rep["steps"].append(("drop_caches", False, str(e)))
        else:
            rep["steps"].append(("drop_caches", False, "needs root (e.g. sudo raptor ram clean --deep)"))
    elif mode == "safe":
        # Best-effort per-process page reclaim for our own processes on Linux: none exists
        # without ptrace or kernel support; the kernel already reclaims file-backed pages.
        plan = plan_clean(dry_run=True, allow=allow, min_mib=min_mib)
        rep["steps"].append(("reclaim", True,
                             "Linux reclaims file-backed pages automatically; only dirty pages were flushed"))
        rep["trimmed"] = [(p["name"], p["pid"], p["ws_mib"]) for p in plan["trim"]]
    time.sleep(0.5)
    rep["after"] = status()
    rep["gain_mib"] = rep["after"].get("avail", 0) - before.get("avail", 0)
    rep["ok"] = True
    return rep


def _mac_clean(mode: str, dry_run: bool, allow: tuple[str, ...] | list[str], min_mib: int) -> dict[str, Any]:
    before = status()
    rep: dict[str, Any] = {"before": before, "steps": [], "trimmed": [], "dry_run": dry_run,
                           "admin": False, "mode": mode}
    if not dry_run:
        r = subprocess.run(["sync"], timeout=30, capture_output=True)
        rep["steps"].append(("sync dirty pages", r.returncode == 0, ""))
        rep["steps"].append(("reclaim", True, "macOS reclaims memory automatically; no privileged purge attempted"))
    time.sleep(0.4)
    rep["after"] = status()
    rep["gain_mib"] = rep["after"].get("avail", 0) - before.get("avail", 0)
    rep["ok"] = True
    return rep


def clean(mode: str = "safe", dry_run: bool = False, allow: tuple[str, ...] | list[str] = (),
          min_mib: int = 16, deep: bool = False, protect_model: bool = False,
          log: bool = True) -> dict[str, Any]:
    """Clean memory. mode: safe (own apps), full (all users' apps; admin on Windows), deep (also standby/page cache)."""
    mode = mode if mode in ("safe", "full", "deep") else "safe"
    if dry_run:
        plan = plan_clean(dry_run=True, allow=allow, min_mib=min_mib)
        rep = {"ok": True, "mode": mode, "dry_run": True, "platform": status().get("platform"),
               "before": status(), "after": status(), "gain_mib": 0, "trimmed": [],
               "steps": [("dry-run", True, f"{len(plan['trim'])} processes, {plan['planned_mib']} MiB would be trimmed")],
               "plan": plan, "small": False}
        return rep
    if IS_WIN:
        raw = _windows_clean(mode, dry_run, allow, min_mib, deep or mode == "deep", protect_model)
    elif IS_LINUX:
        raw = _linux_clean(mode, dry_run, allow, min_mib)
    elif IS_MAC:
        raw = _mac_clean(mode, dry_run, allow, min_mib)
    else:
        raw = {"ok": False, "why": "RAM clean is not supported on this platform", "before": status(), "after": status()}
    rep = _summarize(raw, mode)
    if log:
        _log(rep)
    return rep


def reserve_advice(total_mib: int, available_mib: int, reserve_mib: int = 2560) -> dict[str, Any]:
    """How much of the available RAM is safe for an expert pool / spill."""
    free_for_models = max(0, available_mib - reserve_mib)
    return {
        "reserve_mib": reserve_mib,
        "available_mib": available_mib,
        "usable_mib": free_for_models,
        "tight": available_mib < reserve_mib,
        "low": available_mib < reserve_mib + 1024,
    }
