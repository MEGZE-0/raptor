"""`raptor doctor` - cross-platform health check and diagnostics.

Every check returns a Finding with status ok | info | warn | fail, a plain
explanation and a concrete fix when something is wrong. Checks never raise:
a broken probe becomes a "warn/fail" finding, not a crash.
"""
from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable

from .util import MIB, GIB, GIB as _G, human_bytes, which, run_capture, paint, bar, table
from .sysprobe import probe, Profile, IS_WIN, IS_LINUX, IS_MAC
from .config import Config

STATUS_ORDER = {"fail": 0, "warn": 1, "ok": 2, "info": 3}
STATUS_ICON = {"fail": "✖ FAIL", "warn": "▲ WARN", "ok": "✔ OK  ", "info": "ℹ INFO"}
STATUS_STYLE = {"fail": "red", "warn": "yellow", "ok": "green", "info": "steel"}
MIN_PY = (3, 10)


@dataclass
class Finding:
    id: str
    title: str
    status: str            # ok | info | warn | fail
    detail: str
    fix: str = ""
    category: str = "general"
    data: Any = None


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    profile: dict[str, Any] | None = None
    elapsed_ms: float = 0.0
    version: str = ""

    def counts(self) -> dict[str, int]:
        c = {"ok": 0, "warn": 0, "fail": 0, "info": 0}
        for f in self.findings:
            c[f.status] = c.get(f.status, 0) + 1
        return c

    def exit_code(self, strict: bool = False) -> int:
        c = self.counts()
        if c["fail"]:
            return 1
        if strict and c["warn"]:
            return 2
        return 0

    def to_dict(self) -> dict[str, Any]:
        return {"findings": [asdict(f) for f in self.findings], "profile": self.profile,
                "counts": self.counts(), "elapsed_ms": round(self.elapsed_ms, 1), "version": self.version}


def _safe(fn: Callable[[], Any]) -> tuple[bool, Any]:
    try:
        return True, fn()
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def _port_free(port: int, host: str = "127.0.0.1") -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.4)
    try:
        return s.connect_ex((host, port)) != 0
    except OSError:
        return True
    finally:
        s.close()


# ---------------------------------------------------------------- checks

def _check_python() -> list[Finding]:
    out = []
    ver = sys.version_info[:3]
    if ver >= MIN_PY:
        out.append(Finding("python", "Python runtime", "ok", f"Python {platform.python_version()} ({sys.executable})", category="runtime"))
    else:
        out.append(Finding("python", "Python runtime", "fail",
                           f"Python {platform.python_version()} is too old",
                           f"Install Python {MIN_PY[0]}.{MIN_PY[1]}+ or use the standalone binary build.", "runtime"))
    return out


def _check_deps() -> list[Finding]:
    out = []
    for mod, why, need in (
        ("psutil", "process list, RAM details, battery/power sensing", "recommended"),
        ("PIL", "clipboard image paste in the original chat UI", "optional"),
    ):
        try:
            m = __import__(mod)
            v = getattr(m, "__version__", "")
            out.append(Finding(f"dep-{mod}", f"Python package {mod}", "ok", f"installed {v}".strip(), category="runtime"))
        except Exception:  # noqa: BLE001
            status = "warn" if need == "recommended" else "info"
            out.append(Finding(f"dep-{mod}", f"Python package {mod}", status,
                               f"missing ({why})",
                               f"{sys.executable} -m pip install {mod}", "runtime"))
    return out


def _check_cpu(p: Profile) -> list[Finding]:
    out = []
    feat = []
    if p.cpu_avx2:
        feat.append("AVX2")
    if p.cpu_avx512:
        feat.append("AVX-512")
    name = p.cpu_name or platform.processor() or "unknown CPU"
    detail = f"{name} · {p.cpu_threads} threads"
    if feat:
        detail += " · " + " + ".join(feat)
    status = "ok"
    fix = ""
    if p.cpu_avx2 is False:
        status = "warn"
        detail += " · no AVX2"
        fix = "Prefer a CPU engine build without AVX2 requirements (or use the GPU build)."
    out.append(Finding("cpu", "CPU", status, detail, fix, "hardware"))
    return out


def _check_ram(p: Profile, cfg: Config) -> list[Finding]:
    out = []
    total_gb = p.ram_total_mb / 1024
    avail_gb = p.ram_available_mb / 1024
    reserve = int(cfg.data.get("ram", {}).get("reserve_mib", 2560))
    status = "ok"
    fix = ""
    if p.ram_total_mb <= 0:
        out.append(Finding("ram", "System RAM", "warn", "could not determine total RAM", "Install psutil for reliable RAM readings.", "memory"))
        return out
    if total_gb < 7.5:
        status, fix = "fail", "8 GB is the practical minimum for 7B-class GGUF models; use quantised 3–4B models or a bigger machine."
    elif total_gb < 15:
        status, fix = "warn", "16 GB is recommended for comfort; close browsers or run `raptor ram clean` before loading large models."
    detail = f"{total_gb:.1f} GB total, {avail_gb:.1f} GB available now (reserve {reserve / 1024:.1f} GB)"
    out.append(Finding("ram", "System RAM", status, detail, fix, "memory"))
    if p.ram_total_mb and p.ram_available_mb and p.ram_available_mb < reserve:
        out.append(Finding("ram-tight", "Free RAM", "warn",
                           f"only {p.ram_available_mb} MiB available, below the {reserve} MiB reserve",
                           "Close heavy apps, or run `raptor ram plan` / `raptor ram clean --safe` to see what can be freed.", "memory"))
    # page file / swap
    if IS_WIN and p.swap_total_mb <= 0:
        out.append(Finding("pagefile", "Page file", "warn", "no page file reported",
                           "Keep a system-managed page file (needed for mmap of models bigger than RAM).", "memory"))
    elif p.swap_total_mb > 0:
        out.append(Finding("swap", "Swap / page file", "ok",
                           f"{p.swap_total_mb / 1024:.1f} GB total, {p.swap_used_mb / 1024:.1f} GB used", category="memory"))
    elif IS_LINUX:
        out.append(Finding("swap", "Swap", "warn", "no swap enabled",
                           "mmap of models larger than RAM relies on swap/page cache; enable zram or a swap file.", "memory"))
    return out


def _check_gpu(p: Profile) -> list[Finding]:
    out = []
    if not p.gpus:
        out.append(Finding("gpu", "GPU", "warn", "no GPU detected (CPU-only mode)",
                           "Install the vendor driver. NVIDIA needs nvidia-smi in PATH; AMD/Intel on Linux need the amdgpu/i915 drivers.", "gpu"))
        return out
    for i, g in enumerate(p.gpus):
        name = f"gpu-{i}"
        title = "GPU" if i == 0 else f"GPU {i}"
        if g.vendor in ("nvidia", "amd") and not g.unified:
            if g.driver:
                # NVIDIA driver 570+ is recommended for recent llama.cpp CUDA builds
                status, fix = "ok", ""
                try:
                    major = int(str(g.driver).split(".")[0])
                    if g.vendor == "nvidia" and major < 535:
                        status = "warn"
                        fix = "Driver older than 535: update NVIDIA driver for current CUDA/Vulkan builds."
                except ValueError:
                    pass
                # numerically compare dotted versions too (621.24 style)
                if g.vendor == "nvidia" and status == "ok":
                    try:
                        parts = [int(x) for x in str(g.driver).split(".")[:2]]
                        if len(parts) == 2 and (parts[0], parts[1]) < (535, 0):
                            status = "warn"
                            fix = "Driver older than 535: update NVIDIA driver for current CUDA/Vulkan builds."
                    except ValueError:
                        pass
                detail = f"{g.name} · {g.vram_gib or '?'} GB VRAM"
                if g.free_mb is not None:
                    detail += f" ({g.free_mb / 1024:.1f} GB free) · driver {g.driver}"
                out.append(Finding(name, title, status, detail, fix, "gpu", data=g.to_dict()))
            else:
                detail = f"{g.name} · {g.vram_gib or '?'} GB VRAM"
                if g.bandwidth_gbs:
                    detail += f" · est. {g.bandwidth_gbs:.0f} GB/s"
                status = "ok" if g.vram_mb and g.vram_mb >= 6000 else "warn"
                fix = "" if status == "ok" else "Less than 6 GB VRAM: stick to small or CPU-mixed models; see `raptor fit`."
                out.append(Finding(name, title, status, detail, fix, "gpu", data=g.to_dict()))
            # NVIDIA: verify driver/library state with nvidia-smi details already captured
        else:
            out.append(Finding(name, title, "info",
                               f"{g.name} · {g.vram_gib or '?'} GB usable"
                               + (" · unified memory" if g.unified else " · integrated / display"),
                               category="gpu", data=g.to_dict()))
    # digit check on primary GPU nvidia
    g = p.gpu
    if g and g.vendor == "nvidia" and (g.vram_mb or 0) >= 6000:
        if p.ram_total_mb and p.ram_total_mb < 16384 and (g.vram_mb or 0) > p.ram_total_mb * 0.5:
            out.append(Finding("gpu-ram-balance", "VRAM/RAM balance", "info",
                               "GPU VRAM is large compared with system RAM; KV cache and mmap still need RAM headroom.", category="gpu"))
    return out


def _check_disk(p: Profile) -> list[Finding]:
    out = []
    if p.disk_free_gb is None:
        out.append(Finding("disk", "Model disk", "warn", f"could not stat {p.disk_path or 'disk'}", category="storage"))
        return out
    kind = (p.disk_kind or "unknown")
    status = "ok"
    fix = ""
    if p.disk_free_gb < 10:
        status, fix = "warn", "Less than 10 GB free: models, KV caches and downloaded GGUFs need room."
    detail = f"{p.disk_path}: {p.disk_free_gb:.0f} GB free of {p.disk_total_gb:.0f} GB · {kind}"
    if kind.upper() in ("HDD", "USB-HDD") or kind.startswith("USB"):
        if status == "ok":
            status = "info"
        detail += " (external/USB: slow for mmap-streamed models)"
        fix = fix or "Move models that exceed VRAM+RAM to an internal NVMe SSD to avoid USB/HDD streaming speed."
    out.append(Finding("disk", "Model disk", status, detail, fix, "storage"))
    return out


def _check_disk_speed(p: Profile, mb: int = 64) -> list[Finding]:
    """Measure real sequential + random 2 MiB read speed of the model disk and persist it for the planner."""
    from . import diskbench
    target = p.disk_path or str(os.getcwd())
    try:
        rec = diskbench.measure(target, mb=mb)
    except Exception as e:  # noqa: BLE001
        return [Finding("disk-speed", "Model disk speed", "warn", f"could not measure {target}: {e}",
                        "Pick another folder in the config or run `raptor doctor --disk` from the drive that holds models.",
                        "storage")]
    seq = rec.get("seq_mbs") or 0.0
    rnd = rec.get("rand_mbs") or 0.0
    status = "ok"
    fix = ""
    if seq and seq < 120:
        status = "warn"
        fix = "Slow reads: models streamed from this disk for mmap placement will generate very slowly. Prefer GPU/RAM fits or a faster disk."
    elif seq and seq < 400:
        status = "info"
    detail = (f"{target}: {seq:.0f} MB/s sequential, {rnd:.0f} MB/s random 2 MiB reads "
              f"({rec.get('method', '?')}, {rec.get('size_mb')} MiB test file); saved for the planner")
    return [Finding("disk-speed", "Model disk speed", status, detail, fix, "storage")]


def _check_engines(cfg: Config) -> list[Finding]:
    from . import engines as eng
    out = []
    ok, lst = _safe(lambda: eng.engines(cfg.get("engine_dir") or None))
    if not ok:
        out.append(Finding("engine", "Inference engine", "fail", f"discovery failed: {lst}",
                           "Set RAPTOR_ENGINE_DIR to the folder containing llama-server.", "engine"))
        return out
    with_server = [e for e in lst if e.server]
    if not with_server:
        out.append(Finding("engine", "Inference engine", "fail",
                           "no llama-server binary found",
                           "Point RAPTOR_ENGINE_DIR at a llama.cpp build (llama-server[.exe]) or add it to PATH. "
                           "See `raptor engines` for searched locations.", "engine"))
        return out
    e = with_server[0]
    ver = e.version() or "unknown version"
    out.append(Finding("engine", "Inference engine", "ok", f"{e.dir} · {ver} · {len(with_server)} installation(s)",
                       category="engine", data={"dir": str(e.dir), "version": ver, "name": e.name}))
    others = with_server[1:]
    if others:
        out.append(Finding("engine-alt", "Other engines", "info",
                           "; ".join(str(o.dir) for o in others), category="engine"))
    ok2, res2 = _safe(lambda: eng.list_devices(e))
    if ok2 and res2 and res2[0] and res2[1]:
        devs = res2[1]
        joined = " | ".join(str(d) for d in devs[:6])
        gpu_seen = any(("cuda" in d.lower() or "vulkan" in d.lower() or "metal" in d.lower() or "hip" in d.lower() or "rocm" in d.lower()) for d in devs)
        out.append(Finding("engine-devices", "Engine devices", "ok" if gpu_seen else "info",
                           joined[:400], category="engine"))
    else:
        out.append(Finding("engine-devices", "Engine devices", "info",
                           "engine did not list devices (this is normal for some CPU-only builds)", category="engine"))
    # missing companions
    missing = [b for b in ("llama-bench", "llama-quantize", "llama-gguf-split") if not e.binary(b)]
    if missing:
        out.append(Finding("engine-tools", "Engine helper tools", "info",
                           "missing: " + ", ".join(missing), category="engine"))
    return out


def _check_models(cfg: Config) -> list[Finding]:
    from .gguf import scan_models, GGUFError, read_metadata
    out = []
    ok, models = _safe(lambda: scan_models())
    if not ok:
        out.append(Finding("models", "Model scan", "warn", f"scan failed: {models}", category="models"))
        return out
    if not models:
        out.append(Finding("models", "Local models", "warn", "no GGUF / safetensors files found",
                           "Put models under ./local-models, ~/.raptor/models, or set RAPTOR_MODELS_DIR.", "models"))
        return out
    total_gb = sum(m.size_gib for m in models)
    out.append(Finding("models", "Local models", "ok", f"{len(models)} files / {total_gb:.1f} GB across scanned roots",
                       category="models", data={"count": len(models), "total_gib": round(total_gb, 2)}))
    # corrupt or unreadable GGUF
    bad = []
    zero = []
    checked = 0
    for m in models:
        if m.kind != "gguf":
            continue
        for s in m.shards or [m.path]:
            try:
                sz = os.path.getsize(s)
            except OSError:
                sz = -1
            if sz == 0:
                zero.append(Path(s).name)
            if sz < 24 and sz >= 0:
                bad.append(Path(s).name)
        checked += 1
        # header was cached; re-verify only the primary if it was flagged empty
    if zero:
        out.append(Finding("models-zero", "Empty model files", "warn",
                           f"{len(zero)} zero-byte file(s): " + ", ".join(zero[:5]),
                           "Delete or re-download the incomplete files.", "models"))
    if bad:
        out.append(Finding("models-bad", "Corrupt GGUF headers", "fail",
                           f"{len(bad)} file(s) too small to be GGUF: " + ", ".join(bad[:5]),
                           "Re-download these files.", "models"))
    # orphan companions
    mmproj = [m for m in models if m.special == "companion" and "mmproj" in os.path.basename(m.path).lower()]
    if mmproj and not any(m.category in ("vision",) for m in models):
        out.append(Finding("models-orphan", "Companion projector files", "warn",
                           f"{len(mmproj)} mmproj projector(s) without a vision-language main model",
                           "A projector (mmproj) only works together with its matching vision model.", "models"))
    return out


def _is_raptor_dashboard(port: int) -> bool:
    """True when a RAPTOR dashboard answers /api/health on this port."""
    try:
        from . import APP_NAME, server as srv
        code, data = srv.http_json(f"http://127.0.0.1:{port}/api/health", timeout=0.8)
        return code == 200 and isinstance(data, dict) and data.get("app") in (APP_NAME, "raptor")
    except Exception:  # noqa: BLE001
        return False


def _check_ports(cfg: Config) -> list[Finding]:
    out = []
    own_dash = os.environ.get("RAPTOR_OWN_DASHBOARD_PORT") or ""
    try:
        from . import server as srv
        srv_st = srv.status()
    except Exception:  # noqa: BLE001
        srv_st = {}
    for key, label in (("port", "API server port"), ("dashboard_port", "Dashboard port")):
        port = int(cfg.get(key) or 8080)
        if _port_free(port):
            out.append(Finding(f"port-{key}", label, "ok", f"{port} is free", category="network"))
        elif key == "dashboard_port" and own_dash == str(port):
            out.append(Finding(f"port-{key}", label, "ok", f"{port} is serving this dashboard", category="network"))
        elif key == "port" and srv_st.get("running") and int(srv_st.get("port") or 0) == port:
            out.append(Finding(f"port-{key}", label, "ok", f"{port} is used by the managed model server ({srv_st.get('model')})", category="network"))
        elif key == "dashboard_port" and _is_raptor_dashboard(port):
            out.append(Finding(f"port-{key}", label, "ok", f"{port} is serving a RAPTOR dashboard", category="network"))
        else:
            out.append(Finding(f"port-{key}", label, "warn", f"{port} is already in use",
                               f"Change `{key}` in {Path.home() / '.raptor' / 'config.json'} or stop the process using it.",
                               "network"))
    return out


def _check_power(p: Profile) -> list[Finding]:
    out = []
    if p.battery_percent is not None and p.on_ac is not None:
        if p.on_ac:
            out.append(Finding("power", "Power", "ok", f"on AC ({p.battery_percent:.0f}% battery)", category="power"))
        elif p.battery_percent < 25:
            out.append(Finding("power", "Power", "warn", f"on battery at {p.battery_percent:.0f}%",
                               "Plug in before launching a model; laptops throttle GPU and CPU on battery.", "power"))
        else:
            out.append(Finding("power", "Power", "info", f"on battery ({p.battery_percent:.0f}%)",
                               "Plug in for full GPU performance.", "power"))
    if IS_WIN:
        ok, res = _safe(lambda: run_capture(["powercfg", "/getactivescheme"], 3))
        if ok and res[0] == 0 and res[1].strip():
            scheme = res[1].strip()
            low = scheme.lower()
            # Professional workstations / High performance / Ultimate Performance good; Balanced/Power saver warn
            if "power saver" in low:
                out.append(Finding("power-plan", "Windows power plan", "warn", scheme,
                                   "Switch to Balanced or High performance: power saver limits CPU/GPU clocks.", "power"))
            else:
                out.append(Finding("power-plan", "Windows power plan", "info", scheme, category="power"))
    return out


def _check_env(cfg: Config) -> list[Finding]:
    out = []
    for k in ("RAPTOR_HOME", "RAPTOR_MODELS_DIR", "RAPTOR_ENGINE_DIR", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        v = os.environ.get(k)
        if v:
            shown = ("set (" + str(len(v)) + " chars)") if "TOKEN" in k else v
            out.append(Finding(f"env-{k.lower()}", f"Environment {k}", "info", shown, category="config"))
    return out


def _check_admin(p: Profile) -> list[Finding]:
    if p.admin is None:
        return []
    if p.admin:
        return [Finding("admin", "Privileges", "info", "running with administrator/root rights", category="runtime")]
    return [Finding("admin", "Privileges", "info", "standard user (fine for inference; deep RAM clean will prompt for elevation / sudo)",
                    category="runtime")]


def _check_config(cfg: Config) -> list[Finding]:
    out = []
    if cfg.warnings:
        out.append(Finding("config", "Configuration", "warn", "; ".join(cfg.warnings),
                           "Fix the listed keys in ~/.raptor/config.json", "config"))
    else:
        out.append(Finding("config", "Configuration", "ok", "valid (or default)", category="config"))
    return out


def _check_recommendations(p: Profile) -> list[Finding]:
    """Cross-cutting advice from the planner for this machine."""
    out = []
    from .gguf import scan_models, auto_pick
    from .planner import plan_for_model
    ok, models = _safe(lambda: scan_models())
    if not ok or not models:
        return out
    pick = auto_pick(models)
    if pick:
        plan = plan_for_model(pick, p, 8192, "q8")
        status = "ok" if plan["placement"] == "gpu" else ("warn" if plan["placement"] in ("hybrid", "mmap") else "info")
        out.append(Finding("pick", "Recommended default model", status,
                           f"{pick.name} ({pick.size_gib:.1f} GB) → {plan['placement']} · {plan['speed_label']} · {plan['verdict']}",
                           category="recommendation"))
    risky = []
    vram_gb = p.vram_mb / 1024
    ram_gb = p.ram_total_mb / 1024
    for m in models:
        if m.category not in ("llm", "security", "vision"):
            continue
        if m.size_gib > vram_gb + ram_gb * 0.75 and m.size_gib > 12:
            risky.append(f"{m.name} ({m.size_gib:.1f} GB)")
    if risky:
        out.append(Finding("risky", "Models likely to thrash", "info",
                           f"{len(risky)} large model(s) exceed comfortable VRAM+RAM: " + "; ".join(risky[:4]),
                           "Use mmap on an NVMe SSD with a page file/swap, or pick a smaller quant.", "recommendation"))
        kind = (p.disk_kind or "").lower()
        if "usb" in kind or "hdd" in kind:
            out.append(Finding("disk-mmap", "Slow disk for oversized models", "warn",
                               f"model disk is {p.disk_kind}: mmap-streamed models will be limited to disk speed",
                               "Move models larger than VRAM+RAM to an internal NVMe SSD, or use a smaller quantisation.",
                               "recommendation"))
    return out


# ---------------------------------------------------------------- runner

def run_doctor(cfg: Config | None = None, quick: bool = False, disk: bool = False,
               disk_mb: int = 64) -> Report:
    from . import __version__
    t0 = time.perf_counter()
    cfg = cfg or Config()
    rep = Report(version=__version__)
    ok, p = _safe(lambda: probe())
    if not ok or not isinstance(p, Profile):
        rep.findings.append(Finding("probe", "Hardware probe", "fail", f"probe failed: {p}",
                                    "Install psutil and re-run; report this if it persists.", "hardware"))
        p = Profile(os_name=platform.system(), arch=platform.machine(), python=platform.python_version())
    rep.profile = p.to_dict()
    groups: list[tuple[str, Callable[[], list[Finding]]]] = [
        ("runtime", lambda: _check_python() + _check_deps() + _check_admin(p) + _check_config(cfg)),
        ("hardware", lambda: _check_cpu(p) + _check_ram(p, cfg) + _check_gpu(p) + _check_disk(p)),
        ("engine", lambda: _check_engines(cfg)),
        ("models", lambda: _check_models(cfg)),
        ("network", lambda: _check_ports(cfg)),
        ("power", lambda: _check_power(p)),
        ("config", lambda: _check_env(cfg)),
    ]
    if disk:
        groups.append(("storage", lambda: _check_disk_speed(p, mb=disk_mb)))
    if not quick:
        groups.append(("recommendation", lambda: _check_recommendations(p)))
    for cat, fn in groups:
        ok2, res = _safe(fn)
        if ok2:
            rep.findings.extend(res)
        else:
            rep.findings.append(Finding(f"crash-{cat}", f"{cat} checks", "fail", f"check crashed: {res}",
                                        "Please report this with `raptor doctor --json`.", cat))
    rep.findings.sort(key=lambda f: (STATUS_ORDER.get(f.status, 9), f.category, f.id))
    rep.elapsed_ms = (time.perf_counter() - t0) * 1000
    return rep


def render_report(rep: Report, verbose: bool = False, use_color: bool = True) -> str:
    c = rep.counts()
    lines: list[str] = []
    head = f"RAPTOR {rep.version} — doctor"
    lines.append(paint(head, "bold", "amber"))
    if rep.profile:
        pr = rep.profile
        gpu = pr.get("gpu") or {}
        lines.append(paint(
            f"{pr.get('os_name', '?')} {pr.get('os_version', '')} · {pr.get('cpu_name', '?')[:48]} · "
            f"{pr.get('ram_total_gb', 0):.1f} GB RAM · {gpu.get('name', 'no GPU')}"
            + (f" ({pr.get('vram_gib', 0):.1f} GB VRAM)" if pr.get("vram_gib") else ""),
            "dim"))
    lines.append("")
    cur_cat = None
    cat_order = ["runtime", "hardware", "memory", "gpu", "storage", "engine", "models", "network",
                 "power", "config", "recommendation", "general"]
    cat_titles = {"runtime": "Runtime", "hardware": "Hardware", "memory": "Memory", "gpu": "GPU", "storage": "Storage",
                  "engine": "Engine", "models": "Models", "network": "Network", "power": "Power", "config": "Configuration",
                  "recommendation": "Recommendation", "general": "General"}

    def cat_rank(c: str) -> int:
        return cat_order.index(c) if c in cat_order else len(cat_order)

    ordered = sorted(rep.findings, key=lambda f: (cat_rank(f.category), STATUS_ORDER.get(f.status, 9), f.id))
    for f in ordered:
        if f.category != cur_cat:
            cur_cat = f.category
            lines.append(paint(cat_titles.get(cur_cat, cur_cat.title()), "bold", "steel"))
        if f.status == "info" and not verbose and cur_cat == "config":
            continue
        tag = paint(STATUS_ICON.get(f.status, f.status), *( [STATUS_STYLE.get(f.status, "white")] if use_color else [] ))
        # paint() already no-ops when colour disabled globally; for use_color False we pass raw label
        if not use_color:
            tag = STATUS_ICON.get(f.status, f.status)
        lines.append(f"  {tag}  {f.title}: {f.detail}")
        if f.fix and f.status in ("warn", "fail"):
            lines.append(paint(f"          → {f.fix}", "dim"))
    lines.append("")
    summary = (paint(f" {c['fail']} failed ", "bold", "red", "bgdark") if c["fail"] else paint(" 0 failed ", "green"))
    summary += "  " + (paint(f" {c['warn']} warnings ", "bold", "yellow", "bgdark") if c["warn"] else paint(" 0 warnings ", "green"))
    summary += "  " + paint(f" {c['ok']} ok ", "green") + "  " + paint(f" {c['info']} info ", "steel")
    summary += paint(f"   ({rep.elapsed_ms:.0f} ms)", "dim")
    lines.append(summary)
    return "\n".join(lines)
