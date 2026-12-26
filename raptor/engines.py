"""Engine discovery: find llama.cpp binaries (llama-server, llama-cli, ...).

Search order:
  1. $RAPTOR_ENGINE_DIR (or config engine_dir)
  2. <workspace>/engines/* (each subdirectory containing llama-server[.exe])
  3. <repo>/engines, <repo>/bin
  4. PATH
  5. platform install locations (last resort)

Every result carries the engine directory so child processes get the right PATH
for bundled DLLs / shared libraries on both Windows and Linux.
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from .util import which, run_capture, home_dir

IS_WIN = os.name == "nt"
EXE = ".exe" if IS_WIN else ""

ENGINE_BINARIES = (
    "llama-server", "llama-cli", "llama-completion", "llama-bench", "llama-perplexity",
    "llama-quantize", "llama-gguf-split", "llama-imatrix", "llama-mtmd-cli", "llama-tokenize",
    "llama-fit-params", "llama-tts", "llama-embedding", "llama-batched-bench", "ggml-rpc-server",
)

_ENGINE_MARKERS = ("llama-server", "llama-cli", "llama-bench")
_version_cache: dict[str, str] = {}

BACKEND_RANK = {
    "cuda": 0,
    "rocm": 1,
    "hip": 1,
    "vulkan": 2,
    "metal": 3,
    "sycl": 4,
    "cpu": 5,
}


def detect_backend(name: str, engine_dir: Path | None = None) -> str:
    """Detect engine backend from folder/engine name and bundled shared libraries."""
    hay = name.lower()
    if engine_dir is not None:
        hay += " " + str(engine_dir).lower()
        try:
            for p in engine_dir.iterdir():
                if p.is_file():
                    hay += " " + p.name.lower()
        except OSError:
            pass
    if any(k in hay for k in ("cuda", "cublas", "cudart")):
        return "cuda"
    if any(k in hay for k in ("rocm", "hip", "rocblas")):
        return "rocm"
    if "vulkan" in hay:
        return "vulkan"
    if "metal" in hay:
        return "metal"
    if "sycl" in hay or "oneapi" in hay:
        return "sycl"
    return "cpu"


def _version_key(ver: str) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", ver or "")]
    return tuple(nums) if nums else (0,)


@dataclass
class Engine:
    dir: Path
    name: str   # e.g. "llama-vulkan"
    source: str  # "env" | "workspace" | "path" | "install"

    def binary(self, tool: str) -> Path | None:
        base = tool[:-4] if tool.lower().endswith(".exe") else tool
        p = self.dir / (base + EXE)
        if p.is_file():
            return p
        p2 = self.dir / (base + ".exe")
        return p2 if p2.is_file() else None

    @property
    def server(self) -> Path | None:
        return self.binary("llama-server")

    def binaries(self) -> dict[str, Path]:
        out: dict[str, Path] = {}
        for b in ENGINE_BINARIES:
            p = self.binary(b)
            if p:
                out[b] = p
        return out

    def version(self) -> str:
        return engine_version(self.server) if self.server else ""

    @property
    def backend(self) -> str:
        return detect_backend(self.name, self.dir)

    @property
    def backend_rank(self) -> int:
        return BACKEND_RANK.get(self.backend, 6)

    def env(self) -> dict[str, str]:
        e = os.environ.copy()
        e["PATH"] = str(self.dir) + os.pathsep + e.get("PATH", "")
        if not IS_WIN:
            ld = e.get("LD_LIBRARY_PATH", "")
            e["LD_LIBRARY_PATH"] = str(self.dir) + (os.pathsep + ld if ld else "")
        return e


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _workspace_engines_dir() -> Path | None:
    """Look for an `engines` folder near the working directory, the repo, or the models folder."""
    cwd = Path.cwd().resolve()
    bases: list[Path] = [cwd, *list(cwd.parents)[:4], _repo_root().parent, _repo_root()]
    try:
        from .util import models_dir
        md = models_dir()
        bases += [md.parent, md]
    except Exception:  # noqa: BLE001
        pass
    seen: set[Path] = set()
    for base in bases:
        if base in seen:
            continue
        seen.add(base)
        cand = base / "engines"
        if cand.is_dir():
            return cand
    return None


def _has_marker(d: Path) -> bool:
    return any((d / (m + EXE)).is_file() or (d / (m + ".exe")).is_file() for m in _ENGINE_MARKERS)


def _scan_dir(root: Path, source: str, out: list[Engine]) -> None:
    """Add root itself (if it holds llama binaries) and any immediate subdirectories that do."""
    if not root.is_dir():
        return
    if _has_marker(root):
        out.append(Engine(root, root.name or "engine", source))
    try:
        children = sorted((c for c in root.iterdir() if c.is_dir()), key=lambda p: p.name.lower())
    except OSError:
        return
    for sub in children:
        if sub.name in ("__pycache__", ".git", "models", "model"):
            continue
        if _has_marker(sub):
            out.append(Engine(sub, sub.name, source))
        # some release zips nest one more level (llama-b1234/llama-vulkan)
        if len(sub.name) > 0:
            try:
                for sub2 in sorted(sub.iterdir()):
                    if sub2.is_dir() and _has_marker(sub2):
                        out.append(Engine(sub2, f"{sub.name}/{sub2.name}", source))
            except OSError:
                pass


def engines(preferred_dir: str | None = None) -> list[Engine]:
    out: list[Engine] = []
    seen: set[str] = set()

    def add(e: Engine) -> None:
        key = str(e.dir.resolve()).lower()
        if key not in seen:
            seen.add(key)
            out.append(e)

    # 1. explicit
    cand = preferred_dir or os.environ.get("RAPTOR_ENGINE_DIR") or ""
    if cand:
        for e in _collect(cand, "env"):
            add(e)
    # 2. workspace engines
    wdir = _workspace_engines_dir()
    if wdir:
        tmp: list[Engine] = []
        _scan_dir(wdir, "workspace", tmp)
        for e in tmp:
            add(e)
    # 3. repo engines / bin / .venv bin
    for d in (_repo_root() / "engines", _repo_root() / "bin"):
        tmp = []
        _scan_dir(d, "repo", tmp)
        for e in tmp:
            add(e)
    # 4. PATH
    found = which("llama-server")
    if found:
        add(Engine(Path(found).resolve().parent, "PATH", "path"))
    # 5. install locations (last resort)
    for d in _install_dirs():
        tmp = []
        _scan_dir(d, "install", tmp)
        for e in tmp:
            add(e)
    return out


def _collect(cand: str, source: str) -> list[Engine]:
    p = Path(cand).expanduser()
    if p.is_file():
        # pointed to a binary directly
        p = p.parent
    if not p.is_absolute():
        # relative to cwd first, then workspace
        for base in (Path.cwd(), _repo_root(), _repo_root().parent):
            if (base / p).is_dir():
                p = (base / p).resolve()
                break
        else:
            return []
    tmp: list[Engine] = []
    _scan_dir(p, source, tmp)
    return tmp


def _install_dirs() -> list[Path]:
    dirs: list[Path] = []
    if IS_WIN:
        local = os.environ.get("LOCALAPPDATA")
        if local:
            dirs.append(Path(local) / "Programs" / "KineT-rex")
        dirs.append(Path.home() / ".kinetrex")
    else:
        dirs += [Path.home() / ".local" / "share" / "kinetrex", Path.home() / ".kinetrex",
                 Path("/opt/kinetrex")]
    return dirs


def discover_engines(preferred_dir: str | None = None) -> list[Engine]:
    return engines(preferred_dir)


def primary_engine(preferred_dir: str | None = None) -> Engine | None:
    """Best engine: one that has llama-server, preferring GPU backends and newer versions."""
    candidates = [e for e in engines(preferred_dir) if e.server]
    if not candidates:
        return None
    source_rank = {"env": 0, "workspace": 1, "repo": 2, "path": 3, "install": 4}
    return min(
        candidates,
        key=lambda e: (
            0 if e.source == "env" else 1,
            e.backend_rank,
            tuple(-x for x in _version_key(e.version())),
            source_rank.get(e.source, 9),
        ),
    )


def engine_version(server: Path | None) -> str:
    if not server or not Path(server).is_file():
        return ""
    key = str(server)
    if key in _version_cache:
        return _version_cache[key]
    ver = ""
    rc, out, err = run_capture([str(server), "--version"], 5)
    text = (out or "") + "\n" + (err or "")
    m = re.search(r"version:\s*(\S+)", text)
    if m:
        ver = m.group(1)
    else:
        m = re.search(r"llama\.cpp[^\n]*?b(\d+)", text)
        if m:
            ver = "b" + m.group(1)
        else:
            first = next((l.strip() for l in text.splitlines() if l.strip()), "")
            ver = first[:80]
    _version_cache[key] = ver
    return ver


def list_devices(engine: Engine, timeout: float = 6.0) -> tuple[bool, list[str]]:
    """Run `llama-server --list-devices` and return (ok, device lines)."""
    if not engine.server:
        return False, []
    rc, out, err = run_capture([str(engine.server), "--list-devices"], timeout)
    lines = [l.strip() for l in ((out or "") + "\n" + (err or "")).splitlines() if l.strip()]
    devs = [l for l in lines if re.search(r"(CUDA|Vulkan|Metal|SYCL|HIP|ROCm|CPU|OpenCL|device)", l, re.I)]
    # first run on Windows sometimes prints only "Available devices:" header
    ok = rc == 0 or bool(devs)
    return ok, (devs or lines[:8])


def fit_params(engine: Engine | None, model_path: Path | str, ctx: int = 8192, kv: str = "q8",
               timeout: float = 8.0) -> dict | None:
    """Probe `llama-fit-params` when present; returns parsed fit dict or None on unavailable/failure."""
    if not engine:
        return None
    bin_path = engine.binary("llama-fit-params")
    if not bin_path or not Path(model_path).is_file():
        return None
    kv_arg = "q8_0" if kv in ("q8", "q8_0", "lowloss", "q8_q4") else ("q4_0" if kv in ("q4", "q4_0") else kv)
    cmd = [str(bin_path), "-m", str(model_path), "-c", str(int(ctx)), "-ctk", kv_arg, "-ctv", kv_arg]
    try:
        rc, out, err = run_capture(cmd, timeout)
    except Exception:  # noqa: BLE001
        return None
    if rc != 0:
        return None
    text = (out or "") + "\n" + (err or "")
    res: dict[str, object] = {"raw": text.strip()}
    m_ngl = re.search(r"(?:-ngl|--gpu-layers)\s+(\d+)", text)
    if m_ngl:
        res["gpu_layers"] = int(m_ngl.group(1))
    m_ctx = re.search(r"(?:-c|--ctx-size)\s+(\d+)", text)
    if m_ctx:
        res["ctx"] = int(m_ctx.group(1))
    return res if ("gpu_layers" in res or "ctx" in res) else None
