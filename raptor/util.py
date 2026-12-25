"""Small shared helpers: paths, terminal colours, formatting and subprocess calls."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MIB = 1 << 20
GIB = 1 << 30


def home_dir() -> Path:
    """Config/state home. Override with RAPTOR_HOME."""
    p = Path(os.environ.get("RAPTOR_HOME", str(Path.home() / ".raptor")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def sub(name: str) -> Path:
    p = home_dir() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def models_dir(override: str | None = None) -> Path:
    """Where local models live.

    Priority: --models-dir > RAPTOR_MODELS_DIR > ./local-models (if present, walking up from
    cwd) > <home>/models
    """
    if override:
        return Path(override).expanduser().resolve()
    env = os.environ.get("RAPTOR_MODELS_DIR")
    if env:
        return Path(env).expanduser().resolve()
    here = Path.cwd().resolve()
    for base in (here, *here.parents):
        cand = base / "local-models"
        if cand.is_dir():
            return cand
    return sub("models")


def models_roots(override: str | None = None) -> list[Path]:
    """Roots scanned for models (first is the writable default)."""
    roots: list[Path] = [models_dir(override)]
    env = os.environ.get("RAPTOR_MODELS_EXTRA", "")
    for extra in env.split(os.pathsep):
        if extra.strip():
            p = Path(extra).expanduser()
            if p.is_dir() and p not in roots:
                roots.append(p)
    # extra roots listed in the config file (`model_roots`: list of directories)
    try:
        from .config import load_config
        for extra in (load_config().get("model_roots") or []):
            p = Path(str(extra)).expanduser()
            if p.is_dir() and p not in roots:
                roots.append(p)
    except Exception:  # noqa: BLE001
        pass
    # workspace sibling folders when run from the model workspace
    base = models_dir(override).parent
    for name in ("agentic-coding", "coding", "cybersecurity", "general-and-summarization",
                 "image", "video", "sound", "qwen4-bundle"):
        cand = base / name
        if cand.is_dir() and cand not in roots:
            roots.append(cand)
    return roots


def which(name: str) -> str | None:
    """Like shutil.which but also checks .exe on Windows."""
    found = shutil.which(name)
    if found:
        return found
    if os.name == "nt" and not name.lower().endswith(".exe"):
        return shutil.which(name + ".exe")
    return None


def run_capture(cmd: list[str], timeout: float = 4.0) -> tuple[int, str, str]:
    """Run a command quickly and quietly. Returns (rc, stdout, stderr); rc=-1 on failure."""
    try:
        creation = 0
        if os.name == "nt":
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           creationflags=creation if os.name == "nt" else 0)
        return p.returncode, p.stdout or "", p.stderr or ""
    except Exception as e:  # noqa: BLE001
        return -1, "", str(e)


# ---------------------------------------------------------------- colours

_USE_COLOR = (
    sys.stdout.isatty()
    and os.environ.get("NO_COLOR") is None
    and os.environ.get("TERM") != "dumb"
)

_CODES = {
    "bold": "1", "dim": "2", "italic": "3", "underline": "4",
    "red": "31", "green": "32", "yellow": "33", "blue": "34",
    "magenta": "35", "cyan": "36", "white": "37", "grey": "90",
    "orange": "38;5;208", "amber": "38;5;214", "teal": "38;5;80",
    "mint": "38;5;114", "rose": "38;5;204", "steel": "38;5;67",
    "bgdark": "48;5;235",
}


def set_color(enabled: bool) -> None:
    global _USE_COLOR
    _USE_COLOR = bool(enabled)


def color_enabled() -> bool:
    return _USE_COLOR


def paint(text: str, *styles: str) -> str:
    """Wrap text in ANSI SGR styles when colour is enabled."""
    if not _USE_COLOR or not styles:
        return text
    codes = ";".join(_CODES.get(s, s) for s in styles)
    return f"\x1b[{codes}m{text}\x1b[0m"


# ---------------------------------------------------------------- formatting

def human_bytes(n: float | int | None) -> str:
    if n is None:
        return "—"
    n = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(n) < 1024 or unit == "TiB":
            if unit in ("B", "KiB", "MiB"):
                return f"{n:.0f} {unit}"
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TiB"


def gib(n_bytes: float | int | None) -> float:
    return 0.0 if not n_bytes else n_bytes / GIB


def bar(value: float, maximum: float, width: int = 22, fill: str = "amber", empty: str = "grey") -> str:
    maximum = max(maximum, 1e-9)
    frac = max(0.0, min(1.0, value / maximum))
    n = int(round(frac * width))
    return paint("█" * n, fill) + paint("░" * (width - n), empty, "dim")


def pct(v: float, total: float) -> str:
    if not total:
        return "0%"
    return f"{v / total * 100:.0f}%"


def table(rows: list[list[str]], headers: list[str] | None = None, gap: str = "  ") -> str:
    """Plain aligned table (ANSI in cells is tolerated when computing widths via strip_ansi)."""
    import re
    ansi = re.compile(r"\x1b\[[0-9;]*m")

    def width(s: str) -> int:
        return len(ansi.sub("", s))

    all_rows = ([headers] if headers else []) + rows
    if not all_rows:
        return ""
    cols = max(len(r) for r in all_rows)
    widths = [0] * cols
    for r in all_rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], width(str(c)))
    lines = []
    for r in all_rows:
        cells = []
        for i in range(cols):
            c = str(r[i]) if i < len(r) else ""
            pad = widths[i] - width(c)
            cells.append(c + " " * pad)
        lines.append(gap.join(cells).rstrip())
    if headers:
        line = gap.join("-" * w for w in widths)
        lines.insert(1, line)
    return "\n".join(lines)


def now() -> float:
    return time.perf_counter()


def write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return default


def short_path(p: str | Path, limit: int = 58) -> str:
    s = str(p)
    if len(s) <= limit:
        return s
    keep = limit - 1
    head = keep // 2
    return s[:head] + "…" + s[-(keep - head):]
