"""Pure-stdlib terminal UI engine for RAPTOR (Windows-10+ VT & cp1252-safe)."""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from typing import Any, TextIO

from . import brand

_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
_STD_OUTPUT_HANDLE = -11
_STD_ERROR_HANDLE = -12
_VT_ENABLED: bool | None = None


def is_tty(stream: TextIO | None = None) -> bool:
    """Return True if *stream* (default ``sys.stdout``) is an interactive TTY."""
    s = sys.stdout if stream is None else stream
    try:
        return bool(s.isatty())
    except Exception:
        return False


def enable_vt() -> bool:
    """Enable Windows-10+ Virtual Terminal processing on stdout/stderr when needed."""
    global _VT_ENABLED
    if os.name != "nt":
        _VT_ENABLED = is_tty(sys.stdout) or is_tty(sys.stderr)
        return _VT_ENABLED
    try:
        import ctypes
        import ctypes.wintypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        ok_any = False
        for handle_id in (_STD_OUTPUT_HANDLE, _STD_ERROR_HANDLE):
            handle = kernel32.GetStdHandle(handle_id)
            if not handle or handle == -1:
                continue
            mode = ctypes.wintypes.DWORD()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                new_mode = mode.value | _ENABLE_VIRTUAL_TERMINAL_PROCESSING
                if kernel32.SetConsoleMode(handle, new_mode):
                    ok_any = True
                elif mode.value & _ENABLE_VIRTUAL_TERMINAL_PROCESSING:
                    ok_any = True
        _VT_ENABLED = ok_any
        return ok_any
    except Exception:
        _VT_ENABLED = False
        return False


def supports_color(stream: TextIO | None = None) -> bool:
    """Return True if 24-bit ANSI color output should be used on *stream*."""
    if os.environ.get("NO_COLOR", "") != "":
        return False
    force = os.environ.get("FORCE_COLOR", "") or os.environ.get("CLICOLOR_FORCE", "")
    if force and force != "0":
        return True
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    s = sys.stdout if stream is None else stream
    if not is_tty(s):
        return False
    if os.name == "nt":
        if os.environ.get("WT_SESSION") or os.environ.get("TERM_PROGRAM") or os.environ.get("ANSICON"):
            return True
        if _VT_ENABLED is None:
            enable_vt()
        return bool(_VT_ENABLED)
    return True


def supports_unicode(stream: TextIO | None = None) -> bool:
    """Return True if *stream*'s encoding can represent box-drawing & block chars."""
    s = sys.stdout if stream is None else stream
    enc = getattr(s, "encoding", None) or "utf-8"
    try:
        "\u256d\u2500\u2502\u2570\u2588\u2591\u2580\u2584\u280b".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def _no_anim_env() -> bool:
    return os.environ.get("RAPTOR_NO_ANIM", "").strip().lower() in ("1", "true", "yes", "on")


def _hex_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _fg(hex_color: str) -> str:
    r, g, b = _hex_rgb(hex_color)
    return f"\x1b[38;2;{r};{g};{b}m"


def _lerp_hex(c1: str, c2: str, t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_rgb(c1)
    r2, g2, b2 = _hex_rgb(c2)
    return (
        round(r1 + (r2 - r1) * t),
        round(g1 + (g2 - g1) * t),
        round(b1 + (b2 - b1) * t),
    )


def _shimmer_text(text: str, frame: int) -> str:
    """Apply a sweeping Ghost Rider truecolor shimmer across *text* for *frame*."""
    if not text or not supports_color():
        return text
    stops = ("#FF4826", "#FF6E1F", "#FFA13A", "#FFE27A", "#FFF6E0", "#FFE27A", "#FFA13A", "#FF6E1F")
    n_stops = len(stops)
    n = len(text)
    phase = (frame * 0.45) % n_stops
    parts: list[str] = []
    for idx, ch in enumerate(text):
        pos = (phase - idx * 0.55) % n_stops
        i0 = int(pos) % n_stops
        i1 = (i0 + 1) % n_stops
        frac = pos - int(pos)
        r, g, b = _lerp_hex(stops[i0], stops[i1], frac)
        parts.append(f"\x1b[1;38;2;{r};{g};{b}m{ch}")
    parts.append("\x1b[0m")
    return "".join(parts)


def visible_len(text: str) -> int:
    """Return character length of *text* excluding ANSI escape sequences."""
    return len(_ANSI_RE.sub("", text))


def _truncate_ansi(text: str, max_chars: int) -> str:
    """Truncate *text* to at most *max_chars* visible characters, preserving ANSI resets."""
    if max_chars <= 0:
        return ""
    if visible_len(text) <= max_chars:
        return text
    out: list[str] = []
    vis = 0
    i = 0
    has_ansi = False
    n = len(text)
    while i < n and vis < max_chars:
        if text[i] == "\x1b":
            m = _ANSI_RE.match(text, i)
            if m:
                out.append(m.group(0))
                has_ansi = True
                i = m.end()
                continue
        out.append(text[i])
        vis += 1
        i += 1
    if has_ansi:
        out.append("\x1b[0m")
    return "".join(out)


def gradient_text(text: str, start_hex: str = "#FFC15E", end_hex: str = "#FF4826") -> str:
    """Render *text* with a smooth 24-bit truecolor horizontal gradient."""
    if not text or not supports_color():
        return text
    r1, g1, b1 = _hex_rgb(start_hex)
    r2, g2, b2 = _hex_rgb(end_hex)
    lines = text.splitlines(keepends=True)
    if not lines:
        return text
    out_lines: list[str] = []
    for line in lines:
        eol = ""
        body = line
        if line.endswith("\r\n"):
            body, eol = line[:-2], "\r\n"
        elif line.endswith("\n"):
            body, eol = line[:-1], "\n"
        n = len(body)
        if n == 0:
            out_lines.append(eol)
            continue
        parts: list[str] = []
        denom = max(1, n - 1)
        for idx, ch in enumerate(body):
            t = idx / denom
            r = round(r1 + (r2 - r1) * t)
            g = round(g1 + (g2 - g1) * t)
            b = round(b1 + (b2 - b1) * t)
            parts.append(f"\x1b[38;2;{r};{g};{b}m{ch}")
        parts.append("\x1b[0m")
        out_lines.append("".join(parts) + eol)
    return "".join(out_lines)


def box(
    title: str,
    lines: list[str],
    *,
    width: int = 78,
    border_hex: str = "#26303A",
    title_hex: str = "#FFA13A",
) -> str:
    """Render a rounded Unicode (or ASCII fallback) box panel with ANSI-aware padding."""
    width = max(12, width)
    inner_w = width - 4
    use_uni = supports_unicode()
    use_col = supports_color()

    if use_uni:
        tl, tr, bl, br, hz, vt = "\u256d", "\u256e", "\u2570", "\u256f", "\u2500", "\u2502"
    else:
        tl, tr, bl, br, hz, vt = "+", "+", "+", "+", "-", "|"

    bc = _fg(border_hex) if use_col else ""
    tc = f"\x1b[1m{_fg(title_hex)}" if use_col else ""
    rst = "\x1b[0m" if use_col else ""

    clean_title = title.strip()
    if clean_title:
        max_title = max(1, width - 6)
        if visible_len(clean_title) > max_title:
            clean_title = _truncate_ansi(clean_title, max_title)
        t_vis = visible_len(clean_title)
        rem = max(1, width - 5 - t_vis)
        top = f"{bc}{tl}{hz} {rst}{tc}{clean_title}{rst}{bc} {hz * rem}{tr}{rst}"
    else:
        top = f"{bc}{tl}{hz * (width - 2)}{tr}{rst}"

    body: list[str] = [top]
    for raw_line in lines:
        line = str(raw_line)
        vlen = visible_len(line)
        if vlen > inner_w:
            line = _truncate_ansi(line, inner_w)
            vlen = visible_len(line)
        pad = " " * max(0, inner_w - vlen)
        body.append(f"{bc}{vt}{rst} {line}{rst if use_col else ''}{pad} {bc}{vt}{rst}")

    bottom = f"{bc}{bl}{hz * (width - 2)}{br}{rst}"
    body.append(bottom)
    return "\n".join(body)


_RGB_STOPS = ("#FF4826", "#FFA13A", "#FFE27A", "#6FE3A1", "#38BDF8", "#A855F7")


def rgb_bar(value: float, maximum: float = 100.0, width: int = 16, *, phase: int = 0) -> str:
    """Render a 24-bit truecolor RGB spectrum progress bar (or clean ASCII fallback)."""
    width = max(4, int(width))
    ratio = 0.0 if maximum <= 0 else max(0.0, min(1.0, float(value) / float(maximum)))
    filled = round(ratio * width)
    empty = width - filled

    use_uni = supports_unicode()
    use_col = supports_color()
    if not use_uni or not use_col:
        return f"[{'#' * filled}{'-' * empty}]"

    n_stops = len(_RGB_STOPS)
    fill_parts: list[str] = []
    if filled:
        for idx in range(filled):
            if phase == 0:
                pos = (idx / max(1, width - 1)) * (n_stops - 1)
                i0 = min(n_stops - 2, int(pos))
                i1 = i0 + 1
                frac = pos - i0
            else:
                pos = ((idx / max(1, width)) * n_stops + (phase * 0.35)) % n_stops
                i0 = int(pos) % n_stops
                i1 = (i0 + 1) % n_stops
                frac = pos - int(pos)
            r, g, b = _lerp_hex(_RGB_STOPS[i0], _RGB_STOPS[i1], frac)
            fill_parts.append(f"\x1b[38;2;{r};{g};{b}m\u2588")
        fill_str = "".join(fill_parts) + "\x1b[0m"
    else:
        fill_str = ""
    empty_ch = "\u2591"
    empty_str = f"{_fg(brand.COLORS['line'])}{empty_ch * empty}\x1b[0m" if empty else ""
    return f"{fill_str}{empty_str}"


def score_badge(score: int, *, width: int = 14, show_pct: bool = True, phase: int = 0) -> str:
    """Format a 0-100 compatibility score with percentage and an RGB progress bar."""
    s = max(0, min(100, int(score)))
    label = f"{s}/100 ({s}%)" if show_pct else f"{s}/100"
    bar = rgb_bar(s, 100.0, width=width, phase=phase)
    if supports_color() and supports_unicode():
        if s >= 85:
            col = brand.COLORS["green"]
        elif s >= 70:
            col = brand.COLORS["amber_hi"]
        elif s >= 45:
            col = brand.COLORS["blue"]
        else:
            col = brand.COLORS["red"]
        return f"\x1b[1m{_fg(col)}{label}\x1b[0m {bar}"
    return f"{label} {bar}"


def meter(value: float, maximum: float, width: int = 24, *, label: str = "", phase: int = 0) -> str:
    """Render a colored block progress/usage meter with 24-bit RGB gradient."""
    width = max(4, width)
    ratio = 0.0 if maximum <= 0 else max(0.0, min(1.0, float(value) / float(maximum)))
    pct = round(ratio * 100)
    bar = rgb_bar(value, maximum, width=width, phase=phase)

    if supports_color() and supports_unicode():
        if ratio >= 0.85:
            pct_hex = brand.COLORS["claw"]
        elif ratio >= 0.65:
            pct_hex = brand.COLORS["amber"]
        else:
            pct_hex = brand.COLORS["green"]
        pct_str = f"{_fg(pct_hex)}{pct:3d}%\x1b[0m"
    else:
        pct_str = f"{pct:3d}%"

    if label:
        return f"{label} {bar} {pct_str}"
    return f"{bar} {pct_str}"


def progress_bar(label: str, done: int, total: int, *, width: int = 28, phase: int = 0) -> str:
    """Render a colored RGB progress bar string for downloads and transfers."""
    width = max(6, width)
    use_uni = supports_unicode()
    use_col = supports_color()

    if total > 0:
        clamped = max(0, min(int(done), int(total)))
        ratio = clamped / total
        pct = round(ratio * 100)
        bar = rgb_bar(clamped, total, width=width, phase=phase)
        if use_col and use_uni:
            pct_str = f"{_fg(brand.COLORS['amber_hi'])}{pct:3d}%\x1b[0m"
        else:
            pct_str = f"{pct:3d}%"
        return f"{label} {bar} {pct_str}"

    # Indeterminate total <= 0
    if use_col and use_uni:
        seg = max(2, width // 3)
        start = phase % width
        n_stops = len(_RGB_STOPS)
        parts: list[str] = []
        for idx in range(width):
            dist = (idx - start) % width
            if dist < seg:
                pos = (idx / max(1, width - 1)) * (n_stops - 1)
                i0 = min(n_stops - 2, int(pos))
                r, g, b = _lerp_hex(_RGB_STOPS[i0], _RGB_STOPS[i0 + 1], pos - i0)
                parts.append(f"\x1b[38;2;{r};{g};{b}m\u2588")
            else:
                parts.append(f"{_fg(brand.COLORS['line'])}\u2591")
        bar = "".join(parts) + "\x1b[0m"
    else:
        bar = f"[{'-' * width}]"
    return f"{label} {bar}"


def _shimmer_raptor_title(line: str, anim_frame: int) -> str:
    """Replace the ``RAPTOR`` wordmark in *line* with a frame-swept truecolor gradient."""
    if anim_frame <= 0 or not supports_color():
        return line
    plain = _ANSI_RE.sub("", line)
    idx = plain.find(brand.NAME)
    if idx < 0:
        return line
    # Find the end index in *line* corresponding to visible char (idx + len(brand.NAME))
    target_start = idx
    target_end = idx + len(brand.NAME)
    vis = 0
    pos = 0
    n = len(line)
    raw_start: int | None = None
    raw_end: int | None = None
    while pos < n:
        if line[pos] == "\x1b":
            m = _ANSI_RE.match(line, pos)
            if m:
                pos = m.end()
                continue
        if vis == target_start and raw_start is None:
            raw_start = pos
        vis += 1
        pos += 1
        if vis == target_end:
            raw_end = pos
            # Include any trailing reset sequence immediately following RAPTOR
            m_rst = _ANSI_RE.match(line, pos)
            if m_rst and m_rst.group(0) == "\x1b[0m":
                raw_end = m_rst.end()
            break
    if raw_start is None or raw_end is None:
        return line
    prefix_plain = plain[:target_start]
    suffix = line[raw_end:]
    shimmered = _shimmer_text(brand.NAME, anim_frame)
    return f"{prefix_plain}{shimmered}{suffix}"


def _build_hero_frame(header_lines: list[str], *, anim_frame: int = 0) -> list[str]:
    """Compose the full 24x14 Ghost Rider flaming skull side-by-side with *header_lines*."""
    use_col = supports_color()
    use_uni = supports_unicode()
    if use_col and use_uni:
        skull_lines = brand.skull_ansi(brand.SKULL_ROWS, anim_frame=anim_frame)
        skull_w = 24
    else:
        skull_lines = brand.ascii_mark(brand.SKULL_ROWS).splitlines()
        skull_w = max((len(ln) for ln in skull_lines), default=24)

    if not header_lines:
        wordmark = (
            _shimmer_text(brand.NAME, anim_frame)
            if (use_col and anim_frame > 0)
            else gradient_text(brand.NAME, brand.COLORS["amber_hi"], brand.COLORS["claw"])
        )
        tagline = (
            f"{_fg(brand.COLORS['dim'])}{brand.TAGLINE}\x1b[0m"
            if use_col
            else brand.TAGLINE
        )
        right = ["", wordmark, tagline]
    else:
        right = [
            _shimmer_raptor_title(ln, anim_frame) if (use_col and anim_frame > 0) else ln
            for ln in header_lines
        ]

    n_rows = max(len(skull_lines), len(right))
    top_pad = max(0, (n_rows - len(right)) // 2)
    padded_right = [""] * top_pad + right
    while len(padded_right) < n_rows:
        padded_right.append("")

    out: list[str] = []
    for i in range(n_rows):
        left = skull_lines[i] if i < len(skull_lines) else ""
        left_pad = " " * max(0, skull_w - visible_len(left))
        r_text = padded_right[i]
        if r_text:
            out.append(f"  {left}{left_pad}   {r_text}")
        else:
            out.append(f"  {left}")
    return out


def animate_hero(
    header_lines: list[str],
    *,
    frames: int = 20,
    fps: float = 16.0,
    animate: bool | None = None,
    loop: bool = False,
) -> None:
    """Animate the 24x14 Ghost Rider flaming skull alongside *header_lines* in-place."""
    if animate is None:
        animate = is_tty() and supports_color() and not _no_anim_env()

    if not animate or (not loop and frames <= 1):
        frame = _build_hero_frame(header_lines, anim_frame=0)
        sys.stdout.write("\n".join(frame) + "\n")
        sys.stdout.flush()
        return

    delay = 1.0 / max(1.0, float(fps))
    initial = _build_hero_frame(header_lines, anim_frame=1)
    n_lines = len(initial)

    sys.stdout.write("\x1b[?25l")
    sys.stdout.flush()
    try:
        if loop:
            idx = 0
            try:
                while True:
                    af = idx + 1
                    lines = initial if idx == 0 else _build_hero_frame(header_lines, anim_frame=af)
                    if idx > 0:
                        sys.stdout.write(f"\x1b[{n_lines}A")
                    for ln in lines:
                        sys.stdout.write(f"\r\x1b[2K{ln}\n")
                    sys.stdout.flush()
                    idx += 1
                    time.sleep(delay)
            except KeyboardInterrupt:
                resting = _build_hero_frame(header_lines, anim_frame=0)
                sys.stdout.write(f"\x1b[{n_lines}A")
                for ln in resting:
                    sys.stdout.write(f"\r\x1b[2K{ln}\n")
                sys.stdout.flush()
        else:
            for idx in range(frames):
                af = 0 if idx == frames - 1 else (idx + 1)
                lines = initial if idx == 0 else _build_hero_frame(header_lines, anim_frame=af)
                if idx > 0:
                    sys.stdout.write(f"\x1b[{n_lines}A")
                for ln in lines:
                    sys.stdout.write(f"\r\x1b[2K{ln}\n")
                sys.stdout.flush()
                if idx < frames - 1:
                    time.sleep(delay)
    finally:
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()


def animate_panels(
    panels: list[str],
    *,
    delay: float = 0.045,
    animate: bool | None = None,
) -> None:
    """Reveal boxed UI panels smoothly line-by-line on TTY, or print statically on pipes."""
    non_empty = [p for p in panels if p]
    if not non_empty:
        return
    if animate is None:
        animate = is_tty() and supports_color() and not _no_anim_env()

    if not animate or delay <= 0:
        sys.stdout.write("\n\n".join(non_empty) + "\n")
        sys.stdout.flush()
        return

    line_delay = max(0.008, float(delay) * 0.35)
    sys.stdout.write("\x1b[?25l")
    sys.stdout.flush()
    try:
        try:
            for p_idx, panel in enumerate(non_empty):
                if p_idx > 0:
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                    time.sleep(delay)
                for line in panel.splitlines():
                    sys.stdout.write(line + "\n")
                    sys.stdout.flush()
                    time.sleep(line_delay)
        except KeyboardInterrupt:
            sys.stdout.write("\n")
            sys.stdout.flush()
    finally:
        sys.stdout.write("\x1b[?25h")
        sys.stdout.flush()


class Spinner:
    """Context manager that animates a Ghost Rider ember/flame spinner on TTY, or logs once on pipes."""

    _FLAME_HEX = ("#FFE27A", "#FFF6E0", "#FFA13A", "#FF6E1F", "#FF4826", "#FF6E1F", "#FFA13A")
    _EMBER_FRAMES = (
        "\u2591\u2582",
        "\u2592\u2584",
        "\u2593\u2586",
        "\u2588\u2584",
        "\u2586\u2588",
        "\u2584\u2593",
        "\u2582\u2592",
        "\u2591\u2584",
    )
    _BRAILLE = ("\u280b", "\u2819", "\u2839", "\u2838", "\u283c", "\u2834", "\u2826", "\u2827", "\u2807", "\u280f")
    _ASCII = ("|", "/", "-", "\\")

    def __init__(self, label: str, *, style: str = "flame") -> None:
        self.label = label
        self.style = style
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._tty = False
        self._color = False
        self._unicode = False

    def _run(self) -> None:
        if not self._unicode:
            frames = self._ASCII
        elif self.style == "flame":
            frames = self._EMBER_FRAMES
        else:
            frames = self._BRAILLE
        idx = 0
        while not self._stop.is_set():
            glyph = frames[idx % len(frames)]
            if self._color:
                if self.style == "flame":
                    hex_c = self._FLAME_HEX[idx % len(self._FLAME_HEX)]
                else:
                    hex_c = brand.COLORS["amber"]
                msg = f"\r  {_fg(hex_c)}{glyph}\x1b[0m {self.label}"
            else:
                msg = f"\r  {glyph} {self.label}"
            try:
                sys.stdout.write(msg)
                sys.stdout.flush()
            except Exception:
                break
            idx += 1
            self._stop.wait(0.08)

    def __enter__(self) -> Spinner:
        self._tty = is_tty() and not _no_anim_env()
        self._color = supports_color()
        self._unicode = supports_unicode()
        if self._tty:
            if self._color:
                sys.stdout.write("\x1b[?25l")
                sys.stdout.flush()
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()
        else:
            sys.stdout.write(f"  ... {self.label}\n")
            sys.stdout.flush()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._tty:
            try:
                if self._color:
                    sys.stdout.write("\r\x1b[2K\x1b[?25h")
                else:
                    clear = " " * (len(self.label) + 8)
                    sys.stdout.write(f"\r{clear}\r")
                sys.stdout.flush()
            except Exception:
                pass


def pick_menu(
    title: str,
    options: list[tuple[str, str, str]],
    *,
    prompt: str = "Click a button, use arrows + Enter, or type a number: ",
    default_key: str | None = None,
) -> str | None:
    """Interactive clickable-button & keyboard selector for terminal UIs.

    Each option is ``(key, label, hint)``. On Windows/POSIX TTYs with color,
    renders pill buttons and supports:
      - Mouse click directly on any button (VT SGR mouse mode)
      - Arrow keys (Up/Down/Left/Right) + Enter
      - Typing the option number/key directly
    Falls back cleanly to numbered ``input()`` when stdin/stdout is not a TTY.
    """
    if not options:
        return None
    keys = [str(k) for k, _lbl, _hint in options]
    interactive = is_tty() and sys.stdin is not None and sys.stdin.isatty() and supports_color()

    if not interactive:
        sys.stdout.write(f"\n{gradient_text(title) if supports_color() else title}\n")
        for key, label, hint in options:
            h = f"  ({hint})" if hint else ""
            sys.stdout.write(f"  [{key}] {label}{h}\n")
        sys.stdout.flush()
        try:
            ans = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            return None
        if not ans and default_key is not None:
            return default_key
        return ans if ans in keys else None

    # Render clickable button rows inside a clean box
    sel_idx = 0
    if default_key in keys:
        sel_idx = keys.index(default_key)

    def _render_lines(active_idx: int) -> tuple[list[str], list[tuple[int, int, int, str]]]:
        lines: list[str] = []
        hitboxes: list[tuple[int, int, int, str]] = []
        for idx, (key, label, hint) in enumerate(options):
            active = idx == active_idx
            if active:
                btn = f"\x1b[1;38;2;11;13;16;48;2;255;161;58m [ {key} ] {label} \x1b[0m"
                h_txt = f" {_fg(brand.COLORS['amber_hi'])}{hint}\x1b[0m" if hint else ""
            else:
                btn = f"\x1b[38;2;242;239;233;48;2;28;34;43m [ {key} ] {label} \x1b[0m"
                h_txt = f" \x1b[2m{hint}\x1b[0m" if hint else ""
            row_str = f"{btn}{h_txt}"
            lines.append(row_str)
            # Inside box(): left border is "│ " (col 3, 1-based), button spans visible_len(btn)
            btn_w = visible_len(btn)
            hitboxes.append((idx, 3, 3 + btn_w - 1, key))
        return lines, hitboxes

    def _draw(active_idx: int, first: bool) -> list[tuple[int, int, int, str]]:
        lines, hitboxes = _render_lines(active_idx)
        panel = box(title, lines, width=78, border_hex="#26303A", title_hex="#FFA13A")
        total_lines = len(panel.splitlines()) + 1
        if not first:
            sys.stdout.write(f"\x1b[{total_lines}A")
        for ln in panel.splitlines():
            sys.stdout.write(f"\r\x1b[2K{ln}\n")
        sys.stdout.write(f"\r\x1b[2K  \x1b[2m{prompt}\x1b[0m")
        sys.stdout.flush()
        # Map 0-based line offset from top of panel (row 0 = top border, row 1 = option 0)
        return [(1 + idx, x0, x1, k) for idx, x0, x1, k in hitboxes]

    # Enable VT input + SGR mouse on Windows/POSIX
    if os.name == "nt":
        enable_vt()
        try:
            import msvcrt  # type: ignore[import-not-found]
        except ImportError:
            msvcrt = None
    else:
        msvcrt = None

    def _read_event() -> tuple[str, Any]:
        if os.name == "nt" and msvcrt is not None:
            ch = msvcrt.getwch()
            if ch in ("\x00", "\xe0"):
                code = msvcrt.getwch()
                return ("key", {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(code, ""))
            if ch == "\x1b":
                # Check if VT mouse/arrow sequence follows quickly
                buf = ""
                t_end = time.perf_counter() + 0.03
                while time.perf_counter() < t_end:
                    if msvcrt.kbhit():
                        c = msvcrt.getwch()
                        buf += c
                        if buf.startswith("[<") and c in ("M", "m"):
                            break
                        if len(buf) >= 2 and buf[0] == "[" and c.isalpha():
                            break
                    time.sleep(0.002)
                if buf.startswith("[<") and buf.endswith("M"):
                    parts = buf[2:-1].split(";")
                    if len(parts) == 3:
                        try:
                            b, x, y = int(parts[0]), int(parts[1]), int(parts[2])
                            if b == 0:
                                return ("mouse", (x, y))
                        except ValueError:
                            pass
                    return ("noop", None)
                if buf in ("[A", "OA"):
                    return ("key", "UP")
                if buf in ("[B", "OB"):
                    return ("key", "DOWN")
                return ("key", "ESC")
            if ch in ("\r", "\n"):
                return ("key", "ENTER")
            if ch == "\x03":
                raise KeyboardInterrupt
            if ch == "\x08":
                return ("key", "BACKSPACE")
            return ("char", ch)
        # POSIX fallback via input()
        try:
            ans = input().strip()
        except (EOFError, KeyboardInterrupt):
            return ("key", "ESC")
        return ("line", ans)

    # Query/track cursor or use relative mouse row? On Windows Terminal, SGR mouse y is 1-based screen row.
    # Use DSR (\x1b[6n) when available to know panel's starting screen row!
    def _query_cursor_row() -> int | None:
        if os.name != "nt" or msvcrt is None:
            return None
        try:
            while msvcrt.kbhit():
                msvcrt.getwch()
            sys.stdout.write("\x1b[6n")
            sys.stdout.flush()
            resp = ""
            deadline = time.perf_counter() + 0.08
            while time.perf_counter() < deadline:
                if msvcrt.kbhit():
                    c = msvcrt.getwch()
                    resp += c
                    if c == "R":
                        break
                time.sleep(0.002)
            m = re.match(r"\x1b\[(\d+);(\d+)R", resp)
            if m:
                return int(m.group(1))
        except Exception:
            pass
        return None

    panel_top_row = _query_cursor_row()
    typed_buf = ""
    if os.name == "nt" and msvcrt is not None:
        # Enable ENABLE_MOUSE_INPUT (0x0010) and disable ENABLE_QUICK_EDIT_MODE (0x0040) on stdin
        old_in_mode = None
        h_in = None
        try:
            import ctypes
            STD_INPUT_HANDLE = -10
            h_in = ctypes.windll.kernel32.GetStdHandle(STD_INPUT_HANDLE)
            mode = ctypes.c_uint32()
            if ctypes.windll.kernel32.GetConsoleMode(h_in, ctypes.byref(mode)):
                old_in_mode = mode.value
                new_mode = (old_in_mode | 0x0010 | 0x0200) & ~0x0040  # ENABLE_MOUSE_INPUT | ENABLE_VIRTUAL_TERMINAL_INPUT, ~QUICK_EDIT
                ctypes.windll.kernel32.SetConsoleMode(h_in, new_mode)
        except Exception:
            old_in_mode = None

        sys.stdout.write("\x1b[?25l\x1b[?1000h\x1b[?1006h")
        sys.stdout.flush()
        try:
            boxes = _draw(sel_idx, first=True)
            if panel_top_row is None:
                cur_after = _query_cursor_row()
                if cur_after is not None:
                    panel_top_row = max(1, cur_after - (len(options) + 2))
            while True:
                ev, val = _read_event()
                if ev == "key":
                    if val == "UP":
                        sel_idx = (sel_idx - 1) % len(options)
                        boxes = _draw(sel_idx, first=False)
                    elif val == "DOWN":
                        sel_idx = (sel_idx + 1) % len(options)
                        boxes = _draw(sel_idx, first=False)
                    elif val == "ENTER":
                        if typed_buf and typed_buf in keys:
                            return typed_buf
                        return keys[sel_idx]
                    elif val == "ESC":
                        return None
                    elif val == "BACKSPACE":
                        typed_buf = typed_buf[:-1]
                elif ev == "char":
                    c = str(val)
                    if c.isdigit() or c.isalpha():
                        typed_buf += c
                        # If unambiguous single-char match (no longer key starts with typed_buf), return immediately!
                        if typed_buf in keys and not any(k != typed_buf and k.startswith(typed_buf) for k in keys):
                            return typed_buf
                        if not any(k.startswith(typed_buf) for k in keys):
                            typed_buf = c if any(k.startswith(c) for k in keys) else ""
                            if typed_buf in keys and not any(k != typed_buf and k.startswith(typed_buf) for k in keys):
                                return typed_buf
                elif ev == "mouse" and panel_top_row is not None:
                    mx, my = val
                    rel_row = my - panel_top_row
                    for row_off, x0, x1, k in boxes:
                        if rel_row == row_off and x0 <= mx <= x1:
                            return k
                elif ev == "line":
                    return val if val in keys else None
        except KeyboardInterrupt:
            return None
        finally:
            sys.stdout.write("\x1b[?1000l\x1b[?1006l\x1b[?25h\n")
            sys.stdout.flush()
            if old_in_mode is not None and h_in is not None:
                try:
                    import ctypes
                    ctypes.windll.kernel32.SetConsoleMode(h_in, old_in_mode)
                except Exception:
                    pass

    # Fallback interactive POSIX/no-msvcrt
    _draw(sel_idx, first=True)
    try:
        ans = input().strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if not ans:
        return keys[sel_idx]
    return ans if ans in keys else None
