"""Lightweight native Desktop App launcher for RAPTOR (stdlib only)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from typing import Any


def _win_browser_candidates() -> list[str]:
    """Return ordered candidate browser executables on Windows."""
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    local = os.environ.get("LocalAppData") or os.environ.get("LOCALAPPDATA") or ""
    roots = [r for r in (pf, pf86, local) if r]

    rel_paths = [
        ("msedge.exe", Path("Microsoft") / "Edge" / "Application" / "msedge.exe"),
        ("chrome.exe", Path("Google") / "Chrome" / "Application" / "chrome.exe"),
        ("brave.exe", Path("BraveSoftware") / "Brave-Browser" / "Application" / "brave.exe"),
    ]
    candidates: list[str] = []
    for exe_name, rel in rel_paths:
        for root in roots:
            candidate = Path(root) / rel
            if candidate.is_file():
                candidates.append(str(candidate))
        which_hit = shutil.which(exe_name) or shutil.which(exe_name.removesuffix(".exe"))
        if which_hit:
            candidates.append(which_hit)
    return candidates


def find_app_browser(url: str = "{url}") -> tuple[str, list[str]] | None:
    """Locate a Chromium/Edge browser supporting --app mode and return (exe, argv)."""
    if sys.platform.startswith("win"):
        for exe in _win_browser_candidates():
            return exe, [exe, f"--app={url}", "--window-size=1280,860", "--class=RAPTOR"]
        return None

    for name in (
        "google-chrome",
        "chromium",
        "chromium-browser",
        "microsoft-edge",
        "brave-browser",
        "vivaldi",
    ):
        exe = shutil.which(name)
        if exe:
            return exe, [exe, f"--app={url}", "--window-size=1280,860", "--class=raptor"]
    return None


def _is_healthy(host: str, port: int, timeout: float = 0.8) -> bool:
    """Return True if the RAPTOR dashboard /api/health endpoint responds with 2xx."""
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/health", timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except (urllib.error.URLError, OSError, TimeoutError, ValueError):
        return False


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _is_windows() -> bool:
    return os.name == "nt"


def ensure_windows_shortcuts() -> bool:
    """Best-effort, non-blocking Windows shortcut & local-exe setup on first launch.

    When a frozen Windows binary (e.g. ``raptor-windows-x64.exe``) is launched
    directly without running ``RAPTOR-Setup.exe``, copy it to
    ``%LOCALAPPDATA%\\Programs\\raptor\\raptor.exe`` if missing and create
    Desktop and Start Menu shortcuts pointing to ``raptor.exe app``.
    """
    if not _is_windows() or not getattr(sys, "frozen", False):
        return False
    try:
        user_profile = Path(os.environ.get("USERPROFILE") or Path.home())
        app_data = Path(os.environ.get("APPDATA") or (user_profile / "AppData" / "Roaming"))
        programs_dir = app_data / "Microsoft" / "Windows" / "Start Menu" / "Programs"
        start_menu_lnk = programs_dir / "RAPTOR.lnk"
        if start_menu_lnk.exists():
            return False

        local_app = Path(os.environ.get("LOCALAPPDATA") or (user_profile / "AppData" / "Local"))
        dest_dir = local_app / "Programs" / "raptor"
        target = dest_dir / "raptor.exe"
        current_exe = Path(sys.executable)
        if not target.exists() and current_exe.is_file():
            dest_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(current_exe, target)

        shortcut_target = target if target.exists() else current_exe
        shortcut_paths = [
            user_profile / "Desktop" / "RAPTOR.lnk",
            start_menu_lnk,
            programs_dir / "RAPTOR" / "RAPTOR.lnk",
        ]
        ps_paths = ", ".join(_ps_quote(p) for p in shortcut_paths)
        ps = (
            f"$t = {_ps_quote(shortcut_target)}; "
            "$w = New-Object -ComObject WScript.Shell; "
            f"foreach ($p in @({ps_paths})) {{ "
            "  $parent = Split-Path -Parent $p; "
            "  if ($parent -and -not (Test-Path -LiteralPath $parent)) { "
            "    New-Item -ItemType Directory -Force -Path $parent | Out-Null "
            "  }; "
            "  $s = $w.CreateShortcut($p); "
            "  $s.TargetPath = $t; "
            "  $s.Arguments = 'app'; "
            "  $s.WindowStyle = 7; "
            "  $s.WorkingDirectory = $env:USERPROFILE; "
            "  $s.Description = 'RAPTOR - Local AI Cockpit'; "
            "  $s.IconLocation = \"$t,0\"; "
            "  $s.Save() "
            "}"
        )
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception:  # noqa: BLE001
        return False


def launch_app(
    port: int = 8095,
    host: str = "127.0.0.1",
    cfg: Any = None,
    open_window: bool = True,
    shutdown_event: threading.Event | None = None,
) -> int:
    """Launch the RAPTOR Desktop App (in-process server + standalone --app browser window)."""
    ensure_windows_shortcuts()
    port = int(port or (cfg.get("dashboard_port") if cfg is not None else None) or 8095)
    host = host or "127.0.0.1"
    url = f"http://{host}:{port}/console"
    stop_event = shutdown_event or threading.Event()

    srv = None
    server_thread: threading.Thread | None = None

    if not _is_healthy(host, port):
        from . import dashboard

        srv = dashboard.make_server(port, host, cfg)

        def _serve() -> None:
            try:
                srv.serve_forever(poll_interval=0.25)
            finally:
                stop_event.set()
                try:
                    srv.server_close()
                except Exception:  # noqa: BLE001
                    pass

        server_thread = threading.Thread(target=_serve, name="raptor-app-server", daemon=True)
        server_thread.start()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not stop_event.is_set():
            if _is_healthy(host, port, timeout=0.25):
                break
            time.sleep(0.05)

    proc: subprocess.Popen[bytes] | None = None
    detached = False

    if open_window:
        browser = find_app_browser(url)
        if browser is not None:
            _exe, cmd = browser
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                proc = None
        if proc is not None and os.name == "nt":
            try:
                from . import cli

                if cli._owns_console():
                    import ctypes

                    hwnd = ctypes.windll.kernel32.GetConsoleWindow()
                    if hwnd:
                        ctypes.windll.user32.ShowWindow(hwnd, 0)
            except Exception:  # noqa: BLE001
                pass
        if proc is None:
            webbrowser.open(url)
            detached = True
    else:
        detached = True

    if srv is None:
        return 0

    def _shutdown_server() -> None:
        stop_event.set()
        try:
            srv.shutdown()
        except Exception:  # noqa: BLE001
            pass
        if server_thread is not None:
            server_thread.join(timeout=2.0)

    try:
        if proc is not None:
            launch_t = time.monotonic()
            while not stop_event.is_set():
                rc = proc.poll()
                if rc is not None:
                    # Chromium/Edge exits 0 immediately when handing off to an existing process.
                    if rc == 0 and (time.monotonic() - launch_t) < 2.0:
                        detached = True
                        proc = None
                    break
                stop_event.wait(timeout=0.25)

        if detached and not stop_event.is_set():
            print(f"RAPTOR Desktop App running at {url}", flush=True)
            while not stop_event.is_set():
                stop_event.wait(timeout=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        _shutdown_server()

    return 0
