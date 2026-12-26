"""Unit tests for the lightweight native Desktop App launcher."""
from __future__ import annotations

import shutil
import socket
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

from raptor import app, cli


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_find_app_browser_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: "/usr/bin/chromium" if name == "chromium" else None,
    )
    res = app.find_app_browser("http://127.0.0.1:8095/console")
    assert res == (
        "/usr/bin/chromium",
        [
            "/usr/bin/chromium",
            "--app=http://127.0.0.1:8095/console",
            "--window-size=1280,860",
            "--class=raptor",
        ],
    )


def test_find_app_browser_linux_none(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    assert app.find_app_browser() is None


def test_find_app_browser_windows_edge_and_chrome(monkeypatch, tmp_path):
    monkeypatch.setattr(sys, "platform", "win32")
    pf = tmp_path / "ProgramFiles"
    pf86 = tmp_path / "ProgramFilesX86"
    local = tmp_path / "LocalAppData"
    monkeypatch.setenv("ProgramFiles", str(pf))
    monkeypatch.setenv("ProgramFiles(x86)", str(pf86))
    monkeypatch.setenv("LocalAppData", str(local))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(shutil, "which", lambda _name: None)

    edge = pf86 / "Microsoft" / "Edge" / "Application" / "msedge.exe"
    edge.parent.mkdir(parents=True, exist_ok=True)
    edge.write_text("stub", encoding="utf-8")

    res = app.find_app_browser("http://127.0.0.1:8095/console")
    assert res is not None
    exe, cmd = res
    assert exe == str(edge)
    assert cmd == [
        str(edge),
        "--app=http://127.0.0.1:8095/console",
        "--window-size=1280,860",
        "--class=RAPTOR",
    ]

    # Remove Edge -> falls back to Chrome
    edge.unlink()
    chrome = pf / "Google" / "Chrome" / "Application" / "chrome.exe"
    chrome.parent.mkdir(parents=True, exist_ok=True)
    chrome.write_text("stub", encoding="utf-8")

    res2 = app.find_app_browser()
    assert res2 is not None
    assert res2[0] == str(chrome)
    assert res2[1][-1] == "--class=RAPTOR"


def test_launch_app_headless_health_and_shutdown(capsys):
    port = _free_port()
    stop_ev = threading.Event()
    result: dict[str, int] = {}

    def _run():
        result["rc"] = app.launch_app(
            port=port,
            host="127.0.0.1",
            open_window=False,
            shutdown_event=stop_ev,
        )

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    try:
        deadline = time.monotonic() + 5.0
        healthy = False
        while time.monotonic() < deadline:
            if app._is_healthy("127.0.0.1", port, timeout=0.3):
                healthy = True
                break
            time.sleep(0.05)
        assert healthy, "launch_app did not bring up /api/health in time"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=1.0) as resp:
            assert resp.status == 200

        # Calling launch_app when already healthy returns 0 without blocking.
        assert app.launch_app(port=port, host="127.0.0.1", open_window=False) == 0
    finally:
        stop_ev.set()
        t.join(timeout=5.0)

    assert result.get("rc") == 0
    out = capsys.readouterr().out
    assert f"RAPTOR Desktop App running at http://127.0.0.1:{port}/console" in out


def test_launch_app_window_close_shuts_down_server(monkeypatch):
    port = _free_port()
    calls: list[list[str]] = []

    class _FakeProc:
        def __init__(self):
            self._polls = 0

        def poll(self):
            self._polls += 1
            # Simulate a real window open for >2s or non-zero exit so it doesn't look detached.
            if self._polls >= 2:
                return 1
            return None

    monkeypatch.setattr(
        app,
        "find_app_browser",
        lambda url="{url}": ("/usr/bin/chromium", ["/usr/bin/chromium", f"--app={url}"]),
    )

    def _fake_popen(cmd, **_kwargs):
        calls.append(list(cmd))
        return _FakeProc()

    monkeypatch.setattr(app.subprocess, "Popen", _fake_popen)
    rc = app.launch_app(port=port, host="127.0.0.1", open_window=True)
    assert rc == 0
    assert calls == [["/usr/bin/chromium", f"--app=http://127.0.0.1:{port}/console"]]
    assert not app._is_healthy("127.0.0.1", port, timeout=0.2)


def test_cli_app_help_and_no_args_routing(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["app", "--help"])
    assert exc.value.code == 0
    help_out = capsys.readouterr().out
    assert "--no-browser" in help_out
    assert "--port" in help_out

    # no_args with RAPTOR_CLI unset -> routes to cmd_app / launch_app
    seen: list[tuple[int, str, bool]] = []
    monkeypatch.delenv("RAPTOR_CLI", raising=False)
    monkeypatch.setattr(
        app,
        "launch_app",
        lambda port=8095, host="127.0.0.1", cfg=None, open_window=True: (
            seen.append((port, host, open_window)) or 0
        ),
    )
    assert cli.main([]) == 0
    assert seen == [(8095, "127.0.0.1", True)]

    # no_args with RAPTOR_CLI=1 -> routes to cmd_home (and skips cmd_shell when RAPTOR_NO_SHELL=1)
    home_called: list[bool] = []
    monkeypatch.setenv("RAPTOR_CLI", "1")
    monkeypatch.setenv("RAPTOR_NO_SHELL", "1")
    monkeypatch.setattr(cli, "cmd_home", lambda _args, _cfg: (home_called.append(True) or 0))
    assert cli.main([]) == 0
    assert home_called == [True]
