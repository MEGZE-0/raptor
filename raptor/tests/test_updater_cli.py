"""Unit tests for raptor.updater, CLI new commands, and dashboard endpoints."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import pytest

from raptor import __version__, cli, dashboard, updater
from raptor.config import Config


class _FakeResponse:
    def __init__(self, payload: bytes | dict):
        self._data = payload if isinstance(payload, bytes) else json.dumps(payload).encode("utf-8")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            out, self._data = self._data, b""
            return out
        out, self._data = self._data[:n], self._data[n:]
        return out

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def _make_tiny_gguf(path: Path) -> Path:
    # Valid GGUF v3 header with 0 tensors and 0 kv pairs
    path.write_bytes(b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (0).to_bytes(8, "little"))
    return path


# ---------------------------------------------------------------------------
# updater.py tests
# ---------------------------------------------------------------------------

def test_semver_comparison():
    assert updater.parse_version("v2.5.0") == (2, 5, 0)
    assert updater.parse_version("2.10.1") == (2, 10, 1)
    assert updater.is_newer("2.6.0", "2.5.0") is True
    assert updater.is_newer("v2.10.0", "2.9.9") is True
    assert updater.is_newer("2.5.0", "2.5.0") is False
    assert updater.is_newer("2.4.9", "2.5.0") is False


def test_check_for_update_mocked_and_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    asset_name = updater.expected_asset_name()
    calls = {"n": 0}

    def fake_urlopen(req, timeout=2.5):
        calls["n"] += 1
        return _FakeResponse({
            "tag_name": "v99.0.0",
            "html_url": "https://github.com/MEGZE-0/raptor/releases/tag/v99.0.0",
            "body": "Release notes",
            "assets": [
                {"name": asset_name, "browser_download_url": "https://example.invalid/bin", "size": 128}
            ],
        })

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen)
    res1 = updater.check_for_update(force=True, timeout=1.0)
    assert res1["ok"] is True
    assert res1["current_version"] == __version__
    assert res1["latest_version"] == "99.0.0"
    assert res1["update_available"] is True
    assert res1["asset_name"] == asset_name
    assert calls["n"] == 1

    # Second non-forced check should hit 6h cache
    res2 = updater.check_for_update(force=False, timeout=1.0)
    assert res2["ok"] is True
    assert res2["latest_version"] == "99.0.0"
    assert calls["n"] == 1


def test_check_for_update_offline_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))

    def fail_urlopen(req, timeout=2.5):
        raise OSError("network unreachable")

    monkeypatch.setattr(updater.urllib.request, "urlopen", fail_urlopen)
    res = updater.check_for_update(force=True, timeout=0.5)
    assert res["ok"] is False
    assert res["update_available"] is False
    assert "OSError" in (res.get("error") or "")


def test_apply_update_frozen_atomic_swap(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    exe = tmp_path / ("raptor.exe" if updater.os.name == "nt" else "raptor")
    exe.write_bytes(b"OLD_BINARY")

    asset_name = updater.expected_asset_name()
    magic = b"MZ" if updater.os.name == "nt" else b"\x7fELF"
    new_payload = magic + b"\x00" * 60

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))

    def fake_urlopen(req, timeout=10.0):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "api.github.com" in url:
            return _FakeResponse({
                "tag_name": "v99.1.0",
                "html_url": "https://github.com/MEGZE-0/raptor/releases/tag/v99.1.0",
                "assets": [
                    {"name": asset_name, "browser_download_url": "https://example.invalid/raptor-bin", "size": len(new_payload)}
                ],
            })
        return _FakeResponse(new_payload)

    monkeypatch.setattr(updater.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        updater.subprocess,
        "run",
        lambda cmd, **kw: SimpleNamespace(returncode=0, stdout="raptor 99.1.0\n", stderr=""),
    )

    res = updater.apply_update(yes=True, timeout=10.0)
    assert res["ok"] is True
    assert res["updated"] is True
    assert res["install_mode"] == "frozen"
    assert exe.read_bytes() == new_payload

    # cleanup_old_binary removes .old if present
    old = exe.with_name(exe.name + ".old")
    old.write_bytes(b"stale")
    assert updater.cleanup_old_binary() is True
    assert not old.exists()


# ---------------------------------------------------------------------------
# cli.py tests
# ---------------------------------------------------------------------------

def test_cli_update_check_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    monkeypatch.setattr(
        updater,
        "check_for_update",
        lambda force=False, timeout=2.5: {
            "ok": True,
            "current_version": __version__,
            "latest_version": "9.9.9",
            "update_available": True,
            "tag": "v9.9.9",
            "url": "https://example.invalid",
            "notes": "",
            "install_mode": "git",
            "asset_name": "raptor-linux-x64",
            "asset_url": "",
            "asset_size": 0,
            "error": None,
            "checked_at": 1.0,
        },
    )
    rc = cli.main(["update", "--check", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["latest_version"] == "9.9.9"
    assert out["update_available"] is True


def test_cli_tools_list_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    rc = cli.main(["tools", "list", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    names = {t["name"] for t in out["tools"]}
    assert {"read_file", "list_dir", "search_files", "system_info"}.issubset(names)


def test_cli_connect_list_and_hermes_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    rc = cli.main(["connect", "list", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert any(t["name"] == "hermes" for t in out["targets"])

    rc2 = cli.main(["connect", "hermes", "--model", "qwen3-test", "--port", "8088", "--json"])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True
    assert out2["target"] == "hermes"
    assert "8088" in out2["content"]
    assert "qwen3-test" in out2["content"]


def test_cli_import_dry_run_json(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    gguf_file = _make_tiny_gguf(tmp_path / "tiny-test.gguf")
    rc = cli.main(["import", str(gguf_file), "--dry-run", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["dry_run"] is True


# ---------------------------------------------------------------------------
# dashboard.py tests
# ---------------------------------------------------------------------------

def test_dashboard_update_and_connect_endpoints(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    monkeypatch.setattr(
        updater,
        "check_for_update",
        lambda force=False, timeout=2.5: {
            "ok": True,
            "current_version": __version__,
            "latest_version": "3.0.0",
            "update_available": True,
            "tag": "v3.0.0",
            "url": "https://example.invalid",
            "notes": "",
            "install_mode": "source",
            "asset_name": "raptor-linux-x64",
            "asset_url": "",
            "asset_size": 0,
            "error": None,
            "checked_at": 1.0,
        },
    )
    cfg = Config()
    srv = dashboard.make_server(port=0, host="127.0.0.1", cfg=cfg)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/update/check", timeout=3.0) as r:
            upd = json.loads(r.read().decode("utf-8"))
        assert upd["ok"] is True
        assert upd["latest_version"] == "3.0.0"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/connect?target=hermes", timeout=3.0) as r:
            conn = json.loads(r.read().decode("utf-8"))
        assert conn["ok"] is True
        assert conn["target"] == "hermes"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tools", timeout=3.0) as r:
            tools_res = json.loads(r.read().decode("utf-8"))
        assert tools_res["ok"] is True
        assert len(tools_res["tools"]) >= 4

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/console", timeout=3.0) as r:
            html = r.read().decode("utf-8")
        assert 'id="updateBadge"' in html
        assert "Connect Any Agent / Harness" in html
    finally:
        srv.shutdown()
        srv.server_close()
