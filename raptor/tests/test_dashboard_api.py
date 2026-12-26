"""Tests for the RAPTOR Desktop App REST API in raptor.dashboard."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from raptor import config as raptor_config, dashboard, doctor, engines, finetune, learn, ramtool, run as runner, server as srv


@pytest.fixture()
def api_server(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    cfg = raptor_config.Config()
    cfg.save()
    httpd = dashboard.make_server(port=0, host="127.0.0.1", cfg=cfg)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{port}", cfg, tmp_path
    httpd.shutdown()
    httpd.server_close()


def _get(base: str, path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(base + path, timeout=5.0) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def _post(base: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body or {}).encode("utf-8")
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def test_health_and_basic_gets(api_server, monkeypatch):
    base, _cfg, _tmp = api_server

    code, health = _get(base, "/api/health")
    assert code == 200
    assert health["ok"] is True
    assert health["app"] == "raptor"

    code, conn = _get(base, "/api/connect?target=list")
    assert code == 200
    assert conn["ok"] is True
    assert isinstance(conn["targets"], list)

    code, conn_hermes = _get(base, "/api/connect?target=hermes")
    assert code == 200
    assert conn_hermes["ok"] is True
    assert conn_hermes["target"] == "hermes"

    code, tools_res = _get(base, "/api/tools?profile=safe")
    assert code == 200
    assert tools_res["ok"] is True
    assert tools_res["profile"] == "safe"
    assert isinstance(tools_res["tools"], list)
    assert len(tools_res["tools"]) >= 1


def test_learn_endpoints(api_server):
    base, _cfg, _tmp = api_server

    code, mist = _post(base, "/api/learn/mistake", {
        "prompt": "Parse JSON safely",
        "initial_output": "json.loads(None)",
        "error": "TypeError: the JSON object must be str",
        "corrected_output": "if text: json.loads(text)",
    })
    assert code == 200
    assert mist["ok"] is True
    assert mist["id"].startswith("m-")

    code, st = _get(base, "/api/learn/status")
    assert code == 200
    assert st["ok"] is True
    assert "mistakes" in st and len(st["mistakes"]) >= 1
    assert "skills" in st and isinstance(st["skills"], list)

    code, refl = _post(base, "/api/learn/reflect", {})
    assert code == 200
    assert refl["ok"] is True
    assert refl["checked"] >= 1


def test_train_and_engine_endpoints(api_server, monkeypatch):
    base, cfg, tmp_path = api_server

    code, tr_st = _get(base, "/api/train/status")
    assert code == 200
    assert tr_st["ok"] is True
    assert "adapters" in tr_st

    monkeypatch.setattr(
        finetune,
        "auto_train",
        lambda c, model=None, dry_run=False: {
            "ok": True,
            "dry_run": dry_run,
            "model": model or "demo-model",
        },
    )
    code, tr_auto = _post(base, "/api/train/auto", {"model": "qwen3-8b", "dry_run": True})
    assert code == 200
    assert tr_auto["ok"] is True
    assert tr_auto["dry_run"] is True
    assert tr_auto["model"] == "qwen3-8b"

    fake_eng = str(tmp_path / "engines" / "llama-test-cpu")
    monkeypatch.setattr(
        engines,
        "install_engine",
        lambda backend="auto": {"ok": True, "backend": backend, "engine_dir": fake_eng},
    )
    code, eng_res = _post(base, "/api/engines/install", {"backend": "cpu"})
    assert code == 200
    assert eng_res["ok"] is True
    assert cfg.data["engine_dir"] == fake_eng
    saved = raptor_config.load_config()
    assert saved["engine_dir"] == fake_eng


def test_doctor_turbo_and_ram_clean(api_server, monkeypatch):
    base, cfg, _tmp = api_server

    monkeypatch.setattr(
        doctor,
        "run_doctor",
        lambda c=None, quick=False, disk=False: SimpleNamespace(
            to_dict=lambda: {
                "findings": [{"id": "python", "title": "Python", "status": "ok", "detail": "ok"}],
                "counts": {"ok": 1, "warn": 0, "fail": 0, "info": 0},
                "elapsed_ms": 1.2,
            }
        ),
    )
    code, doc = _get(base, "/api/doctor")
    assert code == 200
    assert doc["ok"] is True
    assert len(doc["findings"]) == 1
    assert doc["counts"]["ok"] == 1

    fake_prof = SimpleNamespace(
        gpu=SimpleNamespace(name="RTX 3060", vram_mb=6144.0, free_mb=5800.0),
        vram_mb=6144.0,
        vram_gib=6.0,
        ram_total_gb=16.0,
        ram_available_gb=10.5,
        cpu_cores=6,
        cpu_threads=12,
    )
    monkeypatch.setattr(dashboard, "_profile", lambda *a, **k: fake_prof)
    monkeypatch.setattr(dashboard, "_models", lambda *a, **k: [])

    code, turbo_res = _post(base, "/api/turbo", {"profile": "speed"})
    assert code == 200
    assert turbo_res["ok"] is True
    assert turbo_res["applied"] is True
    assert turbo_res["profile"] == "speed"
    assert cfg.data["turbo_profile"] == "speed"
    assert raptor_config.load_config()["turbo_profile"] == "speed"

    monkeypatch.setattr(
        ramtool,
        "clean",
        lambda mode="safe", dry_run=False, allow=(): {
            "mode": mode,
            "dry_run": dry_run,
            "gain_mib": 128,
            "trimmed": ["proc1"],
        },
    )
    code, ram_res = _post(base, "/api/ram/clean", {})
    assert code == 200
    assert ram_res["ok"] is True
    assert ram_res["report"]["mode"] == "safe"
    assert ram_res["report"]["dry_run"] is False


def test_chat_modes_and_app_quit(api_server, monkeypatch):
    base, _cfg, _tmp = api_server

    monkeypatch.setattr(srv, "running_state", lambda: {"host": "127.0.0.1", "port": 8080, "model": "demo-llm"})
    monkeypatch.setattr(
        runner,
        "post_chat",
        lambda url, payload, **kw: {
            "ok": True,
            "content": '{"answer": 42}',
            "finish_reason": "stop",
            "usage": {"total_tokens": 12},
            "timings": {},
        },
    )
    code, chat_res = _post(base, "/api/chat", {
        "prompt": "Return JSON 42",
        "mode": "code",
        "verify": "json",
        "tools_profile": "off",
    })
    assert code == 200
    assert chat_res["ok"] is True
    assert chat_res["verify"]["mode"] == "json"
    assert chat_res["verify"]["ok"] is True
    assert "learn" in chat_res

    monkeypatch.setattr(
        runner,
        "run_tool_loop",
        lambda url, payload, **kw: {
            "ok": True,
            "content": "checked files",
            "tool_trace": [{"name": "list_files", "ok": True}],
            "usage": {"total_tokens": 20},
            "timings": {},
            "steps": 2,
        },
    )
    code, tool_chat = _post(base, "/api/chat", {
        "messages": [{"role": "user", "content": "list files"}],
        "tools_profile": "safe",
        "allow_exec": False,
        "max_steps": 4,
    })
    assert code == 200
    assert tool_chat["ok"] is True
    assert tool_chat["steps"] == 2
    assert len(tool_chat["tool_trace"]) == 1

    code, quit_res = _post(base, "/api/app/quit", {})
    assert code == 200
    assert quit_res["ok"] is True
