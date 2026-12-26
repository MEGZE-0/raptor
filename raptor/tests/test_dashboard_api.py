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


def test_chat_stream_sse(api_server, monkeypatch):
    import http.client
    import io
    from urllib.parse import urlparse

    base, _cfg, _tmp = api_server

    # 1. No running server -> 409
    monkeypatch.setattr(srv, "running_state", lambda: None)
    code, err = _post(base, "/api/chat/stream", {"prompt": "hi"})
    assert code == 409
    assert err["ok"] is False

    # 2. Running server -> SSE stream with mocked urllib.request.urlopen
    monkeypatch.setattr(
        srv,
        "running_state",
        lambda: {"host": "127.0.0.1", "port": 18080, "model": "demo-llm", "model_id": "demo-llm"},
    )

    seen_payloads: list[dict] = []
    sse_bytes = (
        b'data: {"choices": [{"delta": {"reasoning_content": "step 1"}}]}\n\n'
        b'data: {"choices": [{"delta": {"content": "Hello "}}]}\n\n'
        b'data: {"choices": [{"delta": {"content": "world"}, "finish_reason": "stop"}], '
        b'"usage": {"total_tokens": 9}, "timings": {"predicted_per_second": 42.0}}\n\n'
        b'data: [DONE]\n\n'
    )

    class _FakeSSEResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def _fake_urlopen(req, timeout=300.0):
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeSSEResp(sse_bytes)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    learn_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        learn,
        "finish_task",
        lambda prompt, out, **_kw: (learn_calls.append((prompt, out)) or {"logged": True}),
    )

    parsed = urlparse(base)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=5.0)
    conn.request(
        "POST",
        "/api/chat/stream",
        body=json.dumps({"prompt": "Say hi", "mode": "reason"}),
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    raw = resp.read().decode("utf-8")
    conn.close()

    assert resp.status == 200
    assert "text/event-stream" in (resp.getheader("Content-Type") or "")
    assert "no-cache" in (resp.getheader("Cache-Control") or "")

    assert len(seen_payloads) == 1
    assert seen_payloads[0]["stream"] is True
    assert seen_payloads[0]["temperature"] == 0.3
    assert any(m.get("role") == "system" for m in seen_payloads[0]["messages"])

    events = [
        json.loads(line[5:].strip())
        for line in raw.splitlines()
        if line.startswith("data:")
    ]
    assert len(events) == 4
    assert events[0] == {"delta": "", "reasoning_delta": "step 1"}
    assert events[1] == {"delta": "Hello ", "reasoning_delta": ""}
    assert events[2] == {"delta": "world", "reasoning_delta": ""}
    assert events[3]["done"] is True
    assert events[3]["content"] == "Hello world"
    assert events[3]["usage"] == {"total_tokens": 9}
    assert events[3]["timings"] == {"predicted_per_second": 42.0}
    assert events[3]["learn"] == {"logged": True}
    assert learn_calls == [("Say hi", "Hello world")]


def test_bench_endpoint(api_server, monkeypatch, tmp_path):
    import subprocess
    from raptor import benchstore

    base, _cfg, _tmp = api_server

    # 1. No engine -> 400
    monkeypatch.setattr(engines, "primary_engine", lambda *_a, **_k: None)
    code, res = _post(base, "/api/bench", {"model": "demo"})
    assert code == 400
    assert res["ok"] is False

    # 2. Engine present, model not found -> 404
    fake_bench = tmp_path / "llama-bench"
    fake_bench.write_text("stub", encoding="utf-8")
    fake_engine = SimpleNamespace(
        binary=lambda name: fake_bench if name == "llama-bench" else None,
        env=lambda: {},
    )
    monkeypatch.setattr(engines, "primary_engine", lambda *_a, **_k: fake_engine)
    monkeypatch.setattr(dashboard, "_find_model", lambda _cfg, _q: (None, None))
    code, res = _post(base, "/api/bench", {"model": "missing"})
    assert code == 404
    assert res["ok"] is False

    # 3. Engine + model present -> runs llama-bench, saves to benchstore, returns summary
    fake_model = SimpleNamespace(id="demo-q4", path=str(tmp_path / "demo.gguf"))
    fake_plan = {"placement": "gpu", "gpu_layers": 32, "total_layers": 32, "ctx_pick": 8192, "kv": "q8"}
    monkeypatch.setattr(dashboard, "_find_model", lambda _cfg, _q: (fake_model, fake_plan))

    bench_json = json.dumps([
        {"n_prompt": 128, "n_gen": 0, "avg_ts": 412.5},
        {"n_prompt": 0, "n_gen": 64, "avg_ts": 54.2},
    ])
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **_kw: SimpleNamespace(returncode=0, stdout=bench_json, stderr=""),
    )

    saved_calls: list[tuple] = []
    monkeypatch.setattr(
        benchstore,
        "save_benchmark",
        lambda mid, ctx, kv, rec: (saved_calls.append((mid, ctx, kv, rec)) or tmp_path / "bench.json"),
    )

    code, res = _post(base, "/api/bench", {"model": "demo-q4"})
    assert code == 200
    assert res["ok"] is True
    assert res["model"] == "demo-q4"
    assert isinstance(res["summary"], list) and len(res["summary"]) >= 2
    assert len(saved_calls) == 1
    assert saved_calls[0][0] == "demo-q4"


def test_learn_research_and_chat_defaults_smart(api_server, monkeypatch):
    base, _cfg, _tmp = api_server

    # 1. POST /api/learn/research
    code_bad, res_bad = _post(base, "/api/learn/research", {"topic": ""})
    assert code_bad == 400
    assert res_bad["ok"] is False

    seen_topics: list[str] = []

    def _fake_research(topic: str):
        seen_topics.append(topic)
        return {
            "ok": True,
            "topic": topic,
            "sources": [{"title": "Python 3.13", "url": "https://docs.python.org/3.13/"}],
            "lessons_added": 1,
            "lessons": [{"id": "s-1", "name": "python-313", "instruction": "Use Python 3.13 features."}],
        }

    monkeypatch.setattr(learn, "research_and_learn", _fake_research, raising=False)
    code, res = _post(base, "/api/learn/research", {"topic": "Python 3.13"})
    assert code == 200
    assert res["ok"] is True
    assert res["lessons_added"] == 1
    assert seen_topics == ["Python 3.13"]

    # 2. POST /api/chat defaults to tools_profile="smart", injects learn.system_for, and logs finish_task
    monkeypatch.setattr(srv, "running_state", lambda: {"host": "127.0.0.1", "port": 8080, "model": "demo-llm"})
    monkeypatch.setattr(learn, "load_playbook", lambda: {"version": 2, "skills": [{"id": "s1", "name": "web-fact", "instruction": "Always cite 2026 facts."}]})
    monkeypatch.setattr(learn, "system_for", lambda base_sys, pb, prompt="": (f"{base_sys or ''}\n[Playbook] Always cite 2026 facts.".strip(), pb["skills"]))

    tool_calls: list[dict] = []

    def _fake_tool_loop(url, payload, **kw):
        tool_calls.append({"payload": payload, "kw": kw})
        return {
            "ok": True,
            "content": "Here are the latest 2026 facts.",
            "tool_trace": [{"name": "web_search", "ok": True}],
            "usage": {"total_tokens": 25},
            "timings": {},
            "steps": 2,
        }

    monkeypatch.setattr(runner, "run_tool_loop", _fake_tool_loop)

    finish_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(learn, "finish_task", lambda prompt, out, **_kw: (finish_calls.append((prompt, out)) or {"logged": True}))

    code, chat_res = _post(base, "/api/chat", {"prompt": "What is new in 2026?"})
    assert code == 200
    assert chat_res["ok"] is True
    assert chat_res["tool_trace"] == [{"name": "web_search", "ok": True}]
    assert chat_res["learn"] == {"logged": True}
    assert len(tool_calls) == 1
    assert tool_calls[0]["kw"]["tools_profile"] == "smart"
    sys_msgs = [m["content"] for m in tool_calls[0]["payload"]["messages"] if m.get("role") == "system"]
    assert any("Always cite 2026 facts." in s for s in sys_msgs)
    assert finish_calls == [("What is new in 2026?", "Here are the latest 2026 facts.")]

