"""Unit tests for tools.py, run_tool_loop, connect.py, and importer.py."""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import pytest

from raptor import config as raptor_config, connect, importer, run as runner, tools


def _write_minimal_gguf(path: Path, arch: str = "llama") -> Path:
    """Write a minimal valid GGUF v3 file with one general.architecture KV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    key = b"general.architecture"
    val = arch.encode("utf-8")
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)   # version
    buf += struct.pack("<Q", 0)   # tensor_count
    buf += struct.pack("<Q", 1)   # n_kv
    buf += struct.pack("<Q", len(key)) + key
    buf += struct.pack("<I", 8)   # string type
    buf += struct.pack("<Q", len(val)) + val
    path.write_bytes(bytes(buf))
    return path


# ---------------------------------------------------------------- tools.py

def test_tools_read_file_jail_and_truncate(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    inside = ws / "hello.txt"
    inside.write_text("line1\nline2\nline3\n", encoding="utf-8")
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")

    ctx = tools.ToolContext(workspace=ws, max_output_chars=256)
    ok_res = tools.run_tool("read_file", {"path": "hello.txt", "start_line": 2, "end_line": 3}, ctx=ctx)
    assert ok_res["ok"] is True
    assert ok_res["content"] == "line2\nline3"

    esc_rel = tools.run_tool("read_file", {"path": "../secret.txt"}, ctx=ctx)
    assert esc_rel["ok"] is False
    assert "escapes workspace" in esc_rel["error"]

    esc_abs = tools.run_tool("read_file", {"path": str(outside)}, ctx=ctx)
    assert esc_abs["ok"] is False
    assert "escapes workspace" in esc_abs["error"]

    # Symlink escape check
    link = ws / "escape_link.txt"
    link.symlink_to(outside)
    esc_sym = tools.run_tool("read_file", {"path": "escape_link.txt"}, ctx=ctx)
    assert esc_sym["ok"] is False
    assert "escapes workspace" in esc_sym["error"]


def test_tools_list_search_system_and_gates(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    ctx = tools.ToolContext(workspace=ws, allow_exec=False, allow_net=False)

    listed = tools.run_tool("list_dir", {}, ctx=ctx)
    assert listed["ok"] is True
    assert [e["name"] for e in listed["entries"]] == ["a.py"]

    searched = tools.run_tool("search_files", {"pattern": "greet"}, ctx=ctx)
    assert searched["ok"] is True
    assert len(searched["matches"]) == 1
    assert searched["matches"][0]["path"] == "a.py"

    sys_info = tools.run_tool("system_info", {}, ctx=ctx)
    assert sys_info["ok"] is True
    assert sys_info["ram_total_mb"] >= 0

    # Network & exec gates
    assert tools.run_tool("web_fetch", {"url": "https://example.com"}, ctx=ctx)["ok"] is False
    assert tools.run_tool("run_python", {"code": "print(1)"}, ctx=ctx)["ok"] is False
    assert tools.run_tool("run_shell", {"command": "echo hi"}, ctx=ctx)["ok"] is False

    # SSRF block even when allow_net=True
    net_ctx = tools.ToolContext(workspace=ws, allow_net=True)
    for bad_url in ("http://127.0.0.1:8080/", "http://localhost/admin", "http://169.254.169.254/latest"):
        res = tools.run_tool("web_fetch", {"url": bad_url}, ctx=net_ctx)
        assert res["ok"] is False
        assert "blocked" in res["error"].lower()

    # Exec works when allow_exec=True
    exec_ctx = tools.ToolContext(workspace=ws, allow_exec=True)
    py_res = tools.run_tool("run_python", {"code": "print(2 + 3)"}, ctx=exec_ctx)
    assert py_res["ok"] is True
    assert py_res["stdout"].strip() == "5"


def test_repair_json_and_extract_tool_calls():
    assert tools.repair_json("```json\n{'a': 1, 'b': [2, 3,],}\n```") == {"a": 1, "b": [2, 3]}
    assert tools.repair_json("Here is the JSON: {\"x\": true,}") == {"x": True}

    # Native OpenAI tool_calls
    native = {
        "tool_calls": [
            {"id": "tc_1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
        ]
    }
    c1 = tools.extract_tool_calls(native)
    assert c1 == [{"id": "tc_1", "name": "read_file", "arguments": {"path": "a.py"}}]

    # <tool_call> tags with trailing comma & single quotes
    tagged = {"content": "<tool_call>\n{'name': 'list_dir', 'arguments': {'path': '.',}}\n</tool_call>"}
    c2 = tools.extract_tool_calls(tagged)
    assert len(c2) == 1
    assert c2[0]["name"] == "list_dir"
    assert c2[0]["arguments"] == {"path": "."}

    # Fenced JSON block
    fenced = {"content": "```json\n{\"name\": \"system_info\", \"arguments\": {}}\n```"}
    c3 = tools.extract_tool_calls(fenced)
    assert len(c3) == 1
    assert c3[0]["name"] == "system_info"

    # Malformed tool call detected
    bad = {"content": "<tool_call>{\"name\": \"read_file\", \"arguments\": {broken</tool_call>"}
    c4 = tools.extract_tool_calls(bad)
    assert len(c4) == 1
    assert c4[0].get("parse_error")

    # Profiles
    assert {s.name for s in tools.list_tools("safe")} == {"read_file", "list_dir", "search_files", "system_info"}
    assert "web_fetch" in {s.name for s in tools.list_tools("web")}
    assert "run_python" in {s.name for s in tools.list_tools("dev")}
    assert {s.name for s in tools.list_tools("read_file,list_dir")} == {"read_file", "list_dir"}


def test_mcp_client_stdio_and_config(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "raptor_home"))
    server_script = tmp_path / "mock_mcp.py"
    server_script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method')\n"
        "    if 'id' not in msg: continue\n"
        "    if m == 'initialize':\n"
        "        res = {'protocolVersion': '2024-11-05', 'capabilities': {}}\n"
        "    elif m == 'tools/list':\n"
        "        res = {'tools': [{'name': 'echo', 'description': 'Echo text', 'inputSchema': {'type': 'object'}}]}\n"
        "    elif m == 'tools/call':\n"
        "        res = {'content': [{'type': 'text', 'text': msg['params']['arguments'].get('text', '')}]}\n"
        "    else:\n"
        "        res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg['id'], 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )

    cfg = raptor_config.Config()
    tools.add_mcp_server("demo", [sys.executable, str(server_script)], cfg)
    assert "demo" in cfg.data["mcp_servers"]

    res = tools.run_tool("mcp_demo_echo", {"text": "ping"}, cfg=cfg)
    assert res["ok"] is True
    assert res["result"]["content"][0]["text"] == "ping"

    tools.remove_mcp_server("demo", cfg)
    assert "demo" not in cfg.data["mcp_servers"]


# ---------------------------------------------------------------- run.py

def test_run_with_verify_includes_initial_fields():
    calls = []

    def fake_chat(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"content": "{bad", "finish_reason": "stop"}
        return {"content": '{"fixed": true}', "finish_reason": "stop"}

    res = runner.run_with_verify(fake_chat, "Give JSON", mode="code", verify="json")
    assert res["verify"]["repaired"] is True
    assert res["verify"]["initial_output"] == "{bad"
    assert res["verify"]["initial_error"] is not None


def test_run_tool_loop_mocked_post_chat(tmp_path: Path, monkeypatch):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "note.txt").write_text("secret-value-42", encoding="utf-8")

    seen_payloads = []
    responses = iter([
        # Step 1: malformed tool call -> triggers retry at temperature=0.0
        {
            "ok": True,
            "content": "<tool_call>{\"name\": \"read_file\", \"arguments\": {bad</tool_call>",
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            "timings": {"predicted_per_second": 40.0},
            "response": {"choices": [{"message": {"content": "<tool_call>{\"name\": \"read_file\", \"arguments\": {bad</tool_call>"}}]},
        },
        # Step 1 retry: valid tool call
        {
            "ok": True,
            "content": "",
            "usage": {"prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18},
            "timings": {"predicted_per_second": 42.0},
            "response": {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "note.txt"}'}}],
                    }
                }]
            },
        },
        # Step 2: final answer
        {
            "ok": True,
            "content": "The note says secret-value-42.",
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
            "timings": {"predicted_per_second": 45.0},
            "response": {"choices": [{"message": {"content": "The note says secret-value-42."}}]},
        },
    ])

    def fake_post_chat(url, payload, api_key=None, timeout=60):
        seen_payloads.append(payload)
        return next(responses)

    monkeypatch.setattr(runner, "post_chat", fake_post_chat)

    res = runner.run_tool_loop(
        "http://127.0.0.1:8080",
        {"model": "local", "messages": [{"role": "user", "content": "Read note.txt"}], "temperature": 0.7},
        tools_profile="safe",
        workspace=ws,
    )
    assert res["ok"] is True
    assert res["content"] == "The note says secret-value-42."
    assert len(res["tool_trace"]) == 1
    assert res["tool_trace"][0]["name"] == "read_file"
    assert res["tool_trace"][0]["result"]["content"] == "secret-value-42"
    assert res["usage"]["total_tokens"] == 61
    # Verify retry used temperature=0.0
    assert seen_payloads[1]["temperature"] == 0.0


# ---------------------------------------------------------------- connect.py

def test_connect_targets_build_and_apply(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    cfg = raptor_config.Config({"host": "127.0.0.1", "port": 8099, "model": "qwen3-8b"})

    names = {t["name"] for t in connect.list_targets()}
    assert {"hermes", "claude-code", "codex", "cline", "roo-code", "continue", "opencode", "openai"} <= names

    h = connect.build_connection("hermes", cfg)
    assert h["ok"] is True and h["format"] == "yaml"
    assert "http://127.0.0.1:8099/v1" in h["content"]
    assert "qwen3-8b" in h["content"]

    c = connect.build_connection("claude-code", cfg)
    assert c["ok"] is True and c["format"] == "json"
    assert c["env"]["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8099"

    cx = connect.build_connection("colix", cfg)  # alias -> codex
    assert cx["ok"] is True and cx["target"] == "codex" and cx["format"] == "toml"
    assert "[model_providers.raptor]" in cx["content"]

    ag = connect.build_connection("agent", cfg)  # alias -> openai
    assert ag["ok"] is True and ag["target"] == "openai" and ag["format"] == "env"

    # apply_connection backs up existing JSON and merges
    proj_claude = tmp_path / ".claude" / "settings.json"
    proj_claude.parent.mkdir(parents=True, exist_ok=True)
    proj_claude.write_text(json.dumps({"theme": "dark", "env": {"FOO": "bar"}}), encoding="utf-8")

    applied = connect.apply_connection("claude-code", cfg, project=True)
    assert applied["ok"] is True
    assert Path(applied["backup_path"]).exists()
    merged = json.loads(proj_claude.read_text(encoding="utf-8"))
    assert merged["theme"] == "dark"
    assert merged["env"]["FOO"] == "bar"
    assert merged["env"]["ANTHROPIC_MODEL"] == "qwen3-8b"


# ---------------------------------------------------------------- importer.py

def test_importer_discover_and_import_ollama_and_local(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "raptor_home"))
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(tmp_path / "raptor_models"))

    # Fake Ollama store
    ollama_root = tmp_path / "ollama_models"
    digest = "sha256:abcdef123456"
    blob_path = ollama_root / "blobs" / "sha256-abcdef123456"
    _write_minimal_gguf(blob_path, arch="qwen3")

    manifest_path = ollama_root / "manifests" / "registry.ollama.ai" / "library" / "qwen3" / "8b"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"layers": [{"mediaType": "application/vnd.ollama.image.model", "digest": digest}]}),
        encoding="utf-8",
    )
    monkeypatch.setenv("OLLAMA_MODELS", str(ollama_root))

    discovered = importer.discover_external_models(source="ollama")
    assert len(discovered) == 1
    assert discovered[0]["name"] == "qwen3:8b"
    assert Path(discovered[0]["path"]) == blob_path

    cfg = raptor_config.Config()

    # Dry run import from Ollama
    dry = importer.import_model("qwen3:8b", cfg, source="ollama", mode="link", dry_run=True)
    assert dry["ok"] is True and dry["dry_run"] is True
    assert dry["target_path"].endswith("qwen3-8b.gguf")
    assert not Path(dry["target_path"]).exists()

    # Actual link import from Ollama
    imp = importer.import_model("qwen3:8b", cfg, source="ollama", mode="link")
    assert imp["ok"] is True
    assert Path(imp["target_path"]).exists()
    assert imp["metadata"]["arch"] == "qwen3"

    # Local GGUF register mode
    local_gguf = _write_minimal_gguf(tmp_path / "external" / "custom.gguf", arch="llama")
    reg = importer.import_model(local_gguf, cfg, mode="register")
    assert reg["ok"] is True
    assert str(local_gguf.parent) in cfg.data["model_roots"]

    # Invalid GGUF rejected
    bad_file = tmp_path / "bad.gguf"
    bad_file.write_bytes(b"NOT_A_GGUF")
    bad_res = importer.import_model(bad_file, cfg, mode="copy")
    assert bad_res["ok"] is False
    assert "invalid GGUF" in bad_res["error"]
