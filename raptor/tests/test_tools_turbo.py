"""Unit tests for smart tools, intelligence-preserving harness, and Turbo UX upgrades."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from raptor import cli, config as raptor_config, dashboard, learn, pull, run as runner


def test_config_turbo_defaults_and_validation():
    cfg = raptor_config.Config()
    assert cfg["turbo_profile"] == "auto"
    assert cfg["flash_attn"] is True
    assert cfg["batch_size"] is None
    assert cfg["ubatch_size"] is None
    assert cfg["draft_model"] is None

    cfg2 = raptor_config.Config({
        "turbo_profile": "invalid",
        "flash_attn": "yes",
        "batch_size": 0,
        "ubatch_size": True,
        "draft_model": 123,
        "kv": "q8_q4",
    })
    assert cfg2["turbo_profile"] == "auto"
    assert cfg2["flash_attn"] is True
    assert cfg2["batch_size"] is None
    assert cfg2["ubatch_size"] is None
    assert cfg2["draft_model"] is None
    assert cfg2["kv"] == "q8_q4"
    assert len(cfg2.warnings) == 5


def test_select_skills_topic_boosting():
    pb = {
        "version": 3,
        "skills": [
            {"id": "s1", "name": "general-style", "instruction": "Use bullet points for clarity.",
             "tags": ["writing"], "confidence": 0.95, "hits": 5, "created": 1.0},
            {"id": "s2", "name": "sql-indexing", "instruction": "Use B-tree indexes for PostgreSQL queries.",
             "tags": ["postgres", "database"], "confidence": 0.60, "hits": 1, "created": 2.0},
            {"id": "s3", "name": "pytest-fixtures", "instruction": "Use pytest tmp_path for isolated tests.",
             "tags": ["python", "testing"], "confidence": 0.70, "hits": 2, "created": 3.0},
        ],
    }
    # Without prompt: highest confidence wins first
    no_prompt = learn.select_skills(pb, max_skills=2, max_chars=240)
    assert no_prompt[0]["id"] == "s1"

    # With PostgreSQL prompt: sql-indexing is boosted to the top despite lower confidence
    boosted = learn.select_skills(pb, max_skills=2, max_chars=260,
                                  prompt="How do I optimize PostgreSQL queries with indexes?")
    assert boosted[0]["id"] == "s2"


def test_run_modes_and_verify_helpers():
    sys_code, temp_code = runner.apply_mode("code")
    assert temp_code == pytest.approx(0.15)
    assert "code" in (sys_code or "").lower()

    sys_reason, temp_reason = runner.apply_mode("reason", system="Be brief.")
    assert temp_reason == pytest.approx(0.3)
    assert "step by step" in (sys_reason or "").lower()
    assert "Be brief." in (sys_reason or "")

    ok, parsed, err = runner.verify_json('```json\n{"a": 1}\n```')
    assert ok and parsed == {"a": 1} and err is None

    ok_bad, _, err_bad = runner.verify_json("{not valid json")
    assert not ok_bad and err_bad is not None

    ok_py, err_py = runner.verify_python_code("```python\ndef add(a, b):\n    return a + b\n```")
    assert ok_py and err_py is None

    ok_py_bad, err_py_bad = runner.verify_python_code("```python\ndef broken(:\n    pass\n```")
    assert not ok_py_bad and "SyntaxError" in (err_py_bad or "")

    best, meta = runner.pick_self_consistency(["42", "41", "42"], prompt="What is 6*7?")
    assert best == "42"
    assert meta["consensus_votes"] == 2


def test_run_with_verify_repair_and_self_consistency():
    # JSON repair retry
    calls = []

    def fake_json_chat(payload):
        calls.append(payload)
        if len(calls) == 1:
            return {"content": "{bad json", "finish_reason": "stop"}
        return {"content": '{"ok": true}', "finish_reason": "stop"}

    res = runner.run_with_verify(fake_json_chat, "Return JSON", mode="code", verify="json")
    assert len(calls) == 2
    assert res["verify"]["ok"] is True
    assert res["verify"]["repaired"] is True
    assert json.loads(res["content"]) == {"ok": True}

    # Code AST repair retry
    code_calls = []

    def fake_code_chat(payload):
        code_calls.append(payload)
        if len(code_calls) == 1:
            return {"content": "```python\ndef f(:\n  pass\n```", "finish_reason": "stop"}
        return {"content": "```python\ndef f():\n  return 1\n```", "finish_reason": "stop"}

    res_code = runner.run_with_verify(fake_code_chat, "Write f()", mode="code", verify="code")
    assert len(code_calls) == 2
    assert res_code["verify"]["ok"] is True
    assert res_code["verify"]["repaired"] is True

    # Self-consistency sampling
    sc_iter = iter([
        {"content": "Paris", "finish_reason": "stop"},
        {"content": "Lyon", "finish_reason": "stop"},
        {"content": "Paris", "finish_reason": "stop"},
    ])
    res_sc = runner.run_with_verify(lambda _p: next(sc_iter), "Capital of France?", verify="self-consistency", samples=3)
    assert res_sc["content"] == "Paris"
    assert res_sc["verify"]["consensus_votes"] == 2


def test_choose_best_quant_and_recommend_draft_pair():
    files = [
        {"rfilename": "Qwen3-8B-Q6_K.gguf", "size": int(6.6 * 1024 * 1024 * 1024)},
        {"rfilename": "Qwen3-8B-Q5_K_M.gguf", "size": int(5.7 * 1024 * 1024 * 1024)},
        {"rfilename": "Qwen3-8B-Q4_K_M.gguf", "size": int(4.7 * 1024 * 1024 * 1024)},
        {"rfilename": "Qwen3-8B-IQ4_XS.gguf", "size": int(4.2 * 1024 * 1024 * 1024)},
        {"rfilename": "Qwen3-8B-IQ3_M.gguf", "size": int(3.5 * 1024 * 1024 * 1024)},
    ]
    # 12 GB VRAM -> Q6_K fits 100%
    assert pull.choose_best_quant(files, vram_mb=12288) == "Q6_K"
    # 8 GB VRAM (85% = 6963 MB) -> Q6_K (6758 MB) fits
    assert pull.choose_best_quant(files, vram_mb=8192) == "Q6_K"
    # 6 GB VRAM (85% = 5222 MB) -> Q4_K_M (4812 MB) fits, Q5_K_M (5836 MB) does not
    assert pull.choose_best_quant(files, vram_mb=6144) == "Q4_K_M"
    # 4.5 GB VRAM (85% = 3916 MB) -> IQ3_M (3584 MB) fits
    assert pull.choose_best_quant(files, vram_mb=4608) == "IQ3_M"

    local_models = [
        SimpleNamespace(name="Llama-3.2-1B-Instruct-Q4_K_M", path="/models/llama1b.gguf", params=int(1e9),
                        special=None, category="llm"),
        SimpleNamespace(name="Qwen3-0.6B-Q4_K_M", path="/models/qwen3-0.6b.gguf", params=int(0.6e9),
                        special="drafter", category="llm"),
        SimpleNamespace(name="Qwen3-8B-Q4_K_M", path="/models/qwen3-8b.gguf", params=int(8e9),
                        special=None, category="llm"),
    ]
    rec = pull.recommend_draft_pair("Qwen3-8B-Q4_K_M", local_models)
    assert rec is not None
    assert rec["name"] == "Qwen3-0.6B-Q4_K_M"
    assert rec["path"] == "/models/qwen3-0.6b.gguf"

    assert pull.recommend_draft_pair("Mistral-7B-Instruct", local_models) is None


def test_raptor_turbo_json_and_apply(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path))
    fake_prof = SimpleNamespace(
        gpu=SimpleNamespace(name="RTX 3060 6GB", vram_mb=6144.0, free_mb=5800.0),
        vram_mb=6144.0,
        vram_gib=6.0,
        ram_total_gb=16.0,
        ram_available_gb=10.5,
        cpu_cores=6,
        cpu_threads=12,
    )
    monkeypatch.setattr(cli, "_profile", lambda cfg=None: fake_prof)

    rc = cli.main(["turbo", "speed", "--json", "--apply"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["applied"] is True
    assert out["profile"] == "speed"
    assert out["flash_attn"] is True
    assert out["parallel"] == 1
    assert out["batch_size"] == 1024
    assert out["ubatch_size"] == 256
    assert out["kv"] == "q8_q4"

    saved = raptor_config.load_config()
    assert saved["turbo_profile"] == "speed"
    assert saved["kv"] == "q8_q4"
    assert saved["batch_size"] == 1024
    assert saved["ubatch_size"] == 256


def test_dashboard_exposes_turbo_controls():
    assert 'id="turbosel"' in dashboard.CONSOLE_HTML
    assert 'id="facheck"' in dashboard.CONSOLE_HTML
    assert 'value="q8_q4"' in dashboard.CONSOLE_HTML
    assert 'id="draftinp"' in dashboard.CONSOLE_HTML
