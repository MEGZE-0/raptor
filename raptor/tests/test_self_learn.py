"""Unit tests for autonomous self-learning from mistakes & self-fine-tuning."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from raptor import finetune as ft, learn


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    m = tmp_path / "models"
    m.mkdir()
    monkeypatch.setenv("RAPTOR_HOME", str(h))
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(m))
    monkeypatch.delenv("RAPTOR_MODELS_EXTRA", raising=False)
    return h


def test_record_mistake_and_list_mistakes(home):
    assert learn.list_mistakes() == []

    # Unrepaired mistake logs to mistakes.jsonl without adding an anti-bug skill
    r1 = learn.record_mistake(
        prompt="Parse JSON config in Python",
        initial_output="json.load('bad')",
        error="TypeError: expected file-like object",
        model="qwen3-4b",
    )
    assert r1["ok"] is True
    assert r1["record"]["repaired"] is False
    assert r1["lesson"] is None
    assert learn.load_playbook()["skills"] == []

    # Repaired mistake logs and immediately adds an anti-bug skill to the playbook
    r2 = learn.record_mistake(
        prompt="Parse JSON config in Python",
        initial_output="json.load('{\"a\": 1}')",
        error="TypeError: str has no read",
        corrected_output="json.loads('{\"a\": 1}')",
        model="qwen3-4b",
    )
    assert r2["ok"] is True
    assert r2["record"]["repaired"] is True
    assert r2["lesson"] is not None
    assert "anti-bug" in r2["lesson"]["tags"]

    pb = learn.load_playbook()
    assert pb["version"] == 1
    assert len(pb["skills"]) == 1
    assert "anti-bug" in pb["skills"][0]["tags"]

    # list_mistakes respects limit
    all_m = learn.list_mistakes(limit=20)
    assert len(all_m) == 2
    last_one = learn.list_mistakes(limit=1)
    assert len(last_one) == 1
    assert last_one[0]["id"] == r2["id"]


def test_finish_task_with_verify_records_mistake(home):
    # verify.ok == True -> no mistake recorded
    res_ok = learn.finish_task(
        "Explain Python lists",
        "Python lists are ordered, mutable sequences.\n\n1. Create with `[]`.\n2. Append with `.append()`.",
        verify={"ok": True},
    )
    assert res_ok["task"]["verify"] == {"ok": True}
    assert learn.list_mistakes() == []

    # verify.repaired == True -> persists verify and auto-records mistake + anti-bug skill
    res_rep = learn.finish_task(
        "Write a Python function to reverse a string",
        "def rev(s: str) -> str:\n    return s[::-1]",
        verify={
            "ok": True,
            "repaired": True,
            "initial_output": "def rev(s):\n    return s.reverse()",
            "error": "AttributeError: 'str' object has no attribute 'reverse'",
        },
    )
    assert res_rep["task"]["verify"]["repaired"] is True
    mistakes = learn.list_mistakes()
    assert len(mistakes) == 1
    assert mistakes[0]["repaired"] is True
    assert "s.reverse()" in mistakes[0]["initial_output"]
    assert "s[::-1]" in mistakes[0]["corrected_output"]
    pb = learn.load_playbook()
    assert any("anti-bug" in sk.get("tags", []) for sk in pb["skills"])


def test_reflect_mistakes_deterministic_and_post_fn(home):
    # Seed tasks.jsonl with various failure modes
    learn.append_task({
        "id": "t-low",
        "prompt": "Explain SQLite indexing performance",
        "output": "Short.",
        "quality": {"score": 30.0},
    })
    learn.append_task({
        "id": "t-len",
        "prompt": "Explain Docker multi-stage builds",
        "output": "Docker multi-stage builds use multiple FROM statements...",
        "quality": {"score": 70.0},
        "finish_reason": "length",
    })
    learn.append_task({
        "id": "t-vfail",
        "prompt": "Write SQLite query for top users",
        "output": "SELECT * FROM users;",
        "quality": {"score": 75.0},
        "verify": {"ok": False, "error": "missing ORDER BY and LIMIT"},
    })
    learn.append_task({
        "id": "t-good",
        "prompt": "Explain HTTP status codes",
        "output": "HTTP status codes indicate response outcomes.\n\n1. 2xx success.\n2. 4xx client error.",
        "quality": {"score": 88.0},
    })

    # Deterministic synthesis
    res = learn.reflect_mistakes(limit=30)
    assert res["ok"] is True
    assert res["checked"] == 4
    assert res["lessons_added"] >= 2
    assert all("anti-bug" in l["tags"] for l in res["lessons"])
    pb = learn.load_playbook()
    assert pb["version"] >= 1

    # With post_fn callback
    called = []

    def fake_post(payload):
        called.append(payload)
        return {
            "content": json.dumps({
                "keep": True,
                "name": "anti-bug-custom-rule",
                "lesson": "Always include ORDER BY and LIMIT when querying top records.",
                "tags": ["anti-bug", "sql"],
                "confidence": 0.85,
            })
        }

    learn.record_mistake(
        prompt="Generate PostgreSQL top-N query",
        initial_output="SELECT * FROM orders",
        error="missing LIMIT",
    )
    res2 = learn.reflect_mistakes(post_fn=fake_post, limit=30)
    assert res2["ok"] is True
    assert len(called) >= 1
    assert any(l["name"] == "anti-bug-custom-rule" for l in res2["lessons"])


def test_export_dataset_includes_verified_repairs(home, tmp_path):
    # 1. Task with verify.repaired == True
    learn.append_task({
        "id": "t-rep",
        "prompt": "Fix off-by-one bug in binary search",
        "output": "Use `right = len(arr) - 1` and `while left <= right:`.",
        "quality": {"score": 85.0},
        "verify": {
            "ok": True,
            "repaired": True,
            "initial_output": "Use `right = len(arr)` and `while left < right:`.",
            "error": "missed last element",
        },
    })
    # 2. Mistake logged via record_mistake
    learn.record_mistake(
        prompt="Safely read UTF-8 file in Python",
        initial_output="open(path).read()",
        error="UnicodeDecodeError on Windows",
        corrected_output="Path(path).read_text(encoding='utf-8')",
    )

    out_dir = tmp_path / "ds"
    res = ft.export_dataset(out=out_dir, fmt="both", val_fraction=0.0)
    assert res["ok"] is True

    sft_rows = [json.loads(ln) for ln in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    dpo_rows = [json.loads(ln) for ln in (out_dir / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()]

    assert len(sft_rows) == 2
    assert all(r.get("source") == "verified_repair" for r in sft_rows)
    assert len(dpo_rows) == 2
    assert all(r.get("source") == "verified_repair" for r in dpo_rows)
    assert any("Path(path).read_text" in r["chosen"] and "open(path)" in r["rejected"] for r in dpo_rows)


def test_auto_train_dry_run_model_resolution(home, tmp_path):
    # Seed a verified repair so export_dataset succeeds
    learn.record_mistake(
        prompt="Convert string to int safely in Python",
        initial_output="int(s)",
        error="ValueError on non-numeric",
        corrected_output="int(s) if s.isdigit() else None",
    )

    # 1. No model anywhere -> clear error
    res_none = ft.auto_train({}, dry_run=True)
    assert res_none["ok"] is False
    assert res_none["stage"] == "model"
    assert "no base model" in res_none["error"].lower()

    # 2. Explicit model arg
    res_arg = ft.auto_train({}, model="Qwen/Qwen2.5-Coder-3B-Instruct", dry_run=True)
    assert res_arg["ok"] is True
    assert res_arg["dry_run"] is True
    assert res_arg["model"] == "Qwen/Qwen2.5-Coder-3B-Instruct"
    assert res_arg["plan"]["dry_run"] is True

    # 3. Config train.base_model
    res_cfg = ft.auto_train({"train": {"base_model": "meta-llama/Llama-3.2-3B-Instruct"}}, dry_run=True)
    assert res_cfg["ok"] is True
    assert res_cfg["model"] == "meta-llama/Llama-3.2-3B-Instruct"

    # 4. Active local GGUF's raptor-pull.json repo field
    models_dir = tmp_path / "models" / "qwen-coder"
    models_dir.mkdir(parents=True, exist_ok=True)
    (models_dir / "raptor-pull.json").write_text(
        json.dumps({"format": 1, "repo": "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF", "files": []}),
        encoding="utf-8",
    )
    res_pull = ft.auto_train({}, dry_run=True)
    assert res_pull["ok"] is True
    assert res_pull["model"] == "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF"


def test_research_and_learn_deterministic_and_post_fn(home, tmp_path, monkeypatch):
    from raptor import tools

    fake_results = [
        {
            "title": "Python 3.14 Release Notes (2026)",
            "url": "https://docs.python.org/3.14/whatsnew/",
            "snippet": "Python 3.14 introduces free-threaded improvements and faster JIT specialization.",
        },
        {
            "title": "PEP 750 Template Strings",
            "url": "https://peps.python.org/pep-0750/",
            "snippet": "Template strings (t-strings) provide safe, structured string interpolation.",
        },
    ]

    calls = []

    def fake_web_search(query, max_results=5):
        calls.append((query, max_results))
        return {"ok": True, "query": query, "results": fake_results[:max_results]}

    monkeypatch.setattr(tools, "web_search", fake_web_search, raising=False)

    # 1. Deterministic distillation
    res = learn.research_and_learn("Python 3.14 features", max_results=4)
    assert res["ok"] is True
    assert res["topic"] == "Python 3.14 features"
    assert len(res["sources"]) == 2
    assert 1 <= res["lessons_added"] <= 3
    assert all("web-fact" in l["tags"] for l in res["lessons"])
    assert calls == [("Python 3.14 features", 4)]

    pb = learn.load_playbook()
    assert pb["version"] == 1
    assert len(pb["skills"]) == res["lessons_added"]
    assert all("web-fact" in sk["tags"] for sk in pb["skills"])

    tasks = learn.load_tasks()
    assert len(tasks) == 1
    assert tasks[0]["source"] == "web_research"
    assert tasks[0]["quality"]["score"] >= 50.0

    # Grounded entry in tasks.jsonl is exportable for fine-tuning
    out_dir = tmp_path / "web_ds"
    ds = ft.export_dataset(out=out_dir, fmt="sft", val_fraction=0.0)
    assert ds["ok"] is True
    sft_rows = [json.loads(ln) for ln in (out_dir / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(sft_rows) == 1
    assert "Python 3.14" in sft_rows[0]["messages"][1]["content"]

    # 2. With post_fn synthesis
    post_calls = []

    def fake_post(payload):
        post_calls.append(payload)
        return {
            "content": json.dumps({
                "lessons": [
                    {
                        "name": "py314-t-strings",
                        "lesson": "Use Python 3.14 template strings (t-strings) for safe structured interpolation.",
                        "confidence": 0.9,
                    }
                ]
            })
        }

    res2 = learn.research_and_learn("Python 3.14 t-strings", post_fn=fake_post, max_results=2)
    assert res2["ok"] is True
    assert len(post_calls) == 1
    assert res2["lessons_added"] == 1
    assert res2["lessons"][0]["name"] == "py314-t-strings"
    assert "web-fact" in res2["lessons"][0]["tags"]
    assert learn.load_playbook()["version"] == 2
    assert len(learn.load_tasks()) == 2


def test_research_and_learn_errors(home, monkeypatch):
    from raptor import tools

    assert learn.research_and_learn("   ")["ok"] is False

    monkeypatch.setattr(
        tools, "web_search",
        lambda q, max_results=5: {"ok": False, "error": "network unavailable"},
        raising=False,
    )
    res = learn.research_and_learn("latest AI news")
    assert res["ok"] is False
    assert "network unavailable" in res["error"]


def test_finish_task_short_chat_and_verify_fail(home):
    # Short answer for a detailed prompt scores < 70 and auto-extracts a lesson
    res_short = learn.finish_task(
        "Explain how Raft consensus leader election works in distributed systems",
        "Nodes vote for a leader.",
    )
    assert res_short["quality"]["score"] < 70
    assert res_short["lesson"] is not None
    assert res_short["task"]["reflection"] == "lesson"
    assert learn.load_playbook()["version"] == 1

    # Failed verify without repair extracts an anti-bug lesson and logs mistake
    res_fail = learn.finish_task(
        "Write a valid JSON object for config",
        "{bad json}",
        verify={"ok": False, "error": "JSONDecodeError: Expecting property name"},
    )
    assert res_fail["lesson"] is not None
    assert "anti-bug" in learn.load_playbook()["skills"][-1]["tags"]
    assert len(learn.list_mistakes()) == 1
