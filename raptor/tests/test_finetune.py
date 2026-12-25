"""Tests for the 2.3 fine-tuning layer (`raptor learn export`, `raptor train`): dataset export
(SFT/DPO, min score, deterministic split), config validation, setup plan/steps, training
orchestration with a stubbed trainer/convert subprocess, the eval gate (accept/reject/force),
adapter registry + active map, `server --lora` plumbing, report and dashboard exposure.
No GPU, no network, no real models, no real torch: the trainer subprocess is always stubbed."""
from __future__ import annotations

import json
import os
import threading
import urllib.request
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from raptor import cli, config as raptor_config, finetune as ft, learn, report, server

GOOD_TCP = (
    "TCP opens a connection with a three-step handshake.\n\n"
    "1. The client sends a SYN packet with its initial sequence number.\n"
    "2. The server answers with SYN-ACK, acknowledging the client and sending its own sequence number.\n"
    "3. The client sends ACK and the connection is established.\n\n"
    "The handshake agrees on sequence numbers and confirms both sides can send and receive."
)


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    (tmp_path / "models").mkdir()
    monkeypatch.setenv("RAPTOR_HOME", str(h))
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.delenv("RAPTOR_MODELS_EXTRA", raising=False)
    monkeypatch.delenv("RAPTOR_LLAMA_SRC", raising=False)
    return h


def _good(prompt: str) -> str:
    return (f"{prompt} is best understood step by step.\n\n"
            f"1. First, define the core idea behind {prompt}.\n"
            f"2. Second, walk through a concrete example of {prompt}.\n"
            f"3. Finally, check the result and summarize {prompt}.\n\n"
            f"In short, {prompt} works through these clear steps, and this answer covers each part in plain language.")


def _task(i: int, prompt: str | None = None, answer: str | None = None, score: float = 80, **kw) -> dict:
    p = prompt or f"Explain topic {i} in simple terms"
    rec = {"id": f"t-{i}", "prompt": p, "output": answer if answer is not None else _good(p),
           "quality": {"score": score}}
    rec.update(kw)
    return rec


def _fake_python(home: Path) -> Path:
    py = ft.venv_python(ft.venv_dir())
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("stub python\n", encoding="utf-8")
    return py


def _fake_llama_src(home: Path) -> Path:
    src = ft.llama_dir()
    src.mkdir(parents=True, exist_ok=True)
    (src / "convert_lora_to_gguf.py").write_text("# stub converter\n", encoding="utf-8")
    (src / "conversion").mkdir(exist_ok=True)
    return src


def _make_dataset(tmp_path: Path, name: str = "ds", n: int = 4) -> Path:
    tasks = [_task(i, prompt=f"Explain how component {i} works in a local LLM stack") for i in range(1, n + 1)]
    res = ft.export_dataset(tasks=tasks, out=tmp_path / name, fmt="both", min_score=50, val_fraction=0.25)
    assert res["ok"], res
    return tmp_path / name


def _install_trainer_stub(monkeypatch, *, adapter_fn=None, base_fn=None, failed: str | None = None,
                          write_eval: bool = True, write_gguf: bool = True,
                          train_loss: float = 0.42) -> list[list[str]]:
    calls: list[list[str]] = []
    base_fn = base_fn or (lambda p: "I am sorry, but I cannot help with that request.")
    adapter_fn = adapter_fn or _good

    def fake_exec(cmd, log_path=None, timeout=None, cwd=None, env=None, append=False):
        cmd = [str(c) for c in cmd]
        calls.append(cmd)
        if log_path:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)
            Path(log_path).write_text("stub log\n", encoding="utf-8")
        joined = " ".join(cmd)
        if "peft_trainer.py" in joined and "train" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            if failed:
                (out / "result.json").write_text(json.dumps({"ok": False, "error": failed}), encoding="utf-8")
                return {"ok": False, "rc": 1, "out": failed, "error": "exit code 1", "cmd": cmd}
            (out / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16, "base_model_name_or_path": "x"}),
                                                    encoding="utf-8")
            (out / "adapter_model.safetensors").write_bytes(b"stub")
            (out / "result.json").write_text(json.dumps({
                "ok": True, "train_loss": train_loss, "val_loss": 0.5, "examples": 3, "steps": 2,
                "device": "cuda", "gpu": "Stub GPU", "load_in_4bit": True, "seconds": 1.5,
                "epochs": [{"epoch": 1, "train_loss": train_loss, "val_loss": 0.5}],
            }), encoding="utf-8")
            if write_eval and "--eval-data" in cmd:
                eval_data = Path(cmd[cmd.index("--eval-data") + 1])
                eval_out = Path(cmd[cmd.index("--eval-out") + 1])
                prompts = [json.loads(ln).get("prompt") for ln in eval_data.read_text(encoding="utf-8").splitlines() if ln.strip()]
                exs = [{"prompt": p, "base": base_fn(p), "adapter": adapter_fn(p)} for p in prompts]
                eval_out.write_text(json.dumps({"examples": exs}), encoding="utf-8")
            return {"ok": True, "rc": 0, "out": "trained", "error": None, "cmd": cmd}
        if "convert_lora_to_gguf.py" in joined:
            lora_dir = Path(cmd[-1])
            if not write_gguf:
                return {"ok": False, "rc": 1, "out": "convert failed", "error": "exit code 1", "cmd": cmd}
            (lora_dir / "adapter.gguf").write_bytes(b"GGUF-stub")
            return {"ok": True, "rc": 0, "out": "converted", "error": None, "cmd": cmd}
        return {"ok": True, "rc": 0, "out": "", "error": None, "cmd": cmd}

    monkeypatch.setattr(ft, "_exec", fake_exec)
    return calls


# ---------------------------------------------------------------- dataset export

def test_export_sft_dpo_min_score_split_and_cli(tmp_path, home):
    tasks = [
        _task(1, prompt="Explain how the TCP handshake works"),
        _task(2, prompt="Explain how a hash table resolves collisions"),
        _task(3, prompt="Explain how a B-tree keeps lookups fast"),
        _task(4, prompt="Describe how a process differs from a thread"),
        _task(5, prompt="Explain topic five", score=20),
        _task(6, prompt="Explain something", answer="I am sorry, but I cannot help with that request."),
        _task(7, prompt="Explain empty", answer="   "),
        _task(8, prompt="Explain how compression works", quality={"score": 82},
              draft={"text": "Compression is short. It removes stuff.", "quality": {"score": 30}},
              enhance={"draft_quality": 30, "final_quality": 82, "kept_draft": False}),
        _task(9, prompt="Explain how DNS resolves names", quality={"score": 90},
              draft={"text": "DNS is like a phone book.", "quality": {"score": 90}},
              enhance={"draft_quality": 90, "final_quality": 90, "kept_draft": True}),
    ]
    out1 = tmp_path / "ds1"
    res = ft.export_dataset(tasks=tasks, out=out1, fmt="both", min_score=50, val_fraction=0.25)
    assert res["ok"] and res["dir"] == str(out1)
    c = res["counts"]
    # eligible SFT rows: tasks 1,2,3,4,8,9 = 6 -> val round(6*0.25)=2, train 4
    assert c["sft_train"] == 4 and c["sft_val"] == 2 and c["eval_prompts"] == 2, c
    # DPO pairs: only task 8 (final beat draft and was kept); 1 row -> all train, no val
    assert c["dpo_train"] == 1 and c["dpo_val"] == 0, c
    assert res["skipped"]["below_min_score"] == 1 and res["skipped"]["refusal"] == 1 and res["skipped"]["empty"] == 1
    assert res["source_tasks"] == 9
    for name in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "dpo_val.jsonl", "eval_prompts.jsonl", "meta.json"):
        assert (out1 / name).is_file(), name
    sft_rows = [json.loads(l) for l in (out1 / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()]
    row = sft_rows[0]
    assert [m["role"] for m in row["messages"]] == ["user", "assistant"]
    assert row["messages"][0]["content"] and row["messages"][1]["content"]
    dpo_rows = [json.loads(l) for l in (out1 / "dpo_train.jsonl").read_text(encoding="utf-8").splitlines()]
    assert dpo_rows[0]["prompt"][0]["content"] == "Explain how compression works"
    assert dpo_rows[0]["chosen"].startswith("Explain how compression works is best understood")
    assert dpo_rows[0]["rejected"].startswith("Compression is short")
    meta = json.loads((out1 / "meta.json").read_text(encoding="utf-8"))
    assert meta["counts"] == c and meta["formats"] == ["sft", "dpo"] and meta["dir"] == str(out1)

    # deterministic split: second export gets identical val/train membership
    out2 = tmp_path / "ds2"
    res2 = ft.export_dataset(tasks=tasks, out=out2, fmt="both", min_score=50, val_fraction=0.25)
    assert res2["counts"] == c
    for name in ("sft_train.jsonl", "sft_val.jsonl", "dpo_train.jsonl", "eval_prompts.jsonl"):
        a = sorted((out1 / name).read_text(encoding="utf-8").splitlines())
        b = sorted((out2 / name).read_text(encoding="utf-8").splitlines())
        assert a == b, name
    # no overlap between train and val
    tr = {json.loads(l)["messages"][0]["content"] for l in (out1 / "sft_train.jsonl").read_text(encoding="utf-8").splitlines()}
    va = {json.loads(l)["messages"][0]["content"] for l in (out1 / "sft_val.jsonl").read_text(encoding="utf-8").splitlines()}
    assert not (tr & va) and len(tr | va) == 6

    # sft-only export writes no dpo files; high min_score yields no dataset
    out3 = tmp_path / "ds3"
    r3 = ft.export_dataset(tasks=tasks, out=out3, fmt="sft", min_score=50, val_fraction=0.1)
    assert r3["ok"] and not (out3 / "dpo_train.jsonl").exists() and "dpo_train" not in r3["counts"]
    r4 = ft.export_dataset(tasks=tasks, out=tmp_path / "ds4", fmt="sft", min_score=95)
    assert r4["ok"] is False and r4["dir"] is None and not (tmp_path / "ds4").exists()
    assert "nothing exported" in ft.export_text(r4)
    with pytest.raises(ValueError):
        ft.export_dataset(tasks=tasks, fmt="bogus")


def test_learn_export_cli_and_empty_journal(tmp_path, home, monkeypatch, capsys):
    # empty journal -> rc 1 with a helpful message
    rc = cli.main(["learn", "export"])
    out = capsys.readouterr().out
    assert rc == 1 and "nothing exported" in out
    rc = cli.main(["learn", "export", "--json"])
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False and data["source_tasks"] == 0

    for i in range(3):
        p = f"Explain how stage {i + 1} of the pipeline works"
        learn.append_task(_task(i + 1, prompt=p, answer=_good(p), score=75))

    rc = cli.main(["learn", "export", "--json", "--format", "sft", "--min-score", "60", "--val-fraction", "0.34"])
    assert rc == 0
    res = json.loads(capsys.readouterr().out)
    assert res["ok"] and res["formats"] == ["sft"] and res["counts"]["sft_train"] + res["counts"]["sft_val"] == 3
    d = Path(res["dir"])
    assert d.is_dir() and d.parent == ft.datasets_dir() and (d / "sft_train.jsonl").is_file()
    assert "export" in res["next"] or "train" in res["next"]

    rc = cli.main(["learn", "export", "--out", str(tmp_path / "custom")])
    assert rc == 0
    txt = capsys.readouterr().out
    assert "RAPTOR · LEARN EXPORT" in txt and str(tmp_path / "custom") in txt


# ---------------------------------------------------------------- config validation

def test_config_train_block_defaults_and_validation(home):
    cfg = raptor_config.Config({})
    assert cfg.warnings == []
    t = cfg.data["train"]
    assert t["epochs"] == 3 and t["lora_r"] == 16 and t["lora_alpha"] == 32 and t["min_gain"] == 1.0
    assert t["load_in_4bit"] is True and t["backend"] == "peft" and t["val_fraction"] == 0.1
    assert t["lr"] == 0.0002 and t["max_seq"] == 1024 and t["grad_accum"] == 8 and t["min_score"] == 50
    bad = raptor_config.Config({"train": {"epochs": 0, "lora_r": "sixteen", "min_gain": 5, "lr": 0.001,
                                       "val_fraction": 0.9, "backend": "unsloth", "load_in_4bit": "yes",
                                       "merge": 1, "venv": 123, "max_seq": 1024}})
    w = " | ".join(bad.warnings)
    for frag in ("train.epochs", "train.lora_r", "train.val_fraction", "train.backend", "train.load_in_4bit",
                 "train.merge", "train.venv"):
        assert frag in w, (frag, w)
    assert "train.max_seq" not in w
    t2 = bad.data["train"]
    assert t2["epochs"] == 3 and t2["lora_r"] == 16 and t2["backend"] == "peft" and t2["load_in_4bit"] is True
    assert t2["min_gain"] == 5.0 and isinstance(t2["min_gain"], float) and t2["lr"] == 0.001
    assert t2["val_fraction"] == 0.1 and t2["merge"] is False and t2["venv"] == ""
    bad.save()
    loaded = raptor_config.load_config()
    assert loaded["train"]["min_gain"] == 5.0
    broken = raptor_config.Config({"train": "nope"})
    assert any("train: expected an object" in x for x in broken.warnings) and broken.data["train"]["epochs"] == 3


# ---------------------------------------------------------------- setup (venv plan + stubbed steps)

def test_setup_dry_run_stub_and_failure(home, monkeypatch, capsys):
    cfg = raptor_config.load_config()
    dry = ft.setup(cfg, dry_run=True)
    assert dry["ok"] and dry["dry_run"] and dry["ran"] is False
    assert dry["steps"][0][-1] == str(ft.venv_dir()) and "venv" in dry["steps"][0] and "-m" in dry["steps"][0]
    flat = [c for s in dry["steps"] for c in s]
    assert "torch" in flat and "peft>=0.10" in flat and "transformers>=4.40" in flat and "bitsandbytes>=0.43" in flat
    dry_idx = ft.setup(cfg, torch_index="https://download.pytorch.org/whl/cu124", dry_run=True)
    assert any("--index-url" in s and "torch" in s for s in dry_idx["steps"])
    assert not ft.venv_python(ft.venv_dir()).exists()
    txt = ft.setup_text(dry)
    assert "dry run" in txt and "venv" in txt and "pip install" in txt

    calls: list[list[str]] = []

    def fake_exec(cmd, log_path=None, timeout=None, cwd=None, env=None, append=False):
        calls.append([str(c) for c in cmd])
        if "venv" in cmd and "-m" in cmd:
            py = ft.venv_python(Path(cmd[-1]))
            py.parent.mkdir(parents=True, exist_ok=True)
            py.write_text("stub", encoding="utf-8")
        return {"ok": True, "rc": 0, "out": "", "error": None, "cmd": cmd}

    monkeypatch.setattr(ft, "_exec", fake_exec)
    res = ft.setup(cfg)
    assert res["ok"] and res["ready"] and res["ran"] and ft.venv_python(ft.venv_dir()).is_file()
    assert Path(res["log"]).is_file()
    assert calls[0][-1] == str(ft.venv_dir()) and "torch" in calls[-1]
    assert "ready" in ft.setup_text(res)
    calls.clear()
    assert ft.setup(cfg)["ok"] and all("venv" not in c for c in calls)

    # external python (train.python) skips venv creation entirely
    ext_py = home / "ext" / "python.exe"
    ext_py.parent.mkdir(parents=True)
    ext_py.write_text("stub", encoding="utf-8")
    cfg_ext = raptor_config.Config({"train": {"python": str(ext_py)}})
    dry_ext = ft.setup(cfg_ext, dry_run=True)
    assert dry_ext["ok"] and dry_ext["external_python"] and all(c[0] == str(ext_py) for c in dry_ext["steps"])
    assert all("venv" not in c for c in dry_ext["steps"])
    missing_ext = ft.setup(raptor_config.Config({"train": {"python": str(home / "nope" / "python.exe")}}), dry_run=True)
    assert missing_ext["ok"] is False and "train.python not found" in missing_ext["error"]

    # failing step propagates the error + tail
    monkeypatch.setattr(ft, "_exec", lambda cmd, **kw: {"ok": False, "rc": 1, "out": "pip exploded", "error": "exit code 1", "cmd": cmd})
    res_fail = ft.setup(cfg)
    assert res_fail["ok"] is False and "setup step" in res_fail["error"] and "pip exploded" in res_fail["tail"]
    assert "failed" in ft.setup_text(res_fail)

    # CLI dry-run prints steps and installs nothing
    rc = cli.main(["train", "setup", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "SETUP" in out and "pip install" in out


# ---------------------------------------------------------------- training: eval gate accepts + activates

def _model_dir(tmp_path: Path) -> Path:
    d = tmp_path / "Qwen2.5-Coder-3B-Instruct"
    d.mkdir(exist_ok=True)
    (d / "config.json").write_text("{}", encoding="utf-8")
    return d


def test_train_run_gate_accept_activates_and_converts(home, tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    ds = _make_dataset(tmp_path, "ds", n=4)
    _fake_python(home)
    _fake_llama_src(home)
    cfg = raptor_config.load_config()
    calls = _install_trainer_stub(monkeypatch)
    res = ft.run_train(cfg, model=str(model_dir), data=str(ds), overrides={"epochs": 2, "lora_r": 8})
    assert res["ok"], res
    aid = res["adapter"]
    assert aid.startswith("ad-") and "qwen25coder3b" in aid and res["family"] == "qwen25coder3b"
    tsrc = ft.trainer_path()
    assert tsrc.is_file() and "PEFT" in tsrc.read_text(encoding="utf-8")
    tcmd = calls[0]
    assert "peft_trainer.py" in tcmd[1] and tcmd[2] == "train"
    assert tcmd[tcmd.index("--epochs") + 1] == "2" and tcmd[tcmd.index("--lora-r") + 1] == "8"
    assert "--val-data" in tcmd and "--eval-data" in tcmd and "--eval-out" in tcmd
    assert tcmd[tcmd.index("--out") + 1] == str(ft.adapters_dir() / aid)
    assert any("convert_lora_to_gguf.py" in " ".join(c) for c in calls)
    adir = Path(res["adapter_dir"])
    for name in ("meta.json", "adapter_config.json", "adapter_model.safetensors", "eval_generations.json",
                 "eval_scores.json", "adapter.gguf", "result.json"):
        assert (adir / name).is_file(), name
    assert res["metrics"]["train_loss"] == 0.42 and res["metrics"]["device"] == "cuda"
    ev = res["eval"]
    assert ev["passed"] is True and ev["examples"] >= 1 and ev["delta"] >= 1.0 and ev["adapter_mean"] > ev["base_mean"]
    assert res["gate_passed"] is True and res["activated"] is True and res["activation"]["ok"] is True
    assert res["gguf"] == str(adir / "adapter.gguf") and res["gguf_error"] is None
    meta = json.loads((adir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "trained" and meta["args"]["epochs"] == 2 and meta["args"]["lora_r"] == 8
    assert meta["gguf"] == str(adir / "adapter.gguf") and meta["eval"]["passed"] is True
    assert ft.active_map() == {"qwen25coder3b": aid}
    hit = ft.active_for_model("Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf")
    assert hit and hit["id"] == aid and hit["matched"] == "exact"
    hit2 = ft.active_for_model("FF-Qwen2.5-Coder-3B-Instruct-Q8_0.gguf")
    assert hit2 and hit2["id"] == aid and hit2["matched"] == "family"
    assert ft.active_for_model("Llama-3.1-8B-Instruct-Q4_K_M.gguf") is None
    items = ft.list_adapters()
    assert len(items) == 1 and items[0]["id"] == aid and items[0]["has_weights"] is True and items[0]["gguf"]
    texts = json.loads(json.dumps(items))
    lt = ft.list_text(texts, active=ft.status_dict(cfg)["active"])
    assert aid in lt and "ACTIVE" in lt and "pass" in lt
    st = ft.status_dict(cfg)
    assert st["adapters"] == 1 and st["venv_ready"] is True and st["latest"]["activated"] is True
    assert st["active"][0]["family"] == "qwen25coder3b" and st["hints"] == []
    status_txt = ft.status_text(st)
    assert "RAPTOR · TRAIN" in status_txt and aid in status_txt and "ACTIVE" in status_txt
    run_txt = ft.run_text(res)
    assert "done" in run_txt and "PASSED" in run_txt and "active     YES" in run_txt
    # off / remove
    off = ft.off_adapter()
    assert off["ok"] and off["removed"] == ["qwen25coder3b"] and ft.active_map() == {}
    assert ft.off_adapter(aid)["removed"] == []
    assert "no adapter was active" in ft.use_text(ft.off_adapter(aid))
    rm = ft.remove_adapter(aid)
    assert rm["ok"] and rm["removed"] == [aid] and not adir.exists()
    assert ft.list_adapters() == []
    assert ft.remove_adapter(aid)["ok"] is False


# ---------------------------------------------------------------- training: gate rejects, force, eval rescore, failures

def test_train_run_gate_rejects_force_eval_and_failures(home, tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    ds = _make_dataset(tmp_path, "ds", n=4)
    _fake_python(home)
    _fake_llama_src(home)
    cfg = raptor_config.load_config()
    _install_trainer_stub(monkeypatch, base_fn=_good,
                          adapter_fn=lambda p: "I am sorry, but I cannot help with that request.")
    res = ft.run_train(cfg, model=str(model_dir), data=str(ds))
    assert res["ok"] and res["eval"]["passed"] is False and res["activated"] is False
    assert res["eval"]["delta"] < 0 and "eval gate failed" in res["gate_note"]
    assert "FAILED" in ft.run_text(res)
    aid = res["adapter"]
    assert ft.active_map() == {}
    u = ft.use_adapter(aid)
    assert u["ok"] is False and u["gate"] == "failed" and "eval gate failed" in u["error"]
    assert "not activated" in ft.use_text(u)
    u2 = ft.use_adapter(aid, force=True)
    assert u2["ok"] and u2["forced"] and ft.active_map()[res["family"]] == aid
    assert "forced" in ft.use_text(u2)
    ev = ft.eval_adapter(aid)
    assert ev["ok"] and ev["kind"] == "eval" and ev["passed"] is False and Path(ev["scores_file"]).is_file()
    assert "TRAIN EVAL" in ft.eval_text(ev) and "FAILED" in ft.eval_text(ev)
    assert ft.eval_adapter()["adapter"] == aid
    ft.off_adapter()

    # no saved eval generations -> gate pending; use refuses unless forced
    _install_trainer_stub(monkeypatch, write_eval=False)
    res2 = ft.run_train(cfg, model=str(model_dir), data=str(ds))
    assert res2["ok"] and res2["eval"] is None and res2["gate_passed"] is None and res2["activated"] is False
    assert "no evaluation generations" in res2["gate_note"]
    u3 = ft.use_adapter(res2["adapter"])
    assert u3["ok"] is False and u3["gate"] == "no_eval"
    assert ft.eval_adapter(res2["adapter"])["ok"] is False
    assert ft.use_adapter(res2["adapter"], force=True)["ok"] is True

    # failed trainer -> ok False with the trainer error, listed as failed
    _install_trainer_stub(monkeypatch, failed="CUDA out of memory (stub)")
    res3 = ft.run_train(cfg, model=str(model_dir), data=str(ds))
    assert res3["ok"] is False and res3["status"] == "failed" and "CUDA out of memory" in res3["error"]
    assert "run failed" in ft.run_text(res3) and "CUDA out of memory" in ft.run_text(res3)
    assert any(a["id"] == res3["adapter"] and a.get("status") == "failed" for a in ft.list_adapters())
    assert ft.use_adapter("does-not-exist")["ok"] is False


# ---------------------------------------------------------------- dry run, guard rails, auto export

def test_train_run_dry_run_missing_runtime_and_auto_export(home, tmp_path, monkeypatch):
    model_dir = _model_dir(tmp_path)
    ds = _make_dataset(tmp_path, "ds", n=4)
    cfg = raptor_config.load_config()
    plan = ft.run_train(cfg, model=str(model_dir), data=str(ds), dry_run=True,
                        overrides={"load_in_4bit": False, "merge": True})
    assert plan["ok"] and plan["dry_run"] and plan["ran"] is False and plan["venv_ready"] is False
    assert "--no-4bit" in plan["command"] and "--merge" in plan["command"] and "--epochs" in plan["command"]
    assert plan["args"]["load_in_4bit"] is False and plan["args"]["merge"] is True
    assert not ft.adapters_dir().exists() and not ft.trainer_path().exists()
    txt = ft.run_text(plan)
    assert "dry run" in txt and "peft_trainer.py" in txt and "raptor train setup" in txt

    no_model = ft.run_train(cfg, data=str(ds), dry_run=True)
    assert no_model["ok"] is False and no_model["stage"] == "model" and "no base model" in no_model["error"]
    missing = ft.run_train(cfg, model="C:/definitely/not/here/Qwen3-4B", data=str(ds), dry_run=True)
    assert missing["ok"] is False and missing["stage"] == "model" and "not found" in missing["error"]
    bad_backend = ft.run_train(cfg, model=str(model_dir), data=str(ds), dry_run=True,
                               overrides={"backend": "unsloth"})
    assert bad_backend["ok"] is False and "unsupported training backend" in bad_backend["error"]
    bad_data = ft.run_train(cfg, model=str(model_dir), data=str(tmp_path / "no-such-ds"), dry_run=True)
    assert bad_data["ok"] is False and bad_data["stage"] == "dataset"
    hub = ft.run_train(cfg, model="Qwen/Qwen2.5-Coder-3B-Instruct", data=str(ds), dry_run=True)
    assert hub["ok"] and hub["family"] == "qwen25coder3b"

    real = ft.run_train(cfg, model=str(model_dir), data=str(ds))
    assert real["ok"] is False and real["stage"] == "setup" and "raptor train setup" in real["error"]
    assert "run failed" in ft.run_text(real)

    # no dataset yet -> auto-export from the journal, skip GGUF, no eval -> saved but not activated
    for i in range(1, 4):
        p = f"Explain how part {i} of the runtime works"
        learn.append_task(_task(i, prompt=p, answer=_good(p), score=75))
    _fake_python(home)
    calls = _install_trainer_stub(monkeypatch, write_eval=False)
    res = ft.run_train(cfg, model=str(model_dir), data=None, no_gguf=True, timeout=5)
    assert res["ok"], res
    assert res["dataset_auto_exported"] is True and Path(res["dataset"]).is_dir()
    assert res["gguf"] is None and res["gguf_error"] is None and res["activated"] is False
    assert not any("convert_lora_to_gguf.py" in " ".join(c) for c in calls)
    tcmd = calls[0]
    assert "--data" in tcmd and str(Path(res["dataset"]) / "sft_train.jsonl") in tcmd
    assert (Path(res["adapter_dir"]) / "meta.json").is_file()
    assert "dataset_auto_exported" in json.dumps(res) or res["dataset_auto_exported"] is True


# ---------------------------------------------------------------- CLI flow

def test_cli_train_flow(home, tmp_path, monkeypatch, capsys):
    rc = cli.main(["train", "status"])
    out = capsys.readouterr().out
    assert rc == 0 and "RAPTOR · TRAIN" in out and "not set up" in out
    rc = cli.main(["train", "explain", "--json"])
    ex = json.loads(capsys.readouterr().out)
    assert "raptor train" in ex["title"] and "train.venv" in ex["config_keys"]
    rc = cli.main(["train", "explain"])
    out = capsys.readouterr().out
    assert rc == 0 and "raptor train — LoRA" in out
    rc = cli.main(["train", "setup", "--dry-run", "--json"])
    sd = json.loads(capsys.readouterr().out)
    assert rc == 0 and sd["dry_run"] and any("venv" in s for s in sd["steps"])
    rc = cli.main(["train", "run", "--dry-run", "--json"])
    rd = json.loads(capsys.readouterr().out)
    assert rc == 1 and rd["ok"] is False and rd["stage"] == "export"
    rc = cli.main(["train", "list"])
    out = capsys.readouterr().out
    assert rc == 0 and "no adapters yet" in out

    for i in range(1, 5):
        p = f"Explain how module {i} of the local stack works"
        learn.append_task(_task(i, prompt=p, answer=_good(p), score=78))
    model_dir = _model_dir(tmp_path)
    _fake_python(home)
    _fake_llama_src(home)
    raptor_config.Config({"train": {"base_model": str(model_dir)}}).save()

    rc = cli.main(["train", "run", "--dry-run"])
    out = capsys.readouterr().out
    assert rc == 0 and "dry run" in out and str(model_dir) in out and "auto-exported" in out

    _install_trainer_stub(monkeypatch, base_fn=_good,
                          adapter_fn=lambda p: "I am sorry, but I cannot help with that request.")
    rc = cli.main(["train", "run", "--epochs", "1", "--lora-r", "8", "--json"])
    res = json.loads(capsys.readouterr().out)
    assert rc == 0 and res["ok"] and res["activated"] is False and res["eval"]["passed"] is False
    aid = res["adapter"]
    assert res["args"]["epochs"] == 1 and res["args"]["lora_r"] == 8

    rc = cli.main(["train", "list"])
    out = capsys.readouterr().out
    assert rc == 0 and aid in out and "fail" in out and "ACTIVE" not in out
    rc = cli.main(["train", "status"])
    out = capsys.readouterr().out
    assert rc == 0 and aid in out and "inactive" in out
    rc = cli.main(["train", "use", aid])
    out = capsys.readouterr().out
    assert rc == 1 and "eval gate failed" in out
    rc = cli.main(["train", "use", aid, "--force"])
    out = capsys.readouterr().out
    assert rc == 0 and "activated adapter" in out and aid in out
    rc = cli.main(["train", "status", "--json"])
    stj = json.loads(capsys.readouterr().out)
    assert stj["adapters"] == 1 and stj["active"][0]["adapter"] == aid and stj["latest"]["activated"] is True
    rc = cli.main(["train", "off"])
    out = capsys.readouterr().out
    assert rc == 0 and "deactivated" in out and ft.active_map() == {}
    rc = cli.main(["train", "off"])
    out = capsys.readouterr().out
    assert rc == 0 and "no adapter was active" in out
    rc = cli.main(["train", "use"])
    out = capsys.readouterr().out
    assert rc == 2 and "usage: raptor train use" in out
    rc = cli.main(["train", "eval", aid])
    out = capsys.readouterr().out
    assert rc == 0 and "TRAIN EVAL" in out and "FAILED" in out
    rc = cli.main(["train", "remove", aid])
    out = capsys.readouterr().out
    assert rc == 2 and "without --yes" in out and (ft.adapters_dir() / aid).is_dir()
    rc = cli.main(["train", "remove", aid, "--yes"])
    out = capsys.readouterr().out
    assert rc == 0 and "removed adapter" in out and not (ft.adapters_dir() / aid).exists()
    rc = cli.main(["train", "eval", aid])
    out = capsys.readouterr().out
    assert rc == 1 and "not found" in out


# ---------------------------------------------------------------- server / serve / run attach

def test_server_lora_command_and_serve_run_attach(home, tmp_path, monkeypatch, capsys):
    cfg = raptor_config.load_config()
    plan = {"path": str(tmp_path / "m.gguf"), "placement": "gpu", "gpu_layers": 20, "total_layers": 24,
            "ctx_pick": 8192, "kv": "q8", "flags": [], "category": "llm", "verdict": "fits on GPU"}
    eng = tmp_path / "eng"
    eng.mkdir()
    (eng / "llama-server.exe").write_bytes(b"")
    lora_file = tmp_path / "adapter.gguf"
    lora_file.write_bytes(b"GGUF")
    cmd = server.build_command(eng, plan, cfg, lora=[str(lora_file)])
    assert "--lora" in cmd and cmd[cmd.index("--lora") + 1] == str(lora_file)
    assert "--lora" in server._FLAGS_WITH_VALUE
    assert "--lora" not in server.build_command(eng, plan, cfg)
    assert server.build_command(eng, plan, cfg, lora=str(lora_file)).count("--lora") == 1

    aid = "ad-test-serve"
    adir = ft.adapters_dir() / aid
    adir.mkdir(parents=True)
    (adir / "adapter.gguf").write_bytes(b"GGUF")
    meta = {"id": aid, "model": "Qwen2.5-Coder-3B-Instruct", "family": "qwen25coder3b", "status": "trained",
            "eval": {"examples": 4, "base_mean": 40.0, "adapter_mean": 80.0, "delta": 40.0, "min_gain": 1.0,
                     "passed": True},
            "gguf": str(adir / "adapter.gguf")}
    (adir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert ft.use_adapter(aid)["ok"] is True

    m = SimpleNamespace(id="m1", name="Qwen2.5-Coder-3B-Instruct-Q4_K_M",
                        path=str(tmp_path / "Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf"),
                        size_gib=2.0, category="llm", role="")
    monkeypatch.setattr(cli, "_resolve_model", lambda q: (m, [m]))
    monkeypatch.setattr(cli, "_engine_or_fail", lambda c: SimpleNamespace(dir=str(eng)))
    monkeypatch.setattr(cli, "_serve_key", lambda a, s, c: None)
    monkeypatch.setattr(cli, "_plan", lambda *a, **k: dict(plan))
    monkeypatch.setattr(cli, "_profile", lambda c=None: SimpleNamespace())
    monkeypatch.setattr("raptor.roles.find_mmproj_for_plan", lambda plan=None, **k: None)

    rc = cli.main(["serve", "--print-only"])
    out = capsys.readouterr().out
    assert rc == 0 and "--lora" in out and str(adir / "adapter.gguf") in out
    rc = cli.main(["serve", "--print-only", "--no-lora"])
    out = capsys.readouterr().out
    assert rc == 0 and "--lora" not in out
    rc = cli.main(["serve", "--print-only", "--lora", str(tmp_path / "missing.gguf")])
    out = capsys.readouterr().out
    assert rc == 1 and "not found" in out

    calls: dict = {}

    def fake_start(engine_dir, plan_, cfg_=None, **kw):
        calls.clear()
        calls.update(kw)
        return {"ok": True, "api_key": None, "port": int(kw.get("port") or 8080),
                "url": "http://127.0.0.1:8080", "pid": 1, "model": m.name}

    monkeypatch.setattr(server, "start", fake_start)
    monkeypatch.setattr(server, "running_state", lambda: None)
    monkeypatch.setattr(server, "stop", lambda *a, **k: {"stopped": False})
    monkeypatch.setattr(cli, "_find_model_for_run", lambda a, c: (m, [m]))
    monkeypatch.setattr("raptor.run.post_chat",
                        lambda url, payload, api_key=None, timeout=60: {"content": "Hi there", "finish_reason": "stop",
                                                                       "usage": {}, "timings": {}})
    rc = cli.main(["run", "say hi", "--json", "--no-learn", "--timeout", "5"])
    data = json.loads(capsys.readouterr().out)
    assert rc == 0 and data["ok"] is True and data["content"] == "Hi there"
    assert calls.get("lora") == [str(adir / "adapter.gguf")]
    rc = cli.main(["run", "say hi", "--json", "--no-learn", "--no-lora", "--timeout", "5"])
    capsys.readouterr()
    assert rc == 0 and not calls.get("lora")


# ---------------------------------------------------------------- report + dashboard

def test_report_and_dashboard_expose_training(home):
    from raptor import dashboard
    aid = "ad-report"
    adir = ft.adapters_dir() / aid
    adir.mkdir(parents=True)
    gguf = adir / "adapter.gguf"
    gguf.write_bytes(b"GGUF")
    meta = {"id": aid, "created": 1000.0, "model": "Qwen2.5-Coder-3B-Instruct", "family": "qwen25coder3b",
            "status": "trained", "metrics": {"train_loss": 0.5}, "min_gain": 1.0,
            "eval": {"examples": 3, "base_mean": 40.0, "adapter_mean": 82.5, "delta": 42.5, "min_gain": 1.0,
                     "passed": True},
            "gguf": str(gguf)}
    (adir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    assert ft.use_adapter(aid)["ok"] is True
    cfg = raptor_config.load_config()
    prof = SimpleNamespace(os_name="Windows", os_version="10", hostname="t", arch="AMD64", cpu_name="Test CPU",
                           cpu_threads=12, cpu_avx2=True, ram_total_mb=16384, ram_available_mb=8192,
                           gpu=None, vram_gib=0, disk_kind="NVMe", disk_path="C:/m", disk_free_gb=100)
    rep = report.build_report(cfg, profile=prof, models=[], with_doctor=False)
    tr = rep["training"]
    assert tr["adapters"] == 1 and tr["venv_ready"] is False and tr["revert"] == "raptor train off"
    assert tr["active"][0]["adapter"] == aid and tr["latest"]["id"] == aid and tr["latest"]["gain"] == 42.5
    html_doc = report.render_html(rep)
    assert "Fine-tuning adapters" in html_doc and "raptor train off" in html_doc and aid in html_doc
    assert "Generated offline by RAPTOR (raptor)" in html_doc

    Handler = dashboard.Handler

    class H(Handler):
        def log_message(self, *a):  # noqa: D401
            return

    H.cfg = cfg
    H.atlas = None
    httpd = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/api/train", timeout=5) as r:
            data = json.loads(r.read().decode("utf-8"))
        assert data["adapters"] == 1 and data["active"][0]["adapter"] == aid and data["latest"]["id"] == aid
        assert data["files"]["adapters"].endswith("adapters") and data["revert"] == "raptor train off"
    finally:
        httpd.shutdown()
        httpd.server_close()
