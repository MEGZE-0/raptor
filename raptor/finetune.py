"""Fine-tuning layer for raptor: dataset export, LoRA training, eval gate, adapters.

This module is pure Python (standard library only). It never trains by itself:
`raptor train run` launches the standalone PEFT trainer script (`raptor/peft_script.py`)
inside an optional training virtualenv that has torch / transformers / peft
(created by `raptor train setup`). The base model weights are never edited; a small
LoRA adapter directory is saved under `~/.raptor/train/adapters/<id>/`
and, after the eval gate passes, converted to ``adapter.gguf`` so that
`raptor serve` / `raptor run` can attach it with ``llama-server --lora``. Removing or
deactivating the adapter returns to the untouched base model at any time.

Data flow:

    learn/tasks.jsonl ──export──▶ train/datasets/<stamp>/{sft,dpo}_{train,val}.jsonl
        ──train (PEFT QLoRA)──▶ train/adapters/<id>/{adapter_config.json, adapter_model.safetensors}
        ──eval gate (base vs adapter quality on held-out prompts)──▶ meta.json + eval_generations.json
        ──convert (llama.cpp convert_lora_to_gguf.py)──▶ train/adapters/<id>/adapter.gguf
        ──activate──▶ train/active.json  (used by `raptor run` / `raptor serve` via --lora)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from . import peft_script
from .config import DEFAULTS
from .util import home_dir, read_json, write_json

PIP_PACKAGES = ["torch", "transformers>=4.40", "peft>=0.10", "accelerate>=0.30",
                "bitsandbytes>=0.43", "safetensors", "sentencepiece", "protobuf", "gguf",
                "huggingface_hub"]
LLAMA_ZIP_URL = "https://github.com/ggml-org/llama.cpp/archive/refs/heads/master.zip"
BACKENDS = ("peft",)

_REFUSAL_RE = re.compile(
    r"^\s*(?:(?:i'?m|i am)\s+sorry|i apologi[sz]e|i (?:cannot|can't|won't|will not|am unable to|am not able to|"
    r"must decline)|as an ai(?: language model)?\b|sorry,?\s+(?:but\s+)?i\b|cannot\s+help\s+with|can'?t\s+help\s+with)",
    re.I,
)


# ---------------------------------------------------------------- paths

def train_dir() -> Path:
    return home_dir() / "train"


def datasets_dir() -> Path:
    return train_dir() / "datasets"


def adapters_dir() -> Path:
    return train_dir() / "adapters"


def runs_dir() -> Path:
    return train_dir() / "runs"


def active_path() -> Path:
    return train_dir() / "active.json"


def trainer_path() -> Path:
    return train_dir() / "peft_trainer.py"


def llama_dir() -> Path:
    return train_dir() / "llama.cpp"


def train_cfg(cfg: Any = None) -> dict[str, Any]:
    """Effective `train` config block (defaults + user overrides)."""
    out = dict(DEFAULTS.get("train") or {})
    try:
        tc = cfg.get("train") if cfg is not None else None
    except Exception:  # noqa: BLE001
        tc = None
    if isinstance(tc, dict):
        for k, v in tc.items():
            if k in out:
                out[k] = v
    return out


def venv_dir(cfg: Any = None) -> Path:
    tc = train_cfg(cfg)
    v = str(tc.get("venv") or "").strip()
    return Path(v).expanduser() if v else (train_dir() / "venv")


def venv_python(base: str | Path) -> Path:
    b = Path(base)
    return b / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def trainer_python(cfg: Any = None) -> Path | None:
    """Python interpreter with torch/transformers/peft, or None when not set up."""
    tc = train_cfg(cfg)
    py = str(tc.get("python") or "").strip()
    if py:
        p = Path(py).expanduser()
        return p if p.is_file() else None
    p = venv_python(venv_dir(cfg))
    return p if p.is_file() else None


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------- model family matching

_FAMILY_DROP = {"hf", "gguf", "instruct", "it", "chat", "base", "lora", "adapter", "adapter_model"}


def model_family(spec: Any) -> str:
    """Short normalized base-model family key, e.g. 'qwen25coder3b'.

    Used to match an adapter trained on 'Qwen2.5-Coder-3B-Instruct' (HF dir or
    hub id) with a GGUF file like 'Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf'.
    Stops at the parameter-size token (3b, 0.8b -> ...08b) and drops obvious
    packaging words (instruct, base, chat, hf, gguf).
    """
    s = str(spec or "").strip().rstrip("/\\")
    if not s:
        return ""
    base = re.split(r"[/\\]", s)[-1]
    base = re.sub(r"\.(gguf|safetensors|bin|json|py)$", "", base, flags=re.I)
    low = base.lower()
    toks = [t for t in re.split(r"[^a-z0-9]+", low) if t]
    out: list[str] = []
    for t in toks:
        if t in _FAMILY_DROP:
            continue
        out.append(t)
        if re.fullmatch(r"\d+(?:\.\d+)?b", t):
            break
    fam = "".join(out)
    if not fam:
        fam = re.sub(r"[^a-z0-9]+", "", low)
    return fam[:40]


# ---------------------------------------------------------------- dataset export

def _score_of_task(rec: dict[str, Any]) -> float | None:
    q = rec.get("quality")
    if isinstance(q, dict):
        q = q.get("score")
    try:
        return float(q) if q is not None else None
    except (TypeError, ValueError):
        return None


def _split_rows(rows: list[dict[str, Any]], val_fraction: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministic train/val split (hash-sorted; the first n_val rows are validation)."""
    ordered = sorted(rows, key=lambda r: hashlib.sha1(
        json.dumps(r, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest())
    n = len(ordered)
    vf = max(0.0, min(0.5, float(val_fraction or 0.0)))
    if n < 2 or vf <= 0.0:
        return ordered, []
    nv = int(round(n * vf))
    nv = max(1, min(n - 1, nv))
    return ordered[nv:], ordered[:nv]


def export_dataset(tasks: list[dict[str, Any]] | None = None, out: str | Path | None = None,
                   fmt: str = "both", min_score: float = 50.0,
                   val_fraction: float = 0.1) -> dict[str, Any]:
    """Export scored `raptor run` tasks into SFT and/or DPO JSONL datasets.

    SFT rows:  {"messages": [user, assistant]}
    DPO rows:  {"prompt": [user], "chosen": <final>, "rejected": <draft>}  (only when the
               refined final answer beat the draft and was kept)
    All rows are split into deterministic train/val files; `meta.json` records counts.
    """
    from . import learn

    fmt = (fmt or "both").lower()
    if fmt in ("sft", "dpo"):
        fmts = [fmt]
    elif fmt == "both":
        fmts = ["sft", "dpo"]
    else:
        raise ValueError("format must be one of: sft, dpo, both")
    tasks_list = learn.load_tasks() if tasks is None else list(tasks)
    mistakes_list = learn.list_mistakes(limit=0) if tasks is None else []
    tasks = tasks_list
    try:
        min_score = float(min_score)
    except (TypeError, ValueError):
        min_score = 50.0
    try:
        val_fraction = float(val_fraction)
    except (TypeError, ValueError):
        val_fraction = 0.1

    skipped: dict[str, int] = {}
    def _skip(why: str) -> None:
        skipped[why] = skipped.get(why, 0) + 1

    sft: dict[str, dict[str, Any]] = {}
    dpo: dict[str, dict[str, Any]] = {}

    def _add_verified_repair(prompt: str, final_text: str, initial_output: str) -> None:
        if not prompt or not final_text or _REFUSAL_RE.match(final_text):
            return
        if "sft" in fmts:
            key = hashlib.sha1((prompt + "\x00" + final_text).encode("utf-8", "replace")).hexdigest()
            sft[key] = {
                "messages": [{"role": "user", "content": prompt},
                             {"role": "assistant", "content": final_text}],
                "source": "verified_repair",
            }
        if "dpo" in fmts and initial_output and initial_output != final_text and not _REFUSAL_RE.match(initial_output):
            key = hashlib.sha1((prompt + "\x00" + final_text + "\x00" + initial_output).encode("utf-8", "replace")).hexdigest()
            dpo[key] = {
                "prompt": [{"role": "user", "content": prompt}],
                "chosen": final_text,
                "rejected": initial_output,
                "source": "verified_repair",
            }

    for rec in tasks:
        if not isinstance(rec, dict):
            _skip("not_a_task")
            continue
        prompt = str(rec.get("prompt") or "").strip()
        answer = str(rec.get("output") or "").strip()
        if not prompt or not answer:
            _skip("empty")
            continue
        verify = rec.get("verify") if isinstance(rec.get("verify"), dict) else None
        if verify and verify.get("repaired") is True:
            init_out = str(verify.get("initial_output") or (rec.get("draft") or {}).get("text") or "").strip()
            _add_verified_repair(prompt, answer, init_out)
            continue
        q = _score_of_task(rec)
        if q is None:
            q = float(learn.score_answer(answer, prompt).get("score") or 0.0)
        if q < min_score:
            _skip("below_min_score")
            continue
        if _REFUSAL_RE.match(answer):
            _skip("refusal")
            continue
        if "sft" in fmts:
            key = hashlib.sha1((prompt + "\x00" + answer).encode("utf-8", "replace")).hexdigest()
            if key not in sft:
                sft[key] = {"messages": [{"role": "user", "content": prompt},
                                         {"role": "assistant", "content": answer}]}
        if "dpo" in fmts:
            draft = rec.get("draft") if isinstance(rec.get("draft"), dict) else None
            enh = rec.get("enhance") if isinstance(rec.get("enhance"), dict) else {}
            draft_text = str((draft or {}).get("text") or "").strip()
            if not draft_text or enh.get("kept_draft") or draft_text == answer:
                _skip("no_draft_pair")
                continue
            dq = _score_of_task({"quality": (draft or {}).get("quality")}) if draft else None
            if dq is None:
                try:
                    dq = float(enh.get("draft_quality")) if enh.get("draft_quality") is not None else None
                except (TypeError, ValueError):
                    dq = None
            if dq is not None and q <= dq + 0.05:
                _skip("draft_not_worse")
                continue
            if _REFUSAL_RE.match(draft_text):
                _skip("draft_refusal")
                continue
            key = hashlib.sha1((prompt + "\x00" + answer + "\x00" + draft_text).encode("utf-8", "replace")).hexdigest()
            if key not in dpo:
                dpo[key] = {"prompt": [{"role": "user", "content": prompt}], "chosen": answer,
                            "rejected": draft_text}

    for m in mistakes_list:
        if not isinstance(m, dict):
            continue
        prompt = str(m.get("prompt") or "").strip()
        corr = str(m.get("corrected_output") or "").strip()
        init_out = str(m.get("initial_output") or "").strip()
        _add_verified_repair(prompt, corr, init_out)

    if not sft and not dpo:
        return {"ok": False, "error": "no qualifying tasks in the learning journal (need scored answers"
                                      " >= min_score; DPO pairs also need a lower-scoring draft)",
                "source_tasks": len(tasks), "skipped": skipped, "dir": None, "formats": fmts,
                "min_score": min_score, "val_fraction": val_fraction}

    out_dir = Path(out).expanduser() if out else (datasets_dir() / _stamp())
    if out_dir.exists() and out_dir.is_dir() and any(out_dir.iterdir()) and not out:
        # never clobber an earlier automatic export made in the same second
        out_dir = datasets_dir() / (out_dir.name + "-" + hashlib.sha1(str(time.time()).encode()).hexdigest()[:4])
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    counts: dict[str, int] = {}

    def _write(name: str, rows: list[dict[str, Any]]) -> int:
        p = out_dir / name
        with p.open("w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        files[name] = str(p)
        counts[name.replace(".jsonl", "")] = len(rows)
        return len(rows)

    eval_rows: list[dict[str, Any]] = []
    if "sft" in fmts and sft:
        rows = list(sft.values())
        tr, va = _split_rows(rows, val_fraction)
        _write("sft_train.jsonl", tr)
        _write("sft_val.jsonl", va)
        for r in (va or tr)[:200]:
            eval_rows.append({"prompt": r["messages"][0]["content"]})
    if "dpo" in fmts and dpo:
        rows = list(dpo.values())
        tr, va = _split_rows(rows, val_fraction)
        _write("dpo_train.jsonl", tr)
        _write("dpo_val.jsonl", va)
        if not eval_rows:
            for r in (va or tr)[:200]:
                msgs = r.get("prompt") or []
                pr = str(msgs[0].get("content") or "") if msgs and isinstance(msgs[0], dict) else str(r.get("prompt") or "")
                if pr.strip():
                    eval_rows.append({"prompt": pr})
    if eval_rows:
        _write("eval_prompts.jsonl", eval_rows)

    meta = {
        "exported_at": time.time(), "when": datetime.now().isoformat(timespec="seconds"),
        "source_tasks": len(tasks), "formats": fmts, "min_score": min_score,
        "val_fraction": val_fraction, "counts": counts, "skipped": skipped,
        "files": files, "dir": str(out_dir),
        "next": "raptor train run --model <HF model dir or hub id> --data " + str(out_dir),
    }
    write_json(out_dir / "meta.json", meta)
    return {"ok": True, **meta}
# ---------------------------------------------------------------- adapter registry + active map

def _adapter_dir(adapter_id: str) -> Path:
    return adapters_dir() / str(adapter_id)


def _meta_file(d: Path) -> Path:
    return d / "meta.json"


def _update_meta(ad: dict[str, Any], **fields: Any) -> dict[str, Any]:
    d = Path(str(ad.get("dir") or _adapter_dir(str(ad.get("id") or ""))))
    meta = read_json(_meta_file(d), {}) or {}
    if not isinstance(meta, dict):
        meta = {}
    meta.update(fields)
    meta["id"] = ad.get("id") or d.name
    try:
        write_json(_meta_file(d), meta)
    except OSError:
        pass
    return meta


def list_adapters() -> list[dict[str, Any]]:
    """All saved adapters (meta.json merged with on-disk facts), newest first."""
    root = adapters_dir()
    out: list[dict[str, Any]] = []
    if not root.is_dir():
        return out
    for d in root.iterdir():
        if not d.is_dir():
            continue
        meta = read_json(_meta_file(d), {}) or {}
        if not isinstance(meta, dict):
            meta = {}
        item = dict(meta)
        item.setdefault("id", d.name)
        item["id"] = str(item["id"])
        item["dir"] = str(d)
        gguf = d / "adapter.gguf"
        if gguf.is_file():
            item["gguf"] = str(gguf)
        elif not (item.get("gguf") and Path(str(item["gguf"])).is_file()):
            item["gguf"] = None
        item["has_weights"] = (d / "adapter_model.safetensors").is_file() or (d / "adapter_model.bin").is_file()
        try:
            item["created"] = float(item.get("created") or d.stat().st_mtime)
        except (TypeError, ValueError, OSError):
            item["created"] = 0.0
        out.append(item)
    out.sort(key=lambda a: (-float(a.get("created") or 0), str(a.get("id"))))
    return out


def get_adapter(adapter_id: Any) -> dict[str, Any] | None:
    aid = str(adapter_id or "").strip()
    if not aid:
        return None
    items = list_adapters()
    for a in items:
        if a.get("id") == aid:
            return a
    cands = [a for a in items if str(a.get("id") or "").startswith(aid)]
    return cands[0] if len(cands) == 1 else None


def active_map() -> dict[str, str]:
    """{model family: adapter id} for adapters currently attached to `raptor serve` / `raptor run`."""
    data = read_json(active_path(), {}) or {}
    act = data.get("active") if isinstance(data, dict) else {}
    if not isinstance(act, dict):
        return {}
    return {str(k): str(v) for k, v in act.items()}


def _write_active(active: dict[str, str]) -> None:
    write_json(active_path(), {"active": active, "updated": time.time()})


def active_for_model(model: Any = None, model_path: Any = None, model_id: Any = None) -> dict[str, Any] | None:
    """Adapter dict active for this served model (matched by model family), or None."""
    act = active_map()
    if not act:
        return None
    fams: list[str] = []
    for s in (model, model_path, model_id):
        fam = model_family(s)
        if fam and fam not in fams:
            fams.append(fam)
    for fam in fams:
        aid = act.get(fam)
        if aid:
            ad = get_adapter(aid)
            if ad:
                return {**ad, "match": fam, "matched": "exact"}
    for fam in fams:
        for key, aid in act.items():
            if key and (key in fam or fam in key) and min(len(key), len(fam)) >= 6:
                ad = get_adapter(aid)
                if ad:
                    return {**ad, "match": key, "matched": "family"}
    return None


# ---------------------------------------------------------------- evaluation gate

def score_eval(data: Any) -> dict[str, Any]:
    """Score base-vs-adapter generations with the same heuristic as `raptor learn`.

    `data` is the trainer's eval JSON ({"examples": [{"prompt","base","adapter"}]})
    or a plain list of such dicts. Rows where either generation is empty are
    skipped so a failed base generation cannot inflate the gain.
    """
    from . import learn
    if isinstance(data, dict):
        exs = data.get("examples") or []
    elif isinstance(data, list):
        exs = data
    else:
        exs = []
    rows: list[dict[str, Any]] = []
    skipped = 0
    sb = 0.0
    sa = 0.0
    for ex in exs:
        if not isinstance(ex, dict):
            continue
        prompt = str(ex.get("prompt") or "")
        base = str(ex.get("base") or "").strip()
        ada = str(ex.get("adapter") or "").strip()
        if not base or not ada:
            skipped += 1
            continue
        bq = float(learn.score_answer(base, prompt).get("score") or 0.0)
        aq = float(learn.score_answer(ada, prompt).get("score") or 0.0)
        sb += bq
        sa += aq
        rows.append({"prompt": prompt[:300], "base": base[:1200], "adapter": ada[:1200],
                     "base_score": round(bq, 2), "adapter_score": round(aq, 2), "delta": round(aq - bq, 2)})
    n = len(rows)
    return {
        "examples": n, "generated": len(exs), "skipped": skipped,
        "base_mean": round(sb / n, 2) if n else None,
        "adapter_mean": round(sa / n, 2) if n else None,
        "delta": round((sa - sb) / n, 2) if n else None,
        "rows": rows, "when": time.time(),
    }


def _eval_summary(scored: dict[str, Any], min_gain: float) -> dict[str, Any]:
    delta = scored.get("delta")
    passed: bool | None = None
    if scored.get("examples") and delta is not None:
        passed = bool(float(delta) >= float(min_gain))
    return {
        "examples": scored.get("examples", 0), "generated": scored.get("generated", 0),
        "skipped": scored.get("skipped", 0), "base_mean": scored.get("base_mean"),
        "adapter_mean": scored.get("adapter_mean"), "delta": delta,
        "min_gain": float(min_gain), "passed": passed, "scored_at": scored.get("when"),
    }


def use_adapter(adapter_id: Any, force: bool = False, min_gain: float | None = None) -> dict[str, Any]:
    """Activate an adapter for its base-model family, enforcing the eval gate.

    Refuses when there is no saved evaluation or when the adapter did not beat
    the base model by `min_gain` points (default train.min_gain), unless `force`.
    """
    ad = get_adapter(adapter_id)
    if not ad:
        return {"ok": False, "error": f"adapter not found: {adapter_id} (see `raptor train list`)"}
    aid = str(ad["id"])
    tc = train_cfg(None)
    mg = float(tc.get("min_gain", 1.0)) if min_gain is None else float(min_gain)
    ev = ad.get("eval") if isinstance(ad.get("eval"), dict) else None
    delta = ev.get("delta") if ev else None
    reason = ""
    if not force:
        if not ev or delta is None or not ev.get("examples"):
            return {"ok": False, "adapter": aid, "gate": "no_eval",
                    "error": "eval gate: no saved base-vs-adapter evaluation for this adapter — "
                             "run `raptor train run` with eval prompts or pass --force to activate anyway",
                    "eval": ev, "min_gain": mg}
        if float(delta) < mg:
            return {"ok": False, "adapter": aid, "gate": "failed", "eval": ev, "min_gain": mg,
                    "error": f"eval gate failed: adapter {ev.get('adapter_mean')} vs base {ev.get('base_mean')} "
                             f"(delta {float(delta):+.2f} < +{mg:.2f}); pass --force to activate anyway"}
    fam = str(ad.get("family") or model_family(ad.get("model") or aid))
    act = active_map()
    act[fam] = aid
    _write_active(act)
    _update_meta(ad, active_family=fam, activated_at=time.time())
    out: dict[str, Any] = {"ok": True, "adapter": aid, "family": fam, "model": ad.get("model"),
                           "gguf": ad.get("gguf"), "forced": bool(force), "min_gain": mg,
                           "delta": delta, "eval": ev, "mode": "use"}
    if not ad.get("gguf"):
        out["warning"] = ("no adapter.gguf yet — `raptor serve` can only attach GGUF LoRA files; "
                          "convert it (run `raptor train run` again with the same adapter, or use "
                          "llama.cpp convert_lora_to_gguf.py) before serving")
    elif not Path(str(ad["gguf"])).is_file():
        out["warning"] = "adapter.gguf path is missing on disk"
    return out


def off_adapter(adapter_id: Any = None) -> dict[str, Any]:
    """Deactivate one adapter (by id) or all adapters (no id)."""
    act = active_map()
    aid = str(adapter_id or "").strip() or None
    removed: list[str] = []
    for fam, cur in list(act.items()):
        if aid is None or cur == aid:
            removed.append(fam)
            del act[fam]
    if removed:
        _write_active(act)
    if aid and not removed:
        # accept a unique id prefix too
        matches = {cur for cur in act.values() if cur.startswith(aid)}
        if len(matches) == 1:
            full = next(iter(matches))
            removed = [fam for fam, cur in act.items() if cur == full]
            for fam in removed:
                del act[fam]
            _write_active(act)
            aid = full
    return {"ok": True, "mode": "off", "adapter": aid, "removed": sorted(removed),
            "active": active_map()}


def remove_adapter(adapter_id: Any) -> dict[str, Any]:
    """Delete an adapter directory (and deactivate it first)."""
    ad = get_adapter(adapter_id)
    if not ad:
        return {"ok": False, "error": f"adapter not found: {adapter_id} (see `raptor train list`)"}
    aid = str(ad["id"])
    deact = off_adapter(aid)
    d = Path(str(ad["dir"]))
    try:
        if d.is_dir():
            shutil.rmtree(d)
    except OSError as ex:
        return {"ok": False, "error": f"could not remove {d}: {ex}", "adapter": aid}
    return {"ok": True, "mode": "remove", "adapter": aid, "removed": [aid],
            "deactivated": deact.get("removed") or [], "dir": str(d)}


def eval_adapter(adapter_id: Any = None, cfg: Any = None, min_gain: float | None = None) -> dict[str, Any]:
    """Re-score an adapter's saved base-vs-adapter generations with today's heuristic."""
    aid = str(adapter_id or "").strip()
    ad = get_adapter(aid) if aid else None
    if aid and not ad:
        return {"ok": False, "error": f"adapter not found: {adapter_id}"}
    if not ad:
        items = list_adapters()
        if not items:
            return {"ok": False, "error": "no adapters yet — train one with `raptor train run`"}
        act = active_map()
        active_ids = set(act.values())
        ad = next((a for a in items if a.get("id") in active_ids), items[0])
    aid = str(ad["id"])
    ev_file = Path(str(ad["dir"])) / "eval_generations.json"
    if not ev_file.is_file():
        return {"ok": False, "adapter": aid, "error": f"no saved eval generations for {aid} ({ev_file.name} missing)"}
    data = read_json(ev_file, {}) or {}
    scored = score_eval(data)
    tc = train_cfg(cfg)
    mg = float(tc.get("min_gain", 1.0)) if min_gain is None else float(min_gain)
    summary = _eval_summary(scored, mg)
    scores_file = Path(str(ad["dir"])) / "eval_scores.json"
    write_json(scores_file, scored)
    ad2 = {**ad, "eval": summary}
    _update_meta(ad2, eval=summary, eval_scores=str(scores_file), min_gain=mg)
    return {"ok": True, "kind": "eval", "adapter": aid, "eval": summary, "passed": summary.get("passed"),
            "scores_file": str(scores_file), "min_gain": mg}
# ---------------------------------------------------------------- subprocess + setup

def _exec(cmd: list[Any], log_path: str | Path | None = None, timeout: float | None = None,
          cwd: str | Path | None = None, env: dict[str, str] | None = None,
          append: bool = False) -> dict[str, Any]:
    """Run a subprocess (single choke point so tests can stub the trainer/pip).

    Returns {"ok", "rc", "out", "error", "cmd"}. With log_path, combined output is
    written there; otherwise it is captured in memory.
    """
    argv = [str(c) for c in cmd]
    try:
        if log_path:
            lp = Path(log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            mode = "a" if append else "w"
            with lp.open(mode, encoding="utf-8", errors="replace") as f:
                if append:
                    f.write("\n$ " + " ".join(argv) + "\n")
                    f.flush()
                try:
                    cp = subprocess.run(argv, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        cwd=str(cwd) if cwd else None, env=env, timeout=timeout)
                except subprocess.TimeoutExpired:
                    f.write(f"\n[raptor] timed out after {timeout}s\n")
                    return {"ok": False, "rc": -9, "out": "", "error": f"timed out after {timeout}s", "cmd": argv}
            rc = int(cp.returncode)
            try:
                out = lp.read_text(encoding="utf-8", errors="replace")[-4000:]
            except OSError:
                out = ""
            return {"ok": rc == 0, "rc": rc, "out": out, "error": None if rc == 0 else f"exit code {rc}", "cmd": argv}
        cp = subprocess.run(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            cwd=str(cwd) if cwd else None, env=env, timeout=timeout, text=True,
                            encoding="utf-8", errors="replace")
        rc = int(cp.returncode)
        return {"ok": rc == 0, "rc": rc, "out": cp.stdout or "",
                "error": None if rc == 0 else f"exit code {rc}", "cmd": argv}
    except FileNotFoundError as ex:
        return {"ok": False, "rc": 127, "out": "", "error": str(ex), "cmd": argv}
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "rc": 1, "out": "", "error": f"{type(ex).__name__}: {ex}", "cmd": argv}


def _tail(text: Any, n: int = 1200) -> str:
    s = str(text or "")
    return s[-n:]


def setup(cfg: Any = None, base_python: str | None = None, torch_index: str | None = None,
          dry_run: bool = False, timeout: float | None = None) -> dict[str, Any]:
    """Create the optional training virtualenv and pip-install torch/transformers/peft.

    A plain `pip install torch` may fetch a CPU-only wheel (fine for a tiny smoke
    test, far too slow for real fine-tuning). Pass --torch-index, e.g.
    https://download.pytorch.org/whl/cu124, to install a CUDA build. With
    train.python configured no venv is created.
    """
    tc = train_cfg(cfg)
    venv = venv_dir(cfg)
    ext = str(tc.get("python") or "").strip()
    steps: list[list[str]] = []
    py: Path
    if ext:
        py = Path(ext).expanduser()
        if not py.is_file():
            return {"ok": False, "error": f"train.python not found: {py}", "steps": []}
        steps.append([str(py), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])
    else:
        base = str(base_python or sys.executable)
        py = venv_python(venv)
        if not py.is_file():
            steps.append([base, "-m", "venv", str(venv)])
        steps.append([str(py), "-m", "pip", "install", "--upgrade", "pip", "wheel", "setuptools"])
    rest = list(PIP_PACKAGES)
    if torch_index:
        steps.append([str(py), "-m", "pip", "install", "--index-url", str(torch_index), "torch"])
        rest = [p for p in rest if p != "torch"]
    steps.append([str(py), "-m", "pip", "install", *rest])
    plan = {"ok": True, "venv": str(venv) if not ext else None, "python": str(py), "steps": steps,
            "packages": PIP_PACKAGES, "torch_index": torch_index, "external_python": bool(ext)}
    if dry_run:
        return {**plan, "dry_run": True, "ran": False}
    venv.parent.mkdir(parents=True, exist_ok=True)
    log = runs_dir() / f"setup-{_stamp()}.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("", encoding="utf-8")
    except OSError:
        pass
    ran: list[list[str]] = []
    for i, cmd in enumerate(steps):
        res = _exec(cmd, log_path=log, timeout=timeout, append=True)
        ran.append(cmd)
        if not res.get("ok"):
            return {**plan, "ok": False, "ran": True, "steps_done": ran, "failed_step": i,
                    "error": f"setup step {i + 1} failed: {res.get('error')}", "log": str(log),
                    "tail": _tail(res.get("out"))}
    if not py.is_file():
        return {**plan, "ok": False, "ran": True, "error": f"venv python missing after setup: {py}",
                "log": str(log)}
    return {**plan, "ran": True, "steps_done": ran, "log": str(log), "ready": True}


# ---------------------------------------------------------------- trainer script + llama.cpp source

def ensure_trainer_script() -> Path:
    """Write the embedded standalone trainer script under train/ (idempotent)."""
    p = trainer_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    txt = peft_script.SCRIPT
    try:
        if p.is_file() and p.read_text(encoding="utf-8") == txt:
            return p
    except OSError:
        pass
    p.write_text(txt, encoding="utf-8", newline="\n")
    return p


def find_llama_src(llama_src: str | Path | None = None) -> Path | None:
    """Locate a llama.cpp checkout containing convert_lora_to_gguf.py + conversion/."""
    cands: list[Path] = []
    if llama_src:
        cands.append(Path(llama_src).expanduser())
    cands += [llama_dir(), train_dir() / "llama.cpp-master"]
    env_src = os.environ.get("RAPTOR_LLAMA_SRC")
    if env_src:
        cands.append(Path(env_src).expanduser())
    for c in cands:
        if (c / "convert_lora_to_gguf.py").is_file():
            return c
    return None


def fetch_llama_src(dry_run: bool = False, timeout: float = 180.0) -> dict[str, Any]:
    """Download the llama.cpp source archive (for convert_lora_to_gguf.py) into train/llama.cpp."""
    target = llama_dir()
    if (target / "convert_lora_to_gguf.py").is_file():
        return {"ok": True, "dir": str(target), "cached": True}
    if dry_run:
        return {"ok": True, "dir": str(target), "would_download": LLAMA_ZIP_URL, "dry_run": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    zpath = train_dir() / "llama.cpp.zip"
    tmp = train_dir() / "llama.cpp-extract"
    try:
        req = urllib.request.Request(LLAMA_ZIP_URL, headers={"User-Agent": "raptor"})
        with urllib.request.urlopen(req, timeout=timeout) as r, zpath.open("wb") as f:
            shutil.copyfileobj(r, f)
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                name = info.filename
                if name.startswith("/") or ".." in Path(name).parts:
                    continue
                zf.extract(info, tmp)
        tops = [p for p in tmp.iterdir() if p.is_dir()]
        src = tops[0] if tops else tmp
        if not (src / "convert_lora_to_gguf.py").is_file():
            return {"ok": False, "error": "downloaded llama.cpp archive has no convert_lora_to_gguf.py"}
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(src), str(target))
        shutil.rmtree(tmp, ignore_errors=True)
        try:
            zpath.unlink()
        except OSError:
            pass
        return {"ok": True, "dir": str(target), "downloaded": LLAMA_ZIP_URL}
    except Exception as ex:  # noqa: BLE001
        return {"ok": False, "error": f"could not download llama.cpp source: {type(ex).__name__}: {ex}"}


def convert_to_gguf(adapter_id: Any, cfg: Any = None, llama_src: str | None = None,
                    outtype: str = "f16", dry_run: bool = False,
                    timeout: float | None = None) -> dict[str, Any]:
    """Convert a PEFT LoRA adapter to `adapter.gguf` with llama.cpp's convert_lora_to_gguf.py."""
    ad = get_adapter(adapter_id)
    if not ad or not ad.get("id"):
        return {"ok": False, "error": f"adapter not found: {adapter_id}"}
    aid = str(ad["id"])
    d = Path(str(ad["dir"]))
    if not (d / "adapter_config.json").is_file():
        return {"ok": False, "adapter": aid, "error": "adapter_config.json missing (trainer did not save the adapter)"}
    py = trainer_python(cfg)
    src = find_llama_src(llama_src)
    out_file = d / "adapter.gguf"
    if dry_run:
        src_s = str(src) if src else str(llama_dir())
        cmd = [str(py or venv_python(venv_dir(cfg))), str(Path(src_s) / "convert_lora_to_gguf.py"),
               "--outfile", str(out_file), "--outtype", outtype, str(d)]
        if src is None:
            cmd = ["# download", LLAMA_ZIP_URL, "->", str(llama_dir()), ";", *cmd]
        return {"ok": True, "dry_run": True, "adapter": aid, "gguf": str(out_file), "command": cmd,
                "llama_src": src_s, "would_download": src is None}
    if py is None:
        return {"ok": False, "adapter": aid, "error": "no training python found for GGUF conversion (run `raptor train setup`)"}
    if src is None:
        got = fetch_llama_src(dry_run=False)
        if not got.get("ok"):
            return {"ok": False, "adapter": aid, "error": got.get("error")}
        src = Path(str(got["dir"]))
    cmd = [str(py), str(src / "convert_lora_to_gguf.py"), "--outfile", str(out_file),
           "--outtype", outtype, str(d)]
    log = runs_dir() / f"{aid}-gguf.log"
    res = _exec(cmd, log_path=log, cwd=str(src), timeout=timeout)
    if res.get("ok") and out_file.is_file():
        meta = _update_meta(ad, gguf=str(out_file), gguf_outtype=outtype, gguf_when=time.time(),
                            gguf_error=None)
        return {"ok": True, "adapter": aid, "gguf": str(out_file), "command": cmd, "log": str(log),
                "bytes": out_file.stat().st_size, "meta": meta}
    err = res.get("error") or "convert_lora_to_gguf did not produce adapter.gguf"
    _update_meta(ad, gguf_error=str(err))
    return {"ok": False, "adapter": aid, "error": str(err), "command": cmd, "log": str(log),
            "tail": _tail(res.get("out")), "llama_src": str(src)}
# ---------------------------------------------------------------- training run (orchestration)

def _latest_dataset_dir() -> Path | None:
    root = datasets_dir()
    if not root.is_dir():
        return None
    cands = [d for d in root.iterdir() if d.is_dir() and (d / "sft_train.jsonl").is_file()]
    if not cands:
        return None
    cands.sort(key=lambda d: (d.stat().st_mtime, d.name), reverse=True)
    return cands[0]


def _coerce_overrides(base: dict[str, Any], overrides: dict[str, Any] | None) -> dict[str, Any]:
    t = dict(base)
    for k, v in (overrides or {}).items():
        if v is None or k not in t:
            continue
        default = DEFAULTS["train"].get(k)
        try:
            if isinstance(default, bool):
                t[k] = bool(v)
            elif isinstance(default, int):
                t[k] = int(v)
            elif isinstance(default, float):
                t[k] = float(v)
            else:
                t[k] = str(v)
        except (TypeError, ValueError):
            pass
    return t


def run_train(cfg: Any = None, model: str | None = None, data: str | None = None,
              dry_run: bool = False, no_gguf: bool = False,
              overrides: dict[str, Any] | None = None,
              timeout: float | None = None) -> dict[str, Any]:
    """Export (if needed), train a PEFT LoRA adapter, score it, convert to GGUF, activate if the gate passes.

    Never installs anything and never trains in-process: it launches the embedded
    trainer script with the configured training python. `dry_run` returns the plan
    and command without running anything.
    """
    t = _coerce_overrides(train_cfg(cfg), overrides)
    if str(t.get("backend") or "peft") not in BACKENDS:
        return {"ok": False, "error": f"unsupported training backend: {t.get('backend')} (supported: {', '.join(BACKENDS)})"}

    # --- dataset
    data_in = str(data or "").strip()
    data_dir: Path | None = None
    auto_exported = False
    if data_in:
        dp = Path(data_in).expanduser()
        if dp.is_file():
            dp = dp.parent
        if not dp.is_dir():
            return {"ok": False, "error": f"dataset directory not found: {data_in}", "stage": "dataset"}
        data_dir = dp
    else:
        data_dir = _latest_dataset_dir()
        if data_dir is None:
            exp = export_dataset(fmt="both", min_score=float(t.get("min_score", 50.0)),
                                 val_fraction=float(t.get("val_fraction", 0.1)))
            if not exp.get("ok"):
                return {"ok": False, "error": exp.get("error"), "stage": "export", "hint": "run a few tasks with `raptor run` first",
                        "export": exp}
            data_dir = Path(str(exp["dir"]))
            auto_exported = True
    sft_train = data_dir / "sft_train.jsonl"
    if not sft_train.is_file():
        return {"ok": False, "error": f"{data_dir} has no sft_train.jsonl — export an SFT dataset with `raptor learn export --format sft`",
                "stage": "dataset"}
    try:
        if sft_train.stat().st_size == 0:
            return {"ok": False, "error": f"{sft_train} is empty", "stage": "dataset"}
    except OSError:
        pass
    val_file = data_dir / "sft_val.jsonl"
    eval_file = data_dir / "eval_prompts.jsonl"

    # --- base model
    model = str(model or t.get("base_model") or "").strip()
    if not model:
        return {"ok": False, "stage": "model",
                "error": "no base model given: pass --model <local HF safetensors dir or hub id> or set train.base_model",
                "hint": "raptor train run --model \"<path to HF model dir>\"   (or: raptor config --set train.base_model=Qwen/Qwen2.5-Coder-3B-Instruct)"}
    mp = Path(model).expanduser()
    if not mp.is_dir() and (re.match(r"^[A-Za-z]:[\\/]", model) or model.startswith(("/", "\\", ".", "~")) or "\\" in model):
        return {"ok": False, "stage": "model", "error": f"base model directory not found: {model}",
                "hint": "use a Hugging Face safetensors folder (config.json + model*.safetensors) or a hub id like Qwen/Qwen2.5-Coder-3B-Instruct"}
    family = model_family(model) or "model"

    # --- runtime python
    py = trainer_python(cfg)
    if py is None and not dry_run:
        return {"ok": False, "stage": "setup",
                "error": "no training runtime found — run `raptor train setup` first (creates a venv with torch, "
                         "transformers, peft, bitsandbytes in " + str(venv_dir(cfg)) + ")",
                "hint": "raptor train setup", "venv": str(venv_dir(cfg))}
    py_use = py or venv_python(venv_dir(cfg))

    # --- adapter id + trainer command
    aid = f"ad-{_stamp()}-{re.sub(r'[^a-z0-9]', '', family.lower())[:20] or 'model'}"
    if (adapters_dir() / aid).exists():
        aid = aid + "-" + hashlib.sha1(str(time.time_ns()).encode()).hexdigest()[:4]
    adapter_dir = adapters_dir() / aid
    epochs = int(t.get("epochs", 3))
    lora_r = int(t.get("lora_r", 16))
    lora_alpha = int(t.get("lora_alpha", 32))
    lr = float(t.get("lr", 0.0002))
    max_seq = int(t.get("max_seq", 1024))
    batch = int(t.get("batch", 1))
    grad_accum = int(t.get("grad_accum", 8))
    seed = int(t.get("seed", 42))
    mg = float(t.get("min_gain", 1.0))
    eval_limit = int(t.get("eval_prompts", 12))
    load_4bit = bool(t.get("load_in_4bit", True))
    merge = bool(t.get("merge", False))
    eval_out = adapter_dir / "eval_generations.json"
    cmd: list[str] = [
        str(py_use), str(trainer_path()), "train",
        "--model", model, "--data", str(sft_train), "--out", str(adapter_dir),
        "--epochs", str(epochs), "--lora-r", str(lora_r), "--lora-alpha", str(lora_alpha),
        "--lr", str(lr), "--max-seq", str(max_seq), "--batch", str(batch),
        "--grad-accum", str(grad_accum), "--seed", str(seed),
        "--eval-limit", str(eval_limit), "--temperature", "0.7", "--top-p", "0.9",
        "--eval-max-new", "256",
    ]
    if val_file.is_file() and val_file.stat().st_size > 0:
        cmd += ["--val-data", str(val_file)]
    if eval_file.is_file() and eval_file.stat().st_size > 0:
        cmd += ["--eval-data", str(eval_file), "--eval-out", str(eval_out)]
    if not load_4bit:
        cmd += ["--no-4bit"]
    if merge:
        cmd += ["--merge", "--merge-out", str(adapter_dir / "merged")]
    log = runs_dir() / f"{aid}.log"
    args_brief = {"epochs": epochs, "lora_r": lora_r, "lora_alpha": lora_alpha, "lr": lr, "max_seq": max_seq,
                  "batch": batch, "grad_accum": grad_accum, "seed": seed, "min_gain": mg,
                  "eval_prompts": eval_limit, "load_in_4bit": load_4bit, "merge": merge,
                  "backend": "peft"}
    plan = {"ok": True, "dry_run": True, "ran": False, "adapter": aid, "adapter_dir": str(adapter_dir),
            "model": model, "family": family, "dataset": str(data_dir), "dataset_auto_exported": auto_exported,
            "python": str(py_use), "venv_ready": bool(py), "trainer_script": str(trainer_path()),
            "command": cmd, "log": str(log), "args": args_brief, "min_gain": mg, "gguf": None}
    if dry_run:
        return plan

    ensure_trainer_script()
    adapter_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    res = _exec(cmd, log_path=log, timeout=timeout)
    result = read_json(adapter_dir / "result.json", {}) or {}
    if not isinstance(result, dict):
        result = {}
    base_meta: dict[str, Any] = {"id": aid, "created": time.time(), "model": model, "family": family,
                                 "dataset": str(data_dir), "args": args_brief, "min_gain": mg}
    if not res.get("ok") or not result.get("ok") or not (adapter_dir / "adapter_config.json").is_file():
        err = result.get("error") or res.get("error") or "trainer failed"
        if res.get("ok") and result.get("ok") and not (adapter_dir / "adapter_config.json").is_file():
            err = "trainer reported success but adapter_config.json is missing"
        meta = {**base_meta, "status": "failed", "error": str(err)[:600],
                "seconds": round(time.time() - t0, 1), "log": str(log), "command": cmd}
        try:
            write_json(adapter_dir / "meta.json", meta)
        except OSError:
            pass
        return {"ok": False, "adapter": aid, "adapter_dir": str(adapter_dir), "model": model, "family": family,
                "status": "failed", "error": str(err)[:600], "log": str(log), "command": cmd,
                "trainer": result, "tail": _tail(res.get("out")), "seconds": round(time.time() - t0, 1),
                "dry_run": False, "ran": True}

    metrics = {k: result.get(k) for k in ("device", "gpu", "load_in_4bit", "examples", "val_examples", "steps",
                                          "trainable_params", "total_params", "train_loss", "val_loss",
                                          "epochs", "peak_vram_mb", "seconds") if k in result}
    ev_summary = None
    gate_passed: bool | None = None
    ev_scored: dict[str, Any] | None = None
    if eval_out.is_file():
        data_e = read_json(eval_out, {}) or {}
        ev_scored = score_eval(data_e)
        ev_summary = _eval_summary(ev_scored, mg)
        gate_passed = ev_summary.get("passed")
        try:
            write_json(adapter_dir / "eval_scores.json", ev_scored)
        except OSError:
            pass
    meta = {**base_meta, "status": "trained", "finished": time.time(),
            "seconds": round(time.time() - t0, 1), "metrics": metrics, "eval": ev_summary,
            "min_gain": mg, "log": str(log), "command": cmd, "gguf": None, "gguf_error": None}
    write_json(adapter_dir / "meta.json", meta)

    gguf_res: dict[str, Any] | None = None
    if not no_gguf:
        try:
            gguf_res = convert_to_gguf(aid, cfg=cfg)
        except Exception as ex:  # noqa: BLE001
            gguf_res = {"ok": False, "error": f"{type(ex).__name__}: {ex}"}
        if gguf_res.get("ok"):
            meta["gguf"] = gguf_res.get("gguf")
            meta["gguf_error"] = None
        else:
            meta["gguf_error"] = str(gguf_res.get("error") or "gguf conversion failed")[:400]
            try:
                _update_meta({"id": aid, "dir": str(adapter_dir)}, gguf=None, gguf_error=meta["gguf_error"])
            except Exception:  # noqa: BLE001
                pass

    activated = False
    activation: dict[str, Any] | None = None
    gate_note = ""
    if gate_passed is True:
        activation = use_adapter(aid, force=False, min_gain=mg)
        activated = bool(activation.get("ok"))
        if not activated:
            gate_note = str(activation.get("error") or "activation failed")
    elif gate_passed is False and ev_summary:
        gate_note = (f"eval gate failed: adapter {ev_summary.get('adapter_mean')} vs base {ev_summary.get('base_mean')} "
                     f"(delta {float(ev_summary.get('delta') or 0):+.2f} < +{mg:.2f}); adapter saved but not activated "
                     f"(`raptor train use {aid} --force` overrides)")
    else:
        gate_note = ("no evaluation generations were produced, so the adapter was saved but not activated "
                     f"(`raptor train use {aid} --force` overrides)")

    out = {"ok": True, "adapter": aid, "adapter_dir": str(adapter_dir), "model": model, "family": family,
           "dataset": str(data_dir), "dataset_auto_exported": auto_exported, "status": "trained",
           "dry_run": False, "ran": True, "metrics": metrics, "eval": ev_summary,
           "gate_passed": gate_passed, "activated": activated, "activation": activation,
           "gate_note": gate_note, "gguf": meta.get("gguf"), "gguf_error": meta.get("gguf_error"),
           "log": str(log), "command": cmd, "seconds": meta["seconds"], "args": args_brief, "meta": meta}
    if gguf_res is not None and not gguf_res.get("ok"):
        out["gguf_result"] = {"error": gguf_res.get("error"), "log": gguf_res.get("log"),
                              "tail": gguf_res.get("tail")}
    return out


def _resolve_auto_model(cfg: Any = None, model: str | None = None) -> str:
    """Resolve base model from arg -> cfg.train.base_model -> active local GGUF's raptor-pull.json repo."""
    m = str(model or "").strip()
    if m:
        return m
    tc = train_cfg(cfg)
    bm = str(tc.get("base_model") or "").strip()
    if bm:
        return bm
    from .gguf import auto_pick, scan_models
    from .pull import read_manifest
    from .util import models_roots

    models = scan_models(use_cache=True)
    picked = None
    pref = ""
    try:
        pref = str((cfg.get("model") if cfg is not None else "") or "").strip().lower()
    except Exception:  # noqa: BLE001
        pref = ""
    if pref and models:
        for cand in models:
            if pref in cand.id.lower() or pref in cand.name.lower() or pref in cand.path.lower():
                picked = cand
                break
    if picked is None and models:
        picked = auto_pick(models)
    if picked is not None:
        man = read_manifest(Path(picked.path).parent)
        repo = str(man.get("repo") or "").strip()
        if repo:
            return repo
    for root in models_roots():
        if not root.is_dir():
            continue
        for folder in [root, *(p for p in sorted(root.iterdir()) if p.is_dir())]:
            man = read_manifest(folder)
            repo = str(man.get("repo") or "").strip()
            if repo:
                return repo
    return ""


def auto_train(cfg: Any = None, model: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    """Autonomous self-learning & fine-tuning loop:

    1. Reflect on recent mistakes/failures and commit anti-bug lessons.
    2. Export SFT + DPO datasets (including verified repairs).
    3. Resolve base model from arg -> train.base_model -> active local GGUF's raptor-pull.json repo.
    4. If dry_run, return plan summary; else run train -> eval_adapter -> convert_to_gguf -> use_adapter.
    """
    from . import learn

    reflect_res = learn.reflect_mistakes()
    export_res = export_dataset(fmt="both")
    if not export_res.get("ok"):
        return {
            "ok": False,
            "stage": "export",
            "error": export_res.get("error") or "dataset export failed",
            "reflect": reflect_res,
            "export": export_res,
        }

    resolved_model = _resolve_auto_model(cfg, model=model)
    if not resolved_model:
        return {
            "ok": False,
            "stage": "model",
            "error": "no base model found: pass model=..., set train.base_model, or pull a local GGUF with a raptor-pull.json repo",
            "reflect": reflect_res,
            "export": export_res,
        }

    data_dir = export_res.get("dir")
    if dry_run:
        plan = run_train(cfg=cfg, model=resolved_model, data=data_dir, dry_run=True)
        return {
            "ok": bool(plan.get("ok")),
            "dry_run": True,
            "model": resolved_model,
            "dataset": data_dir,
            "reflect": reflect_res,
            "export": export_res,
            "plan": plan,
            "error": plan.get("error"),
        }

    train_res = run_train(cfg=cfg, model=resolved_model, data=data_dir, dry_run=False, no_gguf=True)
    if not train_res.get("ok"):
        return {
            "ok": False,
            "stage": "train",
            "model": resolved_model,
            "dataset": data_dir,
            "reflect": reflect_res,
            "export": export_res,
            "train": train_res,
            "error": train_res.get("error") or "training failed",
        }

    aid = str(train_res["adapter"])
    eval_res = eval_adapter(aid, cfg=cfg)
    gguf_res = convert_to_gguf(aid, cfg=cfg)
    passed = eval_res.get("passed") if eval_res.get("ok") else (train_res.get("eval") or {}).get("passed")
    activation = use_adapter(aid) if passed else None
    return {
        "ok": True,
        "dry_run": False,
        "model": resolved_model,
        "adapter": aid,
        "dataset": data_dir,
        "reflect": reflect_res,
        "export": export_res,
        "train": train_res,
        "eval": eval_res,
        "gguf": gguf_res,
        "activated": bool(activation and activation.get("ok")),
        "activation": activation,
    }


# ---------------------------------------------------------------- status / explain

def status_dict(cfg: Any = None, adapters: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    tc = train_cfg(cfg)
    ads = list_adapters() if adapters is None else adapters
    act = active_map()
    active_rows: list[dict[str, Any]] = []
    for fam, aid in sorted(act.items()):
        ad = get_adapter(aid)
        active_rows.append({"family": fam, "adapter": aid, "model": (ad or {}).get("model"),
                            "gguf": (ad or {}).get("gguf"), "missing": ad is None})
    latest = ads[0] if ads else None
    latest_brief = None
    if latest:
        ev = latest.get("eval") if isinstance(latest.get("eval"), dict) else {}
        mt = latest.get("metrics") if isinstance(latest.get("metrics"), dict) else {}
        latest_brief = {
            "id": latest.get("id"), "created": latest.get("created"), "model": latest.get("model"),
            "status": latest.get("status"), "gain": ev.get("delta"), "passed": ev.get("passed"),
            "base_mean": ev.get("base_mean"), "adapter_mean": ev.get("adapter_mean"),
            "train_loss": mt.get("train_loss"), "val_loss": mt.get("val_loss"),
            "gguf": bool(latest.get("gguf")), "activated": str(latest.get("id")) in set(act.values()),
        }
    py = trainer_python(cfg)
    ready = bool(py)
    hints: list[str] = []
    if not ready:
        hints.append("raptor train setup   (one-time: creates " + str(venv_dir(cfg)) + " with torch/transformers/peft)")
    if not ads:
        hints.append("raptor learn export   (build a dataset from the learning journal)")
        hints.append("raptor train run --model <HF model dir or hub id> [--dry-run]")
    elif not active_rows and ready:
        hints.append("raptor train use <id>   (run the eval gate and activate an adapter)")
    return {
        "adapters": len(ads), "active": active_rows, "latest": latest_brief,
        "venv": str(venv_dir(cfg)), "python": str(py) if py else None, "venv_ready": ready,
        "trainer_script": str(trainer_path()), "trainer_script_ready": trainer_path().is_file(),
        "backend": str(tc.get("backend") or "peft"),
        "config": {k: tc.get(k) for k in (DEFAULTS.get("train") or {})},
        "files": {"dir": str(train_dir()), "datasets": str(datasets_dir()), "adapters": str(adapters_dir()),
                  "active": str(active_path()), "runs": str(runs_dir())},
        "hints": hints, "revert": "raptor train off",
    }


def explain() -> dict[str, Any]:
    return {
        "title": "raptor train — LoRA / QLoRA fine-tuning with an eval gate (short)",
        "what": ("Turns the scored task journal into a small SFT/DPO dataset, trains a PEFT LoRA (4-bit QLoRA on a "
                 "CUDA GPU) adapter on a local Hugging Face base model inside an optional venv, compares base vs "
                 "adapter answers on held-out prompts with the `raptor learn` scorer, converts the adapter to GGUF "
                 "and attaches it to `raptor serve` / `raptor run` via llama-server --lora only when it passed the gate. "
                 "The base model file is never modified; `raptor train off` detaches instantly."),
        "steps": [
            "export: raptor learn export → train/datasets/<stamp>/sft_{train,val}.jsonl (+ dpo_*.jsonl, eval_prompts.jsonl)",
            "setup: raptor train setup → training venv under train/venv (torch, transformers, peft, bitsandbytes, gguf)",
            "train: raptor train run → trainer saves adapter_config.json + adapter_model.safetensors in train/adapters/<id>/",
            "gate: base vs adapter generations scored 0-100; activate only if delta >= train.min_gain",
            "convert: llama.cpp convert_lora_to_gguf.py → adapter.gguf (auto-downloaded source on first use)",
            "use: train/active.json maps base-model family → adapter; `raptor serve` / `raptor run` pass --lora adapter.gguf",
        ],
        "commands": {
            "export": "raptor learn export [--format sft|dpo|both] [--min-score 50] [--out DIR]",
            "setup": "raptor train setup [--dry-run]   (installs optional training deps into train/venv)",
            "run": "raptor train run --model <HF dir or hub id> [--epochs 3] [--dry-run]",
            "list": "raptor train list", "status": "raptor train status",
            "use": "raptor train use <id> [--force]", "off": "raptor train off [<id>]",
            "remove": "raptor train remove <id> --yes", "eval": "raptor train eval [<id>]   (rescore saved generations)",
        },
        "config_keys": ["train.venv", "train.python", "train.base_model", "train.epochs", "train.lora_r",
                        "train.lora_alpha", "train.lr", "train.max_seq", "train.batch", "train.grad_accum",
                        "train.min_score", "train.val_fraction", "train.min_gain", "train.eval_prompts",
                        "train.load_in_4bit", "train.seed", "train.merge", "train.backend"],
        "honest_note": ("No training happens inside raptor or the frozen exe: `train run` calls a separate venv "
                        "with PyTorch. On CPU it runs in fp32 (slow; smoke tests only). The heuristic eval gate "
                        "is a guardrail, not a guarantee — inspect eval_scores.json and always keep `raptor train off`."),
        "files": {"dir": str(train_dir()), "adapters": str(adapters_dir()), "datasets": str(datasets_dir()),
                  "active": str(active_path())},
    }
# ---------------------------------------------------------------- plain-text rendering

def _f(x: Any, nd: int = 2) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _fd(x: Any, nd: int = 2) -> str:
    try:
        return f"{float(x):+.{nd}f}"
    except (TypeError, ValueError):
        return "—"


def _active_ids(active: Any) -> set[str]:
    if isinstance(active, dict):
        return {str(v) for v in active.values()}
    if isinstance(active, list):
        return {str(r.get("adapter")) for r in active if isinstance(r, dict) and r.get("adapter")}
    return set()


def export_text(res: dict[str, Any]) -> str:
    if not res.get("ok"):
        lines = ["RAPTOR · LEARN EXPORT — nothing exported", "  " + str(res.get("error") or "no tasks")]
        if res.get("source_tasks") is not None:
            lines.append(f"  tasks in journal: {res.get('source_tasks')} · skipped: {res.get('skipped') or {}}")
        lines.append("  Tip: run a few prompts with `raptor run` first; the journal is ~/.raptor/learn/tasks.jsonl")
        return "\n".join(lines)
    c = res.get("counts") or {}
    lines = ["RAPTOR · LEARN EXPORT — SFT/DPO dataset",
             f"  dir        {res.get('dir')}",
             f"  journal    {res.get('source_tasks', 0)} tasks · format {'+'.join(res.get('formats') or [])} · "
             f"min score {res.get('min_score')} · val fraction {res.get('val_fraction')}"]
    if "sft_train" in c or "sft_val" in c:
        lines.append(f"  sft        train {c.get('sft_train', 0)} · val {c.get('sft_val', 0)}  (messages: user → assistant)")
    if "dpo_train" in c or "dpo_val" in c:
        lines.append(f"  dpo        train {c.get('dpo_train', 0)} · val {c.get('dpo_val', 0)}  (prompt + chosen final + rejected draft)")
    if c.get("eval_prompts"):
        lines.append(f"  eval       {c.get('eval_prompts')} held-out prompts (eval_prompts.jsonl) for the train gate")
    if res.get("skipped"):
        lines.append("  skipped    " + ", ".join(f"{k}={v}" for k, v in sorted(res["skipped"].items())))
    lines.append("  next       " + str(res.get("next") or "raptor train run --model <HF dir or hub id> --data " + str(res.get("dir"))))
    return "\n".join(lines)


def status_text(st: dict[str, Any]) -> str:
    tc = st.get("config") or {}
    lines = ["RAPTOR · TRAIN — LoRA fine-tuning adapters",
             f"  adapters   {st.get('adapters', 0)} · active {len(st.get('active') or [])} · backend {st.get('backend', 'peft')}"]
    if st.get("venv_ready"):
        lines.append(f"  runtime    ready · {st.get('python')}  (trainer script: {'written' if st.get('trainer_script_ready') else 'created on first run'})")
    else:
        lines.append(f"  runtime    not set up · venv {st.get('venv')} · run: raptor train setup")
    lt = st.get("latest")
    if lt:
        ev = ""
        if lt.get("gain") is not None:
            ev = f" · eval Δ {_fd(lt.get('gain'))} ({_f(lt.get('base_mean'), 1)} → {_f(lt.get('adapter_mean'), 1)}, " \
                 f"{'pass' if lt.get('passed') else 'fail' if lt.get('passed') is False else '—'})"
        lines.append(f"  latest     {lt.get('id')} · {lt.get('model')} · {lt.get('status')} · "
                     f"train loss {_f(lt.get('train_loss'), 3)} · val loss {_f(lt.get('val_loss'), 3)}{ev} · "
                     f"GGUF {'yes' if lt.get('gguf') else 'no'} · {'ACTIVE' if lt.get('activated') else 'inactive'}")
    else:
        lines.append("  latest     no adapters yet")
    for a in st.get("active") or []:
        g = "gguf ok" if a.get("gguf") else "no gguf"
        lines.append(f"  active     {a.get('family')} → {a.get('adapter')} ({g}){'' if not a.get('missing') else ' [metadata missing]'}")
    if st.get("hints"):
        lines.append("  next:")
        lines += [f"    · {h}" for h in st["hints"]]
    lines.append(f"  config     epochs {tc.get('epochs')} · lora_r {tc.get('lora_r')} · alpha {tc.get('lora_alpha')} · "
                 f"lr {tc.get('lr')} · max_seq {tc.get('max_seq')} · batch {tc.get('batch')} · grad_accum {tc.get('grad_accum')} · "
                 f"min_gain {tc.get('min_gain')} · 4bit {tc.get('load_in_4bit')}")
    lines.append(f"  files      {st.get('files', {}).get('dir')}  ·  detach any adapter: raptor train off")
    return "\n".join(lines)


def list_text(items: list[dict[str, Any]], active: Any = None) -> str:
    if not items:
        return "no adapters yet — export a dataset (`raptor learn export`) and run `raptor train run --model <HF dir or hub id>`\n" \
               "first time also needs: raptor train setup"
    act = _active_ids(active)
    from .util import table
    rows = []
    for a in items:
        ev = a.get("eval") if isinstance(a.get("eval"), dict) else {}
        mt = a.get("metrics") if isinstance(a.get("metrics"), dict) else {}
        g = ev.get("delta")
        gate = ("✔ pass" if ev.get("passed") else "✘ fail" if ev.get("passed") is False else "—")
        d = Path(str(a.get("dir") or "."))
        try:
            size_mb = sum(p.stat().st_size for p in d.rglob("*") if p.is_file()) / (1024 * 1024)
            size_s = f"{size_mb:.1f} MB" if size_mb < 1024 else f"{size_mb / 1024:.2f} GB"
        except OSError:
            size_s = "?"
        rows.append([
            str(a.get("id")), str(a.get("model") or "?"), str(a.get("status") or "?"),
            _f(mt.get("train_loss"), 3), (f"{_fd(g)} {gate}" if g is not None else "—"),
            "yes" if a.get("gguf") else "no", "ACTIVE" if a.get("id") in act else "—", size_s,
        ])
    out = [table(rows, ["Adapter", "Base model", "Status", "Train loss", "Eval Δ (gate)", "GGUF", "Active", "Size"])]
    out.append("use: raptor train use <id>   ·   detach: raptor train off [<id>]   ·   delete: raptor train remove <id> --yes")
    return "\n".join(out)


def run_text(res: dict[str, Any]) -> str:
    if res.get("kind") == "eval":
        return eval_text(res)
    if not res.get("ok"):
        lines = ["RAPTOR · TRAIN — run failed", "  " + str(res.get("error") or "unknown error")]
        if res.get("stage"):
            lines.append(f"  stage      {res['stage']}")
        if res.get("hint"):
            lines.append(f"  hint       {res['hint']}")
        if res.get("log"):
            lines.append(f"  log        {res['log']}")
        if res.get("tail"):
            lines.append("  last output:")
            lines += ["    " + ln for ln in str(res["tail"]).strip().splitlines()[-8:]]
        return "\n".join(lines)
    if res.get("dry_run"):
        a = res.get("args") or {}
        lines = ["RAPTOR · TRAIN — plan (dry run, nothing executed)",
                 f"  adapter    {res.get('adapter')} → {res.get('adapter_dir')}",
                 f"  model      {res.get('model')}  (family {res.get('family')})",
                 f"  dataset    {res.get('dataset')}{'  [auto-exported]' if res.get('dataset_auto_exported') else ''}",
                 f"  python     {res.get('python')}{'' if res.get('venv_ready') else '  (venv not created yet — raptor train setup)'}",
                 f"  trainer    {res.get('trainer_script')}",
                 f"  args       epochs {a.get('epochs')} · lora_r {a.get('lora_r')} · alpha {a.get('lora_alpha')} · lr {a.get('lr')} · "
                 f"max_seq {a.get('max_seq')} · batch {a.get('batch')} · grad_accum {a.get('grad_accum')} · "
                 f"4bit {a.get('load_in_4bit')} · merge {a.get('merge')} · min_gain {a.get('min_gain')}",
                 f"  log        {res.get('log')}", "  command:"]
        lines += ["    " + w for w in _wrap_cmd(res.get("command") or [])]
        lines.append("  after training: base vs adapter eval → gate (delta >= min_gain) → convert adapter.gguf → activate if passed")
        return "\n".join(lines)
    mt = res.get("metrics") or {}
    ev = res.get("eval") or {}
    lines = ["RAPTOR · TRAIN — done",
             f"  adapter    {res.get('adapter')}  ({res.get('adapter_dir')})",
             f"  model      {res.get('model')}  (family {res.get('family')})",
             f"  dataset    {res.get('dataset')}{'  [auto-exported]' if res.get('dataset_auto_exported') else ''}",
             f"  trained    {mt.get('examples', '?')} examples · {mt.get('steps', '?')} steps · "
             f"train loss {_f(mt.get('train_loss'), 4)} · val loss {_f(mt.get('val_loss'), 4)} · {res.get('seconds')}s · "
             f"{mt.get('device') or '?'}{('/' + str(mt.get('gpu'))) if mt.get('gpu') else ''} · 4bit {mt.get('load_in_4bit')}"]
    if ev and ev.get("examples"):
        lines.append(f"  eval       base {_f(ev.get('base_mean'))} → adapter {_f(ev.get('adapter_mean'))} "
                     f"(Δ {_fd(ev.get('delta'))}, min_gain +{_f(ev.get('min_gain'))}, {ev.get('examples')} prompts) · "
                     f"{'PASSED' if ev.get('passed') else 'FAILED'}")
    else:
        lines.append("  eval       no usable base-vs-adapter generations saved (gate pending)")
    if res.get("activated"):
        lines.append(f"  active     YES · {res.get('adapter')} is now attached for family {res.get('family')} (raptor serve / raptor run pass --lora)")
    elif res.get("gate_note"):
        lines.append(f"  active     no · {res.get('gate_note')}")
    if res.get("gguf"):
        lines.append(f"  gguf       {res.get('gguf')}")
    elif res.get("gguf_error"):
        lines.append(f"  gguf       conversion failed: {res.get('gguf_error')}")
        lines.append("             (PEFT adapter is saved and evaluated; only the GGUF copy for llama-server is missing)")
    lines.append(f"  log        {res.get('log')}")
    lines.append(f"  compare    raptor train list · raptor train eval {res.get('adapter')} · raptor train off")
    return "\n".join(lines)


def _wrap_cmd(cmd: list[Any], width: int = 150) -> list[str]:
    parts = [str(c) for c in cmd]
    out: list[str] = []
    cur = ""
    for p in parts:
        q = ('"' + p + '"') if (" " in p and not (p.startswith('"') and p.endswith('"'))) else p
        if cur and len(cur) + 1 + len(q) > width:
            out.append(cur)
            cur = "  " + q
        else:
            cur = (cur + " " + q) if cur else q
    if cur:
        out.append(cur)
    return out


def setup_text(res: dict[str, Any]) -> str:
    if res.get("dry_run"):
        lines = ["RAPTOR · TRAIN SETUP — plan (dry run, nothing installed)",
                 f"  python     {res.get('python')}" + (f"  (venv {res.get('venv')})" if res.get("venv") else "  (external, train.python)"),
                 "  steps:"]
        for i, cmd in enumerate(res.get("steps") or [], 1):
            lines.append(f"    {i}. " + " ".join(str(c) for c in cmd))
        lines.append("  note       installs ~5 GB (CUDA PyTorch + transformers/peft/bitsandbytes); the base raptor runtime stays pure-stdlib")
        return "\n".join(lines)
    if not res.get("ok"):
        lines = ["RAPTOR · TRAIN SETUP — failed", "  " + str(res.get("error") or "setup failed")]
        if res.get("log"):
            lines.append(f"  log        {res['log']}")
        if res.get("tail"):
            lines.append("  last output:")
            lines += ["    " + ln for ln in str(res["tail"]).strip().splitlines()[-10:]]
        return "\n".join(lines)
    lines = ["RAPTOR · TRAIN SETUP — ready",
             f"  python     {res.get('python')}" + (f"  (venv {res.get('venv')})" if res.get("venv") else "  (external, train.python)"),
             f"  packages   {', '.join(res.get('packages') or [])}",
             f"  log        {res.get('log')}",
             "  next       raptor train run --model <HF model dir or hub id>   (add --dry-run first to see the plan)"]
    return "\n".join(lines)


def use_text(res: dict[str, Any]) -> str:
    mode = res.get("mode") or "use"
    if mode == "off":
        rm = res.get("removed") or []
        if rm:
            return f"deactivated: {', '.join(rm)}  (rewritten {res.get('adapter') or 'all adapters'} → base model untouched)"
        return "no adapter was active" + (f" for {res.get('adapter')}" if res.get("adapter") else "")
    if mode == "remove":
        if not res.get("ok"):
            return "remove failed: " + str(res.get("error"))
        de = ", ".join(res.get("deactivated") or [])
        return f"removed adapter {res.get('adapter')} ({res.get('dir')})" + (f" · deactivated {de}" if de else "")
    if not res.get("ok"):
        return "not activated: " + str(res.get("error"))
    lines = [f"activated adapter {res.get('adapter')} for base-model family {res.get('family')}"
             + ("  (forced)" if res.get("forced") else "")]
    if res.get("delta") is not None:
        lines.append(f"  eval Δ {_fd(res.get('delta'))} (min_gain +{_f(res.get('min_gain'))})")
    if res.get("gguf"):
        lines.append(f"  llama-server will receive: --lora {res.get('gguf')}")
    if res.get("warning"):
        lines.append("  warning: " + str(res["warning"]))
    lines.append("  detach anytime: raptor train off")
    return "\n".join(lines)


def eval_text(res: dict[str, Any]) -> str:
    if not res.get("ok"):
        return "RAPTOR · TRAIN EVAL — failed\n  " + str(res.get("error") or "eval failed")
    ev = res.get("eval") or {}
    gate = "PASSED" if ev.get("passed") else "FAILED" if ev.get("passed") is False else "PENDING (no usable examples)"
    lines = ["RAPTOR · TRAIN EVAL — rescored with the current raptor learn scorer",
             f"  adapter    {res.get('adapter')}",
             f"  eval       base {_f(ev.get('base_mean'))} → adapter {_f(ev.get('adapter_mean'))} "
             f"(Δ {_fd(ev.get('delta'))}, min_gain +{_f(ev.get('min_gain'))}) · {ev.get('examples')} prompts · {gate}",
             f"  scores     {res.get('scores_file')}",
             f"  activate   raptor train use {res.get('adapter')}" + ("" if ev.get("passed") else " [--force]")]
    return "\n".join(lines)


def explain_text(ex: dict[str, Any]) -> str:
    lines = [str(ex.get("title", "")), "", str(ex.get("what", "")), "", "Steps:"]
    lines += [f"  {i + 1}. {s}" for i, s in enumerate(ex.get("steps") or [])]
    lines += ["", "Commands:"]
    lines += [f"  {k:<8} {v}" for k, v in (ex.get("commands") or {}).items()]
    lines += ["", "Config keys (config.json → train): " + ", ".join(ex.get("config_keys") or []),
              "", "Note: " + str(ex.get("honest_note", "")),
              "Files: " + str((ex.get("files") or {}).get("dir", ""))]
    return "\n".join(lines)

