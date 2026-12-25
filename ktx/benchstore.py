"""Measured performance store: llama-bench results in ~/.kinetrex-super/benchmarks.json.

The fit planner's speed ranges are analytical estimates. Once a model has been
measured with `ktx bench`, the planner prefers the measured generation speed
for that model / context / KV profile. Pure helpers (parse_bench_output) are
kept here so they can be tested without an engine.
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .util import home_dir, read_json, write_json

KV_ALIASES = {"q8_0": "q8", "f16": "f16", "q8": "q8", "lowloss": "lowloss", "q5": "q5", "q4": "q4", "q4_0": "q4"}


def norm_kv(kv: str | None) -> str:
    return KV_ALIASES.get((kv or "q8").lower(), "q8")


def bench_path() -> Path:
    return home_dir() / "benchmarks.json"


def load_benchmarks() -> dict[str, dict[str, dict[str, Any]]]:
    raw = read_json(bench_path(), {})
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for mid, entries in raw.items():
        if isinstance(entries, dict):
            clean = {str(k): v for k, v in entries.items() if isinstance(v, dict)}
            if clean:
                out[str(mid)] = clean
    return out


def save_benchmark(model_id: str, ctx: int, kv: str, record: dict[str, Any]) -> Path:
    data = load_benchmarks()
    key = f"{int(ctx)}:{norm_kv(kv)}"
    rec = dict(record)
    rec.setdefault("ctx", int(ctx))
    rec.setdefault("kv", norm_kv(kv))
    rec.setdefault("at", time.time())
    rec.setdefault("when", datetime.fromtimestamp(rec["at"], tz=timezone.utc).isoformat(timespec="seconds"))
    data.setdefault(str(model_id), {})[key] = rec
    p = bench_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    write_json(p, data)
    return p


def lookup(model_id: str, ctx: int, kv: str | None = "q8") -> dict[str, Any] | None:
    """Best measured record for a model at (ctx, kv).

    Exact (ctx, kv) first, then the same kv at the closest context, then any
    measured entry that has a generation speed.
    """
    entries = load_benchmarks().get(str(model_id))
    if not entries:
        return None
    kvn = norm_kv(kv)
    key = f"{int(ctx)}:{kvn}"
    if key in entries and (entries[key].get("tg_tps") or entries[key].get("pp_tps")):
        return entries[key]

    def _ctx(k: str) -> int:
        try:
            return int(k.split(":", 1)[0])
        except (ValueError, IndexError):
            return 0

    same_kv = [v for k, v in entries.items() if k.endswith(":" + kvn) and (v.get("tg_tps") or v.get("pp_tps"))]
    if same_kv:
        return min(same_kv, key=lambda v: abs(int(v.get("ctx") or _ctx(f"{v.get('ctx', 0)}:x")) - int(ctx)))
    any_kv = [v for v in entries.values() if v.get("tg_tps") or v.get("pp_tps")]
    if any_kv:
        return max(any_kv, key=lambda v: float(v.get("at") or 0))
    return None


def _num(v: Any) -> float | None:
    try:
        return float(str(v).split("±")[0].split("+-")[0].strip())
    except (TypeError, ValueError):
        return None


def _ingest(rec: dict[str, Any], test: str, tps: Any, stddev: Any = None, extra: dict | None = None) -> None:
    val = _num(tps)
    if not test or val is None or val <= 0:
        return
    entry: dict[str, Any] = {"test": test, "tps": round(val, 3)}
    sd = _num(stddev)
    if sd is not None:
        entry["stddev"] = round(sd, 3)
    if extra:
        entry.update({k: v for k, v in extra.items() if v is not None and k not in ("test",)})
    rec["tests"].append(entry)
    low = test.lower()
    if low.startswith("pp") and rec["pp_tps"] is None:
        rec["pp_tps"] = round(val, 2)
    elif low.startswith("tg") and rec["tg_tps"] is None:
        rec["tg_tps"] = round(val, 2)
    if extra:
        for k in ("backend", "n_gpu_layers", "model_size", "model_n_params", "build_commit"):
            if rec.get(k) in (None, "") and extra.get(k) not in (None, ""):
                rec[k] = extra[k]


def parse_bench_output(text: str) -> dict[str, Any]:
    """Parse llama-bench output (json, csv or markdown table) into pp/tg tok/s."""
    rec: dict[str, Any] = {"pp_tps": None, "tg_tps": None, "tests": [], "format": ""}
    raw = (text or "").strip()
    if not raw:
        return rec

    # 1. JSON array / object (llama-bench -o json)
    start, end = raw.find("["), raw.rfind("]")
    if start != -1 and end > start:
        try:
            data = json.loads(raw[start:end + 1])
            if isinstance(data, list) and data and all(isinstance(d, dict) for d in data):
                rec["format"] = "json"
                for t in data:
                    test = t.get("test")
                    if not test:
                        n_prompt, n_gen = t.get("n_prompt"), t.get("n_gen")
                        if n_gen in (0, None) and n_prompt:
                            test = f"pp{n_prompt}"
                        elif n_gen:
                            test = f"tg{n_gen}"
                    extra = {k: t.get(k) for k in ("backend", "n_gpu_layers", "model_size", "model_n_params", "build_commit")}
                    _ingest(rec, str(test or ""), t.get("avg_ts", t.get("tps", t.get("ts"))), t.get("stddev_ts"), extra)
                if rec["tests"]:
                    return rec
        except ValueError:
            pass

    # 2. CSV with header (test, avg_ts, ...)
    if "," in raw and ("avg_ts" in raw or "t/s" in raw or "tps" in raw):
        try:
            reader = csv.DictReader(io.StringIO(raw))
            fields = {f.lower(): f for f in (reader.fieldnames or [])}
            if "test" in fields:
                rec["format"] = "csv"
                t_key = fields.get("avg_ts") or fields.get("tps") or fields.get("t/s")
                s_key = fields.get("stddev_ts") or fields.get("stddev")
                for row in reader:
                    _ingest(rec, str(row.get(fields["test"], "")), row.get(t_key) if t_key else None,
                            row.get(s_key) if s_key else None)
                if rec["tests"]:
                    return rec
        except Exception:  # noqa: BLE001
            pass

    # 3. Markdown table: | model | size | params | backend | ngl | test | t/s |
    rec["format"] = "md"
    for line in raw.splitlines():
        if "|" not in line:
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) < 2:
            continue
        test_idx = next((i for i, c in enumerate(cells) if re.fullmatch(r"(pp|tg)\d+", c, re.I)), None)
        if test_idx is None:
            continue
        tps = None
        sd = None
        for c in reversed(cells[test_idx + 1:]):
            m = re.fullmatch(r"([0-9]+(?:\.[0-9]+)?)\s*(?:±|\+-)\s*([0-9]+(?:\.[0-9]+)?)", c)
            if m:
                tps, sd = m.group(1), m.group(2)
                break
            if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", c):
                tps = c
                break
        if tps is None:
            continue
        extra = {}
        if len(cells) > 5:
            extra["backend"] = cells[3] if len(cells) > 4 else None
            extra["n_gpu_layers"] = _num(cells[4]) if len(cells) > 5 else None
        _ingest(rec, cells[test_idx], tps, sd, extra)
    return rec


def summary_lines(rec: dict[str, Any]) -> list[str]:
    out = []
    if rec.get("pp_tps"):
        out.append(f"prompt (pp): {rec['pp_tps']:.1f} tok/s")
    if rec.get("tg_tps"):
        out.append(f"generation (tg): {rec['tg_tps']:.1f} tok/s")
    return out
