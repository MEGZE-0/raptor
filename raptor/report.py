"""Self-contained HTML / JSON report for a machine, its models and measurements."""
from __future__ import annotations

import html
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import APP_NAME, __version__, brand
from .config import Config

_CSS = """
:root{--bg:#0b0d10;--panel:#12161c;--line:#26303a;--fg:#f2efe9;--dim:#8e9baa;--amber:#ffa13a;--green:#6fe3a1;--red:#ff6b5e;--blue:#6fb4ff}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:22px;margin:0 0 2px;color:var(--amber);letter-spacing:.06em;display:flex;align-items:center;gap:10px}
h1 .mark{display:inline-flex;flex:none}h2{font-size:15px;margin:30px 0 10px;color:var(--blue);text-transform:uppercase;letter-spacing:.08em}
.sub{color:var(--dim);font-size:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:18px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.card b{display:block;font-size:18px;margin-top:2px}.card span{color:var(--dim);font-size:11px;text-transform:uppercase;letter-spacing:.07em}
table{width:100%;border-collapse:collapse;background:var(--panel);border:1px solid var(--line);border-radius:8px;overflow:hidden}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top;font-size:12.5px}
th{color:var(--dim);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.06em;background:#12161c}
tr:last-child td{border-bottom:none}.num{text-align:right;font-variant-numeric:tabular-nums}
.pill{display:inline-block;padding:1px 7px;border-radius:999px;font-size:11px;border:1px solid var(--line)}
.gpu{color:#3fb950;border-color:#235b2d}.hybrid{color:#f0a020;border-color:#6b4a10}.mmap{color:#f0883e;border-color:#6b3a14}.cpu{color:#8b949e}.unsupported{color:#f85149;border-color:#6e2620}
.ok{color:var(--green)}.warn{color:var(--amber)}.fail{color:var(--red)}.dim{color:var(--dim)}
footer{margin-top:34px;color:var(--dim);font-size:11px}
"""


def _learning_summary(cfg: Any) -> dict[str, Any]:
    """Compact self-learning playbook status for the report (best effort)."""
    try:
        from . import learn
        st = learn.status_dict(cfg)
        lc = st.get("config") or {}
        return {"version": st.get("version"), "skills": st.get("skill_count"), "tasks": st.get("tasks"),
                "learned": st.get("learned"), "smart_rate": st.get("smart_rate"),
                "baseline": st.get("baseline"), "gain": st.get("gain"),
                "enabled": bool(lc.get("enabled", True)), "revert": "raptor learn undo"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e)}


def _training_summary(cfg: Any) -> dict[str, Any]:
    """Compact fine-tuning adapter status for the report (best effort)."""
    try:
        from . import finetune
        st = finetune.status_dict(cfg)
        lt = st.get("latest") or {}
        return {"adapters": st.get("adapters", 0), "active": st.get("active") or [],
                "venv_ready": bool(st.get("venv_ready")), "python": st.get("python"),
                "latest": lt or None, "revert": "raptor train off"}
    except Exception as e:  # noqa: BLE001
        return {"error": str(e), "adapters": 0, "active": []}


def build_report(cfg: Config, profile: Any = None, models: list[Any] | None = None,
                 ctx: int | None = None, kv: str | None = None, with_doctor: bool = True,
                 quick: bool = True) -> dict[str, Any]:
    from . import benchstore, diskbench, server as srv
    from .gguf import scan_models
    from .planner import plan_model
    from .sysprobe import probe

    p = profile or probe()
    models = models if models is not None else scan_models()
    ctx = int(ctx or cfg.get("ctx") or 8192)
    kv = kv or cfg.get("kv") or "q8"
    rows = []
    for m in models:
        try:
            pl = plan_model(m, p, ctx, kv, parallel=int(cfg.get("parallel") or 1))
        except Exception:  # noqa: BLE001
            pl = {"placement": "unsupported", "verdict": "planner error", "speed_label": "—"}
        rows.append({
            "id": m.id, "name": m.name, "size_gib": round(m.size_gib, 2), "category": m.category,
            "special": m.special, "quant": m.quant_label, "path": m.path,
            "placement": pl.get("placement"), "verdict": pl.get("verdict"),
            "speed_label": pl.get("speed_label"), "speed_source": pl.get("speed_source", "estimate"),
            "estimated": pl.get("estimated", True), "ctx_pick": pl.get("ctx_pick"),
            "gpu_layers": pl.get("gpu_layers"), "total_layers": pl.get("total_layers"),
            "gpu_part_gib": pl.get("gpu_part_gib"), "ram_part_gib": pl.get("ram_part_gib"),
            "disk_part_gib": pl.get("disk_part_gib"), "kv_gib": pl.get("kv_gib_at_ctx"),
            "flags": pl.get("flags", []), "note": pl.get("note", ""),
        })
    rows.sort(key=lambda r: (-(r["size_gib"] or 0), r["name"]))
    out: dict[str, Any] = {
        "app": APP_NAME, "version": __version__, "brand": brand.as_dict(), "generated_at": time.time(),
        "generated": datetime.fromtimestamp(time.time(), tz=timezone.utc).isoformat(timespec="seconds"),
        "hardware": {
            "os": f"{p.os_name} {p.os_version}", "host": p.hostname, "arch": p.arch,
            "cpu": p.cpu_name, "threads": p.cpu_threads, "avx2": p.cpu_avx2,
            "ram_total_gb": round(p.ram_total_mb / 1024, 1), "ram_available_gb": round(p.ram_available_mb / 1024, 1),
            "gpu": p.gpu.name if p.gpu else None, "vram_gb": p.vram_gib,
            "gpu_free_gb": round(p.gpu.free_mb / 1024, 1) if (p.gpu and p.gpu.free_mb) else None,
            "disk_kind": p.disk_kind, "disk_path": p.disk_path, "disk_free_gb": p.disk_free_gb,
        },
        "settings": {"ctx": ctx, "kv": kv, "parallel": int(cfg.get("parallel") or 1)},
        "models": {"count": len(rows), "total_gib": round(sum(r["size_gib"] for r in rows), 1), "rows": rows},
        "server": srv.status(),
        "benchmarks": benchstore.load_benchmarks(),
        "disk_probe": diskbench.load_probe() or None,
        "learning": _learning_summary(cfg),
        "training": _training_summary(cfg),
    }
    if with_doctor:
        try:
            from .doctor import run_doctor
            rep = run_doctor(cfg, quick=quick)
            d = rep.to_dict()
            out["doctor"] = {"counts": d.get("counts"), "findings": [
                {"id": f.get("id"), "title": f.get("title"), "status": f.get("status"), "detail": f.get("detail")}
                for f in (d.get("findings") or [])
            ]}
        except Exception as e:  # noqa: BLE001
            out["doctor"] = {"error": str(e), "findings": []}
    return out


def _e(v: Any) -> str:
    return html.escape("" if v is None else str(v), quote=True)


def render_html(rep: dict[str, Any]) -> str:
    hw = rep.get("hardware") or {}
    ms = rep.get("models") or {}
    rows = ms.get("rows") or []
    cards = [
        ("Models", f"{ms.get('count', 0)}"), ("Model storage", f"{ms.get('total_gib', 0)} GB"),
        ("GPU", hw.get("gpu") or "CPU only"), ("VRAM", f"{hw.get('vram_gb') or 0} GB" if hw.get("gpu") else "—"),
        ("RAM", f"{hw.get('ram_total_gb', 0)} GB ({hw.get('ram_available_gb', 0)} GB free)"),
        ("Disk", f"{hw.get('disk_kind') or '?'} · {hw.get('disk_free_gb', '?')} GB free"),
    ]
    card_html = "".join(f'<div class="card"><span>{_e(a)}</span><b>{_e(b)}</b></div>' for a, b in cards)

    trs = []
    for r in rows:
        pl = str(r.get("placement") or "")
        src = "measured" if r.get("speed_source") == "measured" else "estimate"
        trs.append(
            "<tr>"
            f"<td><b>{_e(r['name'])}</b><br><span class='dim'>{_e(r['id'])}</span></td>"
            f"<td>{_e(r['category'])}{('/' + _e(r['special'])) if r.get('special') else ''}</td>"
            f"<td class='num'>{float(r.get('size_gib') or 0):.2f} GB</td>"
            f"<td><span class='pill {_e(pl)}'>{_e(pl)}</span></td>"
            f"<td class='num'>{_e(r.get('ctx_pick') or '—')}</td>"
            f"<td class='num'>{_e(r.get('gpu_layers'))}/{_e(r.get('total_layers'))}</td>"
            f"<td>{_e(r.get('speed_label'))}<br><span class='dim'>{_e(src)}</span></td>"
            f"<td class='dim'>{_e(r.get('verdict'))}</td>"
            "</tr>")
    model_table = ("<table><thead><tr><th>Model</th><th>Category</th><th class='num'>Size</th><th>Placement</th>"
                   "<th class='num'>Ctx</th><th class='num'>GPU layers</th><th>Speed</th><th>Verdict</th></tr></thead><tbody>"
                   + "".join(trs) + "</tbody></table>") if trs else "<p class='dim'>No local models found.</p>"

    doc = rep.get("doctor") or {}
    cnt = doc.get("counts") or {}
    ftrs = []
    for f in doc.get("findings") or []:
        st = str(f.get("status") or "info")
        cls = {"ok": "ok", "warn": "warn", "fail": "fail"}.get(st, "dim")
        ftrs.append(f"<tr><td class='{cls}'>{_e(st.upper())}</td><td>{_e(f.get('title'))}</td><td>{_e(f.get('detail'))}</td></tr>")
    doctor_html = ""
    if doc:
        doctor_html = ("<h2>Doctor</h2><p class='sub'>" + _e(f"{cnt.get('fail', 0)} fail · {cnt.get('warn', 0)} warn · "
                       f"{cnt.get('ok', 0)} ok · {cnt.get('info', 0)} info") + "</p>"
                       "<table><thead><tr><th>Status</th><th>Check</th><th>Detail</th></tr></thead><tbody>"
                       + "".join(ftrs) + "</tbody></table>") if doc.get("findings") else (
                       f"<h2>Doctor</h2><p class='dim'>{_e(doc.get('error') or 'not run')}</p>")

    benches = rep.get("benchmarks") or {}
    btrs = []
    for mid, entries in benches.items():
        for key, rec in entries.items():
            btrs.append(f"<tr><td>{_e(mid)}</td><td>{_e(key)}</td><td class='num'>{_e(rec.get('pp_tps'))}</td>"
                        f"<td class='num'>{_e(rec.get('tg_tps'))}</td><td class='dim'>{_e(rec.get('when') or rec.get('at'))}</td></tr>")
    bench_html = ""
    if btrs:
        bench_html = ("<h2>Measured benchmarks</h2><table><thead><tr><th>Model</th><th>ctx:kv</th><th class='num'>Prompt t/s</th>"
                      "<th class='num'>Gen t/s</th><th>When</th></tr></thead><tbody>" + "".join(btrs) + "</tbody></table>")
    probe = rep.get("disk_probe") or {}
    probe_html = ""
    if probe:
        probe_html = ("<h2>Disk probe</h2><p class='sub'>" + _e(f"{probe.get('path', '')} · sequential {probe.get('seq_mbs', '?')} MB/s · "
                      f"random 2 MiB {probe.get('rand_mbs', '?')} MB/s · method {probe.get('method', '?')} · {probe.get('when', '')}") + "</p>")
    srv = rep.get("server") or {}
    srv_line = ("running: " + str(srv.get("model")) + " on " + str(srv.get("url"))) if srv.get("running") else "stopped"
    ln = rep.get("learning") or {}
    learn_html = ""
    if ln and not ln.get("error"):
        rate = ln.get("smart_rate")
        base = ln.get("baseline")
        gain = ln.get("gain")
        learn_html = ("<h2>Self-learning playbook</h2><p class='sub'>" + _e(
            f"v{ln.get('version', 0)} · {ln.get('skills', 0)} skills · {ln.get('tasks', 0)} tasks · "
            f"smart rate {f'{rate:.1f}' if isinstance(rate, (int, float)) else '—'} / 100 · "
            f"baseline {f'{base:.1f}' if isinstance(base, (int, float)) else '—'} · "
            f"gain {f'{gain:+.1f}' if isinstance(gain, (int, float)) else '—'} · "
            f"before/after: raptor learn diff · revert: raptor learn undo") + "</p>")

    tr = rep.get("training") or {}
    train_html = ""
    if tr and not tr.get("error"):
        lt = tr.get("latest") or {}
        act = tr.get("active") or []
        act_s = ", ".join(f"{a.get('family')} → {a.get('adapter')}" for a in act) if act else "none"
        latest_s = "—"
        if lt:
            latest_s = (f"{lt.get('id')} · {lt.get('status')}"
                        + (f" · eval Δ {lt.get('gain'):+.2f}" if isinstance(lt.get('gain'), (int, float)) else "")
                        + (" · GGUF" if lt.get("gguf") else ""))
        train_html = ("<h2>Fine-tuning adapters</h2><p class='sub'>" + _e(
            f"{tr.get('adapters', 0)} adapter(s) · active: {act_s} · latest: {latest_s} · "
            f"training runtime: {'ready' if tr.get('venv_ready') else 'not set up (raptor train setup)'} · "
            f"detach: raptor train off") + "</p>")

    mark = brand.favicon_svg().replace(' width="64" height="64"', ' width="40" height="40"')
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<link rel='icon' type='image/svg+xml' href='{brand.favicon_uri()}'>"
            f"<title>RAPTOR report · {_e(hw.get('host'))}</title><style>{_CSS}</style></head><body><main>"
            f"<h1><span class='mark'>{mark}</span>RAPTOR — MACHINE REPORT</h1><p class='sub'>Local inference, evolved. · v{_e(rep.get('version'))} · generated {_e(rep.get('generated'))} UTC · "
            f"{_e(hw.get('host'))} · {_e(hw.get('os'))} · {_e(hw.get('cpu'))} ({_e(hw.get('threads'))} threads) · server {_e(srv_line)}</p>"
            f"<div class='cards'>{card_html}</div>"
            f"<h2>Models &amp; placement (ctx {_e((rep.get('settings') or {}).get('ctx'))} · KV {_e((rep.get('settings') or {}).get('kv'))})</h2>"
            "<p class='sub'>Speed values are analytical estimates unless marked measured (llama-bench via <code>raptor bench</code> / <code>raptor qualify</code>).</p>"
            f"{model_table}{bench_html}{probe_html}{learn_html}{train_html}{doctor_html}"
            "<footer>Generated offline by RAPTOR (raptor) — no external assets, fonts or scripts. Embedded KineT-rex TUI modules: Apache-2.0 (Blaze-Workshop).</footer>"
            "</main></body></html>")


def write_report(rep: dict[str, Any], path: str | Path, as_html: bool = True) -> Path:
    p = Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    if as_html:
        p.write_text(render_html(rep), encoding="utf-8")
    else:
        p.write_text(json.dumps(rep, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return p


def default_report_path(version: str, as_html: bool = True) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return Path.cwd() / f"raptor-report-{stamp}.{'html' if as_html else 'json'}"
