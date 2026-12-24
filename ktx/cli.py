"""Command line interface for KineT-rex Super (`ktx` / `python -m ktx`)."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import Config, load_config, config_path, ensure_config, DEFAULTS
from .util import paint, table, human_bytes, MIB, GIB, home_dir, read_json, write_json

PLACEMENT_STYLE = {"gpu": "green", "hybrid": "amber", "mmap": "orange", "cpu": "steel",
                   "runner": "blue", "companion": "grey", "unsupported": "red"}


def _out(s: str = "") -> None:
    print(s)


def _jprint(obj: Any) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))


def _profile(cfg: Config | None = None):
    from .sysprobe import probe
    return probe()


def _models(use_cache: bool = True):
    from .gguf import scan_models
    return scan_models(use_cache=use_cache)


def _resolve_model(query: str | None):
    """Find a model by id / path substring / name substring; empty -> auto pick."""
    from .gguf import auto_pick
    models = _models()
    if not query:
        return auto_pick(models), models
    q = query.strip().lower()
    # exact path?
    qp = str(Path(query).expanduser())
    for m in models:
        if m.path.lower() == q or m.id.lower() == q:
            return m, models
        if os.path.abspath(m.path).lower() == os.path.abspath(query).lower():
            return m, models
    matches = [m for m in models if q in m.id.lower() or q in m.name.lower() or q in m.path.lower()
               or q == m.folder.lower() or q in m.folder.lower()]
    exact = [m for m in matches if m.name.lower() == q or m.id.lower() == q]
    if exact:
        matches = exact
    if not matches:
        return None, models
    order = {"llm": 0, "security": 1, "vision": 2, "embedding": 3, "speech": 4, "video": 5, "image": 6,
             "research": 7, "companion": 8}
    matches.sort(key=lambda m: (order.get(m.category, 9), m.size_gib))
    return matches[0], models


def _pill(placement: str) -> str:
    return paint(f" {placement} ", PLACEMENT_STYLE.get(placement, "white"))


# ---------------------------------------------------------------- commands

def cmd_home(args, cfg: Config) -> int:
    from . import server as srv
    p = _profile(cfg)
    models = _models()
    pick, _ = _resolve_model(cfg.get("model") or None)
    line = paint("KINET-REX · SUPER", "bold", "amber") + paint(f"  v{__version__}", "dim")
    _out()
    _out("  " + line)
    _out(paint("  local inference cockpit — lighter, cross-platform, with RAM tools & doctor", "dim"))
    _out()
    gpu = p.gpu
    hw = (f"{p.os_name} {p.os_version} · {p.cpu_name or '?'} ({p.cpu_threads} threads) · "
          f"{p.ram_total_mb / 1024:.1f} GB RAM ({p.ram_available_mb / 1024:.1f} GB free)")
    _out("  " + paint("Machine ", "steel") + hw)
    if gpu:
        g = f"{gpu.name} · {gpu.vram_gib or '?'} GB VRAM"
        if gpu.free_mb:
            g += f" ({gpu.free_mb / 1024:.1f} GB free)"
        _out("  " + paint("GPU     ", "steel") + g)
    _out("  " + paint("Disk    ", "steel") + f"{p.disk_kind or '?'} · {p.disk_free_gb if p.disk_free_gb is not None else '?'} GB free · {p.disk_path}")
    _out("  " + paint("Models  ", "steel") + f"{len(models)} found · {sum(m.size_gib for m in models):.1f} GB")
    st = srv.status()
    if st.get("running"):
        _out("  " + paint("Server  ", "steel") + paint(f"running · {st.get('model')} · {st.get('url')}", "green"))
    else:
        _out("  " + paint("Server  ", "steel") + paint("stopped", "dim"))
    if pick:
        from .planner import plan_for_model
        plan = plan_for_model(pick, p, cfg.get("ctx"), cfg.get("kv"))
        _out()
        _out("  " + paint("Recommended for your machine", "bold"))
        _out(f"    {paint(pick.name, 'bold')}  {pick.size_gib:.2f} GB  {_pill(plan['placement'])}  {plan['speed_label']}")
        _out(paint(f"    {plan['verdict']}", "dim"))
        _out(paint(f"    start: ktx serve \"{pick.name}\"", "dim"))
    _out()
    _out("  " + paint("Quick start", "steel"))
    for cmd, desc in [
        ("ktx models", "list local models with placement & estimated speed"),
        ("ktx fit [model]", "placement plan, context options, exact launch flags"),
        ("ktx doctor", "hardware / engine / model / config health check"),
        ("ktx ram status", "RAM breakdown; `ktx ram plan` and `ktx ram clean --dry-run`"),
        ("ktx serve [model]", "launch llama-server from the plan"),
        ("ktx chat [model]", "terminal chat (KineT-rex TUI) against a managed server"),
        ("ktx dashboard", "web console + live API (opens MODEL-ATLAS.html)"),
        ("ktx engines", "discover llama.cpp binaries"),
    ]:
        _out("    " + paint(f"{cmd:<22}", "amber") + paint(desc, "dim"))
    _out()
    return 0


def cmd_models(args, cfg: Config) -> int:
    from .planner import plan_for_model
    p = _profile(cfg)
    models = _models(use_cache=not args.refresh)
    q = (args.filter or "").lower()
    rows = []
    for m in models:
        if q and q not in (m.name + m.category + m.folder + m.kind + m.quant + str(m.special)).lower():
            continue
        plan = plan_for_model(m, p, args.ctx or cfg.get("ctx"), args.kv or cfg.get("kv"))
        rows.append((m, plan))
    if args.json:
        _jprint([{"id": m.id, "name": m.name, "path": m.path, "size_gib": m.size_gib, "category": m.category,
                  "special": m.special, "quant": m.quant_label, "family": m.family, "arch": m.arch,
                  "plan": plan} for m, plan in rows])
        return 0
    if not rows:
        _out("no models found (looked in: " + ", ".join(str(r) for r in _roots_hint()) + ")")
        return 1
    tbl = []
    for m, plan in rows:
        tbl.append([f"{m.size_gib:6.2f} GB", m.category + ("/" + m.special if m.special else ""),
                    _pill(plan["placement"]),
                    (f"{plan['gpu_layers']}/{plan['total_layers']}" if plan.get("total_layers") and plan.get("gpu_layers") is not None and m.category in ("llm", "security", "vision") else "—"),
                    plan.get("speed_label", "—"), m.name[:44], f"[{m.id[:18]}]"])
    _out(paint(f"{len(rows)} models · ctx {args.ctx or cfg.get('ctx')} · KV {args.kv or cfg.get('kv')} · {p.ram_total_mb / 1024:.1f} GB RAM · {p.vram_gib:.1f} GB VRAM", "bold"))
    _out(table(tbl, ["Size", "Category", "Placement", "GPU layers", "Est. speed", "Name", "id"]))
    _out()
    _out(paint("placement: gpu = all in VRAM · hybrid = split VRAM+RAM · mmap = streams from disk · runner = non-LLM tool · companion = helper file", "dim"))
    _out(paint("speed values are analytical estimates, not benchmarks.", "dim"))
    return 0


def _roots_hint():
    from .util import models_roots
    return models_roots()


def _print_plan(m, plan, p) -> None:
    _out()
    _out(paint(f"  {m.name}", "bold", "amber") + paint(f"   {m.size_gib:.2f} GB   [{m.category}{'/' + m.special if m.special else ''}]", "dim"))
    _out(paint(f"  {m.path}", "dim"))
    _out()
    _out(f"  Placement     {_pill(plan['placement'])}   {plan['verdict']}")
    if plan.get("total_layers"):
        _out(f"  GPU layers    {plan.get('gpu_layers')} / {plan.get('total_layers')}")
    if plan.get("speed_label") and plan["speed_label"] != "—":
        _out(f"  Est. speed    {paint(plan['speed_label'], 'bold')}   " + paint("(analytical estimate)", "dim"))
    if m.category in ("llm", "security", "vision"):
        _out(f"  Context       requested {plan.get('ctx_requested')} → picked {plan.get('ctx_pick')} · KV cache {plan.get('kv_gib_at_ctx')} GB ({plan.get('kv')})")
        if plan.get("ctx_gpu_fits"):
            _out(f"  Fits in VRAM  at ctx: {', '.join(str(c) for c in plan['ctx_gpu_fits'])}")
        _out(f"  Memory split  GPU {plan.get('gpu_part_gib', 0):.2f} GB · RAM {plan.get('ram_part_gib', 0):.2f} GB · disk mmap {plan.get('disk_part_gib', 0):.2f} GB")
    _out(f"  VRAM budget   usable {p.vram_gib and round(p.vram_gib * 0.93 - 160 / 1024, 2)} GB of {p.vram_gib:.1f} GB (after driver/desktop reserve)")
    _out(f"  RAM budget    {plan.get('ram_budget_gib', 0):.1f} GB for weights of {p.ram_total_gb:.1f} GB total ({p.ram_available_gb:.1f} GB available now)")
    if plan.get("flags"):
        _out("  Flags         " + paint(" ".join(plan["flags"]), "amber"))
    if plan.get("note"):
        _out("  Note          " + paint(plan["note"], "yellow"))
    if m.category in ("companion", "research") and plan.get("placement") in ("companion", "gpu"):
        pass
    _out()


def cmd_fit(args, cfg: Config) -> int:
    from .planner import plan_for_model
    p = _profile(cfg)
    ctx = args.ctx or cfg.get("ctx")
    kv = args.kv or cfg.get("kv")
    if args.model:
        m, _ = _resolve_model(args.model)
        if not m:
            _out(f"model not found: {args.model}")
            return 1
        plan = plan_for_model(m, p, ctx, kv)
        if args.json:
            _jprint(plan)
        else:
            _print_plan(m, plan, p)
        return 0
    models = _models()
    plans = [(m, plan_for_model(m, p, ctx, kv)) for m in models]
    if args.json:
        _jprint([plan for _, plan in plans])
        return 0
    tbl = []
    for m, plan in plans:
        tbl.append([f"{m.size_gib:6.2f} GB", m.category + ("/" + m.special if m.special else ""),
                    _pill(plan["placement"]), str(plan.get("ctx_pick") or "—"),
                    f"{plan.get('gpu_layers', '—')}/{plan.get('total_layers', '—')}",
                    plan.get("speed_label", "—"), m.name[:44]])
    _out(paint(f"Fit plan · ctx {ctx} · KV {kv} · GPU {p.vram_gib:.1f} GB · RAM {p.ram_total_gb:.1f} GB · disk {p.disk_kind}", "bold"))
    _out(table(tbl, ["Size", "Category", "Placement", "Ctx", "GPU layers", "Est. speed", "Name"]))
    _out()
    _out(paint("Run `ktx fit <model>` for the full breakdown and `ktx serve <model> --dry-run` for the exact command.", "dim"))
    return 0


def cmd_doctor(args, cfg: Config) -> int:
    from .doctor import run_doctor, render_report
    from . import util
    if args.json:
        rep = run_doctor(cfg, quick=args.quick)
        _jprint(rep.to_dict())
        return rep.exit_code(args.strict)
    rep = run_doctor(cfg, quick=args.quick)
    util.set_color(sys.stdout.isatty() and os.environ.get("NO_COLOR") is None)
    _out(render_report(rep, verbose=args.verbose))
    return rep.exit_code(args.strict)


def cmd_ram(args, cfg: Config) -> int:
    from . import ramtool
    action = args.ram_action or "status"
    allow = tuple(cfg.data.get("ram", {}).get("allow", []))
    min_mib = args.min_mib if getattr(args, "min_mib", None) is not None else 16
    if action == "status":
        st = ramtool.status()
        if args.json:
            _jprint(st)
            return 0
        total = st.get("total", 0) or 1
        _out(paint(f"RAM status · {st.get('platform')}", "bold"))
        _out(f"  total {st.get('total')} MiB · available {paint(str(st.get('avail')) + ' MiB', 'green')} · in use {st.get('in_use', total - st.get('avail', 0))} MiB")
        if st.get("platform") == "windows":
            _out(f"  free {st.get('free')} MiB · modified {st.get('modified')} MiB · standby {st.get('standby', 0)} MiB")
        elif st.get("platform") == "linux":
            _out(f"  free {st.get('free')} MiB · cache/reclaimable {st.get('standby')} MiB · dirty {st.get('modified')} MiB")
        if st.get("swap_total") is not None:
            _out(f"  swap/page file {st.get('swap_total')} MiB total · {st.get('swap_used')} MiB used")
        reserve = int(cfg.data.get("ram", {}).get("reserve_mib", 2560))
        adv = ramtool.reserve_advice(st.get("total", 0), st.get("avail", 0), reserve)
        _out(f"  pool budget: {adv['usable_mib']} MiB above the {reserve} MiB reserve" + (paint("  (tight)", "yellow") if adv["tight"] else ""))
        # simple bar
        used = max(0, total - st.get("avail", 0))
        from .util import bar
        _out("  " + bar(used, total, 42, "orange") + f"  {used / total * 100:.0f}% in use")
        _out()
        _out(paint("next: ktx ram top · ktx ram plan · ktx ram clean --dry-run · ktx ram clean (safe)", "dim"))
        return 0
    if action == "top":
        rows = ramtool.top_processes(args.n or 10)
        if args.json:
            _jprint([{"name": n, "count": c, "ws_mib": m} for n, c, m in rows])
            return 0
        _out(table([[f"{m:>8}", str(c), n] for n, c, m in rows], ["RSS MiB", "Procs", "Name"]))
        return 0
    if action == "plan":
        plan = ramtool.plan_clean(dry_run=True, allow=allow, min_mib=min_mib)
        if args.json:
            _jprint(plan)
            return 0
        _out(paint(f"Safe clean plan · would trim {len(plan['trim'])} processes (~{plan['planned_mib']} MiB working set)", "bold"))
        if plan["trim"]:
            _out(table([[f"{p['ws_mib']:>8}", str(p["pid"]), p["name"]] for p in plan["trim"][:30]], ["WS MiB", "PID", "Program"]))
        if plan["skipped"]:
            _out()
            _out(paint("Skipped:", "dim"))
            for s in plan["skipped"][:14]:
                _out(paint(f"  {s['name']}: {s['reason']}", "dim"))
        return 0
    if action == "clean":
        mode = "deep" if args.deep else ("full" if args.full else ("safe" if args.clean else (args.mode or "safe")))
        if args.clean and not args.full and not args.deep:
            mode = "safe"
        if args.full:
            mode = "full"
        if args.deep:
            mode = "deep"
        if args.bare_clean and not (args.full or args.deep):
            mode = "safe"
        rep = ramtool.clean(mode=mode, dry_run=args.dry_run, allow=allow, min_mib=min_mib)
        if args.json:
            _jprint(rep)
            return 0 if rep.get("ok", True) else 1
        if args.dry_run:
            plan = rep.get("plan") or {}
            _out(paint(f"Dry run ({mode}) — nothing was changed", "bold", "amber"))
            _out(f"  would trim {len(plan.get('trim', []))} processes (~{plan.get('planned_mib', 0)} MiB working set)")
            for p_ in (plan.get("trim") or [])[:18]:
                _out(f"    {p_['ws_mib']:>7} MiB  pid {p_['pid']:<7} {p_['name']}")
            if plan.get("skipped"):
                _out(paint("  left alone:", "dim"))
                for s in plan["skipped"][:10]:
                    _out(paint(f"    {s['name']}: {s['reason']}", "dim"))
            return 0
        before = rep.get("before", {}).get("avail")
        after = rep.get("after", {}).get("avail")
        gain = rep.get("gain_mib")
        head = "✔" if rep.get("ok") else "✖"
        _out(paint(f"{head} RAM clean ({mode}) · available {before} → {after} MiB ({gain:+d} MiB)" if isinstance(gain, int) else f"{head} RAM clean ({mode})", "bold", "green" if rep.get("ok") else "red"))
        if rep.get("why"):
            _out("  " + paint("reason: " + str(rep["why"]), "yellow"))
        if rep.get("fallback"):
            _out("  " + paint("fallback: " + str(rep["fallback"]), "yellow"))
        for st in rep.get("steps") or []:
            mark = paint("ok ", "green") if st.get("ok") else paint("no ", "yellow")
            _out(f"  [{mark}] {st.get('name')}: {st.get('detail', '')}")
        if rep.get("trimmed"):
            _out(f"  trimmed {len(rep['trimmed'])} processes: " + ", ".join(f"{t['name']}({t['ws_mib']}M)" for t in rep["trimmed"][:10]))
        if rep.get("small") and rep.get("ok"):
            _out(paint("  note: gain is small — Windows already reclaims standby memory on its own.", "dim"))
        return 0 if rep.get("ok", True) else 1
    if action == "log":
        rows = ramtool.last_clean_log(args.n or 10)
        if args.json:
            _jprint(rows)
            return 0
        if not rows:
            _out("no RAM cleans logged yet (" + str(home_dir() / "results" / "ram-clean.jsonl") + ")")
        for r in rows:
            _out(f"{r.get('time')}  {r.get('mode', ''):5} {'dry ' if r.get('dry_run') else '    '} gain {r.get('gain_mib')} MiB  ({r.get('avail_before_mib')} → {r.get('avail_after_mib')})  trimmed {len(r.get('trimmed') or [])}")
        return 0
    _out("usage: ktx ram [status|top|plan|clean [--safe|--full|--deep] [--dry-run]|log]")
    return 2


def _engine_or_fail(cfg: Config):
    from . import engines as eng
    e = eng.primary_engine(cfg.get("engine_dir") or None)
    if not e:
        _out(paint("no llama-server engine found.", "red"))
        _out("Set KTX_ENGINE_DIR to the folder containing llama-server[.exe], or run `ktx engines` to see what was searched.")
        return None
    return e


def cmd_engines(args, cfg: Config) -> int:
    from . import engines as eng
    lst = eng.engines(cfg.get("engine_dir") or None)
    if args.json:
        _jprint([{"dir": str(e.dir), "name": e.name, "source": e.source, "server": str(e.server) if e.server else None,
                  "version": e.version(), "binaries": {k: str(v) for k, v in e.binaries().items()}} for e in lst])
        return 0
    if not lst:
        _out("no engines found. Set KTX_ENGINE_DIR or put llama-server in PATH.")
        return 1
    for e in lst:
        mark = paint("●", "green") if e.server else paint("○", "dim")
        _out(f"{mark} {e.dir}  {paint('(' + e.source + ')', 'dim')}")
        _out(f"   llama-server: {e.server or 'missing'}  version: {e.version() or '?'}  binaries: {len(e.binaries())}")
    return 0


def cmd_serve(args, cfg: Config) -> int:
    from .planner import plan_for_model
    from . import server as srv
    e = _engine_or_fail(cfg)
    if not e:
        return 1
    m, _ = _resolve_model(args.model or cfg.get("model") or None)
    if not m:
        _out(paint(f"model not found: {args.model}", "red"))
        return 1
    p = _profile(cfg)
    ctx = args.ctx or cfg.get("ctx")
    kv = args.kv or cfg.get("kv")
    plan = plan_for_model(m, p, ctx, kv)
    if plan["placement"] == "unsupported" and not args.force:
        _out(paint(f"refusing: {plan['verdict']}", "red"))
        _out("Use --force to try anyway (it will likely fail to load).")
        return 1
    if plan["placement"] in ("companion",):
        _out(paint(f"{m.name} is a {m.role} — it is not a standalone chat model.", "yellow"))
        _out(paint(plan.get("verdict", ""), "dim"))
        return 1
    extra = list(args.extra or [])
    cmd = srv.build_command(e.dir, plan, cfg, port=args.port, host=args.host, ctx=ctx, extra=extra, api_key=args.api_key)
    if args.dry_run:
        _out(paint("command (not started):", "bold"))
        _out("  " + shlex.join(cmd))
        _out()
        _out(f"  placement: {plan['placement']} · {plan['verdict']}")
        if plan.get("note"):
            _out(paint("  note: " + plan["note"], "yellow"))
        return 0
    if args.print_only:
        _out(shlex.join(cmd))
        return 0
    _out(paint(f"starting {m.name} ({m.size_gib:.2f} GB, {plan['placement']}) on http://{args.host or cfg.get('host')}:{args.port or cfg.get('port')} …", "bold"))
    _out(paint("  " + shlex.join(cmd), "dim"))
    st = srv.start(e.dir, plan, cfg, port=args.port, host=args.host, ctx=ctx, extra=extra,
                   api_key=args.api_key, wait=True, timeout=args.timeout)
    if not st.get("ok"):
        _out(paint(f"server failed to become healthy: {st.get('why') or 'see log'}", "red"))
        _out(paint(f"log: {st.get('log')}", "dim"))
        tail = srv.tail_log(st.get("log", ""), 15)
        if tail:
            _out("\n".join("  " + l for l in tail))
        return 1
    _out(paint(f"✔ ready · OpenAI-compatible API at {st['url']}/v1 · web UI at {st['url']}/", "green"))
    _out(paint(f"  log: {st['log']}    stop with: ktx stop", "dim"))
    if args.wait:
        try:
            while srv.running_state():
                time.sleep(0.5)
        except KeyboardInterrupt:
            _out("\nstopping…")
            srv.stop()
    return 0


def cmd_stop(args, cfg: Config) -> int:
    from . import server as srv
    res = srv.stop()
    if res.get("stopped"):
        _out(paint(f"stopped llama-server (pid {res.get('pid')})", "green"))
        return 0
    _out("no managed server was running" + (f" ({res.get('why')})" if res.get("why") else ""))
    return 0


def cmd_ps(args, cfg: Config) -> int:
    from . import server as srv
    st = srv.status()
    if args.json:
        _jprint(st)
        return 0
    if not st.get("running"):
        _out("server: stopped")
        return 0
    _out(paint(f"server: running (pid {st['pid']})", "green") + f" · {st.get('model')} · {st.get('placement')} · ctx {st.get('ctx')} · KV {st.get('kv')}")
    _out(f"  url: {st.get('url')}  healthy: {st.get('healthy')}  uptime: {st.get('uptime_s'):.0f}s  log: {st.get('log')}")
    return 0


def cmd_chat(args, cfg: Config) -> int:
    """Terminal chat using the upstream KineT-rex TUI modules against a managed server."""
    from .planner import plan_for_model
    from . import server as srv, engines as eng
    m, _ = _resolve_model(args.model or cfg.get("model") or None)
    if not m:
        _out(paint(f"model not found: {args.model}", "red"))
        return 1
    p = _profile(cfg)
    plan = plan_for_model(m, p, args.ctx or cfg.get("ctx"), args.kv or cfg.get("kv"))
    if plan["placement"] == "unsupported":
        _out(paint(f"cannot chat with {m.name}: {plan['verdict']}", "red"))
        return 1
    port = int(cfg.get("port") or 8080)
    host = cfg.get("host") or "127.0.0.1"
    started = False
    if not (srv.healthy(port, host)):
        e = _engine_or_fail(cfg)
        if not e:
            return 1
        _out(paint(f"starting llama-server with {m.name} ({plan['placement']}) …", "dim"))
        st = srv.start(e.dir, plan, cfg, port=port, host=host, ctx=args.ctx or cfg.get("ctx"), wait=True, timeout=300)
        if not st.get("ok"):
            _out(paint("server failed to start: " + str(st.get("why") or "see log " + str(st.get("log"))), "red"))
            return 1
        started = True
    # upstream TUI
    tools_dir = Path(__file__).resolve().parent.parent / "tools" / "kinetrex"
    if not (tools_dir / "kt_chat.py").is_file():
        _out(paint("upstream chat modules not found (tools/kinetrex/kt_chat.py missing)", "red"))
        return 1
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import kt_ui  # type: ignore
    import kt_chat  # type: ignore
    mode = (cfg.data.get("ui") or {}).get("mode", "auto")
    try:
        kt_ui.init({"mode": mode}, os.environ)
    except Exception:  # noqa: BLE001
        pass
    sessions = home_dir() / "sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    try:
        chat = kt_chat.Chat(port, sessions, name=None, title="ktx", kv=args.kv or cfg.get("kv"),
                            layout=cfg.get("layout"), model_name=m.name,
                            ram=True, ram_cfg=cfg.data.get("ram"), results_dir=str(cfg.results_dir()))
        chat.run()
    except KeyboardInterrupt:
        pass
    finally:
        st = srv.running_state()
        if st and args.auto_stop:
            srv.stop()
        elif started:
            _out(paint(f"server still running at http://{host}:{port} — stop with `ktx stop`", "dim"))
    return 0


def cmd_dashboard(args, cfg: Config) -> int:
    from . import dashboard
    if args.port:
        cfg.data["dashboard_port"] = args.port
    dashboard.serve(args.port, args.host, cfg)
    return 0


def cmd_bench(args, cfg: Config) -> int:
    """Run llama-bench for a model (real measured numbers, not estimates)."""
    import subprocess
    e = _engine_or_fail(cfg)
    if not e:
        return 1
    bench = e.binary("llama-bench")
    if not bench:
        _out(paint("llama-bench not found in the engine folder", "red"))
        return 1
    m, _ = _resolve_model(args.model or cfg.get("model") or None)
    if not m:
        _out(paint(f"model not found: {args.model}", "red"))
        return 1
    from .planner import plan_for_model
    p = _profile(cfg)
    plan = plan_for_model(m, p, args.ctx or cfg.get("ctx"), args.kv or cfg.get("kv"))
    cmd = [str(bench), "-m", m.path, "-ngl", str(plan.get("gpu_layers") or 0)]
    if plan.get("placement") in ("gpu", "hybrid", "mmap") and plan.get("total_layers"):
        cmd += ["-fa", "1"]
    cmd += ["-p", str(args.prompt_tokens), "-n", str(args.gen_tokens), "-r", str(args.repeat)]
    cmd += list(args.extra or [])
    _out(paint("mode: " + plan["placement"] + " · estimated " + str(plan.get("speed_label")), "dim"))
    _out(paint("$ " + shlex.join(cmd), "dim"))
    env = e.env()
    try:
        return subprocess.run(cmd, env=env).returncode
    except KeyboardInterrupt:
        return 130


def cmd_config(args, cfg: Config) -> int:
    if args.init:
        p = ensure_config(cfg)
        cfg.save()
        _out(f"config written: {config_path()}")
        return 0
    if args.set:
        for pair in args.set:
            if "=" not in pair:
                _out(f"expected key=value, got: {pair}")
                return 2
            key, _, val = pair.partition("=")
            cur = cfg.data
            parts = key.split(".")
            node = cur
            for k in parts[:-1]:
                if not isinstance(node.get(k), dict):
                    node[k] = {}
                node = node[k]
            old = node.get(parts[-1])
            if isinstance(old, bool):
                node[parts[-1]] = val.lower() in ("1", "true", "yes", "on")
            elif isinstance(old, int):
                try:
                    node[parts[-1]] = int(val)
                except ValueError:
                    node[parts[-1]] = val
            elif isinstance(old, list):
                node[parts[-1]] = [x.strip() for x in val.split(",") if x.strip()]
            else:
                node[parts[-1]] = val
        cfg = Config(cfg.data)
        p = cfg.save()
        for w in cfg.warnings:
            _out(paint("warning: " + w, "yellow"))
        _out(f"saved {config_path()}")
        return 0
    if args.json:
        _jprint({"path": str(config_path()), "config": cfg.data, "warnings": cfg.warnings})
        return 0
    _out(paint(f"config: {config_path()}", "bold") + ("  (not created yet — defaults in use)" if not config_path().exists() else ""))
    _out(json.dumps(cfg.data, indent=2))
    for w in cfg.warnings:
        _out(paint("warning: " + w, "yellow"))
    return 0


def cmd_atlas(args, cfg: Config) -> int:
    from .dashboard import find_atlas
    a = find_atlas(cfg)
    if a:
        _out(str(a))
        return 0
    _out("MODEL-ATLAS.html not found (set KTX_ATLAS or `ktx config --set atlas=...`)", file=sys.stderr)
    return 1


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    from . import __version__ as ver
    ap = argparse.ArgumentParser(prog="ktx", description="KineT-rex Super — local LLM cockpit: fit planner, RAM tools, doctor, server & chat.")
    ap.add_argument("--version", action="version", version=f"ktx {ver} (kinetrex-super)")
    sub = ap.add_subparsers(dest="cmd")

    def add(name: str, help_: str, fn, aliases: tuple[str, ...] = ()):
        p = sub.add_parser(name, help=help_, aliases=list(aliases))
        p.set_defaults(func=fn)
        return p

    p = add("home", "overview of hardware, models and quick commands (default)", cmd_home, ("h",))
    p = add("models", "list local models with placement plans", cmd_models, ("ls", "list"))
    p.add_argument("filter", nargs="?", help="substring filter on name/category/folder")
    p.add_argument("--json", action="store_true")
    p.add_argument("--refresh", action="store_true", help="ignore the scan cache")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)

    p = add("fit", "placement plan for one model or all models", cmd_fit)
    p.add_argument("model", nargs="?", help="model name / id / path substring (omit for all)")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--json", action="store_true")

    p = add("doctor", "hardware, engine, models, config health check", cmd_doctor)
    p.add_argument("--json", action="store_true")
    p.add_argument("--quick", action="store_true", help="skip the model recommendation checks")
    p.add_argument("--strict", action="store_true", help="exit code 2 when there are warnings")
    p.add_argument("--verbose", "-v", action="store_true")

    p = add("ram", "RAM status, safe-clean planning and cleaning", cmd_ram)
    p.add_argument("ram_action", nargs="?", choices=["status", "top", "plan", "clean", "log"], default="status")
    p.add_argument("--json", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="show what would be trimmed without changing anything")
    p.add_argument("--safe", dest="bare_clean", action="store_true", help="trim only your own apps (default mode)")
    p.add_argument("--full", action="store_true", help="elevated full clean (RAMMap Empty menu; UAC / sudo)")
    p.add_argument("--deep", action="store_true", help="like --full plus standby/page-cache purge")
    p.add_argument("--mode", choices=["safe", "full", "deep"], default=None)
    p.add_argument("--clean", action="store_true", help="run a clean (safe unless --full/--deep)")
    p.add_argument("--min-mib", type=int, default=None, help="only trim programs above this working set (default 16)")
    p.add_argument("-n", type=int, default=10, help="rows for top/log")

    p = add("serve", "launch llama-server from the fit plan", cmd_serve)
    p.add_argument("model", nargs="?")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--host", default=None)
    p.add_argument("--api-key", default=None)
    p.add_argument("--dry-run", action="store_true", help="print the command and plan, do not start")
    p.add_argument("--print-only", action="store_true", help="print only the launch command")
    p.add_argument("--wait", action="store_true", help="stay attached and stop the server on Ctrl+C")
    p.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for /health")
    p.add_argument("--force", action="store_true", help="start even if the planner says unsupported")
    p.add_argument("extra", nargs="*", help="extra llama-server flags (after --)")

    p = add("stop", "stop the managed llama-server", cmd_stop)
    p = add("ps", "show managed server status", cmd_ps)
    p.add_argument("--json", action="store_true")

    p = add("chat", "terminal chat (KineT-rex TUI) with a managed server", cmd_chat, ("c",))
    p.add_argument("model", nargs="?")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--auto-stop", action="store_true", help="stop the server when the chat exits")

    p = add("dashboard", "web console + local JSON API (serves MODEL-ATLAS.html)", cmd_dashboard, ("web", "dash"))
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--host", default=None)

    p = add("engines", "list discovered llama.cpp engines", cmd_engines)
    p.add_argument("--json", action="store_true")

    p = add("bench", "measured speed with llama-bench (overrides estimates)", cmd_bench)
    p.add_argument("model", nargs="?")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--prompt-tokens", type=int, default=512)
    p.add_argument("--gen-tokens", type=int, default=128)
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("extra", nargs="*")

    p = add("config", "show or edit configuration", cmd_config, ("cfg",))
    p.add_argument("--json", action="store_true")
    p.add_argument("--init", action="store_true", help="write the default config file")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="set a key (dot notation, e.g. ram.reserve_mib=2048)")

    p = add("atlas", "print the path of MODEL-ATLAS.html", cmd_atlas)

    p = add("version", "print version", lambda a, c: (_out(f"kinetrex-super {ver}"), 0)[1])
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    # allow `ktx <model>` shorthand: unknown first token that is not a command -> chat with it
    known = {"home", "h", "models", "ls", "list", "fit", "doctor", "ram", "serve", "stop", "ps", "chat", "c",
             "dashboard", "web", "dash", "engines", "bench", "config", "cfg", "atlas", "version",
             "-h", "--help", "--version"}
    if argv and argv[0] not in known and not argv[0].startswith("-"):
        argv = ["chat"] + argv
    if not argv:
        argv = ["home"]
    args = ap.parse_args(argv)
    # ensure UTF-8 output on Windows consoles when possible
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    cfg = load_config()
    fn = getattr(args, "func", cmd_home)
    try:
        rc = fn(args, cfg)
        return int(rc) if isinstance(rc, int) else 0
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
