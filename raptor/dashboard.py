"""Web dashboard + local JSON API for RAPTOR (`raptor dashboard`).

Serves on 127.0.0.1 (default port 8095):
  /            -> MODEL-ATLAS.html when found (the offline catalogue), else /console
  /atlas       -> MODEL-ATLAS.html
  /console     -> built-in live control panel (hardware, RAM, models, doctor, server)
  /favicon.svg -> pixel-skull favicon (also /favicon.ico, /logo.svg)

  /api/status  -> hardware + RAM + server summary (JSON)
  /api/models  -> scanned models with placement plans (JSON)
  /api/doctor  -> doctor report (JSON)
  /api/ram     -> RAM status, safe-clean plan, top processes (JSON)
  /api/learn   -> self-learning harness status (JSON)
  /api/train   -> fine-tuning adapters + training runtime status (JSON)
  POST /api/ram/clean         {"dry_run": true|false}   (always "safe" mode only)
  POST /api/server/start      {"model": "<id or name substring>", "ctx": 8192, "kv": "q8"}
  POST /api/server/stop
  POST /api/chat              {"messages": [...], ...}  -> proxied to llama-server /v1/chat/completions
  OPTIONS *    -> CORS preflight for the atlas opened from file://

Only stdlib. Bound to localhost by default; no self-elevation from the web API.
"""
from __future__ import annotations

import json
import mimetypes
import os
import platform
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from . import APP_NAME, __version__, brand
from .config import Config, load_config
from .util import read_json, write_json, home_dir, human_bytes, MIB

_lock = threading.Lock()


# ---------------------------------------------------------------- data helpers

def find_atlas(cfg: Config) -> Path | None:
    cands: list[Path] = []
    if cfg.get("atlas"):
        cands.append(Path(str(cfg.get("atlas"))).expanduser())
    env = os.environ.get("RAPTOR_ATLAS")
    if env:
        cands.append(Path(env).expanduser())
    here = Path(__file__).resolve().parent.parent
    for base in (Path.cwd().resolve(), here, here.parent, home_dir()):
        cands.append(base / "MODEL-ATLAS.html")
        cands.append(base.parent / "MODEL-ATLAS.html")
    seen = set()
    for c in cands:
        s = str(c)
        if s in seen:
            continue
        seen.add(s)
        try:
            if c.is_file() and c.stat().st_size > 1000:
                return c.resolve()
        except OSError:
            continue
    return None


_cache: dict[str, Any] = {"models": None, "models_at": 0.0, "profile": None, "profile_at": 0.0}


def _profile(max_age: float = 20.0):
    from .sysprobe import probe
    now = time.time()
    if _cache["profile"] is None or now - _cache["profile_at"] > max_age:
        _cache["profile"] = probe()
        _cache["profile_at"] = now
    return _cache["profile"]


def _models(max_age: float = 60.0, force: bool = False):
    from .gguf import scan_models
    now = time.time()
    if force or _cache["models"] is None or now - _cache["models_at"] > max_age:
        _cache["models"] = scan_models(use_cache=not force)
        _cache["models_at"] = now
    return _cache["models"]


def _save_discovered_roots(cfg: Config, folders: list[Path]) -> list[str]:
    """Merge discovered model parent folders into config.json model_roots and save."""
    existing = [str(x) for x in (cfg.data.get("model_roots") or []) if str(x).strip()]
    seen = {os.path.normcase(os.path.abspath(x)) for x in existing}
    added: list[str] = []
    for f in folders:
        s = str(f)
        norm = os.path.normcase(os.path.abspath(s))
        if norm not in seen:
            seen.add(norm)
            existing.append(s)
            added.append(s)
    if added:
        cfg.data["model_roots"] = existing
        cfg.save()
    return added


def api_status(cfg: Config) -> dict[str, Any]:
    from . import ramtool, server as srv
    p = _profile()
    models = _models()
    st = ramtool.status()
    srv_st = srv.status()
    d = {
        "app": APP_NAME, "version": __version__, "ts": time.time(), "brand": brand.as_dict(),
        "hardware": {
            "os": f"{p.os_name} {p.os_version}", "host": p.hostname, "arch": p.arch,
            "cpu": p.cpu_name, "threads": p.cpu_threads, "avx2": p.cpu_avx2,
            "ram_total_mb": p.ram_total_mb, "ram_available_mb": p.ram_available_mb,
            "vram_mb": p.vram_mb, "gpu": p.gpu.name if p.gpu else None,
            "gpu_free_mb": p.gpu.free_mb if p.gpu else None, "gpu_driver": p.gpu.driver if p.gpu else None,
            "disk_kind": p.disk_kind, "disk_free_gb": p.disk_free_gb, "disk_path": p.disk_path,
            "on_ac": p.on_ac, "battery": p.battery_percent, "admin": p.admin,
        },
        "memory": st,
        "ram_tools": ramtool.reserve_advice(st.get("total", 0), st.get("avail", 0), int(cfg.data.get("ram", {}).get("reserve_mib", 2560))),
        "top_processes": [{"name": n, "count": c, "ws_mib": m} for n, c, m in ramtool.top_processes(6)],
        "server": srv_st,
        "atlas_available": bool(Handler.atlas and Handler.atlas.is_file()),
        "atlas_path": str(Handler.atlas) if (Handler.atlas and Handler.atlas.is_file()) else None,
        "models": {"count": len(models), "total_gib": round(sum(m.size_gib for m in models), 1)},
        "config": {"ctx": cfg.get("ctx"), "kv": cfg.get("kv"), "port": cfg.get("port")},
    }
    return d


def api_models(cfg: Config, ctx: int | None = None, kv: str | None = None) -> dict[str, Any]:
    from .planner import plan_model
    from .gguf import auto_pick
    p = _profile()
    models = _models()
    ctx = int(ctx or cfg.get("ctx") or 8192)
    kv = kv or cfg.get("kv") or "q8"
    rows = []
    for m in models:
        pl = plan_model(m, p, ctx, kv, parallel=int(cfg.get("parallel") or 1))
        rows.append({
            "id": m.id, "name": m.name, "path": m.path, "size_gib": m.size_gib, "category": m.category,
            "special": m.special, "family": m.family, "arch": m.arch, "quant": m.quant_label,
            "context_length": m.context_length, "layers": m.layers, "experts": m.experts,
            "folder": m.folder, "shards": len(m.shards),
            "placement": pl["placement"], "verdict": pl["verdict"], "speed_label": pl["speed_label"],
            "speed_source": pl.get("speed_source", "estimate"), "measured": pl.get("measured"),
            "gpu_layers": pl.get("gpu_layers"), "total_layers": pl.get("total_layers"),
            "gpu_part_gib": pl.get("gpu_part_gib"), "ram_part_gib": pl.get("ram_part_gib"),
            "disk_part_gib": pl.get("disk_part_gib"), "kv_gib": pl.get("kv_gib_at_ctx"),
            "ctx_pick": pl.get("ctx_pick"), "flags": pl.get("flags", []), "note": pl.get("note", ""),
            "score": int(pl.get("score") or 0),
            "rating": pl.get("rating") or "",
            "speed_plain": pl.get("speed_plain") or "",
            "purpose_plain": pl.get("purpose_plain") or "",
            "plain_reason": pl.get("plain_reason") or "",
        })
    rows.sort(key=lambda r: (-int(r.get("score") or 0), str(r.get("name") or "").lower()))
    pick = auto_pick(models)
    return {"ctx": ctx, "kv": kv, "count": len(rows), "recommended": pick.id if pick else None, "models": rows}


def _find_model(cfg: Config, key: str):
    from .planner import plan_model
    models = _models()
    k = (key or "").strip().lower()
    if not k:
        return None, None
    for m in models:
        if m.id.lower() == k:
            return m, plan_model(m, _profile(), cfg.get("ctx"), cfg.get("kv"), parallel=int(cfg.get("parallel") or 1))
    matches = [m for m in models if k in m.name.lower() or k in m.path.lower() or k == m.folder.lower()]
    if not matches:
        return None, None
    # prefer chat models, then smaller
    order = {"llm": 0, "security": 1, "vision": 2}
    matches.sort(key=lambda m: (order.get(m.category, 9), m.size_gib))
    m = matches[0]
    return m, plan_model(m, _profile(), cfg.get("ctx"), cfg.get("kv"), parallel=int(cfg.get("parallel") or 1))


def _compute_turbo(prof, profile_name: str = "auto", cfg: Config | None = None,
                   local_models: list[Any] | None = None) -> dict[str, Any]:
    prof_name = (profile_name or (cfg.get("turbo_profile") if cfg else None) or "auto").strip().lower()
    if prof_name not in ("auto", "speed", "smart", "max-ctx"):
        prof_name = "auto"
    vram_mb = float(getattr(prof, "vram_mb", 0) or (getattr(prof, "vram_gib", 0) or 0) * 1024)
    has_gpu = bool(getattr(prof, "gpu", None) and vram_mb > 0)
    parallel = 1
    flash_attn = has_gpu

    if not has_gpu or vram_mb <= 4096:
        batch_size, ubatch_size = 512, 128
    elif vram_mb <= 6144:
        batch_size, ubatch_size = 1024, 256
    elif vram_mb <= 12288:
        batch_size, ubatch_size = 1024, 512
    else:
        batch_size, ubatch_size = 2048, 512

    if prof_name == "speed":
        kv = "q8"
        ctx = 4096 if vram_mb <= 4096 else 8192
    elif prof_name == "smart":
        kv = "f16" if (has_gpu and vram_mb >= 12288) else "q8"
        ctx = 8192 if vram_mb >= 6144 else 4096
    elif prof_name == "max-ctx":
        kv = "q4" if vram_mb <= 8192 else "q8"
        ctx = 32768 if vram_mb >= 8192 else (16384 if vram_mb >= 4096 else 8192)
    else:
        kv = "q8"
        ctx = 4096 if vram_mb <= 4096 else (8192 if vram_mb <= 12288 else 16384)

    draft_rec = None
    if local_models and cfg and cfg.get("model"):
        from .pull import recommend_draft_pair
        draft_rec = recommend_draft_pair(str(cfg.get("model")), local_models)

    return {
        "profile": prof_name,
        "kv": kv,
        "flash_attn": flash_attn,
        "batch_size": batch_size,
        "ubatch_size": ubatch_size,
        "parallel": parallel,
        "ctx": ctx,
        "draft_model": draft_rec["path"] if draft_rec else None,
        "hardware": {
            "gpu": prof.gpu.name if getattr(prof, "gpu", None) else None,
            "vram_mb": round(vram_mb, 1),
            "ram_total_gb": round(float(getattr(prof, "ram_total_gb", 0) or 0), 1),
            "ram_available_gb": round(float(getattr(prof, "ram_available_gb", 0) or 0), 1),
            "cpu_cores": getattr(prof, "cpu_cores", None),
            "cpu_threads": getattr(prof, "cpu_threads", None),
        },
    }


def _console_html() -> str:
    try:
        from .ui import CONSOLE_HTML as _UI_HTML  # type: ignore[import-not-found]
        return _UI_HTML
    except ImportError:
        return CONSOLE_HTML


# ---------------------------------------------------------------- HTTP handler

class Handler(BaseHTTPRequestHandler):
    server_version = f"raptor/{__version__}"
    cfg: Config = Config()
    atlas: Path | None = None

    def log_message(self, fmt, *args):  # quiet by default
        if os.environ.get("RAPTOR_DASHBOARD_LOG"):
            super().log_message(fmt, *args)

    def handle(self):
        """One request; dropped client connections (tab closed mid-response) are ignored quietly."""
        try:
            super().handle()
        except (ConnectionError, OSError):
            pass

    # ---- helpers
    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8", extra: dict | None = None):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)
        except (ConnectionError, OSError):
            # the client went away (browser tab closed, page reloaded, server stopping); nothing to report
            pass

    def _json(self, obj: Any, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8"))

    def _read_json(self) -> dict:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if n <= 0 or n > 8 * MIB:
            return {}
        try:
            return json.loads(self.rfile.read(n).decode("utf-8"))
        except Exception:  # noqa: BLE001
            return {}

    def _local_only(self) -> bool:
        """Reject requests carrying a non-local Origin (basic CSRF guard for POST)."""
        origin = self.headers.get("Origin") or ""
        if not origin or origin == "null" or origin.startswith("file://"):
            return True
        host = (urlparse(origin).hostname or "").lower()
        return host in ("localhost", "127.0.0.1", "::1")

    # ---- routing
    def do_OPTIONS(self):  # noqa: N802
        self._send(204, b"")

    def do_GET(self):  # noqa: N802
        u = urlparse(self.path)
        path = u.path
        qs = parse_qs(u.query or "")
        cfg = self.cfg
        try:
            if path in ("/", "/index.html"):
                if self.atlas and self.atlas.is_file():
                    return self._file(self.atlas)
                return self._send(200, _console_html().encode("utf-8"), "text/html; charset=utf-8")
            if path == "/atlas":
                if self.atlas and self.atlas.is_file():
                    return self._file(self.atlas)
                return self._send(302, b"", "text/plain; charset=utf-8", {"Location": "/console"})
            if path == "/console":
                return self._send(200, _console_html().encode("utf-8"), "text/html; charset=utf-8")
            if path == "/api/health":
                return self._json({"ok": True, "app": APP_NAME, "version": __version__,
                                   "name": brand.NAME, "tagline": brand.TAGLINE})
            if path == "/api/brand":
                return self._json(brand.as_dict())
            if path == "/api/status":
                return self._json(api_status(cfg))
            if path == "/api/models":
                ctx = int(qs.get("ctx", [0])[0]) or None
                kv = qs.get("kv", [None])[0]
                return self._json(api_models(cfg, ctx, kv))
            if path == "/api/hf/search":
                from . import pull
                q = (qs.get("q", [""])[0] or "").strip()
                cat = (qs.get("category", [""])[0] or "").strip() or None
                censored = (qs.get("censored", [""])[0] or "").strip() or None
                compat = qs.get("compatible", ["0"])[0] in ("1", "true", "yes")
                sort = (qs.get("sort", ["score"])[0] or "score").strip()
                limit = int(qs.get("limit", ["15"])[0] or 15)
                ctx = int(qs.get("ctx", [0])[0]) or int(cfg.get("ctx") or 8192)
                kv = qs.get("kv", [None])[0] or str(cfg.get("kv") or "q8")
                try:
                    return self._json(pull.search_hf(
                        q, category=cat, censored=censored, compatible_only=compat, sort=sort,
                        limit=min(40, max(1, limit)), ctx=ctx, kv=kv,
                    ))
                except pull.PullError as e:
                    return self._json({"ok": False, "error": str(e)}, 502)
            if path == "/api/downloads":
                return self._json({"ok": True, "downloads": []})
            if path == "/api/doctor":
                from . import doctor as doc_mod
                quick = qs.get("quick", ["1"])[0] in ("1", "true", "yes")
                disk = qs.get("disk", ["0"])[0] in ("1", "true", "yes")
                if hasattr(doc_mod, "run_checks"):
                    rep = doc_mod.run_checks(quick=quick)
                else:
                    rep = doc_mod.run_doctor(cfg, quick=quick, disk=disk)
                data = rep.to_dict() if hasattr(rep, "to_dict") else dict(rep)
                if isinstance(data, dict) and "ok" not in data:
                    data["ok"] = True
                return self._json(data)
            if path == "/api/ram":
                from . import ramtool
                st = ramtool.status()
                allow = tuple(cfg.data.get("ram", {}).get("allow", []))
                reserve = int(cfg.data.get("ram", {}).get("reserve_mib", 2560))
                return self._json({
                    "status": st,
                    "advice": ramtool.reserve_advice(st.get("total", 0), st.get("avail", 0), reserve),
                    "plan": ramtool.plan_clean(dry_run=True, allow=allow),
                    "top": [{"name": n, "count": c, "ws_mib": m} for n, c, m in ramtool.top_processes(8)],
                    "last_clean": ramtool.last_clean_log(1),
                    "reserve_mib": reserve,
                })
            if path == "/api/server":
                from . import server as srv
                return self._json(srv.status())
            if path == "/api/learn":
                from . import learn
                return self._json(learn.status_dict(cfg))
            if path == "/api/learn/status":
                from . import learn
                st = learn.status() if hasattr(learn, "status") else learn.status_dict(cfg)
                mistakes = learn.list_mistakes(limit=20)
                skills = learn.load_playbook().get("skills", [])
                return self._json({"ok": True, **st, "mistakes": mistakes, "skills": skills})
            if path == "/api/train":
                from . import finetune
                return self._json(finetune.status_dict(cfg))
            if path == "/api/train/status":
                from . import finetune
                st = finetune.status() if hasattr(finetune, "status") else finetune.status_dict(cfg)
                return self._json({"ok": True, **st})
            if path == "/api/update/check":
                from . import updater
                force = qs.get("force", ["0"])[0] in ("1", "true", "yes")
                return self._json(updater.check_for_update(force=force))
            if path == "/api/tools":
                from . import tools
                prof = (qs.get("profile", ["all"])[0] or "all").strip()
                specs = tools.list_tools(prof, cfg=cfg)
                items = [
                    t if isinstance(t, dict) else {
                        "name": t.name,
                        "description": t.description,
                        "parameters_schema": t.parameters_schema,
                        "risk": t.risk,
                    }
                    for t in specs
                ]
                return self._json({"ok": True, "profile": prof, "tools": items})
            if path == "/api/connect":
                from . import connect
                target = (qs.get("target", [""])[0] or "").strip()
                if not target or target == "list":
                    return self._json({"ok": True, "targets": connect.list_targets()})
                model = (qs.get("model", [""])[0] or "").strip() or None
                port_s = (qs.get("port", [""])[0] or "").strip()
                port = int(port_s) if port_s.isdigit() else None
                project = qs.get("project", ["0"])[0] in ("1", "true", "yes")
                res = connect.build_connection(target, cfg, model=model, port=port, project=project)
                return self._json(res, 200 if res.get("ok", True) else 400)
            if path == "/api/import/discover":
                from . import importer
                src = (qs.get("source", ["auto"])[0] or "auto").strip()
                items = importer.discover_external_models(source=src)
                return self._json({"ok": True, "source": src, "count": len(items), "models": items})
            if path in ("/favicon.ico", "/favicon.svg"):
                return self._send(200, brand.favicon_svg().encode("utf-8"), "image/svg+xml")
            if path == "/logo.svg":
                return self._send(200, brand.icon_svg(256).encode("utf-8"), "image/svg+xml")
            # static passthrough for same-folder assets requested by the atlas (none expected)
            return self._json({"error": "not found", "path": path}, 404)
        except (ConnectionError, BrokenPipeError):
            return None  # client disconnected while we were answering
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        path = u.path
        if not self._local_only():
            return self._json({"error": "cross-origin POST rejected"}, 403)
        body = self._read_json()
        cfg = self.cfg
        try:
            if path == "/api/scan":
                from . import gguf
                with _lock:
                    _, folders = gguf.scan_drives()
                    added = _save_discovered_roots(cfg, folders)
                    models = _models(force=True)
                return self._json({
                    "ok": True,
                    "count": len(models),
                    "folders": [str(f) for f in folders],
                    "added": added,
                })
            if path == "/api/ram/clean":
                from . import ramtool
                with _lock:
                    dry = bool(body.get("dry_run", False))
                    allow = tuple(cfg.data.get("ram", {}).get("allow", []))
                    rep = ramtool.clean(mode="safe", dry_run=dry, allow=allow)
                return self._json({"ok": True, "report": rep})
            if path == "/api/turbo":
                prof_req = str(body.get("profile") or body.get("turbo_profile") or cfg.get("turbo_profile") or "auto").strip().lower()
                if prof_req not in ("auto", "speed", "smart", "max-ctx"):
                    return self._json({"ok": False, "error": f"invalid turbo profile: {prof_req}"}, 400)
                with _lock:
                    settings = _compute_turbo(_profile(), prof_req, cfg, local_models=_models())
                    applied = False
                    if body.get("apply", True):
                        cfg.data["turbo_profile"] = settings["profile"]
                        cfg.data["kv"] = settings["kv"]
                        cfg.data["flash_attn"] = settings["flash_attn"]
                        cfg.data["batch_size"] = settings["batch_size"]
                        cfg.data["ubatch_size"] = settings["ubatch_size"]
                        cfg.data["parallel"] = settings["parallel"]
                        cfg.data["ctx"] = settings["ctx"]
                        if settings.get("draft_model"):
                            cfg.data["draft_model"] = settings["draft_model"]
                        cfg.save()
                        applied = True
                return self._json({"ok": True, "applied": applied, **settings})
            if path == "/api/learn/reflect":
                from . import learn
                limit = int(body.get("limit") or 30)
                return self._json(learn.reflect_mistakes(limit=limit))
            if path == "/api/learn/research":
                from . import learn
                topic = str(body.get("topic") or "").strip()
                if not topic:
                    return self._json({"ok": False, "error": "topic is required"}, 400)
                res = learn.research_and_learn(topic)
                return self._json(res, 200 if res.get("ok", True) else 400)
            if path == "/api/learn/mistake":
                from . import learn
                prompt_s = str(body.get("prompt") or "")
                initial_s = str(body.get("initial_output") or "")
                error_s = str(body.get("error") or "")
                corrected_s = str(body.get("corrected_output") or "")
                model_s = str(body.get("model") or "")
                if not prompt_s and not error_s:
                    return self._json({"ok": False, "error": "prompt or error is required"}, 400)
                return self._json(learn.record_mistake(prompt_s, initial_s, error_s, corrected_s, model=model_s))
            if path == "/api/train/auto":
                from . import finetune
                with _lock:
                    res = finetune.auto_train(
                        cfg,
                        model=(str(body["model"]).strip() if body.get("model") else None),
                        dry_run=bool(body.get("dry_run", False)),
                    )
                return self._json(res, 200 if res.get("ok") else 400)
            if path == "/api/engines/install":
                from . import engines
                backend = str(body.get("backend") or "auto").strip()
                with _lock:
                    res = engines.install_engine(backend=backend)
                    if res.get("ok") and res.get("engine_dir"):
                        cfg.data["engine_dir"] = res["engine_dir"]
                        cfg.save()
                return self._json(res, 200 if res.get("ok") else 400)
            if path == "/api/app/quit":
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return self._json({"ok": True})
            if path in ("/api/pull", "/api/hf/download"):
                from . import pull
                target = str(body.get("target") or body.get("repo") or "").strip()
                if not target:
                    return self._json({"ok": False, "error": "target is required"}, 400)
                dry = bool(body.get("dry_run", False))
                try:
                    if dry:
                        t = pull.plan_target(target)
                        return self._json({
                            "ok": True, "dry_run": True, "repo": t["repo"],
                            "dest": str(t["dest"]), "needed_bytes": t["needed_bytes"],
                            "files": [{"path": f["path"], "size": f.get("size")} for f in t["files"]],
                        })
                    with _lock:
                        res = pull.pull_target(target)
                    return self._json(res)
                except pull.PullError as e:
                    return self._json({"ok": False, "error": str(e)}, 400)
            if path == "/api/server/start":
                from . import server as srv, engines as eng
                with _lock:
                    if body.get("model"):
                        m, plan = _find_model(cfg, str(body["model"]))
                        if not m:
                            return self._json({"ok": False, "error": f"model not found: {body['model']}"}, 404)
                    elif srv.running_state():
                        return self._json({"ok": True, "already": True, **srv.status()})
                    else:
                        return self._json({"ok": False, "error": "model required"}, 400)
                    if plan.get("placement") == "unsupported":
                        return self._json({"ok": False, "error": plan.get("verdict")}, 400)
                    e = eng.primary_engine(cfg.get("engine_dir") or None)
                    if not e:
                        return self._json({"ok": False, "error": "no llama-server engine found"}, 400)
                    ctx = int(body.get("ctx") or cfg.get("ctx") or 8192)
                    kv_req = body.get("kv")
                    if kv_req:
                        plan["kv"] = kv_req
                    plan2 = dict(plan)
                    if ctx != plan.get("ctx_pick") or kv_req:
                        from .planner import plan_model
                        plan2 = plan_model(m, _profile(), ctx, plan.get("kv") or cfg.get("kv"),
                                           parallel=int(cfg.get("parallel") or 1))
                    turbo_profile = body.get("turbo_profile")
                    run_cfg = cfg
                    if turbo_profile in ("auto", "speed", "smart", "max-ctx"):
                        plan2["turbo_profile"] = turbo_profile
                        run_cfg = Config(dict(cfg.data, turbo_profile=turbo_profile))
                    flash_attn = body.get("flash_attn")
                    flags = list(plan2.get("flags") or [])
                    if flash_attn is False:
                        flags = [f for f in flags if f not in ("-fa", "--flash-attn")]
                    elif flash_attn is True and "-fa" not in flags and "--flash-attn" not in flags:
                        flags.append("-fa")
                    plan2["flags"] = flags
                    draft_model = body.get("draft_model")
                    if isinstance(draft_model, str) and draft_model.strip():
                        plan2["draft_model"] = draft_model.strip()
                    import inspect
                    srv_params = inspect.signature(srv.start).parameters
                    start_kw: dict[str, Any] = {
                        "port": int(body.get("port") or cfg.get("port") or 8080),
                        "ctx": ctx,
                        "wait": False,
                    }
                    if flash_attn is False:
                        if "disable_flags" in srv_params:
                            start_kw["disable_flags"] = ["-fa"]
                        elif "extra" in srv_params:
                            start_kw["extra"] = ["-fa", "off"]
                    if plan2.get("draft_model") and "draft_model" in srv_params:
                        start_kw["draft_model"] = plan2["draft_model"]
                    st = srv.start(e.dir, plan2, run_cfg, **start_kw)
                return self._json(st)
            if path == "/api/server/stop":
                from . import server as srv
                with _lock:
                    res = srv.stop()
                return self._json(res)
            if path == "/api/update/apply":
                from . import updater
                with _lock:
                    res = updater.apply_update(yes=True)
                return self._json(res, 200 if res.get("ok") else 400)
            if path == "/api/tools/test":
                from . import tools
                name = str(body.get("name") or "").strip()
                if not name:
                    return self._json({"ok": False, "error": "tool name is required"}, 400)
                t_args = body.get("args") if isinstance(body.get("args"), dict) else {}
                t_ctx = tools.ToolContext(
                    allow_exec=bool(body.get("allow_exec", False)),
                    allow_net=bool(body.get("allow_net", False)),
                )
                res = tools.run_tool(name, t_args, ctx=t_ctx, cfg=cfg)
                return self._json(res, 200 if res.get("ok", True) else 400)
            if path == "/api/connect/apply":
                from . import connect
                target = str(body.get("target") or "").strip()
                if not target:
                    return self._json({"ok": False, "error": "target is required"}, 400)
                res = connect.apply_connection(
                    target, cfg,
                    model=(str(body["model"]).strip() if body.get("model") else None),
                    port=(int(body["port"]) if body.get("port") else None),
                    project=bool(body.get("project", False)),
                )
                return self._json(res, 200 if res.get("ok") else 400)
            if path == "/api/import":
                from . import importer
                src_path = str(body.get("source_or_path") or body.get("path") or body.get("target") or "").strip()
                if not src_path:
                    return self._json({"ok": False, "error": "source_or_path is required"}, 400)
                with _lock:
                    res = importer.import_model(
                        src_path, cfg,
                        source=str(body.get("source") or "auto"),
                        mode=str(body.get("mode") or "link"),
                        name=(str(body["name"]).strip() if body.get("name") else None),
                        dry_run=bool(body.get("dry_run", False)),
                    )
                return self._json(res, 200 if res.get("ok") else 400)
            if path == "/api/chat":
                from . import run as runner, server as srv
                st = srv.running_state()
                if not st:
                    return self._json({"ok": False, "error": "no model server running; POST /api/server/start first"}, 409)
                url_base = f"http://{st['host']}:{st['port']}"
                mode = str(body.get("mode") or "chat").strip().lower()
                verify = str(body.get("verify") or "none").strip().lower()
                tools_profile = str(body.get("tools_profile") or "smart").strip().lower()
                allow_exec = bool(body.get("allow_exec", False))
                allow_net = bool(body.get("allow_net", False))
                max_steps = int(body.get("max_steps") or 8)
                max_tokens = int(body.get("max_tokens") or body.get("n_predict") or 512)
                temperature = float(body["temperature"]) if body.get("temperature") is not None else None
                system = str(body["system"]) if body.get("system") is not None else None
                messages = body.get("messages") if isinstance(body.get("messages"), list) else None
                prompt_val = body.get("prompt")
                model_name = str(body.get("model") or st.get("model") or "local")

                user_prompt = str(prompt_val or "")
                if not user_prompt and messages:
                    for m in reversed(messages):
                        if isinstance(m, dict) and m.get("role") == "user":
                            c = m.get("content")
                            user_prompt = str(c or "")
                            break
                    if not user_prompt:
                        last_m = messages[-1]
                        user_prompt = str(last_m.get("content") if isinstance(last_m, dict) else last_m or "")

                try:
                    from . import learn
                    pb = learn.load_playbook()
                    if pb.get("skills"):
                        learned_sys, _ = learn.system_for(system, pb, prompt=user_prompt)
                        if learned_sys:
                            system = learned_sys
                except Exception:  # noqa: BLE001
                    pass

                try:
                    if tools_profile and tools_profile != "off":
                        eff_sys, eff_temp = runner.apply_mode(mode, system, temperature)
                        msgs = list(messages) if messages else []
                        if not msgs and user_prompt:
                            if eff_sys:
                                msgs.append({"role": "system", "content": eff_sys})
                            msgs.append({"role": "user", "content": user_prompt})
                        elif eff_sys and not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                            msgs = [{"role": "system", "content": eff_sys}] + msgs
                        payload = {
                            "model": model_name,
                            "messages": msgs,
                            "max_tokens": max_tokens,
                            "temperature": eff_temp,
                            "stream": False,
                        }
                        res = runner.run_tool_loop(
                            url_base, payload, timeout=300.0,
                            tools_profile=tools_profile, allow_exec=allow_exec,
                            allow_net=allow_net, max_steps=max_steps, cfg=cfg,
                        )
                    elif verify and verify != "none":
                        res = runner.run_with_verify(
                            lambda p: runner.post_chat(url_base, p, timeout=300.0),
                            user_prompt, system=system, max_tokens=max_tokens,
                            temperature=temperature, mode=mode, verify=verify,
                            model=model_name,
                        )
                    else:
                        eff_sys, eff_temp = runner.apply_mode(mode, system, temperature)
                        if messages:
                            msgs = list(messages)
                            if eff_sys and not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                                msgs = [{"role": "system", "content": eff_sys}] + msgs
                            payload = {k: v for k, v in body.items() if k in ("max_tokens", "temperature", "top_p", "model", "n_predict")}
                            payload["messages"] = msgs
                            payload.setdefault("temperature", eff_temp)
                            payload["stream"] = False
                        else:
                            payload = runner.build_payload(
                                user_prompt, system=eff_sys, max_tokens=max_tokens,
                                temperature=eff_temp, model=model_name,
                            )
                        res = runner.post_chat(url_base, payload, timeout=300.0)
                except RuntimeError as e:
                    return self._json({"ok": False, "error": str(e)}, 502)

                try:
                    from . import learn
                    out_text = str(res.get("content") or "")
                    if out_text and user_prompt:
                        res["learn"] = learn.finish_task(
                            user_prompt,
                            out_text,
                            model=str(st.get("model") or model_name),
                            model_id=str(st.get("model_id") or ""),
                            finish_reason=res.get("finish_reason"),
                            usage=res.get("usage") if isinstance(res.get("usage"), dict) else None,
                            timings=res.get("timings") if isinstance(res.get("timings"), dict) else None,
                            verify=res.get("verify") if isinstance(res.get("verify"), dict) else None,
                        )
                except Exception:  # noqa: BLE001
                    pass
                return self._json(res)
            if path == "/api/chat/stream":
                import urllib.error
                import urllib.request
                from . import run as runner, server as srv

                st = srv.running_state()
                if not st:
                    return self._json({"ok": False, "error": "no model server running; POST /api/server/start first"}, 409)
                url_base = f"http://{st['host']}:{st['port']}"
                mode = str(body.get("mode") or "chat").strip().lower()
                max_tokens = int(body.get("max_tokens") or body.get("n_predict") or 512)
                temperature = float(body["temperature"]) if body.get("temperature") is not None else None
                system = str(body["system"]) if body.get("system") is not None else None
                messages = body.get("messages") if isinstance(body.get("messages"), list) else None
                prompt_val = body.get("prompt")
                model_name = str(body.get("model") or st.get("model") or "local")

                user_prompt = str(prompt_val or "")
                if not user_prompt and messages:
                    for m in reversed(messages):
                        if isinstance(m, dict) and m.get("role") == "user":
                            user_prompt = str(m.get("content") or "")
                            break
                    if not user_prompt:
                        last_m = messages[-1]
                        user_prompt = str(last_m.get("content") if isinstance(last_m, dict) else last_m or "")

                eff_sys, eff_temp = runner.apply_mode(mode, system, temperature)
                if messages:
                    msgs = list(messages)
                    if eff_sys and not any(isinstance(m, dict) and m.get("role") == "system" for m in msgs):
                        msgs = [{"role": "system", "content": eff_sys}] + msgs
                    payload = {k: v for k, v in body.items() if k in ("max_tokens", "temperature", "top_p", "model", "n_predict")}
                    payload["messages"] = msgs
                    payload.setdefault("temperature", eff_temp)
                else:
                    payload = runner.build_payload(
                        user_prompt, system=eff_sys, max_tokens=max_tokens,
                        temperature=eff_temp, model=model_name,
                    )
                payload["stream"] = True

                req = urllib.request.Request(
                    url_base.rstrip("/") + "/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                    method="POST",
                )
                try:
                    resp_cm = urllib.request.urlopen(req, timeout=300.0)
                except urllib.error.HTTPError as e:
                    return self._json({"ok": False, "error": f"HTTP {e.code}"}, 502)
                except Exception as e:  # noqa: BLE001
                    return self._json({"ok": False, "error": str(e)}, 502)

                self.close_connection = True
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()

                content_parts: list[str] = []
                finish_reason = None
                usage: dict[str, Any] = {}
                timings: dict[str, Any] = {}
                with resp_cm as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", "replace").strip() if isinstance(raw_line, (bytes, bytearray)) else str(raw_line).strip()
                        if not line or line.startswith(":") or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(data_str)
                        except ValueError:
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]
                        if isinstance(chunk.get("timings"), dict):
                            timings = chunk["timings"]
                        choices = chunk.get("choices") or []
                        if choices:
                            c0 = choices[0] or {}
                            if c0.get("finish_reason"):
                                finish_reason = c0.get("finish_reason")
                            d = c0.get("delta") or {}
                            delta = str(d.get("content") or "")
                            r_delta = str(d.get("reasoning_content") or d.get("reasoning") or "")
                            if delta:
                                content_parts.append(delta)
                            if delta or r_delta:
                                ev = json.dumps({"delta": delta, "reasoning_delta": r_delta}, ensure_ascii=False)
                                self.wfile.write(f"data: {ev}\n\n".encode("utf-8"))
                                self.wfile.flush()

                full_content = "".join(content_parts)
                learn_res = None
                try:
                    from . import learn
                    if full_content and user_prompt:
                        learn_res = learn.finish_task(
                            user_prompt,
                            full_content,
                            model=str(st.get("model") or model_name),
                            model_id=str(st.get("model_id") or ""),
                            finish_reason=finish_reason,
                            usage=usage or None,
                            timings=timings or None,
                        )
                except Exception:  # noqa: BLE001
                    pass
                final_payload: dict[str, Any] = {
                    "done": True,
                    "content": full_content,
                    "usage": usage,
                    "timings": timings,
                }
                if learn_res is not None:
                    final_payload["learn"] = learn_res
                self.wfile.write(f"data: {json.dumps(final_payload, ensure_ascii=False, default=str)}\n\n".encode("utf-8"))
                self.wfile.flush()
                return None
            if path == "/api/bench":
                import subprocess
                from . import benchstore, engines as eng

                e = eng.primary_engine(cfg.get("engine_dir") or None)
                if not e:
                    return self._json({"ok": False, "error": "no llama.cpp engine found"}, 400)
                bench_bin = e.binary("llama-bench")
                if not bench_bin:
                    return self._json({"ok": False, "error": "llama-bench not found in engine folder"}, 400)
                model_query = str(body.get("model") or cfg.get("model") or "").strip()
                if not model_query:
                    return self._json({"ok": False, "error": "model is required"}, 400)
                m, plan = _find_model(cfg, model_query)
                if not m or not plan:
                    return self._json({"ok": False, "error": f"model not found: {model_query}"}, 404)

                prompt_tokens = int(body.get("prompt_tokens") or 128)
                gen_tokens = int(body.get("gen_tokens") or 64)
                repeat = int(body.get("repeat") or 1)
                ctx = int(body.get("ctx") or plan.get("ctx_pick") or cfg.get("ctx") or 8192)
                kv = str(body.get("kv") or plan.get("kv") or cfg.get("kv") or "q8")
                timeout = float(body.get("timeout") or 60.0)

                cmd = [str(bench_bin), "-m", str(m.path)]
                placement = plan.get("placement")
                layers = plan.get("gpu_layers")
                if placement in ("gpu", "hybrid", "mmap") and layers is not None and plan.get("total_layers"):
                    cmd += ["-ngl", str(int(layers)), "-fa", "on"]
                elif placement in ("cpu", "unsupported"):
                    cmd += ["-ngl", "0"]
                cmd += ["-p", str(prompt_tokens), "-n", str(gen_tokens), "-r", str(repeat), "-o", "json"]

                try:
                    proc = subprocess.run(
                        cmd, env=e.env(), capture_output=True, text=True, errors="replace", timeout=timeout,
                    )
                except subprocess.TimeoutExpired:
                    return self._json({"ok": False, "error": f"llama-bench timed out after {timeout}s"}, 504)
                except OSError as ex:
                    return self._json({"ok": False, "error": f"could not run llama-bench: {ex}"}, 500)

                raw_out = proc.stdout or ""
                raw_err = proc.stderr or ""
                if proc.returncode != 0:
                    err_msg = (raw_err or raw_out or f"llama-bench exited with {proc.returncode}")[-500:]
                    return self._json({"ok": False, "error": err_msg, "returncode": proc.returncode}, 500)

                rec = benchstore.parse_bench_output(raw_out)
                if not rec.get("tests"):
                    rec = benchstore.parse_bench_output(raw_out + "\n" + raw_err)
                if not rec.get("tests"):
                    return self._json({"ok": False, "error": "no benchmark timings found in llama-bench output"}, 500)

                saved = None
                try:
                    saved = benchstore.save_benchmark(m.id, ctx, kv, rec)
                except Exception:  # noqa: BLE001
                    pass
                summary = benchstore.summary_lines(rec)
                return self._json({
                    "ok": True,
                    "model": m.id,
                    "ctx": ctx,
                    "kv": kv,
                    "summary": summary,
                    "record": rec,
                    "saved": str(saved) if saved else None,
                })
            return self._json({"error": "not found", "path": path}, 404)
        except (ConnectionError, BrokenPipeError):
            return None  # client disconnected while we were answering
        except Exception as e:  # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _file(self, path: Path):
        try:
            data = path.read_bytes()
        except OSError as e:
            return self._json({"error": str(e)}, 500)
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, data, ctype)


def make_server(port: int = 8095, host: str = "127.0.0.1", cfg: Config | None = None) -> ThreadingHTTPServer:
    cfg = cfg or load_config()
    Handler.cfg = cfg
    atlas = find_atlas(cfg)
    Handler.atlas = atlas
    srv = ThreadingHTTPServer((host, int(port)), Handler)
    srv.daemon_threads = True
    os.environ["RAPTOR_OWN_DASHBOARD_PORT"] = str(int(port))  # so a doctor run from the dashboard does not flag its own port
    srv.atlas_path = str(atlas) if atlas else None  # type: ignore[attr-defined]
    return srv


def serve(port: int | None = None, host: str | None = None, cfg: Config | None = None) -> None:
    cfg = cfg or load_config()
    port = int(port or cfg.get("dashboard_port") or 8095)
    host = host or "127.0.0.1"
    srv = make_server(port, host, cfg)
    atlas = srv.atlas_path  # type: ignore[attr-defined]
    print(f"RAPTOR {__version__} dashboard on http://{host}:{port}", flush=True)
    print(f"  atlas:   {atlas or '(not found — serving built-in console at /console)'}", flush=True)
    print(f"  console: http://{host}:{port}/console", flush=True)
    print("  API:     /api/status /api/models /api/scan /api/hf/search /api/pull /api/doctor /api/ram /api/server /api/learn /api/train /api/brand", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nstopping dashboard")
    finally:
        srv.server_close()


# ---------------------------------------------------------------- built-in console page

try:
    from .ui import CONSOLE_HTML  # type: ignore[import-not-found]
except ImportError:
    CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>RAPTOR Console — Your Local AI Cockpit</title>
<link rel="icon" type="image/svg+xml" href="/favicon.svg">
<style>
:root{--bg:#0b0d10;--panel:#12161c;--panel2:#171c23;--line:#26303a;--ink:#f2efe9;--dim:#8e9baa;--amber:#ffa13a;--amber-hi:#ffc15e;--ember:#ff6e1f;--green:#6fe3a1;--red:#ff6b5e;--blue:#6fb4ff;--purple:#c084fc;--mono:ui-monospace,'Cascadia Code',Consolas,monospace}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif}
header{display:flex;gap:14px;align-items:center;padding:14px 22px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#0d1014ee;backdrop-filter:blur(8px);z-index:5}
header h1{font-size:16px;margin:0;letter-spacing:.06em}header h1 b{color:var(--amber)}
nav{margin-left:auto;display:flex;gap:8px;flex-wrap:wrap}nav a,nav button{color:var(--ink);text-decoration:none;border:1px solid var(--line);background:var(--panel);padding:5px 11px;border-radius:7px;font:inherit;cursor:pointer}
nav a:hover,nav button:hover{border-color:var(--amber)}main{display:grid;grid-template-columns:repeat(12,1fr);gap:14px;padding:18px 22px;max-width:1500px;margin:auto}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;min-width:0}.span4{grid-column:span 4}.span6{grid-column:span 6}.span8{grid-column:span 8}.span12{grid-column:span 12}
@media(max-width:1000px){.span4,.span6,.span8{grid-column:span 12}}
.card h2{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--dim);margin:0 0 10px}
.hero{background:linear-gradient(135deg,#151b24 0%,#12161c 55%,#1a1510 100%);border:1px solid #33404e;display:flex;flex-wrap:wrap;gap:16px;align-items:center;justify-content:space-between;padding:18px 20px}
.hero-left{flex:1;min-width:260px}.hero-title{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--amber);font-weight:700;margin-bottom:6px}
.hero-name{font-size:22px;font-weight:700;line-height:1.25;margin-bottom:6px}
.hero-score{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin:8px 0}
.hero-score .bigscore{font-size:26px;font-weight:750;font-variant-numeric:tabular-nums}
.hero-score .sbar{width:160px;height:10px}
.hero-actions{display:flex;gap:10px;flex-wrap:wrap;align-items:center}
.big{font-size:26px;font-weight:650;font-variant-numeric:tabular-nums}.sub{color:var(--dim);font-size:12px}
.bar{height:9px;background:#1e2833;border-radius:9px;overflow:hidden;margin:8px 0 4px;display:flex}.bar i{display:block;height:100%}
.score-wrap{display:flex;align-items:center;gap:8px;white-space:nowrap}.sbar{width:84px;height:7px;background:#1e2833;border-radius:999px;overflow:hidden;display:inline-block;flex-shrink:0}.sbar i{display:block;height:100%;background:linear-gradient(90deg,#ff4826,#ffa13a,#ffe27a,#6fe3a1,#38bdf8,#a855f7);border-radius:999px}
code,.mono{font-family:var(--mono);font-size:12px}pre{font-family:var(--mono);font-size:12px;background:#0b0f13;border:1px solid var(--line);border-radius:8px;padding:10px;overflow:auto;max-height:280px;white-space:pre-wrap}
table{width:100%;border-collapse:collapse;font-size:12.5px}th{color:var(--dim);text-align:left;font-weight:600;font-size:11px;letter-spacing:.08em;text-transform:uppercase;padding:5px 6px;border-bottom:1px solid var(--line);position:sticky;top:0;background:var(--panel)}
td{padding:5px 6px;border-bottom:1px solid #1c2630;vertical-align:top}tr:hover td{background:#18212b}.tablewrap{max-height:520px;overflow:auto}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;font-weight:600;border:1px solid;white-space:nowrap}
.p-gpu{color:var(--green);border-color:#2e6b45;background:#12261a}.p-hybrid{color:var(--amber);border-color:#6e5220;background:#261d0e}.p-mmap{color:#ff9f6e;border-color:#6e3a20;background:#26160e}
.p-unsupported{color:var(--red);border-color:#6e2a26;background:#261110}.p-runner{color:var(--blue);border-color:#214f78;background:#0f1f2e}.p-companion,.p-cpu{color:var(--dim);border-color:var(--line)}
.r-best{color:var(--green);border-color:#2e6b45;background:#12261a}.r-great{color:var(--amber-hi);border-color:#6e5220;background:#261d0e}.r-good{color:var(--blue);border-color:#214f78;background:#0f1f2e}.r-slow{color:#ff9f6e;border-color:#6e3a20;background:#26160e}.r-wont{color:var(--red);border-color:#6e2a26;background:#261110}
.s-std{color:var(--dim);border-color:#344150;background:#141a22}.s-unc{color:var(--purple);border-color:#5b3286;background:#1e122b}
.ok{color:var(--green)}.warn{color:var(--amber)}.fail{color:var(--red)}button.act{background:#1b2530;color:var(--ink);border:1px solid var(--line);border-radius:7px;padding:6px 12px;cursor:pointer;font:inherit}
button.act:hover{border-color:var(--amber)}button.act.primary{border-color:#7a5a22;background:#2a2010;color:var(--amber);font-weight:600}
button.act.launch{border-color:#2e6b45;background:#132b1c;color:var(--green);font-weight:650;padding:9px 16px;font-size:14px}
button.act.launch:hover{border-color:var(--green);background:#193825}
.pillbtn{background:#141920;color:var(--dim);border:1px solid var(--line);border-radius:999px;padding:5px 12px;cursor:pointer;font:inherit;font-size:12.5px;transition:all .12s}
.pillbtn:hover{border-color:var(--amber);color:var(--ink)}.pillbtn.active{background:#2a2010;border-color:var(--amber);color:var(--amber);font-weight:600}
.pillbtn.unc.active{background:#1e122b;border-color:var(--purple);color:var(--purple)}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
input,select{background:#0b0f13;border:1px solid var(--line);color:var(--ink);border-radius:7px;padding:6px 9px;font:inherit}
.finding{display:flex;gap:8px;padding:4px 0;border-bottom:1px solid #1a232c;font-size:12.5px}.finding .tag{font-weight:700;min-width:56px}.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:6px}
.dot.on{background:var(--green);box-shadow:0 0 8px var(--green)}.dot.off{background:#4a5a6a}
</style></head><body>
<header><img src="/favicon.svg" alt="RAPTOR" width="34" height="34" style="image-rendering:pixelated;border-radius:8px"><h1><b style="color:var(--amber)">RAPTOR</b> <span class="sub" id="ver"></span></h1><span class="sub">Local inference, evolved. · Your Local AI Cockpit</span>
<div class="row" style="margin-left:12px"><span class="dot off" id="srvdot"></span><span class="sub" id="srvlabel">AI server: checking…</span></div>
<nav><button id="updateBadge" style="display:none;border-color:var(--green);color:var(--green);font-weight:600" onclick="applyUpdate()"></button><a href="/atlas" id="atlLink" style="display:none">Atlas ↗</a><a href="/console">Console</a><button onclick="loadAll()">Refresh</button></nav></header>
<main>
 <div class="card span12 hero" id="hero">
  <div class="hero-left">
   <div class="hero-title">Best Model For Your PC</div>
   <div id="heroBody" class="sub">Finding the best AI model for your PC…</div>
  </div>
  <div class="hero-actions">
   <button class="act launch" id="heroLaunchBtn" style="display:none" onclick="launchBestModel()">▶ Launch Best Model</button>
   <button class="act primary" id="scanBtn" onclick="scanFullPC()">Scan Full PC for Models</button>
  </div>
 </div>

 <div class="card span4"><h2>Graphics Card &amp; Disk Space</h2><div id="hw" class="sub">loading…</div></div>
 <div class="card span4"><h2>System Memory</h2><div id="mem">loading…</div><div class="row" style="margin-top:10px"><button class="act" onclick="ramClean(true)">Preview Free Up</button><button class="act primary" onclick="ramClean(false)">Free Up Memory</button></div><div class="sub" id="rammsg" style="margin-top:8px"></div></div>
 <div class="card span4"><h2>AI Model Server</h2><div id="srvbox" class="sub">loading…</div><div class="row" style="margin-top:8px"><button class="act" onclick="srvStop()">Stop Server</button></div><pre id="srvlog" style="margin-top:8px;display:none"></pre></div>

 <div class="card span12" id="hfCard"><h2>Zero-Typing Hugging Face Finder <span class="sub" id="hfdev"></span></h2>
  <div class="row" style="margin-bottom:8px">
   <span class="sub" style="min-width:66px">Category:</span>
   <button class="pillbtn active" data-hfcat="llm" onclick="pickHfCat(this)">Chat</button>
   <button class="pillbtn" data-hfcat="coding" onclick="pickHfCat(this)">Coding / Agentic</button>
   <button class="pillbtn" data-hfcat="reasoning" onclick="pickHfCat(this)">Thinking</button>
   <button class="pillbtn" data-hfcat="vision" onclick="pickHfCat(this)">Vision</button>
   <button class="pillbtn" data-hfcat="embedding" onclick="pickHfCat(this)">Embedding</button>
   <button class="pillbtn" data-hfcat="" onclick="pickHfCat(this)">All</button>
  </div>
  <div class="row" style="margin-bottom:10px">
   <span class="sub" style="min-width:66px">Style:</span>
   <button class="pillbtn active" data-hfcens="" onclick="pickHfStyle(this)">Both</button>
   <button class="pillbtn" data-hfcens="censored" onclick="pickHfStyle(this)">Standard</button>
   <button class="pillbtn unc" data-hfcens="uncensored" onclick="pickHfStyle(this)">Uncensored</button>
   <label class="sub" style="display:flex;align-items:center;gap:4px;margin-left:8px"><input type="checkbox" id="hfcompat" checked onchange="searchHF()"> Compatible only</label>
   <input id="hfq" placeholder="Optional keyword (e.g. qwen3, deepseek)…" style="flex:1;min-width:180px" onkeydown="if(event.key==='Enter')searchHF()">
   <button class="act primary" onclick="searchHF()">Search</button>
  </div>
  <div class="sub" id="hfmsg" style="margin-bottom:6px">Click any pill above to find models scored for your PC.</div>
  <div class="tablewrap" style="max-height:380px"><table><thead><tr><th>Score /100</th><th>Rating</th><th>Style</th><th>Model</th><th>Est. Size</th><th>What it does</th><th>Plain Verdict</th><th></th></tr></thead><tbody id="hfbody"></tbody></table></div>
 </div>

 <div class="card span12"><h2>My Local Models <span class="sub" id="mcount"></span></h2>
  <div class="row" style="margin-bottom:8px"><input id="mfilter" placeholder="filter local models…" style="flex:1;min-width:180px" oninput="renderModels()"><select id="turbosel" title="Turbo preset"><option value="auto" selected>Turbo: auto</option><option value="speed">Turbo: speed</option><option value="smart">Turbo: smart</option><option value="max-ctx">Turbo: max-ctx</option></select><select id="ctxsel" onchange="loadModels()"><option value="4096">ctx 4096</option><option value="8192" selected>ctx 8192</option><option value="16384">ctx 16384</option><option value="32768">ctx 32768</option></select><select id="kvsel" onchange="loadModels()"><option value="q8" selected>KV q8</option><option value="q8_q4">KV q8_q4</option><option value="f16">KV f16</option><option value="q4">KV q4</option></select><label class="sub" style="display:flex;align-items:center;gap:4px"><input type="checkbox" id="facheck" checked> Flash Attn</label><input id="draftinp" placeholder="Draft model (optional)" style="min-width:160px"></div>
  <div class="tablewrap"><table><thead><tr><th>Score /100</th><th>Rating</th><th>Model</th><th>Location</th><th>Size</th><th>Good For</th><th>Speed</th><th>Why</th><th></th></tr></thead><tbody id="mbody"></tbody></table></div></div>

 <div class="card span8"><h2>PC Health Check</h2><div class="row" style="margin-bottom:8px"><button class="act" onclick="runDoctor(false)">Run Full Check</button><button class="act" onclick="runDoctor(true)">Quick Check</button><span class="sub" id="docsum"></span></div><div id="doc"></div></div>
 <div class="card span4"><h2>Top Apps Using Memory</h2><div id="top" class="sub">loading…</div><h2 style="margin-top:14px">Memory Clean Log</h2><div id="ramlog" class="sub">no cleans logged yet</div></div>

 <div class="card span12" id="connectCard"><h2>Connect Any Agent / Harness <span class="sub">Use your local RAPTOR model in external coding agents</span></h2>
  <div class="row" style="margin-bottom:8px">
   <button class="pillbtn active" data-conn="hermes" onclick="loadConnect('hermes',this)">Hermes</button>
   <button class="pillbtn" data-conn="claude-code" onclick="loadConnect('claude-code',this)">Claude Code</button>
   <button class="pillbtn" data-conn="codex" onclick="loadConnect('codex',this)">Codex / Colix</button>
   <button class="pillbtn" data-conn="cline" onclick="loadConnect('cline',this)">Cline</button>
   <button class="pillbtn" data-conn="opencode" onclick="loadConnect('opencode',this)">OpenCode</button>
   <button class="pillbtn" data-conn="openai" onclick="loadConnect('openai',this)">OpenAI</button>
   <button class="act" style="margin-left:auto" onclick="discoverImports()">Import from Ollama / LM Studio / HF</button>
  </div>
  <div class="row" style="margin-bottom:6px"><span class="sub" id="connPath">Select a harness above</span><button class="act" onclick="copyConnect()">Copy</button><button class="act primary" onclick="applyConnect()">Apply</button><span class="sub" id="connMsg"></span></div>
  <pre id="connPreview" style="margin:0;max-height:200px">Loading connection snippet…</pre>
  <div id="importBox" style="margin-top:10px;display:none"></div>
 </div>
</main>
<script>
const $=id=>document.getElementById(id);const fmtMiB=m=>m==null?'—':(m>=1024?(m/1024).toFixed(1)+' GB':m+' MiB');
let LAST={models:[],best:null,hfCat:'llm',hfCens:''};
async function api(path,opt){const r=await fetch(path,opt);const txt=await r.text();let d;try{d=JSON.parse(txt)}catch(e){d={raw:txt}}if(!r.ok)throw new Error(d.error||('HTTP '+r.status));return d}
function setText(id,t){$(id).textContent=t}
const esc=s=>String(s==null?'':s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const RATING_CLASS={'BEST PICK':'r-best','GREAT':'r-great','GOOD':'r-good','SLOW':'r-slow',"WON'T FIT":'r-wont'};
function ratingPill(r){const t=r||'—';return `<span class="pill ${RATING_CLASS[t]||'p-cpu'}">${esc(t)}</span>`}
function styleBadge(m){return m==='uncensored'?'<span class="pill s-unc">Uncensored</span>':'<span class="pill s-std">Standard</span>'}
function scoreBar(raw,big){const s=Math.max(0,Math.min(100,Math.round(Number(raw)||0)));return big?`<div class="hero-score"><span class="bigscore">${s}<span class="sub" style="font-size:15px">/100 (${s}%)</span></span><span class="sbar"><i style="width:${s}%"></i></span></div>`:`<div class="score-wrap"><span><b>${s}</b><span class="sub">/100 (${s}%)</span></span><span class="sbar"><i style="width:${s}%"></i></span></div>`}
async function loadStatus(){try{const s=await api('/api/status');$('ver').textContent='v'+s.version;const atl=$('atlLink');if(atl){atl.style.display=(s.atlas_available||s.atlas_path)?'':'none'}const h=s.hardware;
 $('hw').innerHTML=`<div class="big" style="font-size:16px">${esc(h.gpu||'No dedicated Graphics Card')}${h.vram_mb?' · '+(h.vram_mb/1024).toFixed(1)+' GB VRAM':''}</div>
 <div>${esc(h.cpu||'?')} · ${h.threads} threads ${h.avx2===false?'· no AVX2':''}</div>
 <div class="sub">Disk Space: ${h.disk_free_gb!=null?h.disk_free_gb+' GB free':'?'} (${esc(h.disk_kind||'?')}) · ${esc(h.os)}${h.gpu_free_mb?' · GPU free '+(h.gpu_free_mb/1024).toFixed(1)+' GB':''}</div>`;
 const m=s.memory;const tot=m.total||1;const used=Math.max(0,m.in_use||0);const stby=m.standby||0;const free=m.free||0;
 $('mem').innerHTML=`<div class="big">${fmtMiB(m.avail)} <span class="sub">available of ${fmtMiB(m.total)}</span></div>
 <div class="bar" title="in use / standby / free"><i style="width:${Math.min(100,used/tot*100)}%;background:#e0604f"></i><i style="width:${Math.min(100,stby/tot*100)}%;background:#4f86c6"></i><i style="width:${Math.min(100,free/tot*100)}%;background:#39a26b"></i></div>
 <div class="sub">In use ${fmtMiB(used)} · ${m.platform==='windows'?'Standby':'Cache'} ${fmtMiB(stby)} · Free ${fmtMiB(free)}</div>`;
 $('top').innerHTML=(s.top_processes||[]).map(p=>`<div class="finding"><span style="flex:1">${esc(p.name)}${p.count>1?' ×'+p.count:''}</span><span class="mono">${fmtMiB(p.ws_mib)}</span></div>`).join('');
 const sv=s.server||{};const dot=$('srvdot');dot.className='dot '+(sv.running&&sv.healthy?'on':'off');
 setText('srvlabel',sv.running?(sv.healthy?('serving '+sv.model+' :'+sv.port):'starting / unhealthy pid '+sv.pid):'AI server: stopped');
 $('srvbox').innerHTML=sv.running?`<div class="big" style="font-size:15px">${esc(sv.model||'?')}</div><div>${esc(sv.placement)} · ctx ${sv.ctx} · KV ${esc(sv.kv)}</div><div class="sub">${esc(sv.url)} · pid ${sv.pid} · up ${Math.round(sv.uptime_s)}s</div><div class="row" style="margin-top:6px"><a class="act" href="${esc(sv.url)}/" target="_blank" style="text-decoration:none">Open Chat UI ↗</a></div>`:`<div>No AI model running right now.</div><div class="sub">Click Launch Best Model above or Launch on any model below.</div>`;
 }catch(e){setText('srvlabel','dashboard API error: '+e.message)}}
function renderHero(){const rows=[...LAST.models].sort((a,b)=>(b.score||0)-(a.score||0));const compat=rows.filter(m=>['gpu','hybrid','mmap','cpu'].includes(m.placement));const best=compat[0]||rows[0]||null;LAST.best=best;const btn=$('heroLaunchBtn');
 if(!best){btn.style.display='none';$('heroBody').innerHTML=`<div class="hero-name">No local AI models found on this PC yet</div><div class="sub">Click <b>Scan Full PC for Models</b> to search your drives, or pick a category below in the <b>Zero-Typing Hugging Face Finder</b> to download one.</div>`;return}
 btn.style.display=['gpu','hybrid','mmap','cpu'].includes(best.placement)?'':'none';
 $('heroBody').innerHTML=`<div class="hero-name">${esc(best.name)} <span class="sub" style="font-size:14px">(${best.size_gib.toFixed(1)} GB)</span> ${ratingPill(best.rating)}</div>${scoreBar(best.score,true)}<div class="sub">${esc(best.speed_plain||best.speed_label||'—')} · ${esc(best.purpose_plain||best.category||'General Chat')} · ${esc(best.plain_reason||best.verdict||'')}</div>`}
function launchBestModel(){if(LAST.best&&LAST.best.path)srvStart(LAST.best.path)}
async function scanFullPC(){const btn=$('scanBtn');const prev=btn.textContent;btn.disabled=true;btn.textContent='Scanning drives…';try{const r=await api('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});btn.textContent=`Found ${r.count} model(s)`;await loadModels();setTimeout(()=>{btn.textContent=prev;btn.disabled=false},2500)}catch(e){alert('Scan failed: '+e.message);btn.textContent=prev;btn.disabled=false}}
async function loadModels(){try{const ctx=$('ctxsel').value,kv=$('kvsel').value;const d=await api('/api/models?ctx='+ctx+'&kv='+kv);LAST.models=d.models;$('mcount').textContent=d.count+' models';renderHero();renderModels()}catch(e){$('mbody').innerHTML='<tr><td colspan="9" class="fail">'+esc(e.message)+'</td></tr>'}}
function renderModels(){const q=($('mfilter').value||'').toLowerCase();const rows=[...LAST.models].filter(m=>!q||(m.name+' '+m.category+' '+(m.purpose_plain||'')+' '+(m.rating||'')+' '+m.folder+' '+(m.path||'')+' '+m.placement).toLowerCase().includes(q)).sort((a,b)=>(b.score||0)-(a.score||0));$('mbody').innerHTML=rows.map(m=>`<tr><td class="mono">${scoreBar(m.score)}</td><td>${ratingPill(m.rating)}</td><td><b>${esc(m.name)}</b><div class="sub">${esc(m.folder||'')}</div></td><td class="mono sub" style="max-width:260px;word-break:break-all">${esc(m.path||'')}</td><td class="mono">${m.size_gib.toFixed(2)} GB</td><td>${esc(m.purpose_plain||m.category||'General Chat')}</td><td>${esc(m.speed_plain||m.speed_label||'—')}</td><td class="sub" style="max-width:300px">${esc(m.plain_reason||m.verdict||'')}</td><td>${['gpu','hybrid','mmap','cpu'].includes(m.placement)?`<button class="act" onclick="srvStart('${esc((m.path||'').replace(/\\/g,'\\\\').replace(/'/g,"\\'"))}')">Launch</button>`:''}</td></tr>`).join('')||'<tr><td colspan="9" class="sub">No local models found. Use Scan Full PC or Hugging Face Finder above.</td></tr>'}
async function srvStart(path){const ctx=parseInt($('ctxsel').value),kv=$('kvsel').value,turbo_profile=$('turbosel').value,flash_attn=$('facheck').checked,draft_model=($('draftinp').value||'').trim()||null;$('srvbox').innerHTML='<span class="warn">starting '+esc(path.split(/[\\/]/).pop())+'… loading may take a minute</span>';try{const r=await api('/api/server/start',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:path,ctx:ctx,kv:kv,turbo_profile:turbo_profile,flash_attn:flash_attn,draft_model:draft_model})});if(!r.ok)throw new Error(r.why||r.error||'failed');setTimeout(loadStatus,1500)}catch(e){$('srvbox').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
async function srvStop(){try{await api('/api/server/stop',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});setTimeout(loadStatus,400)}catch(e){alert(e.message)}}
async function ramClean(dry){try{$('rammsg').textContent=dry?'previewing…':'freeing up memory…';const r=await api('/api/ram/clean',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({dry_run:dry})});const rep=r.report;const plan=rep.plan;
 if(dry){$('rammsg').textContent='Would trim '+(plan?plan.trim.length:0)+' apps (~'+(plan?plan.planned_mib:0)+' MiB). Nothing was changed.'}
 else{$('rammsg').textContent='Trimmed '+rep.trimmed.length+' apps · freed '+(rep.gain_mib>=0?'+':'')+rep.gain_mib+' MiB'+(rep.small?' · Windows manages memory automatically; gain is small':'');loadStatus();loadRamLog()}}catch(e){$('rammsg').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
async function loadRamLog(){try{const r=await api('/api/ram');const l=r.last_clean;if(l&&l.length){const x=l[0];$('ramlog').innerHTML=`last: ${esc(x.time)} · ${esc(x.mode)}${x.dry_run?' (dry)':''} · freed ${x.gain_mib>=0?'+':''}${x.gain_mib} MiB (${x.avail_before_mib}→${x.avail_after_mib} MiB) · trimmed ${(x.trimmed||[]).length}`}else{$('ramlog').textContent='no cleans logged yet'}}catch(e){}}
async function runDoctor(quick){$('doc').innerHTML='<span class="sub">running PC health check…</span>';try{const d=await api('/api/doctor?quick='+(quick?1:0));const c=d.counts;$('docsum').innerHTML=`<span class="fail">${c.fail} failed</span> · <span class="warn">${c.warn} warnings</span> · <span class="ok">${c.ok} ok</span> · ${c.info} info · ${Math.round(d.elapsed_ms)} ms`;
 $('doc').innerHTML=d.findings.map(f=>`<div class="finding"><span class="tag ${f.status==='ok'?'ok':f.status==='warn'?'warn':f.status==='fail'?'fail':''}">${esc(f.status.toUpperCase())}</span><span><b>${esc(f.title)}</b>: ${esc(f.detail)}${f.fix?'<div class="sub">→ '+esc(f.fix)+'</div>':''}</span></div>`).join('')}catch(e){$('doc').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
function pickHfCat(el){document.querySelectorAll('[data-hfcat]').forEach(b=>b.classList.remove('active'));el.classList.add('active');LAST.hfCat=el.getAttribute('data-hfcat')||'';searchHF()}
function pickHfStyle(el){document.querySelectorAll('[data-hfcens]').forEach(b=>b.classList.remove('active'));el.classList.add('active');LAST.hfCens=el.getAttribute('data-hfcens')||'';searchHF()}
async function searchHF(){const q=$('hfq').value.trim();const cat=LAST.hfCat;const cens=LAST.hfCens;const compat=$('hfcompat').checked?1:0;$('hfmsg').textContent='Searching Hugging Face…';$('hfbody').innerHTML='';try{const u='/api/hf/search?q='+encodeURIComponent(q)+'&category='+encodeURIComponent(cat)+'&censored='+encodeURIComponent(cens)+'&compatible='+compat+'&sort=score&ctx='+$('ctxsel').value+'&kv='+$('kvsel').value;const d=await api(u);const dv=d.device||{};$('hfdev').textContent=dv.gpu?`(${dv.gpu} · ${dv.vram_gb} GB VRAM · ${dv.ram_gb} GB RAM)`:'';$('hfmsg').textContent=d.count+' model(s) found';const rows=[...(d.results||[])].sort((a,b)=>(b.score||0)-(a.score||0));$('hfbody').innerHTML=rows.map(r=>`<tr><td class="mono">${scoreBar(r.score)}</td><td>${ratingPill(r.rating)}</td><td>${styleBadge(r.censored_mode)}</td><td><b>${esc(r.id)}</b><div class="sub">${esc(r.speed_plain||r.est_speed||'')} · ${(r.downloads||0).toLocaleString()} downloads</div></td><td class="mono">~${(r.est_size_gb||0).toFixed(1)} GB</td><td>${esc(r.purpose_plain||r.category||'General Chat')}</td><td class="sub" style="max-width:300px">${esc(r.plain_reason||r.verdict||'')}</td><td><button class="act" onclick="pullHF('${r.id.replace(/'/g,"\\'")}')">Download</button></td></tr>`).join('')||'<tr><td colspan="8" class="sub">No matching models. Try turning off Compatible only or picking Both styles.</td></tr>'}catch(e){$('hfmsg').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
async function pullHF(repo){$('hfmsg').innerHTML='<span class="warn">Downloading '+esc(repo)+'… check terminal/logs for progress.</span>';try{const r=await api('/api/pull',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target:repo})});if(!r.ok)throw new Error(r.error||'pull failed');$('hfmsg').innerHTML='<span class="ok">Downloaded '+esc(repo)+' → '+esc(r.dest)+'</span>';loadModels()}catch(e){$('hfmsg').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
let CONN_TARGET='hermes';
async function loadUpdate(){try{const u=await api('/api/update/check');const b=$('updateBadge');if(b&&u&&u.update_available){b.textContent='Update v'+u.latest_version;b.style.display=''}else if(b){b.style.display='none'}}catch(e){}}
async function applyUpdate(){const b=$('updateBadge');if(b){b.disabled=true;b.textContent='Updating…'}try{const r=await api('/api/update/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});if(!r.ok)throw new Error(r.error||'update failed');if(b){b.textContent='Updated! Restart RAPTOR';b.disabled=false}}catch(e){alert('Update failed: '+e.message);if(b){b.disabled=false;loadUpdate()}}}
async function loadConnect(target,el){CONN_TARGET=target;if(el){document.querySelectorAll('[data-conn]').forEach(b=>b.classList.remove('active'));el.classList.add('active')}$('connMsg').textContent='';try{const d=await api('/api/connect?target='+encodeURIComponent(target));$('connPath').textContent=(d.config_path||target)+' ('+(d.format||'config')+')';$('connPreview').textContent=d.content||JSON.stringify(d.env||d,null,2)}catch(e){$('connPreview').textContent='Connect error: '+e.message}}
function copyConnect(){const txt=$('connPreview').textContent||'';if(navigator.clipboard)navigator.clipboard.writeText(txt).then(()=>{$('connMsg').textContent='Copied!'})}
async function applyConnect(){$('connMsg').textContent='Applying…';try{const r=await api('/api/connect/apply',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target:CONN_TARGET})});if(!r.ok)throw new Error(r.error||'apply failed');$('connMsg').innerHTML='<span class="ok">Applied → '+esc(r.config_path||'')+'</span>'}catch(e){$('connMsg').innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
async function discoverImports(){const box=$('importBox');box.style.display='';box.innerHTML='<span class="sub">Scanning Ollama, LM Studio, and Hugging Face caches…</span>';try{const d=await api('/api/import/discover');const ms=d.models||[];if(!ms.length){box.innerHTML='<span class="sub">No external GGUF models found in Ollama / LM Studio / HF caches.</span>';return}box.innerHTML=ms.slice(0,12).map(m=>`<div class="finding"><span style="flex:1"><b>${esc(m.name||m.model||'?')}</b> <span class="sub">(${esc(m.source||'?')})</span><div class="sub mono">${esc(m.path||'')}</div></span><button class="act" onclick="importModel('${esc((m.path||m.name||'').replace(/\\/g,'\\\\').replace(/'/g,"\\'"))}','${esc(m.source||'auto')}')">Import</button></div>`).join('')}catch(e){box.innerHTML='<span class="fail">'+esc(e.message)+'</span>'}}
async function importModel(srcPath,source){try{const r=await api('/api/import',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({source_or_path:srcPath,source:source,mode:'link'})});if(!r.ok)throw new Error(r.error||'import failed');$('importBox').innerHTML='<span class="ok">Imported → '+esc(r.dest||r.path||srcPath)+'</span>';loadModels()}catch(e){alert('Import failed: '+e.message)}}
function loadAll(){loadStatus();loadModels();loadRamLog();loadUpdate();loadConnect(CONN_TARGET)}
loadAll();setInterval(loadStatus,4000);
</script></body></html>"""
