"""Command line interface for RAPTOR (`raptor` / `python -m raptor`)."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path
from typing import Any

from . import __version__, tui
from .config import Config, load_config, config_path, ensure_config, DEFAULTS
from .util import paint, table, human_bytes, MIB, GIB, home_dir, read_json, write_json

PLACEMENT_STYLE = {"gpu": "green", "hybrid": "amber", "mmap": "orange", "cpu": "steel",
                   "runner": "blue", "companion": "grey", "unsupported": "red"}
RATING_STYLE = {"BEST PICK": "green", "GREAT": "blue", "GOOD": "amber", "SLOW": "orange", "WON'T FIT": "red"}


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


def _rating_pill(rating: str) -> str:
    return paint(f" {rating or '?'} ", RATING_STYLE.get(rating, "white"))


def _score_text(score: int | float, rating: str) -> str:
    return paint(f"{int(score)}/100", RATING_STYLE.get(rating, "white"), "bold")


def _ranked_local_models(
    cfg: Config,
    p,
    *,
    categories: tuple[str, ...] | None = None,
    gguf_only: bool = False,
    compatible_only: bool = False,
    ctx: int | None = None,
    kv: str | None = None,
) -> list[tuple[Any, dict[str, Any]]]:
    """Return local models paired with their plans, sorted highest score first."""
    rows: list[tuple[Any, dict[str, Any]]] = []
    for m in _models():
        if (getattr(m, "size_gib", 0) or 0) <= 0.05:
            continue
        if categories and m.category not in categories:
            continue
        if gguf_only and m.kind != "gguf":
            continue
        plan = _plan(m, p, cfg, ctx, kv)
        if compatible_only and plan.get("placement") == "unsupported":
            continue
        rows.append((m, plan))
    rows.sort(key=lambda pair: (-int(pair[1].get("score", 0)), pair[0].size_gib, pair[0].name.lower()))
    return rows


def _plan(m, p, cfg: Config | None = None, ctx: int | None = None, kv: str | None = None,
          parallel: int | None = None, models: list[Any] | None = None):
    """Plan a model using measured benchmarks/disk probe when available."""
    from .planner import plan_model
    cfg = cfg or Config()
    if parallel is None:
        parallel = int(cfg.get("parallel") or 1)
    return plan_model(m, p, ctx or cfg.get("ctx"), kv or cfg.get("kv"), parallel=parallel,
                      models=(models if models is not None else _models()))


def _speed_note(plan: dict[str, Any]) -> str:
    if plan.get("speed_source") == "measured":
        m = plan.get("measured") or {}
        return f"(measured with llama-bench at ctx {m.get('ctx', '?')}, KV {m.get('kv', '?')})"
    return "(analytical estimate)"


# ---------------------------------------------------------------- commands

def _owns_console() -> bool:
    """True when this process is the sole owner of its Windows console (double-clicked exe)."""
    if os.name != "nt":
        return False
    try:
        if not sys.stdin or not sys.stdin.isatty():
            return False
        import ctypes
        buf = (ctypes.c_uint32 * 4)()
        count = ctypes.windll.kernel32.GetConsoleProcessList(buf, 4)
        return count == 1
    except Exception:  # noqa: BLE001
        return False


def _shell_guided_chat(cfg: Config) -> int:
    """Guided model picker for [1] Chat with AI."""
    p = _profile(cfg)
    ranked = _ranked_local_models(
        cfg, p, categories=("llm", "security", "vision"), gguf_only=True, compatible_only=True
    )
    if not ranked:
        _out(paint("No compatible chat models found on this PC. Try [2] Find & Download New Models.", "yellow"))
        return 1
    top = ranked[:15]
    tbl = []
    for idx, (m, plan) in enumerate(top, 1):
        sc = int(plan.get("score", 0))
        rt = str(plan.get("rating", ""))
        tbl.append([
            str(idx),
            _score_text(sc, rt),
            _rating_pill(rt),
            plan.get("speed_plain", "—"),
            f"{m.size_gib:.1f} GB",
            plan.get("purpose_plain", m.category),
            m.name[:44],
        ])
    _out()
    _out(tui.gradient_text("Compatible Chat Models (Best Score First)"))
    _out(table(tbl, ["#", "Score /100", "Rating", "Speed", "Size", "Good For", "Model"]))
    _out()
    try:
        choice = input("Pick a model number (or press Enter for #1, 0 to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        _out()
        return 0
    if choice == "0":
        return 0
    if not choice:
        pick_idx = 0
    elif choice.isdigit() and 1 <= int(choice) <= len(top):
        pick_idx = int(choice) - 1
    else:
        _out(paint("Invalid selection.", "red"))
        return 1
    chosen = top[pick_idx][0]
    _out(paint(f"Starting chat with {chosen.name}...", "green"))
    return main(["chat", chosen.id])


def _shell_guided_search_and_pull(cfg: Config) -> int:
    """3-step clickable & numbered Hugging Face search + download wizard."""
    from . import pull

    cat_choice = tui.pick_menu(
        "Step 1: What kind of AI model do you want?",
        [
            ("1", "General Chat & Assistant", "everyday Q&A, writing, summarizing"),
            ("2", "Coding & Agentic Coding", "code generation, debugging, tool use"),
            ("3", "Deep Thinking & Reasoning", "math, logic, step-by-step reasoning"),
            ("4", "Vision & Multimodal", "understand images & screenshots"),
            ("5", "Embeddings & Search / RAG", "semantic search & document lookup"),
            ("6", "Voice, Speech & Audio", "speech-to-text & text-to-speech"),
            ("7", "Cybersecurity & Pentesting", "security analysis & CTF"),
            ("8", "Image Generation", "text-to-image diffusion models"),
            ("9", "Video Generation", "text-to-video & image-to-video"),
            ("10", "All Categories / Keyword", "search by custom name or browse all"),
            ("0", "Back", "return to main cockpit"),
        ],
        prompt="Click a button, use arrows + Enter, or type [1-10, 0=back]: ",
    )
    if not cat_choice or cat_choice == "0":
        return 0
    cat_map = {
        "1": "llm",
        "2": "coding",
        "3": "reasoning",
        "4": "vision",
        "5": "embedding",
        "6": "speech",
        "7": "security",
        "8": "image",
        "9": "video",
        "10": None,
    }
    cat: str | None = cat_map.get(cat_choice)
    query = ""
    if cat_choice == "10":
        try:
            query = input("Enter a model name/keyword (or press Enter to browse top models): ").strip()
        except (EOFError, KeyboardInterrupt):
            _out()
            return 0

    style_pick = tui.pick_menu(
        "Step 2: Pick model style (Censored vs Uncensored)",
        [
            ("1", "Standard (Censored)", "safety-aligned official releases"),
            ("2", "Uncensored (Abliterated)", "no refusals / heretic / abliterated"),
            ("3", "Both (Show All)", "show standard and uncensored together"),
            ("0", "Back", "cancel search"),
        ],
        prompt="Click a button, use arrows + Enter, or type [1-3, 0=back]: ",
        default_key="3",
    )
    if not style_pick or style_pick == "0":
        return 0
    censored = {"1": "censored", "2": "uncensored", "3": None}.get(style_pick)

    fit_pick = tui.pick_menu(
        "Step 3: Device Compatibility & Memory Mode",
        [
            ("1", "GPU Only (Fastest)", "fits 100% inside your graphics card"),
            ("2", "Compatible (GPU + Spill on RAM)", "runs smoothly on GPU or GPU + RAM"),
            ("3", "Spill on RAM Only (Hybrid)", "uses both graphics card and system RAM"),
            ("4", "Show All Models", "include slow or too-big models"),
            ("5", "Not Compatible Only", "models too large for this PC"),
            ("0", "Back", "cancel search"),
        ],
        prompt="Click a button, use arrows + Enter, or type [1-5, 0=back]: ",
        default_key="2",
    )
    if not fit_pick or fit_pick == "0":
        return 0
    fit_mode = {
        "1": "gpu",
        "2": "compatible",
        "3": "hybrid",
        "4": "all",
        "5": "incompatible",
    }.get(fit_pick, "compatible")

    ctx = int(cfg.get("ctx") or 8192)
    kv = str(cfg.get("kv") or "q8")
    try:
        with tui.Spinner(f"Searching Hugging Face ({cat or query or 'all'})..."):
            res = pull.search_hf(
                query,
                category=cat,
                censored=censored,
                fit_mode=fit_mode,
                compatible_only=(fit_mode == "compatible"),
                sort="score",
                limit=15,
                gguf_only=True,
                ctx=ctx,
                kv=kv,
            )
    except pull.PullError as e:
        _out(paint(f"Search failed: {e}", "red"))
        return 1
    results = res.get("results") or []
    if not results:
        _out(paint("No matching models found for those filters. Try 'Show All Models' or 'Both'.", "dim"))
        return 0
    mem_labels = {
        "gpu": paint("GPU 100%", "green"),
        "hybrid": paint("Spill on RAM", "amber"),
        "cpu": paint("CPU / RAM", "steel"),
        "mmap": paint("Disk / Slow", "orange"),
        "unsupported": paint("Won't Fit", "red"),
        "companion": paint("Helper", "dim"),
    }
    tbl = []
    for idx, r in enumerate(results, 1):
        sc = int(r.get("score", 0))
        rt = str(r.get("rating", ""))
        sz = f"~{r['est_size_gb']:.1f} GB" if r.get("est_size_gb") else "?"
        mode = r.get("censored_mode", "censored")
        style_txt = paint("Uncensored", "magenta") if mode == "uncensored" else paint("Standard", "dim")
        pl = str(r.get("placement") or "")
        mem_txt = mem_labels.get(pl, pl) if r.get("compatible") else paint("Not Compatible", "red")
        tbl.append([
            str(idx),
            tui.score_badge(sc, width=12),
            _rating_pill(rt),
            style_txt,
            mem_txt,
            sz,
            r.get("speed_plain", r.get("est_speed", "—")),
            r["id"],
        ])
    _out()
    _out(tui.gradient_text("Recommended Downloads (Higher Score = Better for Your PC)"))
    _out(table(tbl, ["#", "Score /100", "Rating", "Style", "Memory Mode", "Size", "Speed", "Model"]))
    _out()
    try:
        pick = input("Type a number to download (or Enter to go back): ").strip()
    except (EOFError, KeyboardInterrupt):
        _out()
        return 0
    if not pick or pick == "0":
        return 0
    if not pick.isdigit() or not (1 <= int(pick) <= len(results)):
        _out(paint("Invalid number.", "red"))
        return 1
    repo_id = results[int(pick) - 1]["id"]
    rc = main(["pull", repo_id])
    if rc != 0:
        return rc
    downloaded_model_id = repo_id
    slug = repo_id.split("/")[-1].lower()
    for m in _models(use_cache=False):
        if slug in m.id.lower() or slug in m.folder.lower() or slug in m.path.lower():
            downloaded_model_id = m.id
            break
    try:
        ans = input("Start chatting with this model now? [Y/n]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        _out()
        return 0
    if ans in ("", "y", "yes"):
        return main(["chat", downloaded_model_id])
    return 0


def cmd_shell(args, cfg: Config) -> int:
    """Interactive RAPTOR cockpit shell (`raptor> `)."""
    models = _models()
    if not models:
        if not (cfg.get("model_roots") or []):
            _out(paint("No local AI models configured yet. Scanning your PC drives for existing GGUF models...", "yellow"))
            from .gguf import list_drives
            found, folders = _scan_drives_with_progress(list_drives(), show_progress=True)
            if folders:
                _save_discovered_roots(cfg, folders)
            models = _models(use_cache=False) if found else []
            if models:
                _out(paint(f"✔ Found {len(models)} local model(s) across {len(folders)} folder(s).", "green"))
        if not models:
            _out(paint("No local models found on this PC yet.", "yellow"))
            _out(paint("Use [2] Find & Download New Models to download a compatible model in one click.", "dim"))
            if tui.is_tty() and sys.stdin and sys.stdin.isatty():
                try:
                    go = input("Open [2] Find & Download New Models now? [Y/n]: ").strip().lower()
                except (EOFError, KeyboardInterrupt):
                    _out()
                    go = "n"
                if go in ("", "y", "yes", "2"):
                    _shell_guided_search_and_pull(cfg)
    from . import updater
    upd = updater.get_cached_update(refresh_if_stale=True)
    upd_avail = bool(upd and upd.get("update_available"))
    if upd_avail:
        _out(paint(f"Update available: v{upd.get('latest_version')} (current v{__version__}) · enter [9] to update", "green", "bold"))
    _out(paint("RAPTOR cockpit · enter a number (1-9, 0=exit) or type a command (models, search, turbo, chat, scan, home, help)", "dim"))
    while True:
        if tui.is_tty() and tui.supports_color():
            prompt = tui.gradient_text("raptor") + paint("> ", "dim")
        else:
            prompt = "raptor> "
        try:
            line = input(prompt)
        except EOFError:
            _out()
            return 0
        except KeyboardInterrupt:
            _out()
            continue
        line = line.strip()
        if not line:
            continue
        if line == "0":
            return 0
        if line in ("1", "2", "3", "4", "5", "6", "7", "8", "9"):
            try:
                if line == "1":
                    _shell_guided_chat(cfg)
                elif line == "2":
                    _shell_guided_search_and_pull(cfg)
                elif line == "3":
                    main(["models"])
                elif line == "4":
                    main(["dashboard"])
                elif line == "5":
                    main(["doctor"])
                elif line == "6":
                    main(["ram", "status"])
                elif line == "7":
                    main(["scan"])
                elif line == "8":
                    main(["turbo", "--apply"])
                elif line == "9":
                    main(["update"])
            except SystemExit:
                pass
            except KeyboardInterrupt:
                _out()
            except Exception as e:  # noqa: BLE001
                _out(paint(f"error: {e}", "red"))
            continue
        try:
            tokens = shlex.split(line)
        except ValueError as e:
            _out(paint(f"parse error: {e}", "red"))
            continue
        if not tokens:
            continue
        if tokens[0].lower() == "raptor" and len(tokens) > 1:
            tokens = tokens[1:]
        cmd = tokens[0].lower()
        if cmd in ("exit", "quit", "q"):
            return 0
        if cmd in ("clear", "cls"):
            if tui.is_tty() and tui.supports_color():
                sys.stdout.write("\x1b[2J\x1b[H")
                sys.stdout.flush()
            else:
                os.system("cls" if os.name == "nt" else "clear")
            continue
        if cmd in ("shell", "interactive", "cockpit"):
            _out(paint("already inside raptor shell", "dim"))
            continue
        if cmd in ("help", "?"):
            tokens = ["--help"]
        try:
            main(tokens)
        except SystemExit:
            pass
        except KeyboardInterrupt:
            _out()
        except Exception as e:  # noqa: BLE001
            _out(paint(f"error: {e}", "red"))


def _is_pruned_model_root(path_str: str) -> bool:
    """Return True if a configured model_root lives under an app-internal/non-model path."""
    norm = str(path_str).replace("\\", "/").lower()
    parts = [p for p in Path(norm).parts if p and p != "/"]
    if ".local" in parts:
        idx = parts.index(".local")
        if idx + 1 < len(parts) and parts[idx + 1] == "share":
            return True
    return any(p in (".hermes", "wakewords", "cutout-models", "checkpoints") for p in parts)


def _discover_setup_paths(models_dir_arg: str | None, engine_dir_arg: str | None, cfg: Config) -> tuple[list[str], str]:
    """Discover model_roots and engine_dir from args, cwd/parents, or existing config."""
    from . import engines as eng

    roots: list[Path] = []
    siblings = (
        "agentic-coding", "coding", "cybersecurity", "general-and-summarization",
        "image", "video", "sound", "qwen4-bundle",
    )

    def _add_root(p: Path) -> None:
        rp = p.resolve()
        if rp not in roots:
            roots.append(rp)

    if models_dir_arg:
        md = Path(models_dir_arg).expanduser().resolve()
        _add_root(md)
        for name in siblings:
            cand = md.parent / name
            if cand.is_dir():
                _add_root(cand)
    else:
        search_bases: list[Path] = []
        here = Path.cwd().resolve()
        search_bases.extend([here, *here.parents])
        pkg_root = Path(__file__).resolve().parent.parent
        search_bases.extend([pkg_root, *pkg_root.parents])
        for base in search_bases:
            cand = base / "local-models"
            if cand.is_dir():
                _add_root(cand)
                for name in siblings:
                    sib = base / name
                    if sib.is_dir():
                        _add_root(sib)
                break

    for existing in (cfg.get("model_roots") or []):
        if _is_pruned_model_root(str(existing)):
            continue
        p = Path(str(existing)).expanduser()
        if p.is_dir():
            _add_root(p)

    engine_dir = ""
    if engine_dir_arg:
        engine_dir = str(Path(engine_dir_arg).expanduser().resolve())
    else:
        primary = eng.primary_engine(cfg.get("engine_dir") or None)
        if primary:
            engine_dir = str(primary.dir.resolve())
        elif cfg.get("engine_dir"):
            engine_dir = str(cfg.get("engine_dir"))

    return [str(r) for r in roots], engine_dir


def _ensure_windows_user_path(target_dir: Path) -> bool:
    """Ensure target_dir is on HKCU\\Environment Path on Windows. Returns True if modified."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        import winreg
        norm_target = str(target_dir.resolve()).rstrip("\\/")
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_WRITE) as key:
            try:
                cur_val, reg_type = winreg.QueryValueEx(key, "Path")
            except FileNotFoundError:
                cur_val, reg_type = "", winreg.REG_EXPAND_SZ
            entries = [e.strip() for e in str(cur_val).split(";") if e.strip()]
            if any(e.rstrip("\\/").lower() == norm_target.lower() for e in entries):
                return False
            entries.append(norm_target)
            new_val = ";".join(entries)
            winreg.SetValueEx(key, "Path", 0, reg_type if reg_type in (winreg.REG_SZ, winreg.REG_EXPAND_SZ) else winreg.REG_EXPAND_SZ, new_val)
        try:
            ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 2, 1000, None)
        except Exception:  # noqa: BLE001
            pass
        return True
    except Exception:  # noqa: BLE001
        return False


def cmd_setup(args, cfg: Config) -> int:
    """Discover local models & engines and persist them into ~/.raptor/config.json."""
    discovered_roots, discovered_engine = _discover_setup_paths(
        getattr(args, "models_dir", None),
        getattr(args, "engine_dir", None),
        cfg,
    )
    yes = bool(getattr(args, "yes", False))
    as_json = bool(getattr(args, "json", False))
    interactive = not yes and not as_json and bool(sys.stdin and sys.stdin.isatty())

    save_confirmed = True
    if interactive:
        _out(tui.gradient_text("RAPTOR Setup"))
        _out(f"  config     : {config_path()}")
        _out(f"  model_roots: {discovered_roots or '(none found)'}")
        _out(f"  engine_dir : {discovered_engine or '(none found)'}")
        try:
            ans = input("Save discovered paths to config.json? [Y/n] ").strip().lower()
            save_confirmed = ans in ("", "y", "yes")
        except (EOFError, KeyboardInterrupt):
            _out()
            return 130

    if save_confirmed:
        if discovered_roots:
            cfg.data["model_roots"] = [r for r in discovered_roots if not _is_pruned_model_root(r)]
        elif cfg.data.get("model_roots"):
            cfg.data["model_roots"] = [
                str(r) for r in (cfg.data.get("model_roots") or [])
                if str(r).strip() and not _is_pruned_model_root(str(r))
            ]
        if discovered_engine:
            cfg.data["engine_dir"] = discovered_engine
        cfg.save()

    path_updated = False
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            install_dir = Path(local_app) / "Programs" / "raptor"
            if install_dir.is_dir():
                do_path = yes
                if interactive:
                    try:
                        ans = input(f"Ensure {install_dir} is on Windows user PATH? [Y/n] ").strip().lower()
                        do_path = ans in ("", "y", "yes")
                    except (EOFError, KeyboardInterrupt):
                        do_path = False
                if do_path:
                    path_updated = _ensure_windows_user_path(install_dir)

    if as_json:
        _jprint({
            "ok": True,
            "saved": save_confirmed,
            "config_path": str(config_path()),
            "model_roots": cfg.data.get("model_roots", []),
            "engine_dir": cfg.data.get("engine_dir", ""),
            "path_updated": path_updated,
        })
        return 0

    if not interactive:
        _out(tui.gradient_text("RAPTOR Setup"))
    lines = [
        f"{paint('Config     ', 'steel')}  {config_path()}" + (" (saved)" if save_confirmed else " (unchanged)"),
        f"{paint('Model roots', 'steel')}  {len(cfg.data.get('model_roots') or [])} configured",
    ]
    for r in (cfg.data.get("model_roots") or []):
        lines.append(f"              {paint(r, 'dim')}")
    lines.append(f"{paint('Engine dir ', 'steel')}  {cfg.data.get('engine_dir') or '(auto-discover)'}")
    if os.name == "nt":
        lines.append(f"{paint('User PATH  ', 'steel')}  {'updated' if path_updated else 'ok'}")
    _out(tui.box("Setup Summary", lines))
    return 0


def cmd_home(args, cfg: Config) -> int:
    from . import server as srv
    p = _profile(cfg)
    models = _models()
    if not models and not (cfg.get("model_roots") or []):
        from .gguf import list_drives
        found, folders = _scan_drives_with_progress(list_drives(), show_progress=False)
        if folders:
            _save_discovered_roots(cfg, folders)
        if found:
            models = _models(use_cache=False)
    st = srv.status()
    srv_str = (
        paint(f"Running ({st.get('model')})", "green")
        if st.get("running")
        else paint("Ready (starts automatically)", "dim")
    )
    from . import updater
    upd = updater.get_cached_update(refresh_if_stale=True)
    upd_avail = bool(upd and upd.get("update_available"))
    header_lines = [
        tui.gradient_text("RAPTOR") + paint(f"  v{__version__}", "dim")
        + (paint(f"  · Update v{upd.get('latest_version')} available!", "green", "bold") if upd_avail else ""),
        paint("Your Local AI Cockpit — Higher Score = Better for Your PC", "bold"),
        "",
        f"{paint('Installed Models', 'steel')} {len(models)} ({sum(m.size_gib for m in models):.1f} GB) · {paint('AI Server', 'steel')} {srv_str}",
    ]
    no_anim = bool(getattr(args, "no_anim", False)) or os.environ.get("RAPTOR_NO_ANIM") == "1"
    animate_flag: bool | None = False if no_anim else None
    loop_flag = bool(getattr(args, "loop", False)) and not no_anim
    _out()
    tui.animate_hero(header_lines, animate=animate_flag, loop=loop_flag)
    _out()

    gpu = p.gpu
    ram_total = p.ram_total_gb
    ram_used = max(0.0, ram_total - p.ram_available_gb)
    hw_lines = []
    if gpu:
        vram_tot = (gpu.vram_mb / 1024) if gpu.vram_mb else 0.0
        if vram_tot > 0 and gpu.free_mb is not None:
            vram_used = max(0.0, vram_tot - (gpu.free_mb / 1024))
            vram_bar = (
                tui.meter(vram_used, vram_tot, 12)
                + f" {vram_used:.1f}/{vram_tot:.1f} GB"
            )
        elif vram_tot > 0:
            vram_bar = tui.meter(vram_tot, vram_tot, 12) + f" {vram_tot:.1f} GB"
        else:
            vram_bar = f"{gpu.vram_gib or '?'} GB"
        hw_lines.append(f"{paint('Graphics Card   ', 'steel')}  {gpu.name} · {vram_bar}")
    else:
        hw_lines.append(f"{paint('Graphics Card   ', 'steel')}  None detected (using processor)")
    hw_lines.append(
        f"{paint('System Memory   ', 'steel')}  {tui.meter(ram_used, ram_total, 20)}  "
        f"{ram_used:.1f}/{ram_total:.1f} GB ({p.ram_available_gb:.1f} GB free)"
    )
    if p.disk_total_gb and p.disk_free_gb is not None:
        disk_used = max(0.0, p.disk_total_gb - p.disk_free_gb)
        hw_lines.append(
            f"{paint('Disk Space      ', 'steel')}  {tui.meter(disk_used, p.disk_total_gb, 20)}  "
            f"{p.disk_free_gb:.1f}/{p.disk_total_gb:.1f} GB free"
        )
    else:
        hw_lines.append(
            f"{paint('Disk Space      ', 'steel')}  "
            f"{p.disk_free_gb if p.disk_free_gb is not None else '?'} GB free"
        )
    hw_lines.append(f"{paint('Installed Models', 'steel')}  {len(models)} found · {sum(m.size_gib for m in models):.1f} GB total")
    hw_lines.append(f"{paint('AI Server       ', 'steel')}  {srv_str}")
    panels = [tui.box("Your PC", hw_lines)]

    pick = None
    pick_plan = None
    if cfg.get("model"):
        pick, _ = _resolve_model(cfg.get("model"))
        if pick:
            pick_plan = _plan(pick, p, cfg)
    if pick is None:
        ranked = _ranked_local_models(
            cfg, p, categories=("llm", "coding", "reasoning", "vision", "security"), gguf_only=True, compatible_only=True
        )
        if not ranked:
            ranked = _ranked_local_models(cfg, p, compatible_only=False)
        if ranked:
            pick, pick_plan = ranked[0]
    if pick and pick_plan:
        sc = int(pick_plan.get("score", 0))
        rt = str(pick_plan.get("rating", ""))
        rec_lines = [
            f"{paint(pick.name, 'bold')}  ({pick.size_gib:.1f} GB)   {tui.score_badge(sc, width=14)} · {_rating_pill(rt)}",
            f"{paint('Speed:', 'steel')} {pick_plan.get('speed_plain', '—')}   ·   {paint('Good For:', 'steel')} {pick_plan.get('purpose_plain', '—')}",
            paint(str(pick_plan.get("plain_reason") or pick_plan.get("verdict") or ""), "dim"),
        ]
        panels.append(tui.box("Best Model For Your PC", rec_lines))
    elif not models:
        empty_lines = [
            paint("No local AI models found on this PC yet.", "yellow", "bold"),
            "Run [2] Find & Download New Models to search and download a compatible model,",
            "or run [7] Scan Full PC / Drives for Models if you already have GGUF files.",
        ]
        panels.append(tui.box("No Local Models Found", empty_lines))

    menu_lines = []
    menu_items = [
        ("[1]", "Chat with AI", "Chat with your best model"),
        ("[2]", "Find & Download New Models", "Search Hugging Face by score"),
        ("[3]", "Browse My Models (Best -> Worst)", "All local models with scores"),
        ("[4]", "Open Web Dashboard", "Visual cockpit in your browser"),
        ("[5]", "Check PC Health", "Hardware, engine & disk check"),
        ("[6]", "Free Up Memory (RAM)", "Check & free system memory"),
        ("[7]", "Scan Full PC / Drives for Models", "Find all models across your drives"),
        ("[8]", "Turbo Optimize", "Auto-tune GPU/RAM/KV/batch & save config"),
    ]
    if upd_avail:
        menu_items.append(("[9]", "Update RAPTOR", f"Install v{upd.get('latest_version')} (current v{__version__})"))
    menu_items.append(("[0]", "Exit", "Close RAPTOR"))
    for num, label, desc in menu_items:
        menu_lines.append(f"{paint(num, 'amber', 'bold')} {paint(f'{label:<34}', 'bold')} {paint(desc, 'dim')}")
    panels.append(tui.box("What would you like to do?", menu_lines))
    tui.animate_panels(panels, animate=animate_flag)
    _out()
    return 0


def _save_discovered_roots(cfg: Config, folders: list[Path]) -> list[str]:
    """Merge discovered model parent folders into config.json model_roots and save."""
    raw_existing = [str(x) for x in (cfg.data.get("model_roots") or []) if str(x).strip()]
    existing = [x for x in raw_existing if not _is_pruned_model_root(x)]
    pruned = len(existing) != len(raw_existing)
    seen = {os.path.normcase(os.path.abspath(x)) for x in existing}
    added: list[str] = []
    for f in folders:
        s = str(f)
        if _is_pruned_model_root(s):
            continue
        norm = os.path.normcase(os.path.abspath(s))
        if norm not in seen:
            seen.add(norm)
            existing.append(s)
            added.append(s)
    if added or pruned:
        cfg.data["model_roots"] = existing
        cfg.save()
    return added


def _scan_drives_with_progress(
    drives: list[Path] | None,
    *,
    show_progress: bool,
) -> tuple[list[Any], list[Path]]:
    """Run gguf.scan_drives with a live animated RGB progress bar on TTY."""
    from .gguf import scan_drives

    phase = [0]
    use_tty = show_progress and tui.is_tty()

    def _on_progress(current_dir: str, dirs_scanned: int, models_found: int) -> None:
        if not use_tty:
            return
        phase[0] += 1
        bar = tui.rgb_bar((dirs_scanned % 100) or 100, 100, width=20, phase=phase[0])
        short_dir = current_dir
        if len(short_dir) > 34:
            short_dir = "..." + short_dir[-31:]
        sys.stdout.write(f"\r  {bar}  {dirs_scanned} dirs · {models_found} models · {short_dir:<34}")
        sys.stdout.flush()

    models, folders = scan_drives(drives, progress=_on_progress if use_tty else None)
    if use_tty:
        sys.stdout.write("\r" + " " * 96 + "\r")
        sys.stdout.flush()
    return models, folders


def cmd_scan(args, cfg: Config) -> int:
    """Scan local drives for AI models and save discovered folders to config.json."""
    from .gguf import list_drives

    as_json = bool(getattr(args, "json", False))
    no_save = bool(getattr(args, "no_save", False))
    drive_args = getattr(args, "drive", None)
    drives = [Path(d) for d in drive_args] if drive_args else list_drives()

    if not as_json:
        _out(tui.gradient_text("Scanning drives for local models: ") + paint(", ".join(str(d) for d in drives), "dim"))

    models, folders = _scan_drives_with_progress(drives, show_progress=not as_json)
    p = _profile(cfg)
    rows = [(m, _plan(m, p, cfg)) for m in models]
    rows.sort(key=lambda pair: (-int(pair[1].get("score", 0)), pair[0].size_gib, pair[0].name.lower()))

    added_roots: list[str] = []
    if not no_save and folders:
        added_roots = _save_discovered_roots(cfg, folders)

    if as_json:
        _jprint({
            "drives": [str(d) for d in drives],
            "folders": [str(f) for f in folders],
            "added_roots": added_roots,
            "saved": bool(not no_save and folders),
            "models": [
                {
                    "id": m.id,
                    "name": m.name,
                    "path": m.path,
                    "size_gib": m.size_gib,
                    "category": m.category,
                    "special": m.special,
                    "quant": m.quant_label,
                    "family": m.family,
                    "arch": m.arch,
                    "plan": plan,
                }
                for m, plan in rows
            ],
        })
        return 0

    if not rows:
        _out(paint("No models found on the scanned drives.", "yellow"))
        return 0

    tbl = []
    for idx, (m, plan) in enumerate(rows, 1):
        sc = int(plan.get("score", 0))
        rt = str(plan.get("rating", ""))
        tbl.append([
            str(idx),
            tui.score_badge(sc, width=14),
            _rating_pill(rt),
            f"{m.size_gib:6.2f} GB",
            plan.get("purpose_plain", m.category),
            m.name[:34],
            m.path,
        ])
    _out(tui.gradient_text(f"Found {len(rows)} models across {len(folders)} folder(s)"))
    _out(table(tbl, ["#", "Score /100", "Rating", "Size", "Good For", "Name", "Location"]))
    _out()
    if no_save:
        _out(paint("Skipped saving model_roots (--no-save).", "dim"))
    elif added_roots:
        _out(paint(f"Saved {len(added_roots)} new folder(s) to {config_path()} (model_roots).", "green"))
    else:
        _out(paint(f"All {len(folders)} discovered folder(s) already in {config_path()} (model_roots).", "dim"))
    return 0


def cmd_models(args, cfg: Config) -> int:
    p = _profile(cfg)
    if getattr(args, "scan_drives", False):
        if not args.json:
            _out(tui.gradient_text("Scanning all drives for models..."))
        models, folders = _scan_drives_with_progress(None, show_progress=not args.json)
        if folders:
            _save_discovered_roots(cfg, folders)
    else:
        models = _models(use_cache=not args.refresh)
    q = (args.filter or "").lower()
    rows = []
    for m in models:
        if args.all and m.category == "companion":
            continue
        if q and q not in (m.name + m.category + m.folder + m.kind + m.quant + str(m.special)).lower():
            continue
        plan = _plan(m, p, cfg, args.ctx, args.kv)
        rows.append((m, plan))
    rows.sort(key=lambda pair: (-int(pair[1].get("score", 0)), pair[0].size_gib, pair[0].name.lower()))
    if args.json:
        data = [{"id": m.id, "name": m.name, "path": m.path, "size_gib": m.size_gib, "category": m.category,
                 "special": m.special, "quant": m.quant_label, "family": m.family, "arch": m.arch,
                 "plan": plan} for m, plan in rows]
        if getattr(args, "all", False):
            _jprint({"models": data, "presets": _preset_list(cfg, q)})
        else:
            _jprint(data)
        return 0
    if not rows and not getattr(args, "all", False):
        _out("no models found (looked in: " + ", ".join(str(r) for r in _roots_hint()) + ")")
        return 1
    tbl = []
    for idx, (m, plan) in enumerate(rows, 1):
        sc = int(plan.get("score", 0))
        rt = str(plan.get("rating", ""))
        tbl.append([
            str(idx),
            tui.score_badge(sc, width=14),
            _rating_pill(rt),
            plan.get("speed_plain", "—"),
            f"{m.size_gib:6.2f} GB",
            plan.get("purpose_plain", m.category),
            m.name[:34],
            m.path,
        ])
    _out(tui.gradient_text(f"{len(rows)} models (ranked best -> worst)") + paint(f" · {p.ram_total_mb / 1024:.1f} GB RAM · {p.vram_gib:.1f} GB VRAM", "dim"))
    if tbl:
        _out(table(tbl, ["#", "Score /100", "Rating", "Speed", "Size", "Good For", "Name", "Location"]))
    else:
        _out("no installed models matched" + (" — pick a preset below" if getattr(args, "all", False) else ""))
    if getattr(args, "all", False):
        presets = _preset_list(cfg, q)
        if presets:
            _out()
            _out(tui.gradient_text("Downloadable presets") + paint(" (`raptor pull <id>`)", "dim"))
            ptbl = [[("✔ installed" if x["installed"] else "—"), f"~{x['size_gb']:.2f} GB" if x.get("size_gb") else "?", x["category"],
                     x["id"], x["title"][:38], (x.get("notes") or "")[:52]] for x in presets]
            _out(table(ptbl, ["Local", "Size", "Kind", "id", "Title", "Notes"]))
    _out()
    _out(paint("Higher Score = Better for Your PC (BEST PICK >=85 · GREAT >=70 · GOOD >=50 · SLOW >=25 · WON'T FIT <25)", "dim"))
    return 0


def _preset_list(cfg: Config, q: str = "") -> list[dict[str, Any]]:
    from . import pull
    from .util import models_dir
    root = models_dir()
    out = []
    for pid, pr in pull.PRESETS.items():
        hay = f"{pid} {pr.get('title', '')} {pr.get('category', '')} {pr.get('notes', '')}".lower()
        if q and q not in hay:
            continue
        out.append({"id": pid, "title": pr.get("title", pid), "repo": pr.get("repo"),
                    "category": pr.get("category", "llm"), "size_gb": pr.get("size_gb"),
                    "notes": pr.get("notes", ""), "installed": pull.preset_status(pid, root)})
    return out


def _roots_hint():
    from .util import models_roots
    return models_roots()


def _print_plan(m, plan, p) -> None:
    _out()
    _out(tui.gradient_text(f"  {m.name}") + paint(f"   {m.size_gib:.2f} GB   [{m.category}{'/' + m.special if m.special else ''}]", "dim"))
    _out(paint(f"  {m.path}", "dim"))
    _out()
    _out(f"  Placement     {_pill(plan['placement'])}   {plan['verdict']}")
    if plan.get("total_layers"):
        _out(f"  GPU layers    {plan.get('gpu_layers')} / {plan.get('total_layers')}")
    if plan.get("speed_label") and plan["speed_label"] != "—":
        _out(f"  Speed         {paint(plan['speed_label'], 'bold')}   " + paint(_speed_note(plan), "dim"))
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
    p = _profile(cfg)
    ctx = args.ctx or cfg.get("ctx")
    kv = args.kv or cfg.get("kv")
    if args.model:
        m, _ = _resolve_model(args.model)
        if not m:
            _out(f"model not found: {args.model}")
            return 1
        plan = _plan(m, p, cfg, ctx, kv)
        if args.json:
            _jprint(plan)
        else:
            _print_plan(m, plan, p)
        return 0
    models = _models()
    plans = [(m, _plan(m, p, cfg, ctx, kv)) for m in models]
    if args.json:
        _jprint([plan for _, plan in plans])
        return 0
    tbl = []
    for m, plan in plans:
        tbl.append([f"{m.size_gib:6.2f} GB", m.category + ("/" + m.special if m.special else ""),
                    _pill(plan["placement"]), str(plan.get("ctx_pick") or "—"),
                    f"{plan.get('gpu_layers', '—')}/{plan.get('total_layers', '—')}",
                    plan.get("speed_label", "—"), m.name[:44]])
    _out(tui.gradient_text("Fit plan") + paint(f" · ctx {ctx} · KV {kv} · GPU {p.vram_gib:.1f} GB · RAM {p.ram_total_gb:.1f} GB · disk {p.disk_kind}", "dim"))
    _out(table(tbl, ["Size", "Category", "Placement", "Ctx", "GPU layers", "Est. speed", "Name"]))
    _out()
    _out(paint("Run `raptor fit <model>` for the full breakdown and `raptor serve <model> --dry-run` for the exact command.", "dim"))
    return 0


def cmd_doctor(args, cfg: Config) -> int:
    from .doctor import run_doctor, render_report
    from . import util
    disk = bool(getattr(args, "disk", False))
    disk_mb = int(getattr(args, "disk_mb", 64) or 64)
    if args.json:
        rep = run_doctor(cfg, quick=args.quick, disk=disk, disk_mb=disk_mb)
        _jprint(rep.to_dict())
        return rep.exit_code(args.strict)
    if disk:
        with tui.Spinner(f"Measuring model-disk read speed ({disk_mb} MiB test file)..."):
            rep = run_doctor(cfg, quick=args.quick, disk=disk, disk_mb=disk_mb)
    else:
        rep = run_doctor(cfg, quick=args.quick, disk=disk, disk_mb=disk_mb)
    util.set_color(sys.stdout.isatty() and os.environ.get("NO_COLOR") is None)
    _out(tui.gradient_text("RAPTOR Doctor") + paint(f" · {'quick' if args.quick else 'full'} health check", "dim"))
    _out(render_report(rep, verbose=args.verbose))
    return rep.exit_code(args.strict)


def cmd_ram(args, cfg: Config) -> int:
    from . import ramtool
    action = args.ram_action or "status"
    allow = list(cfg.data.get("ram", {}).get("allow", []))
    for name in (getattr(args, "protect", None) or []):
        for part in str(name).split(","):
            if part.strip() and part.strip() not in allow:
                allow.append(part.strip())
    allow = tuple(allow)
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
        _out(paint("next: raptor ram top · raptor ram plan · raptor ram clean --dry-run · raptor ram clean (safe)", "dim"))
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
    _out("usage: raptor ram [status|top|plan|clean [--safe|--full|--deep] [--dry-run]|log]")
    return 2


def _engines_or_fail(cfg: Config) -> list[Any]:
    from . import engines as eng
    lst = [e for e in eng.engines(cfg.get("engine_dir") or None) if e.server]
    if not lst:
        _out(paint("no llama-server engine found.", "red"))
        _out("Set RAPTOR_ENGINE_DIR to the folder containing llama-server[.exe], or run `raptor engines` to see what was searched.")
    return lst


def _engine_or_fail(cfg: Config):
    lst = _engines_or_fail(cfg)
    return lst[0] if lst else None


def _start_server_with_retry(
    cfg: Config,
    plan: dict[str, Any],
    *,
    preferred_engine: Any | None = None,
    quiet: bool = False,
    **start_kwargs: Any,
) -> tuple[Any | None, dict[str, Any]]:
    """Start llama-server, falling back to other discovered engines if the primary fails."""
    from . import server as srv, engines as eng_mod
    if preferred_engine is not None:
        try:
            discovered = eng_mod.discover_engines(cfg.get("engine_dir"))
        except Exception:  # noqa: BLE001
            discovered = []
        pref_dir = str(getattr(preferred_engine, "dir", ""))
        candidates = [preferred_engine] + [c for c in discovered if str(getattr(c, "dir", "")) != pref_dir]
    else:
        candidates = _engines_or_fail(cfg)
        if not candidates:
            return None, {"ok": False, "why": "no llama-server engine found"}

    last_st: dict[str, Any] = {"ok": False, "why": "server failed to start"}
    for idx, eng_cand in enumerate(candidates):
        st = srv.start(eng_cand.dir, plan, cfg, **start_kwargs)
        if st.get("ok"):
            return eng_cand, st
        last_st = st
        why = str(st.get("why") or "")
        if why.startswith("model file not found:"):
            break
        if idx + 1 < len(candidates) and not quiet:
            nxt = candidates[idx + 1]
            _out(paint(f"engine {eng_cand.name} failed ({why or 'failed to start'}); trying {nxt.name} …", "yellow"))
    return None, last_st


def cmd_engines(args, cfg: Config) -> int:
    from . import engines as eng
    action = getattr(args, "action", None) or "list"
    if action == "install":
        backend = getattr(args, "backend", None) or "auto"
        if not args.json:
            _out(paint(f"Installing llama.cpp engine ({backend}) from GitHub Releases …", "cyan"))
        res = eng.install_engine(backend=backend)
        if res.get("ok") and res.get("engine_dir"):
            cfg.data["engine_dir"] = str(res["engine_dir"])
            cfg.save()
        if args.json:
            _jprint(res)
            return 0 if res.get("ok") else 1
        if res.get("ok"):
            _out(paint(f"✓ Installed {res.get('tag')} ({res.get('backend')}) -> {res.get('engine_dir')}", "green"))
            _out(f"  version: {res.get('version')}")
            return 0
        _out(paint(f"✗ Engine install failed: {res.get('error')}", "red"))
        return 1

    lst = eng.engines(cfg.get("engine_dir") or None)
    if args.json:
        _jprint([{"dir": str(e.dir), "name": e.name, "source": e.source, "backend": e.backend,
                  "server": str(e.server) if e.server else None,
                  "version": e.version(), "binaries": {k: str(v) for k, v in e.binaries().items()}} for e in lst])
        return 0
    if not lst:
        _out("no engines found. Run `raptor engines install` or set RAPTOR_ENGINE_DIR.")
        return 1
    for e in lst:
        mark = paint("●", "green") if e.server else paint("○", "dim")
        _out(f"{mark} {e.dir}  {paint('(' + e.source + ', ' + e.backend + ')', 'dim')}")
        _out(f"   llama-server: {e.server or 'missing'}  version: {e.version() or '?'}  binaries: {len(e.binaries())}")
    return 0


def _serve_key(args, srv, cfg: Config) -> str | None:
    """Resolve --auth / --api-key into the key llama-server is started with."""
    auth = getattr(args, "auth", None)
    if auth is not None:
        if auth == "__saved__":
            key = srv.rotate_serve_key() if getattr(args, "new_key", False) else srv.get_serve_key()
        else:
            key = str(auth)
        return key or None
    if getattr(args, "api_key", None):
        return str(args.api_key)
    return None


def cmd_serve(args, cfg: Config) -> int:
    from . import server as srv, engines as eng
    from .roles import find_mmproj_for_plan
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
    parallel = args.parallel if getattr(args, "parallel", None) is not None else int(cfg.get("parallel") or 1)
    if parallel < 1:
        _out(paint("--parallel must be >= 1", "red"))
        return 2
    plan = _plan(m, p, cfg, ctx, kv, parallel=parallel)
    if plan["placement"] == "unsupported" and not args.force:
        _out(paint(f"refusing: {plan['verdict']}", "red"))
        _out("Use --force to try anyway (it will likely fail to load).")
        return 1
    if plan["placement"] in ("companion",):
        _out(paint(f"{m.name} is a {m.role} — it is not a standalone chat model.", "yellow"))
        _out(paint(plan.get("verdict", ""), "dim"))
        return 1
    extra = list(args.extra or [])
    api_key = _serve_key(args, srv, cfg)
    vision = args.vision  # None = config default, True/False explicit
    use_vision = bool(vision if vision is not None else cfg.get("vision", True))
    mmproj = None
    if getattr(args, "mmproj", None):
        mmproj = str(Path(args.mmproj).expanduser())
        if not Path(mmproj).is_file():
            _out(paint(f"mmproj not found: {mmproj}", "red"))
            return 1
        use_vision = True
    elif use_vision:
        mmproj = find_mmproj_for_plan(plan)
    embeddings = True if args.embeddings else None
    jinja = args.jinja if args.jinja is not None else bool(cfg.get("jinja", True))
    lora: list[str] = []
    if not getattr(args, "no_lora", False):
        if getattr(args, "lora", None):
            lp = Path(args.lora).expanduser()
            if not lp.is_file():
                _out(paint(f"LoRA adapter file not found: {lp}", "red"))
                return 1
            lora = [str(lp)]
        else:
            try:
                from . import finetune as ft
                ad = ft.active_for_model(m.name, m.path, m.id)
                if ad and ad.get("gguf") and Path(str(ad["gguf"])).is_file():
                    lora = [str(ad["gguf"])]
            except Exception:  # noqa: BLE001
                lora = []
    common = dict(port=args.port, host=args.host, ctx=ctx, extra=extra, api_key=api_key,
                  mmproj=mmproj, embeddings=embeddings, parallel=parallel, jinja=jinja, vision=use_vision,
                  lora=(lora or None))
    cmd = srv.build_command(e.dir, plan, cfg, **common)
    if args.dry_run or args.print_only:
        if args.print_only:
            _out(shlex.join(cmd))
            return 0
        _out(paint("command (not started):", "bold"))
        _out("  " + shlex.join(cmd))
        _out()
        _out(f"  placement: {plan['placement']} · {plan['verdict']}")
        if plan.get("note"):
            _out(paint("  note: " + plan["note"], "yellow"))
        if lora:
            _out(f"  lora: {lora[0]}")
        if api_key and args.auth is not None:
            _out(f"  api key: {api_key}  (saved in {srv.key_path()})")
        if use_vision and not mmproj:
            _out(paint("  note: no mmproj projector found for this model; vision stays disabled.", "dim"))
        return 0
    host = args.host or cfg.get("host") or "127.0.0.1"
    port = args.port or cfg.get("port") or 8080
    _out(paint(f"starting {m.name} ({m.size_gib:.2f} GB, {plan['placement']}) on http://{host}:{port} …", "bold"))
    _out(paint("  " + shlex.join(cmd), "dim"))
    used_e, st = _start_server_with_retry(
        cfg, plan, preferred_engine=e, wait=True, timeout=args.timeout,
        free_ram=(False if getattr(args, "free_ram", None) is False else None), **common
    )
    rc = st.get("ram_clean") if isinstance(st, dict) else None
    if rc and rc.get("gain_mib"):
        _out(paint(f"  freed {rc['gain_mib']} MiB RAM first (safe clean, no apps closed)", "dim"))
    if not st.get("ok"):
        _out(paint(f"server failed to become healthy: {st.get('why') or 'see log'}", "red"))
        _out(paint(f"log: {st.get('log')}", "dim"))
        for r in st.get("recovery") or []:
            _out(paint(f"  recovery: {r}", "yellow"))
        tail = srv.tail_log(st.get("log", ""), 15)
        if tail:
            _out("\n".join("  " + l for l in tail))
        return 1
    if st.get("recovery"):
        for r in st.get("recovery") or []:
            _out(paint(f"  recovery: {r}", "yellow"))
    _out(paint(f"✔ ready · OpenAI-compatible API at {st['url']}/v1 · web UI at {st['url']}/", "green"))
    if used_e is not None and used_e.dir != e.dir:
        _out(paint(f"  engine: {used_e.name} ({used_e.dir})", "dim"))
    if st.get("mmproj"):
        _out(paint(f"  vision projector: {Path(str(st['mmproj'])).name}", "dim"))
    if lora:
        _out(paint(f"  LoRA adapter: {Path(lora[0]).name}", "dim"))
    if st.get("embeddings"):
        _out(paint("  embeddings mode: POST /v1/embeddings", "dim"))
    if api_key:
        _out(paint(f"  API key: {api_key}", "amber") + paint(f"   (Authorization: Bearer …; saved in {srv.key_path()})", "dim"))
    else:
        _out(paint("  no API key (local only). Add one with: raptor serve --auth", "dim"))
    _out(paint(f"  slots: {st.get('parallel', parallel)} · log: {st['log']}    stop with: raptor stop", "dim"))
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


def _parse_attach(s: str, default_host: str = "127.0.0.1") -> tuple[str, int]:
    raw = str(s or "").strip()
    if "://" in raw:
        from urllib.parse import urlparse
        u = urlparse(raw)
        return u.hostname or default_host, int(u.port or 8080)
    if ":" in raw:
        h, _, p = raw.rpartition(":")
        return h or default_host, int(p)
    return default_host, int(raw or 8080)


def _ctx_fits(m, p, cfg: Config, ctx: int | None = None) -> dict[str, int]:
    """Max GPU-resident context per cache type for the upstream /kv picker."""
    from .planner import plan_for_model
    out: dict[str, int] = {}
    base = int(ctx or cfg.get("ctx") or 8192)
    for k in ("f16", "q8", "lowloss", "q4"):
        try:
            pl = plan_for_model(m, p, base, k)
        except Exception:  # noqa: BLE001
            continue
        opts = pl.get("ctx_gpu_fits") or []
        if opts:
            out[k] = int(max(opts))
        elif pl.get("placement") in ("gpu", "hybrid", "mmap") and pl.get("ctx_pick"):
            out[k] = int(pl["ctx_pick"])
    return out


def _chat_model_list(cfg: Config) -> list[dict[str, Any]]:
    """Entries for the upstream /model picker: id, title, tier, size_gb, pack, tps."""
    p = _profile(cfg)
    out: list[dict[str, Any]] = []
    for cand in _models():
        if cand.category not in ("llm", "security", "vision") or cand.kind != "gguf":
            continue
        pl = _plan(cand, p, cfg)
        if pl.get("placement") == "unsupported":
            continue
        low = pl.get("speed_low")
        out.append({"id": cand.id, "title": cand.name[:44], "tier": pl["placement"],
                    "size_gb": round(cand.size_gib, 1), "pack": "n/a",
                    "tps": f"{float(low):.0f}" if low else "", "spec": cand.id,
                    "aliases": f"{cand.name} {cand.folder}"})
    return out


def cmd_chat(args, cfg: Config) -> int:
    """Terminal chat using the upstream KineT-rex TUI modules against a managed server."""
    import re as _re
    from . import server as srv
    tools_dir = Path(__file__).resolve().parent.parent / "tools" / "kinetrex"
    if not (tools_dir / "kt_chat.py").is_file():
        _out(paint("upstream chat modules not found (tools/kinetrex/kt_chat.py missing)", "red"))
        return 1
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    port_cfg = int(cfg.get("port") or 8080)
    host_cfg = cfg.get("host") or "127.0.0.1"
    host, port = host_cfg, port_cfg
    m = None
    started = False
    api_key = getattr(args, "api_key", None)
    loaders: dict[str, Any] | None = None
    state: dict[str, Any] = {}
    st_cur = srv.running_state()
    attach = getattr(args, "attach", None)
    if attach:
        if attach == "__saved__":
            if st_cur and st_cur.get("port"):
                host = st_cur.get("host") or host_cfg
                port = int(st_cur["port"])
            else:
                host, port = host_cfg, port_cfg
        else:
            host, port = _parse_attach(attach, host_cfg)
        if api_key is None and st_cur and int(st_cur.get("port") or 0) == port:
            api_key = st_cur.get("api_key")
        if not srv.healthy(port, host, api_key=api_key):
            _out(paint(f"no healthy llama-server at http://{host}:{port}", "red")
                 + (paint(" — the API key was rejected or the server is still loading", "yellow") if api_key else ""))
            return 1
        if getattr(args, "model", None):
            m, _ = _resolve_model(args.model)
        elif st_cur and st_cur.get("model_path"):
            for cand in _models():
                if os.path.abspath(cand.path).lower() == os.path.abspath(str(st_cur["model_path"])).lower():
                    m = cand
                    break
        model_name = m.name if m else ((st_cur or {}).get("model") or "local model")
    else:
        up = bool(st_cur and srv.healthy(port, host_cfg, api_key=st_cur.get("api_key")))
        if up:
            api_key = api_key or st_cur.get("api_key")
            host = st_cur.get("host") or host_cfg
            port = int(st_cur.get("port") or port_cfg)
            key = args.model or st_cur.get("model_path") or cfg.get("model") or None
            if key:
                m, _ = _resolve_model(str(key))
            model_name = m.name if m else (st_cur.get("model") or "local model")
        else:
            m, _ = _resolve_model(args.model or cfg.get("model") or None)
            if not m:
                _out(paint(f"model not found: {args.model}", "red"))
                return 1
            p = _profile(cfg)
            ctx = args.ctx or cfg.get("ctx")
            kv = args.kv or cfg.get("kv")
            parallel = int(cfg.get("parallel") or 1)
            plan = _plan(m, p, cfg, ctx, kv, parallel=parallel)
            if plan["placement"] == "unsupported":
                _out(paint(f"cannot chat with {m.name}: {plan['verdict']}", "red"))
                return 1
            if plan["placement"] == "companion":
                _out(paint(f"cannot chat with {m.name}: it is a {m.role}.", "red"))
                return 1
            e = _engine_or_fail(cfg)
            if not e:
                return 1
            _out(paint(f"starting llama-server with {m.name} ({plan['placement']}) …", "dim"))
            used_e, st = _start_server_with_retry(
                cfg, plan, preferred_engine=e, port=port, host=host, ctx=ctx, wait=True, timeout=300,
                vision=getattr(args, "vision", None), parallel=parallel,
                free_ram=(False if getattr(args, "no_free_ram", False) else None)
            )
            if not st.get("ok"):
                _out(paint("server failed to start: " + str(st.get("why") or "see log " + str(st.get("log"))), "red"))
                return 1
            started = True
            model_name = m.name
            api_key = st.get("api_key") or api_key
            state = {"m": m, "p": p, "e": used_e or e, "ctx": int(st.get("ctx") or plan.get("ctx_pick") or ctx or 8192),
                     "kv": plan.get("kv") or "q8"}

            def restart(ctx: int | None = None, kv: str | None = None, vision: bool | None = None,
                        model: str | None = None) -> dict[str, Any] | None:
                tm = state["m"]
                if model:
                    want = str(model).strip().lower()
                    for cand in _models():
                        if cand.id.lower() == want or cand.name.lower() == want:
                            tm = cand
                            break
                tctx = int(ctx or state["ctx"] or 8192)
                tkv = kv or state["kv"] or "q8"
                plan2 = _plan(tm, state["p"], cfg, tctx, tkv, parallel=parallel)
                if plan2.get("placement") == "unsupported":
                    return None
                try:
                    srv.stop()
                except Exception:  # noqa: BLE001
                    pass
                used_e2, st2 = _start_server_with_retry(
                    cfg, plan2, preferred_engine=state["e"], quiet=True, port=port, host=host, ctx=tctx,
                    wait=True, timeout=300, vision=vision, parallel=parallel, free_ram=False
                )
                if not st2.get("ok"):
                    return None
                if used_e2 is not None:
                    state["e"] = used_e2
                state["m"], state["ctx"], state["kv"] = tm, int(st2.get("ctx") or tctx), tkv
                return {"id": tm.id, "name": tm.name, "kv_type": tkv, "kv": tkv,
                        "n_ctx": int(st2.get("ctx") or tctx),
                        "ctx_fits": _ctx_fits(tm, state["p"], cfg, tctx),
                        "can_vision": bool(st2.get("mmproj")), "pool_mib": None}

            loaders = {
                "kv_loader": lambda profile, ctx=None: restart(kv=profile, ctx=ctx),
                "vision_loader": lambda: restart(vision=True),
                "model_loader": lambda spec: restart(model=spec),
            }
    import kt_ui  # type: ignore
    import kt_chat  # type: ignore
    ui_cfg: dict[str, Any] = {}
    ui_mode = "plain" if getattr(args, "plain", False) else (cfg.data.get("ui") or {}).get("mode", "auto")
    if ui_mode and ui_mode != "auto":
        ui_cfg["mode"] = ui_mode
    if getattr(args, "no_anim", False):
        ui_cfg["animation"] = "off"
    try:
        kt_ui.init(ui_cfg or None, os.environ)
    except Exception:  # noqa: BLE001
        pass
    sessions = home_dir() / "sessions"
    if getattr(args, "session", None):
        sessions = sessions / _re.sub(r"[^A-Za-z0-9._-]+", "_", str(args.session))
    sessions.mkdir(parents=True, exist_ok=True)
    kv_now = (state.get("kv") if state else (args.kv or cfg.get("kv") or "q8"))
    fits = _ctx_fits(m, state.get("p") or _profile(cfg), cfg, args.ctx) if m else {}
    offline = bool(getattr(args, "offline", False) or getattr(args, "no_search", False))
    kwargs: dict[str, Any] = dict(
        name=getattr(args, "session", None) or None, title="raptor", kv=kv_now, kv_type=kv_now, ctx_fits=fits,
        hide_thinking=bool(getattr(args, "hide_thinking", False)),
        show_thinking=bool(getattr(args, "show_thinking", False)),
        offline=offline, search=cfg.get("search"), think_budgets=cfg.get("think"), image_cfg=cfg.get("image"),
        autosave=not getattr(args, "no_save", False), deep=bool(getattr(args, "deep", False)),
        fullscreen=bool(sys.stdin.isatty() and sys.stdout.isatty() and not getattr(args, "inline", False)
                        and not getattr(args, "plain", False)),
        mouse=not getattr(args, "no_mouse", False), ram=True, ram_cfg=cfg.data.get("ram"),
        results_dir=str(cfg.results_dir()), api_key=api_key, model_name=model_name,
        model_id=m.id if m else None, models_dir=str(_models_dir_path()),
        model_list=(_chat_model_list(cfg) if loaders else None),
        kv_loader=(loaders or {}).get("kv_loader"),
        vision_loader=(loaders or {}).get("vision_loader") if getattr(args, "vision", None) is not False else None,
        model_loader=(loaders or {}).get("model_loader"),
        layout=("plain" if getattr(args, "plain", False) else None),
    )
    try:
        chat = kt_chat.Chat(port, sessions, **kwargs)
        if host not in ("127.0.0.1", "localhost", "::1"):
            chat.host = host
        chat.run()
    except KeyboardInterrupt:
        pass
    except Exception as e:  # noqa: BLE001
        _out(paint(f"chat error: {type(e).__name__}: {e}", "red"))
        return 1
    finally:
        st = srv.running_state()
        if st and getattr(args, "auto_stop", False) and started:
            srv.stop()
        elif started:
            _out(paint(f"server still running at http://{host}:{port} — stop with `raptor stop`", "dim"))
    return 0


def _models_dir_path():
    from .util import models_dir
    return models_dir()


def cmd_dashboard(args, cfg: Config) -> int:
    from . import dashboard
    if args.port:
        cfg.data["dashboard_port"] = args.port
    dashboard.serve(args.port, args.host, cfg)
    return 0


def cmd_app(args, cfg: Config) -> int:
    from . import app
    port = int(getattr(args, "port", None) or cfg.get("dashboard_port") or 8095)
    host = getattr(args, "host", None) or "127.0.0.1"
    open_window = not bool(getattr(args, "no_browser", False))
    return app.launch_app(port=port, host=host, cfg=cfg, open_window=open_window)


def _bench_cmd(e, plan: dict[str, Any], m, prompt_tokens: int, gen_tokens: int, repeat: int,
               extra: list[str] | None) -> tuple[list[str] | None, str | None]:
    bench = e.binary("llama-bench")
    if not bench:
        return None, "llama-bench not found in the engine folder"
    cmd = [str(bench), "-m", m.path]
    placement = plan.get("placement")
    layers = plan.get("gpu_layers")
    if placement in ("gpu", "hybrid", "mmap") and layers is not None and plan.get("total_layers"):
        cmd += ["-ngl", str(int(layers)), "-fa", "on"]
    elif placement in ("cpu", "unsupported"):
        cmd += ["-ngl", "0"]
    cmd += ["-p", str(int(prompt_tokens)), "-n", str(int(gen_tokens)), "-r", str(int(repeat))]
    cmd += ["-o", "json"]
    cmd += list(extra or [])
    return cmd, None


def _run_bench(args, cfg: Config, qualify: bool = False) -> int:
    """Run llama-bench (real measured numbers), save them and feed the planner."""
    import subprocess
    from . import benchstore
    e = _engine_or_fail(cfg)
    if not e:
        return 1
    m, _ = _resolve_model(args.model or cfg.get("model") or None)
    if not m:
        _out(paint(f"model not found: {args.model}", "red"))
        return 1
    p = _profile(cfg)
    ctx = args.ctx or cfg.get("ctx") or 8192
    kv = args.kv or cfg.get("kv") or "q8"
    plan = _plan(m, p, cfg, ctx, kv)
    prompt_tokens = int(args.prompt_tokens)
    gen_tokens = int(args.gen_tokens)
    repeat = int(args.repeat)
    cmd, err = _bench_cmd(e, plan, m, prompt_tokens, gen_tokens, repeat, args.extra)
    if err:
        _out(paint(err, "red"))
        return 1
    assert cmd is not None
    if getattr(args, "dry_run", False):
        _out(paint("mode: " + str(plan["placement"]) + " · estimated " + str(plan.get("speed_label")), "dim"))
        _out("$ " + shlex.join(cmd))
        return 0
    _out(paint("mode: " + str(plan["placement"]) + " · estimated " + str(plan.get("speed_label")), "dim"))
    if not getattr(args, "json", False):
        _out(paint("$ " + shlex.join(cmd), "dim"))
    env = e.env()
    is_json = bool(getattr(args, "json", False))
    try:
        if is_json:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
        else:
            with tui.Spinner(f"Running llama-bench on {m.name}..."):
                proc = subprocess.run(cmd, env=env, capture_output=True, text=True, errors="replace")
    except KeyboardInterrupt:
        return 130
    except OSError as ex:
        _out(paint(f"could not run llama-bench: {ex}", "red"))
        return 1
    raw_out = proc.stdout or ""
    raw_err = proc.stderr or ""
    if not getattr(args, "json", False):
        if raw_out:
            print(raw_out, end="" if raw_out.endswith("\n") else "\n")
        if raw_err:
            print(raw_err, end="" if raw_err.endswith("\n") else "\n", file=sys.stderr)
    if proc.returncode != 0:
        if getattr(args, "json", False):
            _jprint({"ok": False, "returncode": proc.returncode, "stderr": raw_err[-800:], "stdout": raw_out[-800:]})
        return int(proc.returncode)
    rec = benchstore.parse_bench_output(raw_out)
    if not rec.get("tests"):
        rec = benchstore.parse_bench_output(raw_out + "\n" + raw_err)
    ctx_key = int(plan.get("ctx_pick") or ctx)
    saved = None
    if rec.get("tests") and not getattr(args, "no_save", False):
        try:
            saved = benchstore.save_benchmark(m.id, ctx_key, str(plan.get("kv") or kv), rec)
        except Exception as ex:  # noqa: BLE001
            _out(paint(f"benchmark ran but could not be saved: {ex}", "yellow"))
    plan_after = _plan(m, p, cfg, ctx, kv) if saved else plan
    if getattr(args, "json", False):
        _jprint({"ok": bool(rec.get("tests")), "model": m.id, "ctx": ctx_key, "kv": plan.get("kv") or kv,
                 "record": rec, "saved": str(saved) if saved else None,
                 "speed_label": plan_after.get("speed_label"), "speed_source": plan_after.get("speed_source")})
        return 0 if rec.get("tests") else 1
    if rec.get("tests"):
        _out(paint("measured: " + " · ".join(benchstore.summary_lines(rec)), "green"))
        if saved:
            _out(paint(f"saved to {saved} — the planner now uses this for {m.name} at ctx {ctx_key}", "dim"))
        if qualify:
            _out(f"qualified {m.name}: {paint(str(plan_after.get('speed_label')), 'bold')} ({plan_after.get('speed_source', 'estimate')})")
    else:
        _out(paint("llama-bench finished but no pp/tg timings were found in its output; nothing saved.", "yellow"))
    return 0 if rec.get("tests") else 1


def _find_model_for_run(args, cfg: Config):
    return _resolve_model(args.model or cfg.get("model") or None)


def cmd_run(args, cfg: Config) -> int:
    """One-shot prompt: start the planned server if needed, ask once, print the answer."""
    from . import server as srv, run as runner
    from .roles import find_mmproj_for_plan
    m = None
    prompt = " ".join(args.prompt or []).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    images = list(getattr(args, "attach", None) or [])
    for img in images:
        if not Path(img).expanduser().is_file():
            _out(paint(f"image not found: {img}", "red"))
            return 1
    images = [str(Path(i).expanduser()) for i in images]
    port_cfg = int(cfg.get("port") or 8080)
    host_cfg = cfg.get("host") or "127.0.0.1"
    started = False
    api_key = getattr(args, "api_key", None)
    model_name = "local"
    if args.attach_server:
        host, port = _parse_attach(args.attach_server, host_cfg)
        if api_key is None:
            st = srv.running_state()
            if st and int(st.get("port") or 0) == port:
                api_key = st.get("api_key")
        if not srv.healthy(port, host, api_key=api_key):
            _out(paint(f"no healthy llama-server at http://{host}:{port}", "red"))
            return 1
        url = f"http://{host}:{port}"
    else:
        m, _ = _find_model_for_run(args, cfg)
        if not m:
            _out(paint(f"model not found: {args.model}", "red"))
            return 1
        p = _profile(cfg)
        ctx = args.ctx or cfg.get("ctx")
        kv = args.kv or cfg.get("kv")
        plan = _plan(m, p, cfg, ctx, kv)
        if plan.get("placement") in ("unsupported", "companion"):
            _out(paint(f"cannot run {m.name}: {plan.get('verdict')}", "red"))
            return 1
        if images:
            has_mm = bool(find_mmproj_for_plan(plan=plan))
            if not has_mm and m.category != "vision":
                _out(paint(f"{m.name} has no vision projector (mmproj-*.gguf) next to it; use a vision model for --attach.", "red"))
                return 1
        host, port = host_cfg, port_cfg
        st = srv.running_state()
        up = bool(st and int(st.get("port") or 0) == port and srv.healthy(port, host, api_key=st.get("api_key")))
        if up and st:
            api_key = api_key or st.get("api_key")
            # a running server on the same port might serve a different model; only reuse when it matches
            if st.get("model_path") and os.path.abspath(str(st["model_path"])).lower() != os.path.abspath(m.path).lower():
                _out(paint(f"another model is being served on port {port} ({st.get('model')}); stopping it first…", "dim"))
                srv.stop()
                up = False
        if up:
            model_name = m.name
        else:
            if getattr(args, "no_start", False):
                _out(paint(f"no server running on port {port} and --no-start was given", "red"))
                return 1
            e = _engine_or_fail(cfg)
            if not e:
                return 1
            lora_run: list[str] = []
            if not getattr(args, "no_lora", False):
                try:
                    from . import finetune as ft
                    ad = ft.active_for_model(m.name, m.path, m.id)
                    if ad and ad.get("gguf") and Path(str(ad["gguf"])).is_file():
                        lora_run = [str(ad["gguf"])]
                except Exception:  # noqa: BLE001
                    lora_run = []
            _, st_new = _start_server_with_retry(
                cfg, plan, preferred_engine=e, port=port, host=host, ctx=ctx, wait=True, timeout=args.timeout,
                parallel=int(cfg.get("parallel") or 1), vision=getattr(args, "vision", None),
                lora=(lora_run or None),
                free_ram=(False if getattr(args, "no_free_ram", False) else None)
            )
            if not st_new.get("ok"):
                _out(paint(f"server failed to start: {st_new.get('why') or 'see log ' + str(st_new.get('log'))}", "red"))
                return 1
            started = True
            api_key = st_new.get("api_key") or api_key
            model_name = m.name
        url = f"http://{host}:{port}"
    lcfg = _learn_cfg(cfg)
    learn_on = bool(lcfg.get("enabled", True)) and not getattr(args, "no_learn", False)
    learn_info: dict[str, Any] | None = None
    max_tokens = int(args.max_tokens)
    mode = getattr(args, "mode", "chat") or "chat"
    verify = getattr(args, "verify", "none") or "none"
    think = bool(getattr(args, "think", False))
    base_system, temperature = runner.apply_mode(
        mode, getattr(args, "system", None), getattr(args, "temperature", None)
    )
    chat_fn = lambda pl: runner.post_chat(url, pl, api_key=api_key, timeout=float(args.timeout))
    tools_profile = getattr(args, "tools", None)
    try:
        if tools_profile is not None:
            from . import learn as lrn
            sys_text = base_system
            selected = []
            if learn_on:
                pb = lrn.load_playbook()
                if bool(lcfg.get("inject", True)) and pb.get("skills"):
                    sys_text, selected = lrn.system_for(
                        base_system, pb, int(lcfg.get("max_skills") or 24),
                        int(lcfg.get("max_prompt_chars") or 1400), prompt=prompt,
                    )
            payload = runner.build_payload(
                prompt, system=sys_text, max_tokens=max_tokens,
                temperature=temperature, think=think, images=images, model=model_name,
            )
            res = runner.run_tool_loop(
                url, payload, api_key=api_key, timeout=float(args.timeout),
                tools_profile=str(tools_profile),
                allow_exec=bool(getattr(args, "allow_exec", False)),
                allow_net=bool(getattr(args, "allow_net", False)),
                max_steps=int(getattr(args, "max_steps", 8) or 8),
                cfg=cfg,
            )
            if learn_on:
                final_text = res.get("content") or res.get("reasoning") or ""
                final_q = lrn.score_answer(final_text, prompt, res.get("finish_reason"))
                import inspect
                ft_kw: dict[str, Any] = {
                    "model": model_name, "model_id": (m.id if m is not None else ""),
                    "quality": final_q, "finish_reason": res.get("finish_reason"),
                    "usage": res.get("usage"), "timings": res.get("timings"),
                    "injected": [s["id"] for s in selected],
                    "window": int(lcfg.get("rate_window") or 20),
                    "max_skills": int(lcfg.get("max_skills") or 24),
                }
                if "verify" in inspect.signature(lrn.finish_task).parameters:
                    ft_kw["verify"] = res.get("verify")
                learn_info = lrn.finish_task(prompt, final_text, **ft_kw)
        elif learn_on:
            from . import learn as lrn
            pb = lrn.load_playbook()
            window = int(lcfg.get("rate_window") or 20)
            max_skills = int(lcfg.get("max_skills") or 24)
            max_chars = int(lcfg.get("max_prompt_chars") or 1400)
            inject_on = bool(lcfg.get("inject", True))
            selected: list[dict[str, Any]] = []
            wish_enhance = bool(lcfg.get("enhance", True)) and not getattr(args, "no_enhance", False)
            if getattr(args, "enhance", False):
                wish_enhance = True
            enhance_tried = bool(wish_enhance and (prompt.strip() or images) and verify != "self-consistency")
            draft_text = ""
            draft_res: dict[str, Any] | None = None
            draft_q: dict[str, Any] | None = None
            enhance_used = False
            kept_draft = False
            res: dict[str, Any]
            if enhance_tried:
                # "before": a plain draft using only the user's own system prompt
                draft_payload = runner.build_payload(prompt, system=base_system, max_tokens=max_tokens,
                                                     temperature=temperature, think=think, images=images,
                                                     model=model_name)
                draft_res = chat_fn(draft_payload)
                draft_text = draft_res.get("content") or draft_res.get("reasoning") or ""
                draft_q = lrn.score_answer(draft_text, prompt, draft_res.get("finish_reason"))
                res = draft_res
                if draft_text.strip():
                    # "after": a polished final answer written with the learned playbook
                    refine_pb = pb if inject_on else {"version": pb.get("version") or 0, "skills": []}
                    refine_sys, selected = lrn.refine_system(base_system, refine_pb, max_skills, max_chars, prompt=prompt)
                    refine_payload = runner.build_payload(
                        lrn.refine_prompt(prompt, draft_text), system=refine_sys, max_tokens=max_tokens,
                        temperature=min(temperature, 0.5), think=think, model=model_name)
                    cand_res = chat_fn(refine_payload)
                    cand_text = cand_res.get("content") or cand_res.get("reasoning") or ""
                    if cand_text.strip():
                        cand_q = lrn.score_answer(cand_text, prompt, cand_res.get("finish_reason"))
                        enhance_used = True
                        if cand_q["score"] + 0.05 < draft_q["score"]:
                            kept_draft = True
                            res = draft_res
                        else:
                            res = cand_res
                    else:
                        kept_draft = True
                        res = draft_res
            else:
                if inject_on and pb.get("skills"):
                    sys_text, selected = lrn.system_for(base_system, pb, max_skills, max_chars, prompt=prompt)
                else:
                    sys_text = base_system
                res = runner.run_with_verify(
                    chat_fn, prompt, system=sys_text, max_tokens=max_tokens,
                    temperature=temperature, mode="chat", verify=verify,
                    think=think, images=images, model=model_name,
                )

            final_text = res.get("content") or res.get("reasoning") or ""
            final_q = lrn.score_answer(final_text, prompt, res.get("finish_reason"))
            lesson: dict[str, Any] | None = None
            lesson_source = ""
            reflect_error: str | None = None
            if bool(lcfg.get("reflect", True)) and not getattr(args, "no_reflect", False):
                try:
                    rev = lrn.ask_reflection(
                        lambda payload: runner.post_chat(url, payload, api_key=api_key,
                                                         timeout=min(180.0, max(10.0, float(args.timeout)))),
                        prompt, final_text, final_q, model=model_name, max_tokens=180)
                    if rev is None:
                        lesson = lrn.heuristic_lesson(final_q)
                        lesson_source = "heuristic" if lesson else ""
                    elif rev.get("keep") is False:
                        lesson = None  # the model judged the answer already good
                    else:
                        lesson = rev
                        lesson_source = "reflect"
                except Exception as ex:  # noqa: BLE001
                    reflect_error = f"{type(ex).__name__}: {ex}"
                    lesson = lrn.heuristic_lesson(final_q)
                    lesson_source = "heuristic" if lesson else ""
            enhance_obj = None
            draft_obj = None
            if enhance_tried:
                enhance_obj = {"attempted": True, "used": enhance_used, "kept_draft": kept_draft,
                               "draft_quality": draft_q["score"] if draft_q else None,
                               "final_quality": final_q["score"]}
                if draft_text:
                    draft_obj = {"text": draft_text[:8000], "quality": draft_q,
                                 "finish_reason": draft_res.get("finish_reason") if draft_res else None}
            import inspect
            ft_kw: dict[str, Any] = {
                "model": model_name, "model_id": (m.id if m is not None else ""),
                "quality": final_q, "finish_reason": res.get("finish_reason"), "usage": res.get("usage"),
                "timings": res.get("timings"), "draft": draft_obj, "enhance": enhance_obj,
                "injected": [s["id"] for s in selected], "lesson": lesson, "lesson_source": lesson_source,
                "reflect_error": reflect_error, "window": window, "max_skills": max_skills,
            }
            if "verify" in inspect.signature(lrn.finish_task).parameters:
                ft_kw["verify"] = res.get("verify")
            learn_info = lrn.finish_task(prompt, final_text, **ft_kw)
        else:
            res = runner.run_with_verify(
                chat_fn, prompt, system=base_system, max_tokens=max_tokens,
                temperature=temperature, mode="chat", verify=verify,
                think=think, images=images, model=model_name,
            )
    except Exception as ex:  # noqa: BLE001
        _out(paint(f"request failed: {ex}", "red"))
        return 1
    finally:
        if started and getattr(args, "auto_stop", False):
            srv.stop()
    if args.json:
        out = {k: v for k, v in res.items() if k != "response"}
        out["ok"] = True
        if learn_info is not None:
            out["learning"] = learn_info
        _jprint(out)
    else:
        text = res.get("content") or ""
        if text:
            _out(text)
        elif res.get("reasoning"):
            _out(res["reasoning"])
        if res.get("finish_reason") == "length":
            print(paint("(truncated at max_tokens; raise --max-tokens)", "yellow"), file=sys.stderr)
        if learn_info is not None:
            from . import learn as lrn
            print(paint(lrn.footer_text(learn_info, explain=bool(getattr(args, "explain", False))), "dim"),
                  file=sys.stderr)
    return 0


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


def cmd_turbo(args, cfg: Config) -> int:
    """Probe hardware, optionally clean RAM, and compute optimal turbo inference settings."""
    ram_report = None
    if getattr(args, "clean_ram", False):
        try:
            from . import ramtool
            ram_cfg = cfg.get("ram") or {}
            ram_report = ramtool.clean("safe", dry_run=False, allow=list(ram_cfg.get("allow") or []))
        except Exception:  # noqa: BLE001
            ram_report = None
    p = _profile(cfg)
    prof_name = getattr(args, "profile", None) or cfg.get("turbo_profile") or "auto"
    settings = _compute_turbo(p, prof_name, cfg, local_models=_models())
    applied = False
    if getattr(args, "apply", False):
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
    if getattr(args, "json", False):
        out = {"ok": True, "applied": applied, **settings}
        if ram_report is not None:
            out["ram_clean"] = ram_report
        _jprint(out)
        return 0
    hw = settings["hardware"]
    lines = [
        f"Profile     : {paint(settings['profile'], 'amber', 'bold')}",
        f"Hardware    : {hw['gpu'] or 'CPU-only'} ({hw['vram_mb'] / 1024:.1f} GB VRAM, {hw['ram_total_gb']} GB RAM)",
        f"KV / Ctx    : {settings['kv']} / {settings['ctx']}  (parallel={settings['parallel']})",
        f"Flash Attn  : {settings['flash_attn']}",
        f"Batch / UB  : {settings['batch_size']} / {settings['ubatch_size']}",
    ]
    if settings.get("draft_model"):
        lines.append(f"Draft Model : {settings['draft_model']}")
    if applied:
        lines.append(paint(f"Saved to {config_path()}", "green"))
    else:
        lines.append(paint("Run `raptor turbo --apply` to save to config.json.", "dim"))
    _out(tui.box("RAPTOR Turbo Optimize", lines))
    return 0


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
    _out("MODEL-ATLAS.html not found (set RAPTOR_ATLAS or `raptor config --set atlas=...`)", file=sys.stderr)
    return 1


def _fmt_downloads(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}k"
    return str(n)


def cmd_search(args, cfg: Config) -> int:
    from . import pull
    query = " ".join(args.query) if isinstance(args.query, list) else (args.query or "")
    cat = getattr(args, "category", None)
    censored: str | None = None
    if getattr(args, "uncensored", False) and not getattr(args, "censored", False):
        censored = "uncensored"
    elif getattr(args, "censored", False) and not getattr(args, "uncensored", False):
        censored = "censored"
    if not query.strip() and not cat and not censored:
        _out("usage: raptor search <query> [--category llm|coding|reasoning|vision|embedding|speech|security] [--uncensored|--censored] [--compatible]")
        return 2
    ctx = getattr(args, "ctx", None) or int(cfg.get("ctx") or 8192)
    kv = getattr(args, "kv", None) or str(cfg.get("kv") or "q8")
    token = args.token if isinstance(getattr(args, "token", None), str) else None
    search_kwargs = dict(
        category=cat,
        censored=censored,
        compatible_only=bool(getattr(args, "compatible", False)),
        sort=str(getattr(args, "sort", "score") or "score"),
        limit=int(getattr(args, "limit", 15) or 15),
        gguf_only=not bool(getattr(args, "all_formats", False)),
        token=token,
        ctx=ctx,
        kv=kv,
    )
    try:
        if args.json:
            res = pull.search_hf(query, **search_kwargs)
        else:
            with tui.Spinner(f"Searching Hugging Face for '{query or cat or censored}'..."):
                res = pull.search_hf(query, **search_kwargs)
    except pull.PullError as e:
        if args.json:
            _jprint({"ok": False, "error": str(e)})
        else:
            _out(paint("search failed: " + str(e), "red"))
        return 1
    if args.json:
        _jprint(res)
        return 0
    dev = res["device"]
    _out(
        tui.gradient_text(f"Hugging Face search: {query or '*'}")
        + paint(
            f"  (your PC: {dev['gpu']}, {dev['vram_gb']} GB VRAM, {dev['ram_gb']} GB RAM, "
            f"{dev['disk_free_gb'] if dev['disk_free_gb'] is not None else '?'} GB disk free)",
            "dim",
        )
    )
    if not res["results"]:
        _out(paint("  no matching models found (try dropping --compatible, --category, or --uncensored)", "dim"))
        return 0
    tbl = []
    for r in res["results"]:
        sc = int(r.get("score", 0))
        rt = str(r.get("rating", ""))
        sz = f"~{r['est_size_gb']:.1f} GB" if r.get("est_size_gb") else "?"
        mode = r.get("censored_mode", "censored")
        style_txt = paint("Uncensored", "magenta") if mode == "uncensored" else paint("Standard", "dim")
        tbl.append([
            tui.score_badge(sc, width=14),
            _rating_pill(rt),
            style_txt,
            r.get("speed_plain", r.get("est_speed", "—")),
            sz,
            r.get("purpose_plain", r.get("category", "—")),
            r["id"],
        ])
    _out(table(tbl, ["Score /100", "Rating", "Style", "Speed", "Size", "Good For", "Repo"]))
    _out()
    _out(paint("Higher Score = Better for Your PC · Download any model with: raptor pull <Repo>", "dim"))
    return 0


def cmd_pull(args, cfg: Config) -> int:
    from . import pull
    from .util import models_dir
    if getattr(args, "search", None):
        args.query = [args.search]
        return cmd_search(args, cfg)
    if args.list or not args.name:
        presets = _preset_list(cfg, "")
        if args.json:
            _jprint(presets)
            return 0
        tbl = [[("✔ installed" if x["installed"] else "—"), f"~{x['size_gb']:.2f} GB" if x.get("size_gb") else "?",
                x["category"], x["id"], x["title"][:36], (x.get("notes") or "")[:56]] for x in presets]
        _out(paint("preset catalogue (`raptor pull <id>` or `raptor pull owner/repo` for any Hugging Face GGUF)", "bold"))
        _out(table(tbl, ["Local", "Size", "Kind", "id", "Title", "Notes"]))
        _out()
        _out(paint(f"downloads go to {models_dir()} (override with --dest); resumable .part files + SHA-256 checks from the HF LFS metadata", "dim"))
        return 0 if args.list else 2
    name = args.name
    token = args.token if isinstance(args.token, str) else None
    dest = Path(args.dest).expanduser() if args.dest else None
    if args.dry_run:
        try:
            t = pull.plan_target(name, dest_root=dest, revision=args.revision, token=token,
                                 files=args.file or None, patterns=args.include or None)
        except pull.PullError as e:
            _out(paint("error: " + str(e), "red"))
            return 1
        out = {"name": t["name"], "title": t["title"], "repo": t["repo"], "revision": t["revision"],
               "dest": str(t["dest"]), "needed_bytes": t["needed_bytes"],
               "files": [{"path": f["path"], "size": f.get("size"), "sha256": f.get("sha256")} for f in t["files"]]}
        if args.json:
            _jprint(out)
        else:
            _out(paint(f"pull plan · {t['title']} ({t['repo']}@{t['revision']}) → {t['dest']}", "bold"))
            _out(table([[f"{(f.get('size') or 0) / GIB:.2f} GB" if f.get("size") else "?", Path(str(f["path"])).name,
                         (f.get("sha256") or "—")[:16]] for f in t["files"]],
                       ["Size", "File", "sha256"]))
            _out(f"  need {t['needed_bytes'] / GIB:.2f} GB (already-downloaded files are skipped)")
        return 0
    try:
        res = pull.pull_target(name, dest_root=dest, revision=args.revision, token=token,
                               files=args.file or None, patterns=args.include or None,
                               resume=not args.no_resume, verify=not args.no_verify, force=args.force)
    except pull.PullError as e:
        if args.json:
            _jprint({"ok": False, "error": str(e)})
        else:
            _out(paint("pull failed: " + str(e), "red"))
        return 1
    except KeyboardInterrupt:
        _out(paint("\ninterrupted — re-run the same command to resume from the .part file", "yellow"))
        return 130
    if args.json:
        _jprint(res)
    else:
        _out(paint(f"✔ pulled {res['title']} → {res['dest']} ({res['downloaded_bytes'] / GIB:.2f} GB downloaded)", "green"))
        for f in res["files"]:
            _out(f"  {Path(f['dest']).name}: {f['status']} ({f['bytes'] / GIB:.2f} GB"
                + (", sha256 ok" if f.get("sha256_ok") else "") + ")")
        _out(paint("next: raptor fit <model>   ·   raptor run \"hello\"   ·   raptor verify", "dim"))
    return 0


def cmd_verify(args, cfg: Config) -> int:
    from . import store
    models = _models()
    if getattr(args, "model", None):
        m, _ = _resolve_model(args.model)
        if not m:
            _out(paint(f"model not found: {args.model}", "red"))
            return 1
        models = [m]
    res = store.verify_models(models, hash_files=bool(args.hash))
    if args.json:
        _jprint(res)
        return 0 if res["bad"] == 0 else 1
    _out(paint(f"verified {res['count']} model(s): {res['ok']} ok, {res['bad']} with problems", "bold"))
    for r in res["rows"]:
        if r["ok"]:
            tag = paint("✔ ok  ", "green") + (paint(" (sha256 ok)", "dim") if r["hashed"] else "")
            _out(f"  {tag} {r['name'][:52]} [{r['kind']}]")
        else:
            _out(paint("  ✖ FAIL", "red") + f" {r['name'][:52]}")
            for issue in r["issues"]:
                _out("      - " + paint(issue, "yellow"))
    if res["bad"] == 0:
        _out(paint("tip: `raptor verify --hash` also checks SHA-256 against raptor-pull.json manifests (reads every file).", "dim"))
    return 0 if res["bad"] == 0 else 1


def cmd_dedupe(args, cfg: Config) -> int:
    from . import store
    models = _models()
    groups = store.find_duplicates(models, deep=bool(args.deep))
    apply = bool(args.apply or args.hardlink)
    res = store.apply_hardlinks(groups, dry_run=not apply)
    out = {"groups": len(groups), "file_groups": groups, **res}
    if args.json:
        _jprint(out)
        return 0 if res["ok"] else 1
    wasted = sum(g["wasted_bytes"] for g in groups)
    _out(paint(f"duplicate scan: {len(groups)} identical file group(s), {wasted / GIB:.2f} GB reclaimable", "bold"))
    if not groups:
        return 0
    for g in groups:
        _out(f"  {g['size_gib']:.2f} GB × {len(g['files'])} ({g['fingerprint'][:12]}):")
        for f in g["files"]:
            _out("    " + paint(f.get("path", ""), "dim"))
    for a in res["actions"]:
        if a.get("action") == "error":
            _out(paint(f"  error: {a['replace']}: {a.get('error')}", "red"))
        elif a.get("action") == "skip":
            _out(paint(f"  skipped: {a['replace']}: {a.get('error')}", "yellow"))
    if apply:
        _out(paint(f"hardlinked {sum(1 for a in res['actions'] if a.get('action') == 'hardlinked')} file(s); "
                   f"reclaimed {res['reclaimed_bytes'] / GIB:.2f} GB (originals kept in place)", "green"))
    else:
        _out(paint("dry run — nothing changed. Re-run with `--apply` (or `--hardlink`) to replace duplicates with hardlinks.", "yellow"))
        _out(paint("hardlinks need the kept and duplicate files on the same drive; only byte-identical files are linked.", "dim"))
    return 0 if res["ok"] else 1


def cmd_gc(args, cfg: Config) -> int:
    from . import store
    res = store.gc(dry_run=not args.apply, days=float(args.days))
    if args.json:
        _jprint(res)
        return 0
    _out(paint(f"gc · {res['count']} candidate(s), {human_bytes(res['total_bytes'])}"
               + (" removed" if not res["dry_run"] else " reclaimable (dry run)"), "bold"))
    for c in res["candidates"]:
        _out(f"  {human_bytes(c['size_bytes']):>10}  age {c['age_days']:>5.1f}d  {c['reason']:<28} {c['path']}")
    if not res["dry_run"]:
        _out(paint(f"freed {human_bytes(res['freed_bytes'])} ({len(res['removed'])} file(s) removed)", "green"))
    elif res["count"]:
        _out(paint("dry run — re-run with `--apply` to delete these files.", "yellow"))
    return 0


def cmd_space(args, cfg: Config) -> int:
    from . import store
    res = store.space_summary(models=_models(), duplicates=not args.no_dupes)
    if args.json:
        _jprint(res)
        return 0
    tbl = []
    for r in res["roots"]:
        tbl.append([str(r["root"]), "✔" if r["exists"] else "—", str(r["models"]), str(r["files"]),
                    f"{r['used_gib']:.1f} GB", f"{r['free_gib']:.1f} GB" if r.get("free_gib") is not None else "?",
                    "pull target" if r.get("writable_target") else ""])
    _out(paint(f"model space · {res['models']} models · {res['footprint_gib']:.1f} GB in model roots", "bold"))
    _out(table(tbl, ["Root", "Exists", "Models", "Files", "Used", "Drive free", ""]))
    if "duplicate_groups" in res:
        _out(paint(f"duplicates: {res['duplicate_groups']} identical group(s), {res.get('duplicate_wasted_gib', 0):.2f} GB reclaimable "
                   "(`raptor dedupe --apply` hardlinks them)", "dim"))
    return 0


def cmd_report(args, cfg: Config) -> int:
    from . import report as rp
    p = _profile(cfg)
    rep = rp.build_report(cfg, profile=p, models=_models(), ctx=args.ctx or cfg.get("ctx"),
                          kv=args.kv or cfg.get("kv"), with_doctor=not args.no_doctor, quick=not args.full)
    as_html = not args.json
    if args.out:
        out = Path(args.out).expanduser()
        if out.suffix.lower() == ".json":
            as_html = False
        elif out.suffix.lower() in (".html", ".htm"):
            as_html = True
    else:
        out = rp.default_report_path(__version__, as_html=as_html)
    path = rp.write_report(rep, out, as_html=as_html)
    if args.json:
        _out(str(path))
    else:
        _out(paint(f"report written: {path}", "green"))
        _out(paint(f"  {len(rep['models']['rows'])} models · {rep['models']['total_gib']} GB · doctor counts {rep.get('doctor', {}).get('counts', {})}", "dim"))
    if args.open and as_html:
        try:
            import webbrowser
            webbrowser.open(path.resolve().as_uri())
        except Exception:  # noqa: BLE001
            pass
    return 0


def cmd_qualify(args, cfg: Config) -> int:
    """Measure a model with llama-bench and persist the result for the fit planner."""
    return _run_bench(args, cfg, qualify=True)


def cmd_bench(args, cfg: Config) -> int:
    """Run llama-bench for a model (real measured numbers, saved for the planner)."""
    return _run_bench(args, cfg, qualify=False)


# ---------------------------------------------------------------- self-learning (raptor learn)

def _learn_cfg(cfg: Config) -> dict[str, Any]:
    lc = cfg.get("learn")
    out = dict(DEFAULTS["learn"])
    if isinstance(lc, dict):
        out.update(lc)
    return out


def cmd_learn(args, cfg: Config) -> int:
    """Self-learning harness: status, history, before/after diffs, teach, undo/revert, train."""
    from . import learn as lrn
    action = (getattr(args, "action", None) or "status").lower()
    if action == "log":
        action = "history"
    if action == "status":
        st = lrn.status_dict(cfg)
        if args.json:
            _jprint(st)
        else:
            _out(lrn.status_text(st))
        return 0
    if action == "explain":
        ex = lrn.explain()
        if args.json:
            _jprint(ex)
        else:
            _out(lrn.explain_text(ex))
        return 0
    if action in ("enable", "disable"):
        lc = _learn_cfg(cfg)
        lc["enabled"] = (action == "enable")
        cfg.data["learn"] = lc
        cfg2 = Config(cfg.data)
        cfg2.save()
        if args.json:
            _jprint({"enabled": lc["enabled"], "config": cfg2.data.get("learn")})
        else:
            _out(paint(f"raptor learn {'enabled' if lc['enabled'] else 'disabled'}",
                       "green" if lc["enabled"] else "yellow"))
        return 0
    if action == "history":
        items = lrn.history_list()
        if args.json:
            _jprint(items)
        else:
            _out(lrn.history_text(items))
        return 0
    if action == "skills":
        pb = lrn.load_playbook()
        if args.json:
            _jprint({"version": pb["version"], "skills": pb["skills"]})
        else:
            _out(lrn.skills_text(pb))
        return 0
    if action == "show":
        raw = str(args.arg or "").strip()
        if raw and not raw.isdigit():
            _out(paint("usage: raptor learn show [VERSION]", "yellow"))
            return 2
        pb = lrn.load_playbook()
        v = int(raw) if raw else int(pb["version"])
        snap = lrn.load_version(v)
        if snap is None:
            _out(paint(f"version {v} not found (see raptor learn history)", "red"))
            return 1
        if args.json:
            _jprint(snap)
        else:
            _out(lrn.version_text(snap))
        return 0
    if action == "diff":
        from_v, to_v = args.from_version, args.to_version
        pos = [str(x) for x in ([args.arg] + list(args.rest or [])) if x not in (None, "")]
        try:
            if pos:
                from_v = int(pos[0])
                if len(pos) > 1:
                    to_v = int(pos[1])
        except (TypeError, ValueError):
            _out(paint("usage: raptor learn diff [FROM [TO]]  (versions are integers)", "yellow"))
            return 2
        pb = lrn.load_playbook()
        if to_v is None:
            to_v = int(pb["version"])
        if from_v is None:
            from_v = int(pb["prev"]) if pb.get("prev") is not None else 0
        a = lrn.load_version(int(from_v))
        b = lrn.load_version(int(to_v))
        if a is None or b is None:
            _out(paint(f"version not found ({from_v} / {to_v}) — see raptor learn history", "red"))
            return 1
        d = lrn.diff_skills(a["skills"], b["skills"])
        if args.json:
            _jprint({"from": int(from_v), "to": int(to_v), "before": len(a["skills"]),
                     "after": len(b["skills"]), **d})
        else:
            _out(lrn.diff_text(int(from_v), int(to_v), d))
        return 0
    if action == "teach":
        text = " ".join([str(args.arg or "")] + [str(x) for x in (args.rest or [])]).strip()
        if not text:
            _out(paint("usage: raptor learn teach \"<lesson instruction>\" [--name NAME] [--tag TAG]", "yellow"))
            return 2
        pb = lrn.ensure_initial()
        v0 = int(pb["version"])
        pb2, change = lrn.teach(pb, text, name=args.name, tags=args.tag, confidence=float(args.confidence))
        if change is None:
            _out(paint("lesson too short (needs at least 6 characters)", "yellow"))
            return 2
        if args.json:
            _jprint({"before": v0, "after": pb2["version"], "change": change, "skills": len(pb2["skills"])})
        else:
            _out(lrn.change_report(v0, pb2["version"], change))
        return 0
    if action == "forget":
        key = " ".join([str(args.arg or "")] + [str(x) for x in (args.rest or [])]).strip()
        if not key:
            _out(paint("usage: raptor learn forget <skill-name|id>", "yellow"))
            return 2
        pb = lrn.ensure_initial()
        v0 = int(pb["version"])
        pb2, change = lrn.forget(pb, key)
        if change is None:
            _out(paint(f"no skill matches: {key}", "red"))
            return 1
        if args.json:
            _jprint({"before": v0, "after": pb2["version"], "change": change})
        else:
            _out(lrn.change_report(v0, pb2["version"], change))
        return 0
    if action == "undo":
        pb = lrn.ensure_initial()
        v0 = int(pb["version"])
        new, diff = lrn.undo(pb)
        if new is None:
            _out(paint("nothing to undo — this is the first playbook state", "yellow"))
            return 1
        if args.json:
            _jprint({"before": v0, "after": new["version"], "diff": diff, "skills": new["skills"]})
        else:
            _out(lrn.change_report(v0, new["version"], diff))
        return 0
    if action == "revert":
        raw = str(args.arg or "").strip()
        if not raw and args.from_version is not None:
            raw = str(args.from_version)
        if not raw.isdigit():
            _out(paint("usage: raptor learn revert <version>   (versions: raptor learn history)", "yellow"))
            return 2
        pb = lrn.ensure_initial()
        v0 = int(pb["version"])
        try:
            new, diff = lrn.revert(pb, int(raw))
        except ValueError as ex:
            _out(paint(str(ex), "red"))
            return 1
        if args.json:
            _jprint({"before": v0, "after": new["version"], "diff": diff, "skills": new["skills"]})
        else:
            _out(lrn.change_report(v0, new["version"], diff))
        return 0
    if action == "reset":
        if not args.yes:
            _out(paint("refusing to reset without --yes (history is kept, so it can still be reverted)", "yellow"))
            return 2
        pb = lrn.ensure_initial()
        v0 = int(pb["version"])
        new, diff = lrn.reset(pb)
        if args.json:
            _jprint({"before": v0, "after": new["version"], "diff": diff})
        else:
            _out(lrn.change_report(v0, new["version"], diff))
        return 0
    if action == "export":
        from . import finetune as ft
        min_score = args.min_score if getattr(args, "min_score", None) is not None else float(DEFAULTS["train"]["min_score"])
        val_fraction = (args.val_fraction if getattr(args, "val_fraction", None) is not None
                        else float(DEFAULTS["train"]["val_fraction"]))
        try:
            res = ft.export_dataset(out=getattr(args, "out", None), fmt=(getattr(args, "format", None) or "both"),
                                    min_score=min_score, val_fraction=val_fraction)
        except ValueError as ex:
            _out(paint(str(ex), "red"))
            return 2
        if args.json:
            _jprint(res)
        else:
            _out(ft.export_text(res))
        return 0 if res.get("ok") else 1
    if action == "train":
        pb = lrn.ensure_initial()
        lc = _learn_cfg(cfg)
        out = lrn.train(pb, dry_run=bool(args.dry_run), window=int(lc.get("rate_window") or 20),
                        max_skills=int(lc.get("max_skills") or 24))
        if args.json:
            _jprint(out)
        else:
            _out(lrn.train_text(out))
        return 0
    if action == "mistakes":
        tasks = lrn.load_tasks()
        bad = []
        for t in tasks:
            q = t.get("quality") or {}
            sc = float(q.get("score") or 0)
            ver = t.get("verify") or {}
            if sc < 60.0 or ver.get("passed") is False or t.get("reflect_error"):
                bad.append({
                    "id": t.get("id"),
                    "model": t.get("model"),
                    "score": sc,
                    "prompt": str(t.get("prompt") or "")[:120],
                    "issues": q.get("issues") or [],
                    "verify": ver if ver else None,
                })
        if args.json:
            _jprint({"ok": True, "count": len(bad), "mistakes": bad})
        elif not bad:
            _out(paint("No low-scoring or failed tasks recorded.", "green"))
        else:
            tbl = [[b["id"], f"{b['score']:.0f}", b["model"] or "?", b["prompt"][:60]] for b in bad[-20:]]
            _out(table(tbl, ["Task ID", "Score", "Model", "Prompt"]))
        return 0
    if action == "reflect":
        pb = lrn.ensure_initial()
        tasks = lrn.load_tasks()
        lc = _learn_cfg(cfg)
        if hasattr(lrn, "reflect"):
            out = lrn.reflect(pb, tasks=tasks, dry_run=bool(args.dry_run))
        else:
            out = lrn.train(pb, tasks=tasks, dry_run=bool(args.dry_run),
                            window=int(lc.get("rate_window") or 20),
                            max_skills=int(lc.get("max_skills") or 24))
            out = {"ok": True, "tasks_reviewed": len(tasks), **out}
        if args.json:
            _jprint(out)
        else:
            _out(lrn.train_text(out) if "merged" in out else str(out))
        return 0
    if action == "research":
        words = [str(x) for x in ([args.arg] + list(args.rest or [])) if x not in (None, "")]
        topic = " ".join(words).strip()
        if not topic:
            _out(paint("usage: raptor learn research <topic>", "yellow"))
            return 2
        res = lrn.research_and_learn(topic)
        if args.json:
            _jprint(res)
        elif not res.get("ok"):
            _out(paint(str(res.get("error") or "web research failed"), "red"))
        else:
            _out(paint(f"Researched '{topic}': learned {res.get('lessons_added', 0)} rule(s) from {len(res.get('sources') or [])} source(s).", "green"))
            for les in (res.get("lessons") or []):
                name = les.get("name") or les.get("id") or "rule"
                instr = les.get("instruction") or ""
                _out(f"  - [{name}] {instr}")
        return 0 if res.get("ok") else 1
    _out(paint(f"unknown learn action: {action}", "red"))
    return 2


_LEARN_EXPORT_ACTIONS = ("export",)
_TRAIN_OVER_KEYS = ("epochs", "lora_r", "lora_alpha", "lr", "max_seq", "batch", "grad_accum",
                    "min_gain", "eval_prompts", "seed", "min_score", "val_fraction")


def cmd_train(args, cfg: Config) -> int:
    """Fine-tuning layer: dataset-aware LoRA training, eval gate, adapter management (no training in-process)."""
    from . import finetune as ft
    action = (getattr(args, "action", None) or "status").lower()
    j = bool(getattr(args, "json", False))
    if action == "ls":
        action = "list"
    if action == "rm":
        action = "remove"
    if action == "status":
        st = ft.status_dict(cfg)
        if j:
            _jprint(st)
        else:
            _out(ft.status_text(st))
        return 0
    if action == "explain":
        ex = ft.explain()
        if j:
            _jprint(ex)
        else:
            _out(ft.explain_text(ex))
        return 0
    if action == "list":
        items = ft.list_adapters()
        if j:
            st = ft.status_dict(cfg, adapters=items)
            _jprint({"active": st.get("active"), "adapters": items})
        else:
            st = ft.status_dict(cfg, adapters=items)
            _out(ft.list_text(items, active=st.get("active")))
        return 0
    if action == "run":
        over: dict[str, Any] = {}
        for key in _TRAIN_OVER_KEYS:
            v = getattr(args, key, None)
            if v is not None:
                over[key] = v
        if getattr(args, "load_in_4bit", None) is not None:
            over["load_in_4bit"] = args.load_in_4bit
        if getattr(args, "merge", None) is not None:
            over["merge"] = args.merge
        if getattr(args, "backend", None):
            over["backend"] = args.backend
        res = ft.run_train(cfg, model=getattr(args, "model", None), data=getattr(args, "data", None),
                           dry_run=bool(getattr(args, "dry_run", False)),
                           no_gguf=bool(getattr(args, "no_gguf", False)), overrides=over)
        if j:
            _jprint(res)
        else:
            _out(ft.run_text(res))
        return 0 if res.get("ok") else 1
    if action == "setup":
        res = ft.setup(cfg, torch_index=getattr(args, "torch_index", None),
                       dry_run=bool(getattr(args, "dry_run", False)))
        if j:
            _jprint(res)
        else:
            _out(ft.setup_text(res))
        return 0 if res.get("ok") else 1
    if action == "use":
        aid = str(getattr(args, "arg", None) or "").strip()
        if not aid:
            _out(paint("usage: raptor train use <adapter-id> [--force] [--min-gain N]", "yellow"))
            return 2
        res = ft.use_adapter(aid, force=bool(getattr(args, "force", False)),
                             min_gain=getattr(args, "min_gain", None))
        if j:
            _jprint(res)
        else:
            _out(ft.use_text(res))
        return 0 if res.get("ok") else 1
    if action == "off":
        res = ft.off_adapter(getattr(args, "arg", None))
        if j:
            _jprint(res)
        else:
            _out(ft.use_text(res))
        return 0
    if action == "remove":
        aid = str(getattr(args, "arg", None) or "").strip()
        if not aid:
            _out(paint("usage: raptor train remove <adapter-id> --yes", "yellow"))
            return 2
        if not getattr(args, "yes", False):
            _out(paint("refusing to remove without --yes (the adapter directory is deleted; raptor train off only detaches)", "yellow"))
            return 2
        res = ft.remove_adapter(aid)
        if j:
            _jprint(res)
        else:
            _out(ft.use_text(res))
        return 0 if res.get("ok") else 1
    if action == "eval":
        res = ft.eval_adapter(getattr(args, "arg", None), cfg=cfg, min_gain=getattr(args, "min_gain", None))
        if j:
            _jprint(res)
        else:
            _out(ft.eval_text(res))
        return 0 if res.get("ok") else 1
    if action == "auto":
        dry = bool(getattr(args, "dry_run", False))
        mdl = getattr(args, "model", None)
        if hasattr(ft, "auto_train"):
            res = ft.auto_train(cfg, model=mdl, dry_run=dry)
        else:
            exp = ft.export_dataset(
                min_score=float(DEFAULTS["train"]["min_score"]),
                val_fraction=float(DEFAULTS["train"]["val_fraction"]),
            )
            if not exp.get("ok") and not dry:
                res = exp
            else:
                res = ft.run_train(cfg, model=mdl, data=exp.get("out") if exp.get("ok") else None, dry_run=dry)
        if j:
            _jprint(res)
        else:
            _out(ft.run_text(res) if "cmd" in res or "adapter_id" in res else str(res))
        return 0 if res.get("ok") else 1
    _out(paint(f"unknown train action: {action}", "red"))
    return 2


def cmd_update(args, cfg: Config) -> int:
    """Check for or apply RAPTOR self-updates from GitHub Releases."""
    from . import updater
    as_json = bool(getattr(args, "json", False))
    if getattr(args, "check", False):
        res = updater.check_for_update(force=True)
        if as_json:
            _jprint(res)
            return 0 if res.get("ok") else 1
        if not res.get("ok"):
            _out(paint(f"update check failed: {res.get('error')}", "red"))
            return 1
        if res.get("update_available"):
            _out(paint(f"Update available: v{res['latest_version']} (current v{res['current_version']})", "green", "bold"))
            if res.get("url"):
                _out(paint(f"Release: {res['url']}", "dim"))
            _out("Run `raptor update --yes` to install.")
        else:
            _out(paint(f"RAPTOR v{res['current_version']} is up to date.", "green"))
        return 0

    yes = bool(getattr(args, "yes", False))
    res = updater.apply_update(yes=yes)
    if res.get("needs_confirm") and not as_json and sys.stdin and sys.stdin.isatty():
        try:
            ans = input(f"Update RAPTOR v{res.get('current_version')} -> v{res.get('latest_version')}? [y/N]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            _out()
            return 1
        if ans in ("y", "yes"):
            res = updater.apply_update(yes=True)
    if as_json:
        _jprint(res)
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        _out(paint(f"update failed: {res.get('error')}", "red"))
        return 1
    if res.get("updated"):
        _out(paint(f"Updated RAPTOR to v{res.get('latest_version')} ({res.get('install_mode')}).", "green", "bold"))
    else:
        _out(paint(f"RAPTOR v{res.get('current_version')} is already up to date.", "green"))
    return 0


def cmd_tools(args, cfg: Config) -> int:
    """Inspect, test, or manage built-in and MCP tools."""
    from . import tools
    action = (getattr(args, "action", None) or "list").lower()
    as_json = bool(getattr(args, "json", False))
    prof = getattr(args, "profile", None) or ("safe" if action == "schema" else "all")
    if action == "list":
        specs = tools.list_tools(prof, cfg=cfg)
        items = [
            t if isinstance(t, dict) else {
                "name": t.name,
                "risk": t.risk,
                "description": t.description,
                "parameters_schema": t.parameters_schema,
            }
            for t in specs
        ]
        if as_json:
            _jprint({"ok": True, "profile": prof, "tools": items})
        else:
            tbl = [[t.get("name", ""), t.get("risk", ""), str(t.get("description", ""))[:68]] for t in items]
            _out(table(tbl, ["Tool", "Risk", "Description"]))
        return 0
    if action == "schema":
        sch = tools.tools_schema(prof, cfg=cfg)
        _jprint({"ok": True, "profile": prof, "schema": sch} if as_json else sch)
        return 0
    if action == "run":
        name = str(getattr(args, "arg", None) or "").strip()
        if not name:
            _out(paint("usage: raptor tools run <tool_name> ['{\"key\": \"val\"}']", "yellow"))
            return 2
        raw_args = " ".join(str(x) for x in (getattr(args, "rest", None) or [])).strip()
        t_args: dict[str, Any] = {}
        if raw_args:
            try:
                parsed = json.loads(raw_args)
                if isinstance(parsed, dict):
                    t_args = parsed
            except json.JSONDecodeError as e:
                _out(paint(f"invalid JSON args: {e}", "red"))
                return 2
        ctx = tools.ToolContext(
            allow_exec=bool(getattr(args, "allow_exec", False)),
            allow_net=bool(getattr(args, "allow_net", False)),
        )
        res = tools.run_tool(name, t_args, ctx=ctx, cfg=cfg)
        if as_json:
            _jprint(res)
        else:
            _out(json.dumps(res, indent=2) if isinstance(res, dict) else str(res))
        return 0 if (not isinstance(res, dict) or res.get("ok", True)) else 1
    if action == "mcp-add":
        name = str(getattr(args, "arg", None) or "").strip()
        cmd_list = [str(x) for x in (getattr(args, "rest", None) or []) if str(x).strip()]
        if not name or not cmd_list:
            _out(paint("usage: raptor tools mcp-add <name> <command...>", "yellow"))
            return 2
        res = tools.add_mcp_server(name, cmd_list, cfg)
        if as_json:
            _jprint(res)
        else:
            _out(paint(f"Added MCP server {name}: {' '.join(cmd_list)}", "green"))
        return 0 if (not isinstance(res, dict) or res.get("ok", True)) else 1
    if action == "mcp-remove":
        name = str(getattr(args, "arg", None) or "").strip()
        if not name:
            _out(paint("usage: raptor tools mcp-remove <name>", "yellow"))
            return 2
        res = tools.remove_mcp_server(name, cfg)
        if as_json:
            _jprint(res)
        else:
            _out(paint(f"Removed MCP server {name}", "green"))
        return 0 if (not isinstance(res, dict) or res.get("ok", True)) else 1
    _out(paint(f"unknown tools action: {action}", "red"))
    return 2


def cmd_connect(args, cfg: Config) -> int:
    """Export or apply RAPTOR local server config for external AI coding harnesses."""
    from . import connect
    target = str(getattr(args, "target", None) or "list").strip()
    as_json = bool(getattr(args, "json", False))
    if target.lower() == "list":
        items = connect.list_targets()
        if as_json:
            _jprint({"ok": True, "targets": items})
        else:
            tbl = [[t.get("name", ""), t.get("label", ""), t.get("format", ""), t.get("description", "")] for t in items]
            _out(table(tbl, ["Target", "Label", "Format", "Description"]))
        return 0
    kw = {
        "model": getattr(args, "model", None),
        "port": getattr(args, "port", None),
        "project": bool(getattr(args, "project", False)),
    }
    if getattr(args, "apply", False):
        res = connect.apply_connection(target, cfg, **kw)
    else:
        res = connect.build_connection(target, cfg, **kw)
    if as_json:
        _jprint(res)
        return 0 if res.get("ok", True) else 1
    if not res.get("ok", True):
        _out(paint(f"connect failed: {res.get('error')}", "red"))
        return 1
    _out(paint(f"Target: {res.get('target')} ({res.get('format')})", "bold"))
    if res.get("config_path"):
        _out(paint(f"Path  : {res['config_path']}", "dim"))
    if res.get("content"):
        _out()
        _out(res["content"])
    if res.get("instructions"):
        _out()
        _out(paint(res["instructions"], "dim"))
    return 0


def cmd_import(args, cfg: Config) -> int:
    """Discover or import models from Ollama, LM Studio, Hugging Face cache, or local GGUF path."""
    from . import importer
    as_json = bool(getattr(args, "json", False))
    src_path = str(getattr(args, "source_or_path", None) or "").strip()
    from_src = getattr(args, "from_source", "auto") or "auto"
    if not src_path or src_path.lower() in ("discover", "list"):
        items = importer.discover_external_models(source=from_src)
        if as_json:
            _jprint({"ok": True, "source": from_src, "count": len(items), "models": items})
        elif not items:
            _out(paint("No external models discovered in Ollama, LM Studio, or Hugging Face caches.", "yellow"))
        else:
            tbl = [[m.get("source", ""), m.get("name", ""), f"{float(m.get('size_gib') or 0):.2f} GB", m.get("path", "")] for m in items]
            _out(table(tbl, ["Source", "Name", "Size", "Path"]))
        return 0
    res = importer.import_model(
        src_path, cfg,
        source=from_src,
        mode=(getattr(args, "mode", "link") or "link"),
        name=getattr(args, "name", None),
        dry_run=bool(getattr(args, "dry_run", False)),
    )
    if as_json:
        _jprint(res)
        return 0 if res.get("ok") else 1
    if not res.get("ok"):
        _out(paint(f"import failed: {res.get('error')}", "red"))
        return 1
    _out(paint(f"Imported {res.get('name') or src_path} -> {res.get('dest') or res.get('path')}", "green"))
    return 0


# ---------------------------------------------------------------- parser

def build_parser() -> argparse.ArgumentParser:
    from . import __version__ as ver
    ap = argparse.ArgumentParser(prog="raptor", description="RAPTOR - local LLM cockpit (raptor): fit planner, RAM tools, doctor, server & chat.")
    ap.add_argument("--version", action="version", version=f"raptor {ver} (RAPTOR local AI cockpit)")
    sub = ap.add_subparsers(dest="cmd")

    def add(name: str, help_: str, fn, aliases: tuple[str, ...] = ()):
        p = sub.add_parser(name, help=help_, aliases=list(aliases))
        p.set_defaults(func=fn)
        return p

    p = add("home", "overview of hardware, models and quick commands (default)", cmd_home, ("h",))
    p.add_argument("--no-anim", action="store_true", help="disable startup hero animation")
    p.add_argument("--loop", action="store_true", help="continuously animate the Ghost Rider skull until Ctrl+C")
    p = add("models", "list local models with placement plans", cmd_models, ("ls", "list"))
    p.add_argument("filter", nargs="?", help="substring filter on name/category/folder")
    p.add_argument("--json", action="store_true")
    p.add_argument("--refresh", action="store_true", help="ignore the scan cache")
    p.add_argument("--scan-drives", action="store_true", help="scan all mounted drives for models")
    p.add_argument("--all", action="store_true", help="also show downloadable presets (raptor pull)")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)

    p = add("scan", "scan local drives for AI models and save discovered folders", cmd_scan)
    p.add_argument("--drive", action="append", default=None, help="drive or root path to scan (repeatable, e.g. C:\\, J:\\)")
    p.add_argument("--no-save", action="store_true", help="skip saving discovered model_roots to config.json")
    p.add_argument("--json", action="store_true")

    p = add("fit", "placement plan for one model or all models", cmd_fit)
    p.add_argument("model", nargs="?", help="model name / id / path substring (omit for all)")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--json", action="store_true")

    p = add("doctor", "hardware, engine, models, config health check", cmd_doctor)
    p.add_argument("--json", action="store_true")
    p.add_argument("--quick", action="store_true", help="skip the model recommendation checks")
    p.add_argument("--disk", action="store_true", help="measure the model disk's read speed and save it for the planner")
    p.add_argument("--disk-mb", type=int, default=64, help="test file size for --disk (default 64)")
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
    p.add_argument("--auth", nargs="?", const="__saved__", default=None, metavar="KEY",
                   help="require an API key; with no KEY uses/creates the saved key (raptor-...)")
    p.add_argument("--new-key", action="store_true", help="rotate the saved key before starting (use with --auth)")
    p.add_argument("--api-key", default=None, help="explicit API key to require (same as --auth KEY)")
    p.add_argument("--parallel", type=int, default=None, help="llama-server slots (default config parallel=1)")
    p.add_argument("--mmproj", default=None, help="vision projector file (default: auto-pair next to the model)")
    p.add_argument("--embeddings", action="store_true", help="enable /v1/embeddings (embedding models)")
    vis = p.add_mutually_exclusive_group()
    vis.add_argument("--vision", dest="vision", action="store_true", default=None)
    vis.add_argument("--no-vision", dest="vision", action="store_false", help="do not pass a vision projector")
    jg = p.add_mutually_exclusive_group()
    jg.add_argument("--jinja", dest="jinja", action="store_true", default=None)
    jg.add_argument("--no-jinja", dest="jinja", action="store_false")
    p.add_argument("--no-free-ram", dest="free_ram", action="store_false", default=None,
                   help="skip the silent safe RAM clean before launch")
    p.add_argument("--lora", default=None,
                   help="GGUF LoRA adapter for llama-server --lora (default: active adapter for the model family)")
    p.add_argument("--no-lora", action="store_true", help="do not attach the active LoRA adapter")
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
    p.add_argument("--attach", nargs="?", const="__saved__", default=None, metavar="PORT",
                   help="use an already-running server on PORT[/HOST:PORT] or the saved server (do not start one)")
    p.add_argument("--api-key", default=None)
    p.add_argument("--auto-stop", action="store_true", help="stop the server when the chat exits")
    p.add_argument("--no-free-ram", dest="no_free_ram", action="store_true", help="skip the safe RAM clean before launch")
    p.add_argument("--plain", action="store_true", help="plain output (no full-screen UI), scrollback friendly")
    p.add_argument("--no-anim", action="store_true", help="disable animations")
    p.add_argument("--inline", action="store_true", help="scrollback layout instead of the pinned bottom bar")
    p.add_argument("--no-mouse", action="store_true", help="disable mouse capture / wheel scrolling")
    p.add_argument("--session", default=None, metavar="NAME", help="named session folder (resume/keep history)")
    p.add_argument("--show-thinking", action="store_true", help="show reasoning tokens expanded")
    p.add_argument("--hide-thinking", action="store_true", help="hide reasoning tokens")
    p.add_argument("--offline", action="store_true", help="never use the web search tool")
    p.add_argument("--no-search", dest="offline", action="store_true", help="alias of --offline")
    p.add_argument("--no-save", action="store_true", help="do not autosave the transcript")
    p.add_argument("--deep", action="store_true", help="deep clean before chatting")
    vis2 = p.add_mutually_exclusive_group()
    vis2.add_argument("--vision", dest="vision", action="store_true", default=None)
    vis2.add_argument("--no-vision", dest="vision", action="store_false", help="disable the vision projector")

    p = add("dashboard", "web console + local JSON API (serves MODEL-ATLAS.html)", cmd_dashboard, ("web", "dash"))
    p.add_argument("--port", type=int, default=None)
    p.add_argument("--host", default=None)

    p = add("app", "launch the lightweight native RAPTOR Desktop App", cmd_app, ("gui", "desktop"))
    p.add_argument("--port", type=int, default=8095)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--no-browser", action="store_true", help="start the local app server without opening a window")

    p = add("engines", "list or install llama.cpp engines", cmd_engines)
    p.add_argument("action", nargs="?", default="list", choices=["list", "install"])
    p.add_argument("--backend", default="auto", choices=["auto", "cuda", "vulkan", "cpu"])
    p.add_argument("--json", action="store_true")

    def _bench_opts(p, save: bool = False):
        p.add_argument("model", nargs="?")
        p.add_argument("--ctx", type=int, default=None)
        p.add_argument("--kv", default=None)
        p.add_argument("--prompt-tokens", type=int, default=512)
        p.add_argument("--gen-tokens", type=int, default=128)
        p.add_argument("--repeat", type=int, default=2)
        p.add_argument("--json", action="store_true")
        p.add_argument("--dry-run", action="store_true", help="print the llama-bench command only")
        if save:
            p.add_argument("--no-save", action="store_true", help="do not store the measurement for the planner")
        p.add_argument("extra", nargs="*")
        return p

    _bench_opts(add("bench", "measured speed with llama-bench (overrides estimates)", cmd_bench), save=True)
    _bench_opts(add("qualify", "measure a model with llama-bench and teach the planner the real speed", cmd_qualify), save=False)

    p = add("pull", "download a preset or Hugging Face GGUF (resumable, SHA-256 verified)", cmd_pull)
    p.add_argument("name", nargs="?", help="preset id (see --list) or owner/repo")
    p.add_argument("--list", action="store_true", help="show the preset catalogue")
    p.add_argument("--search", default=None, help="search Hugging Face instead of pulling")
    p.add_argument("--category", default=None, help=argparse.SUPPRESS)
    p.add_argument("--dest", default=None, help="destination folder (default: models dir)")
    p.add_argument("--file", action="append", default=None, help="explicit file path in the repo (repeatable)")
    p.add_argument("--include", action="append", default=None, help="glob pattern to include (repeatable)")
    p.add_argument("--revision", default=None, help="branch / tag / commit (default main)")
    p.add_argument("--token", default=None, help="Hugging Face token (default HF_TOKEN env)")
    p.add_argument("--dry-run", action="store_true", help="resolve and show files, do not download")
    p.add_argument("--no-verify", action="store_true", help="skip SHA-256 verification")
    p.add_argument("--no-resume", action="store_true", help="start .part downloads from scratch")
    p.add_argument("--force", action="store_true", help="re-download even if an identical file exists")
    p.add_argument("--json", action="store_true")

    p = add("search", "search Hugging Face models with device compatibility & category", cmd_search)
    p.add_argument("query", nargs="*", help="search keywords (e.g. qwen3, coder, embedding)")
    p.add_argument("--category", default=None,
                   choices=["llm", "coding", "reasoning", "vision", "embedding", "speech", "security", "image", "video"],
                   help="filter by model category")
    p.add_argument("--compatible", action="store_true", help="only show models compatible with this device")
    p.add_argument("--uncensored", action="store_true", help="only show uncensored / abliterated models")
    p.add_argument("--censored", action="store_true", help="only show standard (censored) models")
    p.add_argument("--sort", default="score", choices=["score", "fit", "downloads", "likes"], help="sort order (default: score)")
    p.add_argument("--limit", type=int, default=15, help="maximum results (default 15)")
    p.add_argument("--ctx", type=int, default=None, help="context length for compatibility check")
    p.add_argument("--kv", default=None, help="KV cache type for compatibility check")
    p.add_argument("--all-formats", action="store_true", help="include non-GGUF repositories")
    p.add_argument("--token", default=None, help="Hugging Face token (default HF_TOKEN env)")
    p.add_argument("--json", action="store_true")

    p = add("run", "one-shot prompt (starts the planned server if needed)", cmd_run)
    p.add_argument("prompt", nargs="*", help="prompt text (or pipe it on stdin)")
    p.add_argument("--model", default=None)
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=None)
    p.add_argument("--mode", choices=["chat", "code", "reason"], default="chat",
                   help="execution mode: chat, code (temp 0.15), or reason (temp 0.3)")
    p.add_argument("--verify", choices=["none", "code", "json", "self-consistency"], default="none",
                   help="post-generation verification strategy")
    p.add_argument("--system", default=None)
    p.add_argument("--think", action="store_true", help="allow reasoning tokens (default: disabled, tags stripped)")
    p.add_argument("--attach", action="append", default=None, metavar="IMAGE", help="attach an image (vision models)")
    p.add_argument("--attach-server", default=None, metavar="PORT", help="use a running server instead of starting one")
    p.add_argument("--api-key", default=None)
    p.add_argument("--no-start", action="store_true", help="fail if no server is running")
    p.add_argument("--auto-stop", action="store_true", help="stop the server after the answer")
    p.add_argument("--no-free-ram", dest="no_free_ram", action="store_true")
    p.add_argument("--timeout", type=float, default=600.0)
    p.add_argument("--json", action="store_true")
    p.add_argument("--no-learn", action="store_true",
                   help="disable scoring, playbook injection, enhancement, reflection and recording for this task")
    enh = p.add_mutually_exclusive_group()
    enh.add_argument("--enhance", action="store_true", help="force the draft -> refined final pass (even if learn.enhance=false)")
    enh.add_argument("--no-enhance", action="store_true", help="skip the draft/refine pass for this task")
    p.add_argument("--no-reflect", action="store_true", help="record the task but do not ask the model for a lesson")
    p.add_argument("--no-lora", action="store_true", help="do not attach the active fine-tuned LoRA adapter")
    p.add_argument("--explain", action="store_true", help="print extra learning detail on stderr")
    p.add_argument("--tools", nargs="?", const="safe", default=None, metavar="PROFILE",
                   help="enable tool-calling loop (safe, web, dev, all, or comma list)")
    p.add_argument("--max-steps", dest="max_steps", type=int, default=8,
                   help="maximum tool-calling iterations (default 8)")
    p.add_argument("--allow-exec", dest="allow_exec", action="store_true",
                   help="allow code/shell execution tools during tool loop")
    p.add_argument("--allow-net", dest="allow_net", action="store_true",
                   help="allow network fetch tools during tool loop")

    p = add("turbo", "probe hardware and compute optimal turbo inference settings", cmd_turbo)
    p.add_argument("profile", nargs="?", default=None, choices=["auto", "speed", "smart", "max-ctx"],
                   help="turbo profile (default: config turbo_profile or auto)")
    p.add_argument("--apply", action="store_true", help="save computed settings to config.json")
    p.add_argument("--clean-ram", dest="clean_ram", action="store_true", help="run a safe RAM clean before probing")
    p.add_argument("--json", action="store_true")

    p = add("learn", "self-learning harness: quality, lessons, versioned playbook, undo/revert, dataset export", cmd_learn)
    p.add_argument("action", nargs="?", default="status",
                   choices=["status", "explain", "history", "log", "show", "diff", "skills", "teach", "forget",
                            "undo", "revert", "reset", "train", "export", "enable", "disable", "reflect", "mistakes", "research"])
    p.add_argument("arg", nargs="?", help="version / skill / first words of a lesson (action dependent)")
    p.add_argument("rest", nargs="*", help="extra words for `teach` / `forget` / `diff TO`")
    p.add_argument("--json", action="store_true")
    p.add_argument("--name", default=None, help="skill name for `teach` (default: derived from the lesson)")
    p.add_argument("--tag", action="append", default=None, help="tag for `teach` (repeatable)")
    p.add_argument("--confidence", type=float, default=0.9, help="confidence for `teach` (default 0.9)")
    p.add_argument("--from", dest="from_version", type=int, default=None, help="diff: before version")
    p.add_argument("--to", dest="to_version", type=int, default=None, help="diff: after version")
    p.add_argument("--yes", action="store_true", help="confirm `reset`")
    p.add_argument("--dry-run", action="store_true", help="`train`: show merges without saving")
    p.add_argument("--out", default=None, help="`export`: output directory (default: train/datasets/<stamp>)")
    p.add_argument("--format", choices=["sft", "dpo", "both"], default="both",
                   help="`export`: dataset format (default both)")
    p.add_argument("--min-score", dest="min_score", type=float, default=None,
                   help="`export`: minimum task quality 0-100 (default train.min_score)")
    p.add_argument("--val-fraction", dest="val_fraction", type=float, default=None,
                   help="`export`: held-out validation fraction (default train.val_fraction)")

    p = add("train", "fine-tune a LoRA adapter (PEFT QLoRA) from the journal, with an eval gate", cmd_train)
    p.add_argument("action", nargs="?", default="status",
                   choices=["status", "list", "ls", "run", "use", "off", "remove", "rm", "eval", "setup", "explain", "auto"])
    p.add_argument("arg", nargs="?", help="adapter id for use/off/remove/eval")
    p.add_argument("--json", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="run/setup: print the plan and commands, execute nothing")
    p.add_argument("--model", default=None, help="run: base HF model directory (config.json + safetensors) or hub id")
    p.add_argument("--data", default=None, help="run: dataset directory from `raptor learn export` (default: latest, or auto-export)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lora-r", dest="lora_r", type=int, default=None)
    p.add_argument("--lora-alpha", dest="lora_alpha", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--max-seq", dest="max_seq", type=int, default=None)
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--grad-accum", dest="grad_accum", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--min-gain", dest="min_gain", type=float, default=None,
                   help="eval gate threshold in quality points (default train.min_gain)")
    p.add_argument("--eval-prompts", dest="eval_prompts", type=int, default=None)
    p.add_argument("--min-score", dest="min_score", type=float, default=None, help="run (auto-export): min task quality")
    p.add_argument("--val-fraction", dest="val_fraction", type=float, default=None, help="run (auto-export): val fraction")
    p.add_argument("--backend", choices=["peft"], default=None, help="trainer backend (peft)")
    p.add_argument("--no-4bit", dest="load_in_4bit", action="store_const", const=False, default=None,
                   help="16-bit/32-bit LoRA instead of 4-bit QLoRA")
    p.add_argument("--merge", action="store_const", const=True, default=None,
                   help="also save a merged HF model under adapters/<id>/merged (large)")
    p.add_argument("--no-gguf", action="store_true", help="run: skip convert_lora_to_gguf.py")
    p.add_argument("--force", action="store_true", help="use: activate even if the eval gate failed / no eval")
    p.add_argument("--yes", action="store_true", help="remove: confirm deleting the adapter directory")
    p.add_argument("--torch-index", dest="torch_index", default=None,
                   help="setup: custom PyTorch index-url (e.g. https://download.pytorch.org/whl/cu124)")

    p = add("verify", "check model files and raptor-pull.json manifests", cmd_verify)
    p.add_argument("model", nargs="?")
    p.add_argument("--hash", action="store_true", help="hash whole files and compare with manifest SHA-256")
    p.add_argument("--json", action="store_true")

    p = add("dedupe", "find byte-identical model files and hardlink them", cmd_dedupe)
    p.add_argument("--apply", action="store_true", help="actually replace duplicates with hardlinks")
    p.add_argument("--hardlink", action="store_true", help="alias of --apply")
    p.add_argument("--deep", action="store_true", help="full SHA-256 instead of sampled fingerprint")
    p.add_argument("--json", action="store_true")

    p = add("gc", "clean stale .part downloads, temp files and old logs", cmd_gc)
    p.add_argument("--apply", action="store_true", help="delete the candidates (default: dry run)")
    p.add_argument("--days", type=float, default=7.0, help="minimum age in days (default 7)")
    p.add_argument("--json", action="store_true")

    p = add("space", "disk usage of model folders and free space", cmd_space)
    p.add_argument("--no-dupes", action="store_true", help="skip the duplicate scan")
    p.add_argument("--json", action="store_true")

    p = add("report", "self-contained machine + models + measurements report", cmd_report)
    p.add_argument("--out", default=None, help="output path (.html or .json)")
    p.add_argument("--json", action="store_true", help="write JSON instead of HTML (prints the path)")
    p.add_argument("--no-doctor", action="store_true", help="skip doctor findings")
    p.add_argument("--full", action="store_true", help="include recommendation checks in doctor")
    p.add_argument("--ctx", type=int, default=None)
    p.add_argument("--kv", default=None)
    p.add_argument("--open", action="store_true", help="open the HTML report in the browser")

    p = add("config", "show or edit configuration", cmd_config, ("cfg",))
    p.add_argument("--json", action="store_true")
    p.add_argument("--init", action="store_true", help="write the default config file")
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="set a key (dot notation, e.g. ram.reserve_mib=2048)")

    p = add("atlas", "print the path of MODEL-ATLAS.html", cmd_atlas)

    p = add("shell", "interactive RAPTOR cockpit prompt", cmd_shell, ("interactive", "cockpit"))

    p = add("setup", "discover models/engines and save to config.json", cmd_setup)
    p.add_argument("--models-dir", default=None, help="explicit models directory to add to model_roots")
    p.add_argument("--engine-dir", default=None, help="explicit llama.cpp engine directory")
    p.add_argument("--yes", action="store_true", help="non-interactive: save discovered config and update PATH")
    p.add_argument("--json", action="store_true", help="output JSON summary")

    p = add("update", "check for or install RAPTOR updates", cmd_update, ("upgrade",))
    p.add_argument("--check", action="store_true", help="only check for updates without installing")
    p.add_argument("--yes", action="store_true", help="apply update without interactive confirmation")
    p.add_argument("--json", action="store_true")

    p = add("tools", "list, inspect, or run built-in & MCP tools", cmd_tools)
    p.add_argument("action", nargs="?", default="list",
                   choices=["list", "schema", "run", "mcp-add", "mcp-remove"])
    p.add_argument("arg", nargs="?", help="tool name or MCP server name")
    p.add_argument("rest", nargs="*", help="JSON args for `run` or command for `mcp-add`")
    p.add_argument("--profile", default=None, help="tool profile (safe, web, dev, all)")
    p.add_argument("--allow-exec", dest="allow_exec", action="store_true")
    p.add_argument("--allow-net", dest="allow_net", action="store_true")
    p.add_argument("--json", action="store_true")

    p = add("connect", "connect external AI harnesses (Hermes, Claude Code, Codex, Cline, OpenCode)", cmd_connect)
    p.add_argument("target", nargs="?", default="list", help="target harness or 'list'")
    p.add_argument("--model", default=None, help="override model name")
    p.add_argument("--port", type=int, default=None, help="override server port")
    p.add_argument("--apply", action="store_true", help="write config file (with .raptor.bak backup)")
    p.add_argument("--project", action="store_true", help="write project-local config where supported")
    p.add_argument("--json", action="store_true")

    p = add("import", "discover or import models from Ollama, LM Studio, HF cache, or local path", cmd_import)
    p.add_argument("source_or_path", nargs="?", default="discover", help="model name, path, or 'discover'")
    p.add_argument("--from", dest="from_source", choices=["auto", "ollama", "lmstudio", "hf", "path"],
                   default="auto", help="external source type")
    p.add_argument("--mode", choices=["link", "copy", "register"], default="link",
                   help="import mode (default link)")
    p.add_argument("--name", default=None, help="alias name for imported model")
    p.add_argument("--dry-run", dest="dry_run", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--json", action="store_true")

    p = add("version", "print version", lambda a, c: (_out(f"raptor {ver} (raptor)"), 0)[1])
    return ap


def main(argv: list[str] | None = None) -> int:
    try:
        from . import updater
        updater.cleanup_old_binary()
    except Exception:  # noqa: BLE001
        pass
    argv = list(sys.argv[1:] if argv is None else argv)
    no_args = not argv
    ap = build_parser()
    # allow `raptor <model>` shorthand: unknown first token that is not a command -> chat with it
    known = {"home", "h", "models", "ls", "list", "scan", "fit", "doctor", "ram", "serve", "stop", "ps", "chat", "c",
             "dashboard", "web", "dash", "app", "gui", "desktop", "engines", "bench", "qualify", "pull", "search", "run", "turbo", "learn", "train", "verify",
             "dedupe",
             "gc", "space", "report", "config", "cfg", "atlas", "shell", "interactive", "cockpit", "setup", "version",
             "update", "upgrade", "tools", "connect", "import",
             "-h", "--help", "--version"}
    if argv and argv[0] not in known and not argv[0].startswith("-"):
        argv = ["chat"] + argv
    if not argv:
        argv = ["home"] if os.environ.get("RAPTOR_CLI") == "1" else ["app"]
    args = ap.parse_args(argv)
    # ensure UTF-8 output on Windows consoles when possible
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    if sys.stdout.isatty():
        tui.enable_vt()
    cfg = load_config()
    fn = getattr(args, "func", cmd_home)
    try:
        rc = fn(args, cfg)
        rc_int = int(rc) if isinstance(rc, int) else 0
        if (
            no_args
            and os.environ.get("RAPTOR_CLI") == "1"
            and sys.stdin and sys.stdin.isatty()
            and sys.stdout and sys.stdout.isatty()
            and os.environ.get("RAPTOR_NO_SHELL") != "1"
        ):
            return cmd_shell(argparse.Namespace(_from_home=True), load_config())
        return rc_int
    except BrokenPipeError:
        return 0
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
