"""llama-server lifecycle: build the launch command from a plan, start, probe, stop.

State lives in ~/.raptor/server.json so `raptor ps`, `raptor stop`, the web
dashboard and the chat all agree on what is running. Logs go to
~/.raptor/logs/server-<port>.log.

New in 2.1: API keys (serve.key), vision projector auto-pairing, --jinja,
--parallel slots, embeddings mode and automatic recovery (drop an unsupported
flag or lower GPU layers/context once the log says why startup failed).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .util import home_dir, read_json, write_json, which
from .config import Config
from .gguf import ModelInfo
from .sysprobe import Profile

IS_WIN = os.name == "nt"

try:
    import psutil  # type: ignore
except Exception:  # pragma: no cover
    psutil = None

_FLAGS_WITH_VALUE = {
    "--load-mode", "--n-cpu-moe", "--parallel", "--mmproj", "--mmproj-url", "--flash-attn",
    "-fa", "-ctk", "-ctv", "--api-key", "--api-key-file", "--jinja", "--chat-template", "--lora",
    "-ot", "--override-tensor", "-b", "--batch-size", "-ub", "--ubatch-size",
    "-t", "--threads", "-tb", "--threads-batch", "--model-draft", "-ngld",
    "--draft-max", "--draft-min", "--draft-p-min",
    "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
    "--prio", "--cache-reuse",
}


def state_path() -> Path:
    return home_dir() / "server.json"


def logs_dir() -> Path:
    p = home_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def key_path() -> Path:
    """Bearer key used by `raptor serve --auth` (compatible with upstream's serve.key idea)."""
    return home_dir() / "serve.key"


def get_serve_key(create: bool = True) -> str:
    """Read the saved serve key, generating one (32 hex chars) when missing."""
    p = key_path()
    try:
        key = p.read_text(encoding="utf-8").strip()
    except OSError:
        key = ""
    if key:
        return key
    if not create:
        return ""
    key = "raptor-" + secrets.token_hex(16)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(key + "\n", encoding="utf-8")
    try:
        if not IS_WIN:
            os.chmod(p, 0o600)
    except OSError:
        pass
    return key


def rotate_serve_key() -> str:
    try:
        key_path().unlink()
    except OSError:
        pass
    return get_serve_key(create=True)


def _kv_choice(kv: str | None) -> str:
    kv = (kv or "q8").lower()
    return {
        "f16": "f16", "q8": "q8_0", "q8_0": "q8_0", "q8_q4": "q8_q4", "q8_0_q4_0": "q8_q4",
        "lowloss": "q8_0", "q4": "q4_0", "q4_0": "q4_0", "q5": "q5_1",
    }.get(kv, "q8_0")


def _kv_pair(kv: str | None) -> tuple[str, str]:
    choice = _kv_choice(kv)
    if choice == "q8_q4":
        return "q8_0", "q4_0"
    return choice, choice


def _strip_flag(cmd: list[str], flag: str) -> list[str]:
    """Remove a generated flag (and its value, for value-taking flags) from argv."""
    out: list[str] = []
    i = 0
    takes_value = flag not in ("--jinja", "--embeddings", "--no-mmap", "--no-warmup", "--mlock", "--cont-batching")
    while i < len(cmd):
        tok = cmd[i]
        if tok == flag:
            i += 1
            if takes_value and i < len(cmd) and not cmd[i].startswith("-"):
                i += 1
            continue
        out.append(tok)
        i += 1
    return out


def build_command(engine_dir: str | Path, plan: dict[str, Any], cfg: Config | None = None,
                  port: int | None = None, host: str | None = None,
                  ctx: int | None = None, extra: list[str] | None = None,
                  api_key: str | None = None, mmproj: str | None = None,
                  embeddings: bool | None = None, parallel: int | None = None,
                  jinja: bool | None = None, vision: bool | None = None,
                  disable_flags: list[str] | set[str] | None = None,
                  lora: list[str] | str | None = None,
                  draft_model: str | None = None) -> list[str]:
    """Full llama-server argv for a plan produced by planner.plan_for_model."""
    server = Path(engine_dir) / ("llama-server.exe" if IS_WIN else "llama-server")
    if not server.is_file():
        # engine_dir may already point at the binary
        cand = Path(engine_dir)
        if cand.is_file():
            server = cand
        else:
            cand2 = cand / "llama-server"
            server = cand2 if cand2.is_file() else server
    port = int(port or (cfg.get("port") if cfg else 8080) or 8080)
    host = host or (cfg.get("host") if cfg else "127.0.0.1") or "127.0.0.1"
    kv_ctk, kv_ctv = _kv_pair(plan.get("kv") or (cfg.get("kv") if cfg else "q8"))
    ctx_val = int(ctx or plan.get("ctx_pick") or 8192)
    cmd: list[str] = [str(server), "-m", str(plan["path"])]
    cmd += ["--host", host, "--port", str(port), "-c", str(ctx_val)]
    placement = plan.get("placement")
    flags_tokens = [tok for f in (plan.get("flags") or []) for tok in str(f).split()]
    extra_set = set(extra or [])
    flash_attn = True if (cfg is None or cfg.get("flash_attn") is None) else bool(cfg.get("flash_attn"))
    if placement in ("gpu", "hybrid", "mmap"):
        layers = plan.get("gpu_layers")
        if layers is None:
            layers = plan.get("total_layers") or 0
        cmd += ["-ngl", str(int(layers))]
        if flash_attn:
            cmd += ["-fa", "on"]
        cmd += ["-ctk", kv_ctk, "-ctv", kv_ctv]
        if "--n-cpu-moe" in flags_tokens and "--n-cpu-moe" not in extra_set:
            i = flags_tokens.index("--n-cpu-moe")
            if i + 1 < len(flags_tokens):
                cmd += ["--n-cpu-moe", str(flags_tokens[i + 1])]
        for idx, tok in enumerate(flags_tokens):
            if tok == "-ot" and "-ot" not in extra_set and idx + 1 < len(flags_tokens):
                cmd += ["-ot", str(flags_tokens[idx + 1])]
        if placement == "mmap":
            cmd += ["--load-mode", "mmap"]
    elif placement in ("cpu", "unsupported"):
        cmd += ["-ngl", "0"]
        if flash_attn:
            cmd += ["-fa", "on"]
        cmd += ["-ctk", kv_ctk, "-ctv", kv_ctv]

    for fflag in ("-t", "-tb", "-b", "-ub", "--prio"):
        if fflag in flags_tokens and fflag not in extra_set and fflag not in cmd:
            i = flags_tokens.index(fflag)
            if i + 1 < len(flags_tokens):
                cmd += [fflag, str(flags_tokens[i + 1])]
    if cfg is not None:
        if "-b" not in cmd and "-b" not in extra_set and cfg.get("batch_size") is not None:
            cmd += ["-b", str(int(cfg.get("batch_size")))]
        if "-ub" not in cmd and "-ub" not in extra_set and cfg.get("ubatch_size") is not None:
            cmd += ["-ub", str(int(cfg.get("ubatch_size")))]
    if "--no-mmap" in flags_tokens and "--no-mmap" not in extra_set and "--no-mmap" not in cmd:
        cmd += ["--no-mmap"]
    if "--cache-reuse" not in extra_set and "--cache-reuse" not in cmd:
        cmd += ["--cache-reuse", "256"]
    if "--no-warmup" not in extra_set and "--no-warmup" not in cmd:
        cmd += ["--no-warmup"]

    # --- serving options
    if jinja is None:
        jinja = bool(cfg.get("jinja", True)) if cfg else True
    if jinja:
        cmd += ["--jinja"]
    if parallel is None:
        parallel = int((cfg.get("parallel") if cfg else 1) or 1)
    parallel = max(1, int(parallel or 1))
    cmd += ["--parallel", str(parallel)]

    use_vision = vision if vision is not None else (bool(cfg.get("vision", True)) if cfg else True)
    if mmproj and use_vision:
        cmd += ["--mmproj", str(mmproj)]
    if embeddings is None:
        embeddings = plan.get("category") == "embedding"
    if embeddings:
        cmd += ["--embeddings"]
    lora_paths: list[str] = []
    if lora:
        lora_paths = [str(x) for x in ([lora] if isinstance(lora, (str, Path)) else list(lora)) if str(x).strip()]
    for lp in lora_paths:
        cmd += ["--lora", lp]
    draft = draft_model if draft_model is not None else (plan.get("draft_model") or (cfg.get("draft_model") if cfg else None))
    if draft:
        cmd += ["--model-draft", str(draft), "-ngld", "99",
                "--spec-draft-n-max", "8", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0.5"]
    if api_key:
        cmd += ["--api-key", api_key]
    if extra:
        cmd += list(extra)
    for flag in (disable_flags or []):
        if flag in cmd:
            cmd = _strip_flag(cmd, flag)
    return cmd


def http_json(url: str, body: dict | None = None, timeout: float = 3.0,
              api_key: str | None = None) -> tuple[int, Any]:
    """GET (body None) or POST JSON. Returns (status, parsed-or-text)."""
    data = None
    headers = {"Accept": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            try:
                return r.status, json.loads(raw)
            except ValueError:
                return r.status, raw
    except urllib.error.HTTPError as e:
        try:
            raw = e.read().decode("utf-8", "replace")
            return e.code, json.loads(raw)
        except Exception:  # noqa: BLE001
            return e.code, ""
    except Exception as e:  # noqa: BLE001
        return 0, str(e)


def healthy(port: int, host: str = "127.0.0.1", timeout: float = 1.2, api_key: str | None = None) -> bool:
    code, _ = http_json(f"http://{host}:{port}/health", timeout=timeout, api_key=api_key)
    return code == 200


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    if psutil is not None:
        try:
            return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except Exception:  # noqa: BLE001
            return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def read_state() -> dict[str, Any]:
    st = read_json(state_path(), {})
    return st if isinstance(st, dict) else {}


def _write_state(st: dict[str, Any]) -> None:
    p = state_path()
    try:
        write_json(p, st)
        if not IS_WIN:
            try:
                os.chmod(p, 0o600)
            except OSError:
                pass
    except OSError:
        pass


def running_state() -> dict[str, Any] | None:
    """State of the managed server if its process is still alive."""
    st = read_state()
    if not st:
        return None
    if st.get("pid") and _pid_alive(st.get("pid")):
        return st
    return None


def wait_ready(port: int, host: str = "127.0.0.1", timeout: float = 240.0, proc: subprocess.Popen | None = None,
               api_key: str | None = None) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc is not None and proc.poll() is not None:
            return False
        if healthy(port, host, 1.0, api_key):
            return True
        time.sleep(0.4)
    return False


# ---------------------------------------------------------------- failure diagnosis

def diagnose_failure(text: str) -> str:
    """Classify why llama-server did not become healthy.

    Returns "flag:<token>" when the log complains about an option, "oom" for
    allocation/device-memory failures, else "unknown".
    """
    raw = text or ""
    low = raw.lower()
    flag_markers = ("unknown argument", "invalid argument", "unrecognised option", "unrecognized option",
                    "unknown option", "invalid option", "not supported", "unsupported", "not recognised",
                    "not recognized", "did you mean")
    if any(k in low for k in flag_markers):
        # prefer a flag mentioned in the same line as the complaint
        for line in raw.splitlines():
            ll = line.lower()
            if any(k in ll for k in flag_markers):
                m = re.search(r"(--?[A-Za-z][A-Za-z0-9_-]*)", line)
                if m:
                    tok = m.group(1)
                    # avoid grabbing the word "error" style tokens; require it to start with '-' and length > 2
                    if len(tok) > 2:
                        return f"flag:{tok}"
                # messages like "error: invalid argument: --foo" are covered above
    # bare "unknown argument: --foo" without the flag on the marker line
    m = re.search(r"(?:unknown|invalid|unrecognized|unrecognised)\s+(?:argument|option|parameter|flag)[:\s]+['\"]?(-{1,2}[A-Za-z][A-Za-z0-9_-]*)", raw, re.I)
    if m:
        return f"flag:{m.group(1)}"
    unsupported_markers = (
        "unknown model architecture",
        "unknown architecture",
        "unsupported model",
        "unsupported quant",
        "unknown tensor type",
        "unknown ggml type",
        "unknown file format",
        "not a gguf",
    )
    if any(k in low for k in unsupported_markers):
        return "unsupported_model"
    oom_markers = ("out of memory", "failed to allocate", "alloc failed", "allocation failed", "unable to allocate",
                   "not enough memory", "cudamalloc", "cuda error: out of memory", "vk_error_out_of_device_memory",
                   "vk::systemerror", "device memory allocation", "insufficient memory", "bad_alloc",
                   "failed to load model", "error loading model")  # last two are OOM-ish; retry lower may help
    if any(k in low for k in oom_markers):
        return "oom"
    return "unknown"


def _failure_summary(reason: str, tail: list[str]) -> str:
    if reason.startswith("flag:"):
        return f"engine rejected option {reason.split(':', 1)[1]}"
    if reason == "unsupported_model":
        for line in reversed(tail):
            t = line.strip()
            low = t.lower()
            if t and any(k in low for k in ("unknown", "unsupported", "architecture", "quant", "tensor")):
                return t[:160]
        return "engine does not support this model architecture or quantization"
    if reason == "oom":
        return "engine ran out of memory while loading"
    for line in reversed(tail):
        t = line.strip()
        low = t.lower()
        if t and any(k in low for k in ("error", "failed", "unknown", "out of memory", "abort", "cannot")):
            return t[:160]
    return "server did not become healthy"


def _auto_mmproj(plan: dict[str, Any]) -> str | None:
    try:
        from .roles import find_mmproj_for_plan
        return find_mmproj_for_plan(plan)
    except Exception:  # noqa: BLE001
        return None


def start(engine_dir: str | Path, plan: dict[str, Any], cfg: Config | None = None,
          port: int | None = None, host: str | None = None, ctx: int | None = None,
          extra: list[str] | None = None, api_key: str | None = None,
          wait: bool = True, timeout: float = 300.0, log: bool = True,
          mmproj: str | None = None, embeddings: bool | None = None,
          parallel: int | None = None, jinja: bool | None = None,
          vision: bool | None = None, resilient: bool = True, max_attempts: int = 3,
          auto_mmproj: bool = True, free_ram: bool | None = None,
          lora: list[str] | str | None = None,
          draft_model: str | None = None) -> dict[str, Any]:
    """Start llama-server in the background. Returns state dict with ok/pid/command/log.

    With wait=True and resilient=True a failed start is diagnosed from the log
    and retried (drop an unsupported flag, or lower GPU layers/context on OOM),
    at most max_attempts launches in total.
    """
    cfg = cfg or Config()
    port = int(port or cfg.get("port") or 8080)
    host = host or cfg.get("host") or "127.0.0.1"
    prev = running_state()
    if prev:
        if healthy(port, host, api_key=prev.get("api_key")):
            return {"ok": True, "already": True, **prev}
        # another server (other port/model) may be running; stop it first
        stop_quiet()
    if not Path(plan.get("path", "")).is_file():
        return {"ok": False, "why": f"model file not found: {plan.get('path')}"}

    # Silent safe RAM clean before a fresh launch (never closes apps; honours ram.allow).
    want_free = bool(cfg.get("free_ram_on_launch", True)) if free_ram is None else bool(free_ram)
    ram_clean: dict[str, Any] | None = None
    if want_free:
        try:
            from . import ramtool
            allow = tuple((cfg.data.get("ram") or {}).get("allow") or [])
            rr = ramtool.clean(mode="safe", dry_run=False, allow=allow, min_mib=16)
            ram_clean = {"ok": bool(rr.get("ok", False)), "gain_mib": rr.get("gain_mib"), "mode": "safe"}
        except Exception:  # noqa: BLE001
            ram_clean = None

    use_vision = bool(vision if vision is not None else cfg.get("vision", True))
    if mmproj is None and use_vision and auto_mmproj:
        mmproj = _auto_mmproj(plan)
    if not use_vision:
        mmproj = None

    cur_plan = dict(plan)
    cur_ctx = int(ctx or plan.get("ctx_pick") or 8192)
    cur_draft = draft_model if draft_model is not None else (cur_plan.get("draft_model") or (cfg.get("draft_model") if cfg else None))
    disable: set[str] = set()
    recovery: list[str] = []
    attempts = max(1, int(max_attempts)) if resilient else 1
    log_file = logs_dir() / f"server-{port}.log"
    st: dict[str, Any] = {}

    for attempt in range(attempts):
        cmd = build_command(engine_dir, cur_plan, cfg, port, host, cur_ctx, extra, api_key,
                            mmproj=mmproj, embeddings=embeddings, parallel=parallel, jinja=jinja,
                            vision=use_vision, disable_flags=disable, lora=lora, draft_model=cur_draft or "")
        env = os.environ.copy()
        env["PATH"] = str(Path(engine_dir)) + os.pathsep + env.get("PATH", "") if Path(engine_dir).is_dir() else env.get("PATH", "")
        if not IS_WIN:
            ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = str(Path(engine_dir)) + (os.pathsep + ld if ld else "")
        creation = 0
        if IS_WIN:
            creation = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        try:
            f = open(log_file, "w", encoding="utf-8", errors="replace") if log else subprocess.DEVNULL
        except OSError:
            f = subprocess.DEVNULL
        try:
            proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                    env=env, cwd=str(Path(engine_dir).resolve().parent) if Path(engine_dir).is_file() else str(Path(engine_dir)),
                                    creationflags=creation if IS_WIN else 0, start_new_session=not IS_WIN)
        except Exception as e:  # noqa: BLE001
            if f is not subprocess.DEVNULL:
                f.close()
            return {"ok": False, "why": f"could not start llama-server: {e}", "command": cmd}
        finally:
            if log and f is not subprocess.DEVNULL:
                try:
                    f.close()
                except OSError:
                    pass

        par = int(parallel if parallel is not None else (cfg.get("parallel") or 1) or 1)
        emb = embeddings if embeddings is not None else (cur_plan.get("category") == "embedding")
        st = {
            "ok": True, "pid": proc.pid, "port": port, "host": host, "started_at": time.time(),
            "model": cur_plan.get("model"), "model_path": cur_plan.get("path"),
            "placement": cur_plan.get("placement"), "gpu_layers": cur_plan.get("gpu_layers"),
            "ctx": cur_ctx, "kv": cur_plan.get("kv"),
            "command": cmd, "log": str(log_file), "api_key": api_key or None, "api_key_set": bool(api_key),
            "parallel": par, "embeddings": bool(emb), "mmproj": str(mmproj) if mmproj else None,
            "url": f"http://{host}:{port}", "recovery": list(recovery), "attempts": attempt + 1,
            "ram_clean": ram_clean, "lora": ([lora] if isinstance(lora, str) else list(lora or [])),
        }
        _write_state(st)
        if not wait:
            return st

        ok = wait_ready(port, host, timeout, proc, api_key)
        if ok:
            st["ready"] = True
            st["healthy"] = True
            _write_state(st)
            return st

        tail = tail_log(str(log_file), 30) if log else []
        reason = diagnose_failure("\n".join(tail))
        st["ready"] = False
        st["healthy"] = False
        st["failure"] = reason
        st["log_tail"] = tail[-12:]

        changed = False
        if attempt + 1 < attempts and reason.startswith("flag:"):
            flag = reason.split(":", 1)[1]
            if flag not in disable:
                disable.add(flag)
                recovery.append(f"retried without {flag}")
                changed = True
        elif attempt + 1 < attempts and reason == "oom":
            if cur_draft:
                cur_draft = ""
                cur_plan["draft_model"] = None
                recovery.append("dropped draft_model")
                changed = True
            else:
                gl = cur_plan.get("gpu_layers") or 0
                if gl > 0 and cur_plan.get("placement") in ("gpu", "hybrid", "mmap"):
                    nl = max(0, int(gl * 0.7))
                    if nl >= gl:
                        nl = gl - 1
                    if nl != gl:
                        cur_plan["gpu_layers"] = nl
                        recovery.append(f"reduced GPU layers to {nl}")
                        changed = True
                nctx = max(512, int(cur_ctx * 0.75))
                if nctx < cur_ctx:
                    cur_ctx = nctx
                    recovery.append(f"reduced context to {nctx}")
                    changed = True
        if changed:
            stop_quiet()
            continue

        st["ok"] = False
        st["why"] = _failure_summary(reason, tail)
        st["log"] = str(log_file)
        st["recovery"] = list(recovery)
        stop_quiet()
        return st
    return st


def stop(port: int | None = None, timeout: float = 8.0) -> dict[str, Any]:
    """Stop the managed server (graceful terminate, then kill)."""
    st = read_state()
    if not st:
        return {"ok": True, "stopped": False, "why": "no server state"}
    pid = st.get("pid")
    if not _pid_alive(pid):
        try:
            state_path().unlink()
        except OSError:
            pass
        return {"ok": True, "stopped": False, "why": "not running"}
    ok = _terminate_tree(pid, timeout)
    try:
        state_path().unlink()
    except OSError:
        pass
    return {"ok": ok, "stopped": ok, "pid": pid}


def stop_quiet() -> None:
    try:
        st = read_state()
        pid = st.get("pid") if st else None
        if pid and _pid_alive(pid):
            _terminate_tree(pid, 6.0)
        try:
            state_path().unlink()
        except OSError:
            pass
    except Exception:  # noqa: BLE001
        pass


def _terminate_tree(pid: int, timeout: float = 8.0) -> bool:
    procs = []
    if psutil is not None:
        try:
            p = psutil.Process(pid)
            procs = [p] + p.children(recursive=True)
        except Exception:  # noqa: BLE001
            procs = []
        for q in procs:
            try:
                q.terminate()
            except Exception:  # noqa: BLE001
                pass
        try:
            psutil.wait_procs(procs, timeout=timeout)
        except Exception:  # noqa: BLE001
            pass
        for q in procs:
            try:
                if q.is_running():
                    q.kill()
            except Exception:  # noqa: BLE001
                pass
        return not _pid_alive(pid)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass
    t0 = time.time()
    while time.time() - t0 < timeout:
        if not _pid_alive(pid):
            return True
        time.sleep(0.2)
    try:
        if IS_WIN:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True, timeout=10,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        else:
            os.kill(pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    return not _pid_alive(pid)


def tail_log(path: str, n: int = 25) -> list[str]:
    try:
        lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except OSError:
        return []


def server_props(st: dict[str, Any] | None = None) -> dict[str, Any]:
    """Ask the running server for /props (model facts, context)."""
    st = st or running_state()
    if not st:
        return {}
    code, data = http_json(f"http://{st['host']}:{st['port']}/props", timeout=2.5, api_key=st.get("api_key"))
    return data if code == 200 and isinstance(data, dict) else {}


def status() -> dict[str, Any]:
    """Current managed server status; safe to call from the dashboard (never returns the API key)."""
    st = read_state()
    if not st:
        return {"running": False}
    alive = bool(st.get("pid") and _pid_alive(st.get("pid")))
    port = int(st.get("port") or 8080)
    host = st.get("host") or "127.0.0.1"
    up = healthy(port, host, api_key=st.get("api_key")) if alive else False
    return {
        "running": alive, "healthy": up, "pid": st.get("pid"), "port": port, "host": host,
        "model": st.get("model"), "model_path": st.get("model_path"), "placement": st.get("placement"),
        "gpu_layers": st.get("gpu_layers"), "ctx": st.get("ctx"), "kv": st.get("kv"),
        "parallel": st.get("parallel", 1), "embeddings": bool(st.get("embeddings")),
        "mmproj": st.get("mmproj"), "recovery": st.get("recovery") or [],
        "started_at": st.get("started_at"),
        "uptime_s": round(time.time() - float(st.get("started_at") or time.time()), 0),
        "url": st.get("url"), "log": st.get("log"), "api_key_set": bool(st.get("api_key")),
    }
