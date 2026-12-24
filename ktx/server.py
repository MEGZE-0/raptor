"""llama-server lifecycle: build the launch command from a plan, start, probe, stop.

State lives in ~/.kinetrex-super/server.json so `ktx ps`, `ktx stop`, the web
dashboard and the chat all agree on what is running. Logs go to
~/.kinetrex-super/logs/server-<port>.log.
"""
from __future__ import annotations

import json
import os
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


def state_path() -> Path:
    return home_dir() / "server.json"


def logs_dir() -> Path:
    p = home_dir() / "logs"
    p.mkdir(parents=True, exist_ok=True)
    return p


def _kv_choice(kv: str | None) -> str:
    kv = (kv or "q8").lower()
    return {"f16": "f16", "q8": "q8_0", "q8_0": "q8_0", "lowloss": "q8_0", "q4": "q4_0", "q5": "q5_1"}.get(kv, "q8_0")


def build_command(engine_dir: str | Path, plan: dict[str, Any], cfg: Config | None = None,
                  port: int | None = None, host: str | None = None,
                  ctx: int | None = None, extra: list[str] | None = None,
                  api_key: str | None = None) -> list[str]:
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
    kv = _kv_choice(plan.get("kv") or (cfg.get("kv") if cfg else "q8"))
    ctx_val = int(ctx or plan.get("ctx_pick") or 8192)
    cmd: list[str] = [str(server), "-m", str(plan["path"])]
    cmd += ["--host", host, "--port", str(port), "-c", str(ctx_val)]
    placement = plan.get("placement")
    if placement in ("gpu", "hybrid", "mmap"):
        layers = plan.get("gpu_layers")
        if layers is None:
            layers = plan.get("total_layers") or 0
        cmd += ["-ngl", str(int(layers))]
        cmd += ["-fa", "on", "-ctk", kv, "-ctv", kv]
        # --n-cpu-moe for MoE hybrid/mmap placement (flags are joined "FLAG VALUE" strings)
        flags_tokens = [tok for f in (plan.get("flags") or []) for tok in str(f).split()]
        if "--n-cpu-moe" in flags_tokens:
            i = flags_tokens.index("--n-cpu-moe")
            if i + 1 < len(flags_tokens):
                cmd += ["--n-cpu-moe", str(flags_tokens[i + 1])]
        if placement == "mmap":
            cmd += ["--load-mode", "mmap"]
    elif placement in ("cpu", "unsupported"):
        cmd += ["-ngl", "0", "-fa", "on", "-ctk", kv, "-ctv", kv]
    if api_key:
        cmd += ["--api-key", api_key]
    if extra:
        cmd += list(extra)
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


def start(engine_dir: str | Path, plan: dict[str, Any], cfg: Config | None = None,
          port: int | None = None, host: str | None = None, ctx: int | None = None,
          extra: list[str] | None = None, api_key: str | None = None,
          wait: bool = True, timeout: float = 300.0, log: bool = True) -> dict[str, Any]:
    """Start llama-server in the background. Returns state dict with ok/pid/command/log."""
    cfg = cfg or Config()
    port = int(port or cfg.get("port") or 8080)
    host = host or cfg.get("host") or "127.0.0.1"
    prev = running_state()
    if prev:
        if healthy(port, host):
            return {"ok": True, "already": True, **prev}
        # another server for another port may be running; stop it first
        stop_quiet()
    if not Path(plan.get("path", "")).is_file():
        return {"ok": False, "why": f"model file not found: {plan.get('path')}"}
    cmd = build_command(engine_dir, plan, cfg, port, host, ctx, extra, api_key)
    log_file = logs_dir() / f"server-{port}.log"
    env = os.environ.copy()
    env["PATH"] = str(Path(engine_dir)) + os.pathsep + env.get("PATH", "") if Path(engine_dir).is_dir() else env.get("PATH", "")
    if not IS_WIN:
        ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = str(Path(engine_dir)) + (os.pathsep + ld if ld else "")
    creation = 0
    if IS_WIN:
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    f = open(log_file, "w", encoding="utf-8", errors="replace") if log else subprocess.DEVNULL
    try:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                env=env, cwd=str(Path(engine_dir).resolve().parent) if Path(engine_dir).is_file() else str(Path(engine_dir)),
                                creationflags=creation if IS_WIN else 0, start_new_session=not IS_WIN)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "why": f"could not start llama-server: {e}", "command": cmd}
    finally:
        if log and f is not subprocess.DEVNULL:
            f.close()
    st: dict[str, Any] = {
        "ok": True, "pid": proc.pid, "port": port, "host": host, "started_at": time.time(),
        "model": plan.get("model"), "model_path": plan.get("path"), "placement": plan.get("placement"),
        "ctx": int(ctx or plan.get("ctx_pick") or 8192), "kv": plan.get("kv"),
        "command": cmd, "log": str(log_file), "api_key": bool(api_key),
        "url": f"http://{host}:{port}",
    }
    try:
        write_json(state_path(), st)
    except OSError:
        pass
    if wait:
        ok = wait_ready(port, host, timeout, proc, api_key)
        st["ready"] = ok
        st["healthy"] = ok
        if not ok:
            st["ok"] = False
            try:
                st["log_tail"] = tail_log(str(log_file), 12)
            except Exception:  # noqa: BLE001
                pass
            stop_quiet()
        else:
            try:
                write_json(state_path(), st)
            except OSError:
                pass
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
        os.kill(pid, signal.SIGTERM if not IS_WIN else signal.SIGTERM)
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
    code, data = http_json(f"http://{st['host']}:{st['port']}/props", timeout=2.5)
    return data if code == 200 and isinstance(data, dict) else {}


def status() -> dict[str, Any]:
    """Current managed server status; safe to call from the dashboard."""
    st = read_state()
    if not st:
        return {"running": False}
    alive = bool(st.get("pid") and _pid_alive(st.get("pid")))
    port = int(st.get("port") or 8080)
    host = st.get("host") or "127.0.0.1"
    up = healthy(port, host) if alive else False
    return {
        "running": alive, "healthy": up, "pid": st.get("pid"), "port": port, "host": host,
        "model": st.get("model"), "model_path": st.get("model_path"), "placement": st.get("placement"),
        "ctx": st.get("ctx"), "kv": st.get("kv"), "started_at": st.get("started_at"),
        "uptime_s": round(time.time() - float(st.get("started_at") or time.time()), 0),
        "url": st.get("url"), "log": st.get("log"), "api_key_set": bool(st.get("api_key")),
    }
