"""Built-in tool runner, workspace-jailed tools, MCP stdio client, and small-model JSON repair.

Stdlib only. Designed for local tool-calling loops with small quantized models.
"""
from __future__ import annotations

import ast
import ipaddress
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable


@dataclass
class ToolContext:
    workspace: Path = field(default_factory=Path.cwd)
    allow_exec: bool = False
    allow_net: bool = False
    max_output_chars: int = 12000
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        self.workspace = Path(self.workspace).expanduser().resolve()
        self.max_output_chars = max(256, int(self.max_output_chars))
        self.timeout_s = max(0.5, float(self.timeout_s))


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    risk: str
    handler: Callable[[dict[str, Any], ToolContext], dict[str, Any]]


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[truncated {len(text) - limit} chars]"


def _jail_path(raw_path: str | Path, workspace: Path) -> Path:
    """Resolve `raw_path` inside `workspace`, raising ValueError on escape."""
    ws = workspace.resolve()
    p = Path(raw_path)
    cand = p.resolve() if p.is_absolute() else (ws / p).resolve()
    if cand != ws and not cand.is_relative_to(ws):
        raise ValueError(f"path escapes workspace: {raw_path}")
    return cand


# ---------------------------------------------------------------- built-in tool handlers

def _tool_read_file(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    raw_path = args.get("path")
    if not raw_path or not isinstance(raw_path, str):
        return {"ok": False, "error": "missing required string argument: path"}
    try:
        target = _jail_path(raw_path, ctx.workspace)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    if not target.exists():
        return {"ok": False, "error": f"file not found: {raw_path}"}
    if not target.is_file():
        return {"ok": False, "error": f"not a file: {raw_path}"}
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        return {"ok": False, "error": str(e)}
    start = args.get("start_line")
    end = args.get("end_line")
    if start is not None or end is not None:
        lines = text.splitlines()
        s_idx = max(1, int(start or 1)) - 1
        e_idx = int(end) if end is not None else len(lines)
        text = "\n".join(lines[s_idx:e_idx])
    rel = str(target.relative_to(ctx.workspace))
    return {"ok": True, "path": rel, "content": _truncate(text, ctx.max_output_chars)}


def _tool_list_dir(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    raw_path = args.get("path") or "."
    max_entries = max(1, min(1000, int(args.get("max_entries") or 200)))
    try:
        target = _jail_path(str(raw_path), ctx.workspace)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    if not target.is_dir():
        return {"ok": False, "error": f"not a directory: {raw_path}"}
    entries: list[dict[str, Any]] = []
    try:
        for item in sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
            if len(entries) >= max_entries:
                break
            entries.append({
                "name": item.name,
                "type": "dir" if item.is_dir() else "file",
                "size": item.stat().st_size if item.is_file() else None,
            })
    except OSError as e:
        return {"ok": False, "error": str(e)}
    rel = "." if target == ctx.workspace else str(target.relative_to(ctx.workspace))
    return {"ok": True, "path": rel, "entries": entries}


_SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".pytest_cache"}


def _tool_search_files(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    pattern = args.get("pattern") or args.get("query")
    if not pattern or not isinstance(pattern, str):
        return {"ok": False, "error": "missing required string argument: pattern"}
    raw_path = args.get("path") or "."
    max_results = max(1, min(200, int(args.get("max_results") or 50)))
    try:
        root = _jail_path(str(raw_path), ctx.workspace)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    if not root.exists():
        return {"ok": False, "error": f"path not found: {raw_path}"}
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)

    matches: list[dict[str, Any]] = []
    files = [root] if root.is_file() else []
    if root.is_dir():
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in sorted(dirnames) if d not in _SKIP_DIRS]
            for fn in sorted(filenames):
                files.append(Path(dirpath) / fn)

    for fpath in files:
        if len(matches) >= max_results:
            break
        try:
            resolved = fpath.resolve()
            if not resolved.is_relative_to(ctx.workspace):
                continue
            if resolved.stat().st_size > 1_048_576:
                continue
            raw = resolved.read_bytes()
            if b"\x00" in raw[:4096]:
                continue
            text = raw.decode("utf-8", errors="replace")
        except OSError:
            continue
        rel = str(resolved.relative_to(ctx.workspace))
        for lineno, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                matches.append({"path": rel, "line": lineno, "text": line[:240]})
                if len(matches) >= max_results:
                    break
    return {"ok": True, "pattern": pattern, "matches": matches}


def _tool_system_info(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    from . import ramtool, sysprobe
    prof = sysprobe.probe(ctx.workspace)
    ram = ramtool.status()
    gpus = [
        {
            "name": g.name,
            "vendor": getattr(g, "vendor", "unknown"),
            "vram_mb": getattr(g, "vram_mb", None),
            "free_mb": getattr(g, "free_mb", None),
            "unified": getattr(g, "unified", False),
        }
        for g in (getattr(prof, "gpus", None) or [])
    ]
    return {
        "ok": True,
        "os": f"{prof.os_name} {prof.os_version}",
        "arch": prof.arch,
        "cpu": prof.cpu_name,
        "cpu_cores": prof.cpu_cores,
        "cpu_threads": prof.cpu_threads,
        "ram_total_mb": prof.ram_total_mb,
        "ram_available_mb": prof.ram_available_mb,
        "ram_status": ram,
        "gpus": gpus,
        "disk_free_gb": prof.disk_free_gb,
    }


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_public_url(url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    host = parsed.hostname
    if not host:
        raise ValueError("URL missing hostname")
    lower = host.lower().rstrip(".")
    if lower in ("localhost", "localhost.localdomain") or lower.endswith((".local", ".internal")):
        raise ValueError(f"blocked private/local host: {host}")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        ipaddress.ip_address(host)
        if _is_forbidden_ip(host):
            raise ValueError(f"blocked non-public IP: {host}")
        return host, port
    except ValueError as exc:
        if "blocked non-public IP" in str(exc):
            raise
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"DNS resolution failed for {host}: {e}") from e
    if not infos:
        raise ValueError(f"no addresses resolved for {host}")
    for info in infos:
        addr = info[4][0]
        if _is_forbidden_ip(addr):
            raise ValueError(f"blocked resolved non-public IP {addr} for {host}")
    return host, port


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _validate_public_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)


def _unwrap_ddg_url(href: str) -> str:
    raw = (href or "").strip()
    if not raw:
        return ""
    if raw.startswith("//"):
        raw = "https:" + raw
    elif raw.startswith("/"):
        raw = "https://duckduckgo.com" + raw
    parsed = urllib.parse.urlparse(raw)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = urllib.parse.parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return uddg[0]
    return raw


class _DDGHTMLParser(HTMLParser):
    """Extract (title, url, snippet) tuples from DuckDuckGo HTML search results."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title = False
        self._title_depth = 0
        self._title_parts: list[str] = []
        self._current_url = ""
        self._in_snippet = False
        self._snippet_depth = 0
        self._snippet_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        cls = (attr_map.get("class") or "").split()
        if tag == "a" and "result__a" in cls:
            self._in_title = True
            self._title_depth = 1
            self._title_parts = []
            self._current_url = _unwrap_ddg_url(attr_map.get("href") or "")
            return
        if self._in_title:
            self._title_depth += 1
        if "result__snippet" in cls:
            self._in_snippet = True
            self._snippet_depth = 1
            self._snippet_parts = []
            return
        if self._in_snippet:
            self._snippet_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._in_title:
            self._title_depth -= 1
            if self._title_depth <= 0:
                title = " ".join("".join(self._title_parts).split())
                url = self._current_url
                self._in_title = False
                self._title_parts = []
                self._current_url = ""
                if title and url:
                    self.results.append({"title": title, "url": url, "snippet": ""})
        if self._in_snippet:
            self._snippet_depth -= 1
            if self._snippet_depth <= 0:
                snippet = " ".join("".join(self._snippet_parts).split())
                self._in_snippet = False
                self._snippet_parts = []
                if self.results and not self.results[-1]["snippet"]:
                    self.results[-1]["snippet"] = snippet

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)


def _ddg_instant_answer(query: str, max_results: int, timeout: float) -> list[dict[str, str]]:
    api_url = (
        "https://api.duckduckgo.com/?q="
        + urllib.parse.quote_plus(query)
        + "&format=json&no_html=1"
    )
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": _BROWSER_UA, "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
    if not isinstance(data, dict):
        return []
    results: list[dict[str, str]] = []
    abstract = (data.get("AbstractText") or "").strip()
    if abstract:
        results.append({
            "title": (data.get("Heading") or query).strip(),
            "url": (data.get("AbstractURL") or "").strip(),
            "snippet": abstract,
        })
    answer = (data.get("Answer") or data.get("Definition") or "").strip()
    if answer and len(results) < max_results:
        results.append({
            "title": (data.get("Heading") or query).strip(),
            "url": (data.get("AbstractURL") or data.get("DefinitionURL") or "").strip(),
            "snippet": answer,
        })
    for item in data.get("Results") or []:
        if len(results) >= max_results:
            break
        if isinstance(item, dict) and item.get("FirstURL"):
            text = (item.get("Text") or "").strip()
            results.append({
                "title": text[:80] or item["FirstURL"],
                "url": item["FirstURL"],
                "snippet": text,
            })

    def _collect_topics(topics: list[Any]) -> None:
        for topic in topics:
            if len(results) >= max_results:
                return
            if not isinstance(topic, dict):
                continue
            if isinstance(topic.get("Topics"), list):
                _collect_topics(topic["Topics"])
            elif topic.get("FirstURL") and topic.get("Text"):
                text = str(topic["Text"]).strip()
                results.append({
                    "title": text.split(" - ", 1)[0][:80] or str(topic["FirstURL"]),
                    "url": str(topic["FirstURL"]),
                    "snippet": text,
                })

    _collect_topics(data.get("RelatedTopics") or [])
    return results[:max_results]


def web_search(query: str, max_results: int = 5, *, timeout: float = 15.0) -> dict[str, Any]:
    """Search the live web via DuckDuckGo HTML with Instant Answer JSON fallback."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "missing required string argument: query"}
    limit = max(1, min(20, int(max_results or 5)))
    html_url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(q)}"
    req = urllib.request.Request(
        html_url,
        headers={
            "User-Agent": _BROWSER_UA,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        },
    )
    html_err: Exception | None = None
    results: list[dict[str, str]] = []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read(512_000).decode("utf-8", errors="replace")
        parser = _DDGHTMLParser()
        parser.feed(body)
        parser.close()
        results = parser.results[:limit]
    except Exception as e:  # noqa: BLE001
        html_err = e

    if not results:
        try:
            results = _ddg_instant_answer(q, limit, timeout)
        except Exception as e:  # noqa: BLE001
            err_msg = str(html_err or e)
            return {"ok": False, "query": q, "error": err_msg}

    return {"ok": True, "query": q, "results": results[:limit]}


def _tool_web_search(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if not ctx.allow_net:
        return {"ok": False, "error": "network access disabled (allow_net=False)"}
    query = args.get("query")
    if not query or not isinstance(query, str):
        return {"ok": False, "error": "missing required string argument: query"}
    max_results = int(args.get("max_results") or 5)
    return web_search(query, max_results=max_results, timeout=ctx.timeout_s)


def _tool_web_fetch(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if not ctx.allow_net:
        return {"ok": False, "error": "network access disabled (allow_net=False)"}
    url = args.get("url")
    if not url or not isinstance(url, str):
        return {"ok": False, "error": "missing required string argument: url"}
    try:
        _validate_public_url(url)
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    max_chars = min(ctx.max_output_chars, int(args.get("max_chars") or ctx.max_output_chars))
    opener = urllib.request.build_opener(_SafeRedirectHandler)
    req = urllib.request.Request(url, headers={"User-Agent": "RAPTOR-Tool/1.0"})
    try:
        with opener.open(req, timeout=ctx.timeout_s) as resp:
            raw = resp.read(max_chars * 4)
            text = raw.decode("utf-8", errors="replace")
            return {
                "ok": True,
                "url": resp.geturl(),
                "status": getattr(resp, "status", 200),
                "content": _truncate(text, max_chars),
            }
    except urllib.error.HTTPError as e:
        return {"ok": False, "error": f"HTTP {e.code}: {e.reason}"}
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


def _tool_run_python(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if not ctx.allow_exec:
        return {"ok": False, "error": "execution disabled (allow_exec=False)"}
    code = args.get("code")
    if not code or not isinstance(code, str):
        return {"ok": False, "error": "missing required string argument: code"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(ctx.workspace),
            capture_output=True,
            text=True,
            timeout=ctx.timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": _truncate(proc.stdout or "", ctx.max_output_chars),
            "stderr": _truncate(proc.stderr or "", ctx.max_output_chars),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"python execution timed out after {ctx.timeout_s}s"}
    except OSError as e:
        return {"ok": False, "error": str(e)}


def _tool_run_shell(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
    if not ctx.allow_exec:
        return {"ok": False, "error": "execution disabled (allow_exec=False)"}
    command = args.get("command") or args.get("cmd")
    if not command or not isinstance(command, str):
        return {"ok": False, "error": "missing required string argument: command"}
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(ctx.workspace),
            capture_output=True,
            text=True,
            timeout=ctx.timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": _truncate(proc.stdout or "", ctx.max_output_chars),
            "stderr": _truncate(proc.stderr or "", ctx.max_output_chars),
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"shell command timed out after {ctx.timeout_s}s"}
    except OSError as e:
        return {"ok": False, "error": str(e)}


BUILTIN_TOOLS: dict[str, ToolSpec] = {
    "read_file": ToolSpec(
        name="read_file",
        description="Read a UTF-8 text file inside the workspace.",
        parameters_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative or workspace-contained file path."},
                "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                "end_line": {"type": "integer", "description": "Optional 1-based inclusive end line."},
            },
            "required": ["path"],
        },
        risk="read",
        handler=_tool_read_file,
    ),
    "list_dir": ToolSpec(
        name="list_dir",
        description="List files and subdirectories in a workspace directory.",
        parameters_schema={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path (default '.')."},
                "max_entries": {"type": "integer", "description": "Maximum entries to return."},
            },
        },
        risk="read",
        handler=_tool_list_dir,
    ),
    "search_files": ToolSpec(
        name="search_files",
        description="Search for a regex or text pattern across files in the workspace.",
        parameters_schema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regex or substring to search for."},
                "path": {"type": "string", "description": "Subdirectory or file to search (default '.')."},
                "max_results": {"type": "integer", "description": "Maximum matches to return."},
            },
            "required": ["pattern"],
        },
        risk="read",
        handler=_tool_search_files,
    ),
    "system_info": ToolSpec(
        name="system_info",
        description="Inspect host CPU, RAM, GPU VRAM, and disk availability.",
        parameters_schema={"type": "object", "properties": {}},
        risk="read",
        handler=_tool_system_info,
    ),
    "web_search": ToolSpec(
        name="web_search",
        description="Search the live web using DuckDuckGo and return titles, URLs, and snippets (requires allow_net).",
        parameters_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string."},
                "max_results": {"type": "integer", "description": "Maximum results to return (default 5)."},
            },
            "required": ["query"],
        },
        risk="net",
        handler=_tool_web_search,
    ),
    "web_fetch": ToolSpec(
        name="web_fetch",
        description="Fetch a public HTTP/HTTPS URL (blocks private/loopback IPs; requires allow_net).",
        parameters_schema={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Public http:// or https:// URL."},
                "max_chars": {"type": "integer", "description": "Optional max characters to return."},
            },
            "required": ["url"],
        },
        risk="net",
        handler=_tool_web_fetch,
    ),
    "run_python": ToolSpec(
        name="run_python",
        description="Execute a Python snippet in the workspace (requires allow_exec).",
        parameters_schema={
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to execute."},
            },
            "required": ["code"],
        },
        risk="exec",
        handler=_tool_run_python,
    ),
    "run_shell": ToolSpec(
        name="run_shell",
        description="Execute a shell command in the workspace (requires allow_exec).",
        parameters_schema={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to run."},
            },
            "required": ["command"],
        },
        risk="exec",
        handler=_tool_run_shell,
    ),
}

PROFILES: dict[str, tuple[str, ...]] = {
    "safe": ("read_file", "list_dir", "search_files", "system_info"),
    "smart": ("read_file", "list_dir", "search_files", "system_info", "web_search", "web_fetch"),
    "web": ("read_file", "list_dir", "search_files", "system_info", "web_search", "web_fetch"),
    "dev": ("read_file", "list_dir", "search_files", "system_info", "run_python", "run_shell"),
    "all": tuple(BUILTIN_TOOLS.keys()),
}


# ---------------------------------------------------------------- MCP stdio JSON-RPC 2.0 client

class MCPClient:
    """Minimal stdio JSON-RPC 2.0 client for MCP servers."""

    def __init__(self, command: list[str] | str, *, env: dict[str, str] | None = None,
                 timeout: float = 15.0):
        self.command = shlex.split(command) if isinstance(command, str) else list(command)
        self.env = env
        self.timeout = float(timeout)
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1

    def __enter__(self) -> "MCPClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def start(self) -> None:
        if self._proc is not None:
            return
        merged_env = os.environ.copy()
        if self.env:
            merged_env.update(self.env)
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=merged_env,
        )

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=2.0)
        except Exception:  # noqa: BLE001
            try:
                self._proc.kill()
            except OSError:
                pass
        self._proc = None

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        msg: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr = self._proc.stderr.read() if self._proc.stderr else ""
                raise RuntimeError(f"MCP server closed stdout ({method}): {stderr[:300]}")
            line = line.strip()
            if not line:
                continue
            try:
                resp = json.loads(line)
            except ValueError:
                continue
            if not isinstance(resp, dict) or resp.get("id") != req_id:
                continue
            if "error" in resp and resp["error"] is not None:
                raise RuntimeError(f"MCP error in {method}: {resp['error']}")
            return resp.get("result") or {}

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if self._proc is None or self._proc.stdin is None:
            return
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._proc.stdin.write(json.dumps(msg) + "\n")
        self._proc.stdin.flush()

    def initialize(self) -> dict[str, Any]:
        res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "raptor", "version": "2.4.0"},
            },
        )
        self._notify("notifications/initialized")
        return res

    def tools_list(self) -> list[dict[str, Any]]:
        res = self._rpc("tools/list", {})
        tools = res.get("tools") or []
        return [t for t in tools if isinstance(t, dict)]

    def tools_call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments or {}})


def _cfg_dict(cfg: Any) -> dict[str, Any]:
    if cfg is None:
        return {}
    if hasattr(cfg, "data") and isinstance(cfg.data, dict):
        return cfg.data
    if isinstance(cfg, dict):
        return cfg
    return {}


def add_mcp_server(name: str, cmd: list[str] | str, cfg: Any) -> dict[str, Any]:
    """Register an MCP stdio server in `cfg` and save if supported."""
    data = cfg.data if hasattr(cfg, "data") else cfg
    servers = data.setdefault("mcp_servers", {})
    cmd_list = shlex.split(cmd) if isinstance(cmd, str) else list(cmd)
    servers[name] = {"command": cmd_list}
    if hasattr(cfg, "save"):
        cfg.save()
    return {"ok": True, "name": name, "command": cmd_list}


def remove_mcp_server(name: str, cfg: Any) -> dict[str, Any]:
    """Remove an MCP stdio server from `cfg` and save if supported."""
    data = cfg.data if hasattr(cfg, "data") else cfg
    servers = data.get("mcp_servers")
    removed = bool(isinstance(servers, dict) and servers.pop(name, None) is not None)
    if removed and hasattr(cfg, "save"):
        cfg.save()
    return {"ok": True, "name": name, "removed": removed}


def _mcp_tool_specs(cfg: Any) -> list[ToolSpec]:
    servers = _cfg_dict(cfg).get("mcp_servers") or {}
    if not isinstance(servers, dict):
        return []
    specs: list[ToolSpec] = []
    for srv_name, entry in servers.items():
        if not isinstance(entry, dict) or not entry.get("command"):
            continue
        cmd = entry["command"]
        try:
            with MCPClient(cmd) as client:
                client.initialize()
                for t in client.tools_list():
                    t_name = str(t.get("name") or "")
                    if not t_name:
                        continue
                    full_name = f"mcp_{srv_name}_{t_name}"

                    def _make_handler(command_ref=cmd, remote_name=t_name):
                        def _handler(args: dict[str, Any], ctx: ToolContext) -> dict[str, Any]:
                            with MCPClient(command_ref, timeout=ctx.timeout_s) as c:
                                c.initialize()
                                res = c.tools_call(remote_name, args)
                                return {"ok": True, "result": res}
                        return _handler

                    specs.append(ToolSpec(
                        name=full_name,
                        description=str(t.get("description") or f"MCP tool {t_name} on {srv_name}"),
                        parameters_schema=t.get("inputSchema") or {"type": "object", "properties": {}},
                        risk="mcp",
                        handler=_make_handler(),
                    ))
        except Exception:  # noqa: BLE001
            continue
    return specs


# ---------------------------------------------------------------- registry & execution

def list_tools(profile: str = "all", cfg: Any = None) -> list[ToolSpec]:
    """Return ToolSpecs matching `profile` ('safe', 'smart', 'web', 'dev', 'all', or comma-separated names)."""
    p = (profile or "").strip()
    if not p or p.lower() == "none":
        return []
    low = p.lower()
    if low in PROFILES:
        specs = [BUILTIN_TOOLS[n] for n in PROFILES[low]]
        if low == "all" and cfg is not None:
            specs.extend(_mcp_tool_specs(cfg))
        return specs

    wanted = [part.strip() for part in p.split(",") if part.strip()]
    all_map = dict(BUILTIN_TOOLS)
    if cfg is not None:
        for spec in _mcp_tool_specs(cfg):
            all_map[spec.name] = spec
    return [all_map[n] for n in wanted if n in all_map]


def tools_schema(profile: str = "safe", cfg: Any = None) -> list[dict[str, Any]]:
    """Return OpenAI-compatible function tool definitions for `profile`."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters_schema,
            },
        }
        for spec in list_tools(profile, cfg=cfg)
    ]


def run_tool(name: str, args: dict[str, Any] | str | None, ctx: ToolContext | None = None,
             cfg: Any = None) -> dict[str, Any]:
    """Execute a named tool with `args` under `ctx`."""
    eff_ctx = ctx or ToolContext()
    all_map = {s.name: s for s in list_tools("all", cfg=cfg)}
    spec = all_map.get(name)
    if spec is None:
        return {"ok": False, "error": f"unknown tool: {name}"}
    if isinstance(args, str):
        try:
            parsed = repair_json(args)
        except ValueError as e:
            return {"ok": False, "error": f"invalid JSON arguments: {e}"}
        if not isinstance(parsed, dict):
            return {"ok": False, "error": "tool arguments must be a JSON object"}
        args_dict = parsed
    elif args is None:
        args_dict = {}
    elif isinstance(args, dict):
        args_dict = args
    else:
        return {"ok": False, "error": "tool arguments must be a dict or JSON string"}
    try:
        return spec.handler(args_dict, eff_ctx)
    except Exception as e:  # noqa: BLE001
        return {"ok": False, "error": str(e)}


# ---------------------------------------------------------------- small-model JSON & tool-call parsing

_FENCE_BLOCK_RE = re.compile(r"```(?:[A-Za-z0-9_+-]*)\s*\n(.*?)```", re.S)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S | re.I)


def _strip_fences(text: str) -> str:
    s = text.strip()
    m = _FENCE_BLOCK_RE.search(s)
    if m and (s.startswith("```") or len(m.group(0)) >= len(s) * 0.5):
        return m.group(1).strip()
    return s


def _try_parse_json_or_literal(s: str) -> Any:
    try:
        return json.loads(s)
    except ValueError:
        pass
    no_trailing = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(no_trailing)
    except ValueError:
        pass
    try:
        val = ast.literal_eval(no_trailing)
        if isinstance(val, (dict, list, str, int, float, bool)) or val is None:
            return val
    except (ValueError, SyntaxError):
        pass
    raise ValueError("unable to parse JSON")


def _extract_balanced_json(text: str) -> str | None:
    for idx, ch in enumerate(text):
        if ch not in "{[":
            continue
        close = "}" if ch == "{" else "]"
        depth = 0
        in_str = False
        quote = ""
        esc = False
        for j in range(idx, len(text)):
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == quote:
                    in_str = False
                continue
            if c in ('"', "'"):
                in_str = True
                quote = c
            elif c == ch:
                depth += 1
            elif c == close:
                depth -= 1
                if depth == 0:
                    return text[idx:j + 1]
    return None


def repair_json(text: str) -> Any:
    """Parse potentially malformed JSON (fences, trailing commas, single quotes, surrounding prose)."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("empty JSON text")
    cleaned = _strip_fences(text)
    try:
        return _try_parse_json_or_literal(cleaned)
    except ValueError:
        frag = _extract_balanced_json(cleaned)
        if frag is not None:
            return _try_parse_json_or_literal(frag)
        raise


def _normalize_call(item: dict[str, Any], idx: int) -> dict[str, Any] | None:
    name = item.get("name") or item.get("tool") or item.get("function")
    if isinstance(name, dict):
        # OpenAI nested {"function": {"name": ..., "arguments": ...}}
        fn = name
        name = fn.get("name")
        raw_args = fn.get("arguments", {})
    else:
        raw_args = item.get("arguments", item.get("parameters", item.get("args", {})))
    if not name or not isinstance(name, str):
        return None
    call_id = str(item.get("id") or f"call_{idx}")
    if isinstance(raw_args, dict):
        return {"id": call_id, "name": name, "arguments": raw_args}
    if raw_args is None or raw_args == "":
        return {"id": call_id, "name": name, "arguments": {}}
    if isinstance(raw_args, str):
        try:
            parsed = repair_json(raw_args)
            if isinstance(parsed, dict):
                return {"id": call_id, "name": name, "arguments": parsed}
            return {
                "id": call_id,
                "name": name,
                "arguments": {},
                "raw_arguments": raw_args,
                "parse_error": "arguments must be a JSON object",
            }
        except ValueError as e:
            return {
                "id": call_id,
                "name": name,
                "arguments": {},
                "raw_arguments": raw_args,
                "parse_error": str(e),
            }
    return {
        "id": call_id,
        "name": name,
        "arguments": {},
        "raw_arguments": str(raw_args),
        "parse_error": "unsupported arguments type",
    }


def extract_tool_calls(message: dict[str, Any] | str) -> list[dict[str, Any]]:
    """Extract tool calls from native OpenAI `tool_calls`, `<tool_call>` tags, or JSON blocks."""
    calls: list[dict[str, Any]] = []
    if isinstance(message, dict):
        native = message.get("tool_calls")
        if isinstance(native, list) and native:
            for idx, item in enumerate(native):
                if isinstance(item, dict):
                    norm = _normalize_call(item, idx)
                    if norm is not None:
                        calls.append(norm)
            if calls:
                return calls
        content = message.get("content") or ""
    else:
        content = message or ""

    if not isinstance(content, str) or not content.strip():
        return []

    # 1. <tool_call>...</tool_call> blocks
    tag_matches = _TOOL_CALL_TAG_RE.findall(content)
    if tag_matches:
        for idx, inner in enumerate(tag_matches):
            try:
                obj = repair_json(inner)
                if isinstance(obj, dict):
                    norm = _normalize_call(obj, idx)
                    if norm is not None:
                        calls.append(norm)
                        continue
            except ValueError as e:
                name_m = re.search(r"""['"]name['"]\s*:\s*['"]([^'"]+)['"]""", inner)
                calls.append({
                    "id": f"call_{idx}",
                    "name": name_m.group(1) if name_m else "",
                    "arguments": {},
                    "raw_arguments": inner,
                    "parse_error": str(e),
                })
        return calls

    # 2. Fenced JSON blocks or bare JSON object with tool-call keys
    candidates: list[str] = [m.strip() for m in _FENCE_BLOCK_RE.findall(content)]
    if not candidates:
        candidates = [content.strip()]

    for cand in candidates:
        try:
            obj = repair_json(cand)
        except ValueError:
            continue
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if isinstance(item, dict) and any(k in item for k in ("name", "tool", "function")):
                norm = _normalize_call(item, len(calls))
                if norm is not None:
                    calls.append(norm)
    return calls
