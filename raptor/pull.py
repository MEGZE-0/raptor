"""Preset catalogue and resumable, SHA-256 verified downloads from Hugging Face.

`raptor pull <preset|owner/repo>` resolves files through the public Hugging Face
tree API, resumes partial downloads (`.part` + HTTP Range), verifies the
LFS SHA-256 when the API provides one, and writes a small `raptor-pull.json`
manifest next to the files so `raptor verify` can re-check sizes later.

No Python dependencies: urllib + hashlib only. Set RAPTOR_HF_ENDPOINT to point
the client at a mirror (or a local test stub).
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .util import MIB, GIB, models_dir

CHUNK = 1 << 20
MANIFEST_NAME = "raptor-pull.json"
USER_AGENT = "raptor"

# Curated, permissively licensed GGUF presets for local use. Sizes are the
# approximate Q4 download footprint (the tree API reports exact sizes).
PRESETS: dict[str, dict[str, Any]] = {
    "qwen2.5-0.5b": {
        "title": "Qwen2.5 0.5B Instruct", "repo": "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        "patterns": ["*q4_k_m.gguf"], "size_gb": 0.46, "category": "llm",
        "notes": "Tiny smoke-test model; runs anywhere, even on CPU.",
    },
    "qwen3-0.6b": {
        "title": "Qwen3 0.6B", "repo": "unsloth/Qwen3-0.6B-GGUF",
        "patterns": ["*Q4_K_M.gguf"], "size_gb": 0.37, "category": "llm",
        "notes": "Fast drafting / classification / warm-up model.",
    },
    "qwen3-4b": {
        "title": "Qwen3 4B", "repo": "unsloth/Qwen3-4B-GGUF",
        "patterns": ["*Q4_K_M.gguf"], "size_gb": 2.33, "category": "llm",
        "notes": "Sweet spot for 8 GB GPUs; ~3x faster than 8B class.",
    },
    "qwen3-8b": {
        "title": "Qwen3 8B", "repo": "unsloth/Qwen3-8B-GGUF",
        "patterns": ["*Q4_K_M.gguf"], "size_gb": 4.68, "category": "llm",
        "notes": "Strong general chat model; fits 12 GB GPUs with a 32k context.",
    },
    "qwen2.5-vl-3b": {
        "title": "Qwen2.5-VL 3B Instruct (vision)", "repo": "unsloth/Qwen2.5-VL-3B-Instruct-GGUF",
        "patterns": ["*Q4_K_M.gguf", "mmproj-F16.gguf"], "size_gb": 3.05, "category": "vision",
        "notes": "Vision-language chat + F16 projector; raptor auto-pairs the mmproj.",
    },
    "nomic-embed": {
        "title": "nomic-embed-text v1.5", "repo": "nomic-ai/nomic-embed-text-v1.5-GGUF",
        "patterns": ["*Q8_0.gguf"], "size_gb": 0.14, "category": "embedding",
        "notes": "Text embeddings / RAG for `raptor serve --embeddings`.",
    },
    "qwen3-coder-30b": {
        "title": "Qwen3 Coder 30B A3B Instruct", "repo": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
        "patterns": ["*Q4_K_M.gguf"], "size_gb": 18.6, "category": "llm",
        "notes": "MoE coding model; pairs with the hybrid/mmap planner on small VRAM.",
    },
    "gpt-oss-20b": {
        "title": "gpt-oss 20B (MXFP4)", "repo": "ggml-org/gpt-oss-20b-GGUF",
        "patterns": ["*mxfp4*.gguf"], "size_gb": 12.1, "category": "llm",
        "notes": "Open-weight MoE reasoning model (MXFP4, ~12 GB).",
    },
    "devstral-small": {
        "title": "Devstral Small 2507", "repo": "unsloth/Devstral-Small-2507-GGUF",
        "patterns": ["*Q4_K_M.gguf"], "size_gb": 13.35, "category": "llm",
        "notes": "Agentic coding model (Mistral license); respected by the planner.",
    },
}


class PullError(RuntimeError):
    """A user-presentable download error."""


# ---------------------------------------------------------------- endpoints and tokens

def hf_endpoint(endpoint: str | None = None) -> str:
    ep = endpoint or os.environ.get("RAPTOR_HF_ENDPOINT") or "https://huggingface.co"
    return ep.rstrip("/")


def hf_token(token: str | None = None) -> str | None:
    if token:
        return token
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_TOKEN"):
        v = os.environ.get(key)
        if v and v.strip():
            return v.strip()
    for p in (Path.home() / ".cache" / "huggingface" / "token", Path.home() / ".huggingface" / "token"):
        try:
            v = p.read_text(encoding="utf-8").strip()
            if v:
                return v
        except OSError:
            continue
    return None


def _headers(token: str | None = None, extra: dict[str, str] | None = None) -> dict[str, str]:
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    if token:
        h["Authorization"] = "Bearer " + token
    if extra:
        h.update(extra)
    return h


def _api_json(url: str, token: str | None = None, timeout: float = 30.0) -> tuple[Any, dict[str, str]]:
    req = urllib.request.Request(url, headers=_headers(token))
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode("utf-8", "replace")
            headers = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PullError(f"Hugging Face denied access ({e.code}). This repository may be gated: accept its license on the website and pass --token / set HF_TOKEN.") from None
        if e.code == 404:
            raise PullError(f"Hugging Face has no such repository or revision (404): {url}") from None
        raise PullError(f"Hugging Face request failed ({e.code}) for {url}") from None
    except Exception as e:  # noqa: BLE001
        raise PullError(f"cannot reach {url}: {e}") from None
    try:
        return json.loads(raw), headers
    except ValueError:
        raise PullError(f"unexpected response from {url} (not JSON)") from None


def _next_link(headers: dict[str, str]) -> str | None:
    link = headers.get("link") or ""
    m = re.search(r'<([^>]+)>\s*;\s*rel="next"', link)
    return m.group(1) if m else None


def api_tree(repo: str, revision: str = "main", token: str | None = None,
             endpoint: str | None = None, timeout: float = 30.0) -> list[dict[str, Any]]:
    """All files of a repository revision via /api/models/{repo}/tree/{revision}."""
    ep = hf_endpoint(endpoint)
    rev = urllib.parse.quote(revision, safe="")
    url: str | None = f"{ep}/api/models/{repo}/tree/{rev}?recursive=true"
    out: list[dict[str, Any]] = []
    pages = 0
    while url and pages < 40:
        data, headers = _api_json(url, token, timeout)
        if not isinstance(data, list):
            raise PullError(f"unexpected tree response for {repo}")
        out.extend(d for d in data if isinstance(d, dict) and d.get("type") == "file")
        url = _next_link(headers)
        pages += 1
    return out


def _sha_from_entry(entry: dict[str, Any]) -> str | None:
    lfs = entry.get("lfs")
    if isinstance(lfs, dict) and lfs.get("oid"):
        return str(lfs["oid"])
    # small non-LFS files may expose a git blob id (40 hex), not sha256: skip
    return None


def _file_entry(repo: str, path: str, revision: str, size: int | None, sha256: str | None,
                endpoint: str | None = None) -> dict[str, Any]:
    ep = hf_endpoint(endpoint)
    q = urllib.parse.quote(path, safe="/")
    url = f"{ep}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{q}"
    return {"path": path, "size": int(size) if size else None, "sha256": sha256, "url": url}


def resolve(repo: str, patterns: list[str], revision: str = "main", token: str | None = None,
            endpoint: str | None = None, timeout: float = 30.0) -> list[dict[str, Any]]:
    """Match a repository's files against glob patterns, keeping .gguf files only."""
    entries = api_tree(repo, revision, token, endpoint, timeout)
    ggufs = [e for e in entries if str(e.get("path", "")).lower().endswith(".gguf")]
    picked = []
    for e in ggufs:
        p = str(e["path"])
        low = p.lower()
        if any(fnmatch.fnmatchcase(low, pat.lower()) for pat in patterns):
            picked.append(_file_entry(repo, p, revision, e.get("size"), _sha_from_entry(e), endpoint))
    if not picked:
        have = ", ".join(str(e.get("path")) for e in ggufs[:10]) or "(no .gguf files listed)"
        raise PullError(f"no file in {repo}@{revision} matches {patterns}. Available: {have}"
                        + (" …" if len(ggufs) > 10 else ""))
    return sorted(picked, key=lambda x: x["path"])


def detect_quant_patterns(repo: str) -> list[str]:
    """Default file patterns for `pull owner/repo`: Q4_K_M plus any mmproj projector."""
    return ["*Q4_K_M*.gguf", "*mmproj*.gguf"]


def is_preset(name: str) -> bool:
    return name.strip().lower() in PRESETS


def resolve_preset(preset_id: str, revision: str | None = None, token: str | None = None,
                   endpoint: str | None = None, timeout: float = 30.0) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    pid = preset_id.strip().lower()
    if pid not in PRESETS:
        raise PullError(f"unknown preset: {preset_id}. Try `raptor pull --list` or pass owner/repo.")
    pr = PRESETS[pid]
    repo = pr["repo"]
    rev = revision or str(pr.get("revision") or "main")
    pats = list(pr["patterns"])
    files = resolve(repo, pats, rev, token, endpoint, timeout)
    return pr, files


def preset_status(preset_id: str, dest_root: Path | None = None) -> bool:
    """Cheap local check: is any matching .gguf already in the preset's folder?"""
    pid = preset_id.lower()
    pr = PRESETS.get(pid)
    if not pr:
        return False
    folder = (dest_root or models_dir()) / pid
    if not folder.is_dir():
        return False
    for f in folder.rglob("*.gguf"):
        return True
    return False


# ---------------------------------------------------------------- downloading

def sha256_file(path: Path, chunk: int = 4 * CHUNK, progress: Callable[[int, int], None] | None = None) -> str:
    h = hashlib.sha256()
    total = 0
    try:
        total = path.stat().st_size
    except OSError:
        total = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            if progress:
                progress(f.tell(), total)
    return h.hexdigest()


def _human_progress(label: str, total: int | None = None) -> Callable[[int, int], None]:
    from . import tui

    state = {"t": 0.0, "pct": -1}

    def cb(done: int, tot: int) -> None:
        now = time.time()
        pct = int(done * 100 / tot) if tot else -1
        if now - state["t"] < 0.25 and pct == state["pct"]:
            return
        if now - state["t"] < 0.25 and tot and pct < 100 and done != tot:
            return
        state["t"], state["pct"] = now, pct
        if tui.is_tty():
            line = tui.progress_bar(label, done, tot or 0)
            clr = "\x1b[K" if tui.supports_color() else ""
            end = "\n" if (tot and done >= tot) else ""
            print(f"\r{line}{clr}", end=end, flush=True)
        else:
            gb = f"{done / GIB:.2f}/{tot / GIB:.2f} GB" if tot else f"{done / GIB:.2f} GB"
            bar = ""
            if tot:
                n = int(24 * done / tot)
                bar = " [" + "#" * n + "." * (24 - n) + "]"
            print(f"  {label}: {gb}{bar} {pct if tot else ''}%", flush=True)

    return cb


def download_file(url: str, dest: Path, size: int | None = None, sha256: str | None = None,
                  token: str | None = None, resume: bool = True, verify: bool = True,
                  timeout: float = 60.0, progress: Callable[[int, int], None] | None = None,
                  force: bool = False) -> dict[str, Any]:
    """Download url -> dest with resume (.part + Range) and optional SHA-256 verification.

    Returns {"status": "exists"|"downloaded"|"resumed", "bytes", "sha256_ok": bool|None}.
    Raises PullError on HTTP / size / hash failures; the .part file is kept on
    network/size failures so the next run resumes.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    def _finalize(status: str) -> dict[str, Any]:
        digest = None
        if verify and sha256:
            digest = sha256_file(part, progress=progress)
            if digest.lower() != sha256.lower():
                try:
                    part.unlink()
                except OSError:
                    pass
                raise PullError(f"SHA-256 mismatch for {dest.name}: got {digest[:16]}…, expected {sha256[:16]}… (deleted the bad download)")
        elif verify:
            digest = sha256_file(part)
        if os.name == "nt":
            try:
                if dest.exists():
                    dest.unlink()
            except OSError:
                pass
        os.replace(part, dest)
        return {"status": status, "bytes": dest.stat().st_size, "sha256_ok": (digest.lower() == sha256.lower()) if (digest and sha256) else None,
                "sha256": digest}

    if not force and dest.is_file():
        have = dest.stat().st_size
        if (size is None or have == size):
            if verify and sha256:
                if sha256_file(dest).lower() == sha256.lower():
                    return {"status": "exists", "bytes": have, "sha256_ok": True, "sha256": sha256}
                # existing file is wrong: drop it and fetch again
                dest.unlink()
            else:
                return {"status": "exists", "bytes": have, "sha256_ok": None, "sha256": None}
        else:
            # wrong size: replace it
            try:
                dest.unlink()
            except OSError:
                pass

    offset = 0
    if resume and part.is_file():
        offset = part.stat().st_size
    elif part.exists():
        try:
            part.unlink()
        except OSError:
            pass
    if size is not None and offset > int(size):
        offset = 0
        try:
            part.unlink()
        except OSError:
            pass

    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = "Bearer " + token
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        if e.code == 416 and size is not None and offset == int(size) and part.is_file():
            return _finalize("resumed")
        if e.code in (401, 403):
            raise PullError(f"download denied ({e.code}) for {url} — gated repo? pass --token or set HF_TOKEN") from None
        raise PullError(f"download failed ({e.code}) for {url}") from None
    except Exception as e:  # noqa: BLE001
        raise PullError(f"download failed for {url}: {e}") from None

    with resp:
        length = resp.headers.get("Content-Length")
        declared = int(length) if (length and length.isdigit()) else None
        total: int | None = None
        if resp.status == 206 and offset > 0:
            h = hashlib.sha256()
            with open(part, "rb") as f0:
                while True:
                    b0 = f0.read(4 * CHUNK)
                    if not b0:
                        break
                    h.update(b0)
            mode = "ab"
            done = offset
            total = (int(size) if size else (offset + declared if declared is not None else None))
        else:
            h = hashlib.sha256()
            mode = "wb"
            done = 0
            total = int(size) if size else declared
        status = "resumed" if mode == "ab" and offset > 0 else "downloaded"
        try:
            with open(part, mode) as f:
                if progress:
                    progress(done, total or 0)
                while True:
                    b = resp.read(CHUNK)
                    if not b:
                        break
                    f.write(b)
                    h.update(b)
                    done += len(b)
                    if progress:
                        progress(done, total or 0)
        except Exception as e:  # noqa: BLE001
            raise PullError(f"download interrupted for {dest.name} after {done / GIB:.2f} GB: {e}. Re-run the same command to resume.") from None

    if size is not None and done != int(size):
        raise PullError(f"incomplete download for {dest.name}: got {done} bytes, expected {size}. Re-run to resume.")
    if total is not None and done != total and size is None:
        # served Content-Length disagreed; treat as incomplete
        raise PullError(f"incomplete download for {dest.name}: got {done} bytes, expected {total}. Re-run to resume.")

    # reuse the incremental digest when verification is on (no re-read of the file)
    if verify and sha256:
        got = h.hexdigest() if mode == "ab" or done == 0 else h.hexdigest()
        if got.lower() != sha256.lower():
            try:
                part.unlink()
            except OSError:
                pass
            raise PullError(f"SHA-256 mismatch for {dest.name}: got {got[:16]}…, expected {sha256[:16]}… (deleted the bad download)")
        os.replace(part, dest)
        return {"status": status, "bytes": done, "sha256_ok": True, "sha256": got}
    try:
        os.replace(part, dest)
    except OSError as e:
        raise PullError(f"could not move {part.name} to {dest.name}: {e}") from None
    return {"status": status, "bytes": done, "sha256_ok": None, "sha256": h.hexdigest() if verify else None}


def manifest_path(folder: Path) -> Path:
    return Path(folder) / MANIFEST_NAME


def read_manifest(folder: Path) -> dict[str, Any]:
    try:
        raw = json.loads(manifest_path(folder).read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _update_manifest(folder: Path, repo: str, revision: str, endpoint: str | None,
                     records: list[dict[str, Any]]) -> Path:
    man = read_manifest(folder)
    files = {str(f.get("file")): f for f in (man.get("files") or []) if isinstance(f, dict)}
    for r in records:
        files[Path(r["dest"]).name] = {
            "file": Path(r["dest"]).name, "path": r["path"], "size": r["bytes"],
            "sha256": r.get("sha256"), "url": r.get("url"),
        }
    out = {
        "format": 1, "repo": repo, "revision": revision, "endpoint": hf_endpoint(endpoint),
        "pulled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": sorted(files.values(), key=lambda x: str(x.get("file"))),
    }
    mp = manifest_path(folder)
    tmp = mp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    os.replace(tmp, mp)
    return mp


def _free_bytes(path: Path) -> int | None:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        return shutil.disk_usage(str(p)).free
    except OSError:
        return None


def pull_files(repo: str, files: list[dict[str, Any]], dest_dir: Path, revision: str = "main",
               token: str | None = None, resume: bool = True, verify: bool = True,
               force: bool = False, endpoint: str | None = None, timeout: float = 60.0,
               progress: Callable[[int, int], None] | None = None,
               log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Download already-resolved files into dest_dir and update the manifest."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    say = log or (lambda s: None)
    needed = 0
    for f in files:
        target = dest_dir / Path(str(f["path"])).name
        size = int(f.get("size") or 0)
        part = target.with_name(target.name + ".part")
        have = 0
        if target.is_file() and target.stat().st_size == size and size:
            continue
        if resume and part.is_file():
            have = min(part.stat().st_size, size) if size else part.stat().st_size
        needed += max(0, (size or 0) - have)
    free = _free_bytes(dest_dir)
    if free is not None and needed and free < needed:
        raise PullError(f"not enough disk space in {dest_dir}: need {needed / GIB:.2f} GB, free {free / GIB:.2f} GB")
    records: list[dict[str, Any]] = []
    downloaded = 0
    for f in files:
        target = dest_dir / Path(str(f["path"])).name
        name = target.name
        cb = progress or _human_progress(name, f.get("size"))
        if log is None and progress is None:
            say(f"downloading {name}" + (f" ({f['size'] / GIB:.2f} GB)" if f.get("size") else ""))
        r = download_file(str(f["url"]), target, size=f.get("size"), sha256=f.get("sha256"), token=token,
                          resume=resume, verify=verify, timeout=timeout, progress=cb, force=force)
        if r["status"] != "exists":
            downloaded += int(r.get("bytes") or 0)
        if log is None and progress is None:
            say(f"  {name}: {r['status']} ({r['bytes'] / GIB:.2f} GB" + (", sha256 ok" if r.get("sha256_ok") else "") + ")")
        rec = {"path": f["path"], "dest": str(target), "status": r["status"], "bytes": r["bytes"],
               "sha256": r.get("sha256") or f.get("sha256"), "sha256_ok": r.get("sha256_ok"), "url": f.get("url")}
        records.append(rec)
    _update_manifest(dest_dir, repo, revision, endpoint, records)
    return {"ok": True, "repo": repo, "revision": revision, "dest": str(dest_dir),
            "downloaded_bytes": downloaded, "files": records}


def _resolve_target(name: str, token: str | None = None, revision: str | None = None,
                    files: list[str] | None = None, patterns: list[str] | None = None,
                    dest_root: Path | None = None, endpoint: str | None = None,
                    timeout: float = 30.0) -> dict[str, Any]:
    """Resolve a preset id or `owner/repo` into concrete files (no download)."""
    root = Path(dest_root).expanduser() if dest_root else models_dir()
    name = name.strip()
    if is_preset(name):
        pr, resolved = resolve_preset(name, revision, token, endpoint, timeout)
        repo = str(pr["repo"])
        rev = revision or str(pr.get("revision") or "main")
        dest = root / name.strip().lower()
        title = str(pr.get("title") or name)
        patterns = list(pr["patterns"])
    elif "/" in name:
        repo = name.strip("/")
        rev = revision or "main"
        dest = root / repo.split("/")[-1]
        title = repo
        if files:
            resolved = [_file_entry(repo, f.strip(), rev, None, None, endpoint) for f in files if f.strip()]
            patterns = list(files)
        else:
            patterns = patterns or detect_quant_patterns(repo)
            resolved = resolve(repo, patterns, rev, token, endpoint, timeout)
    else:
        raise PullError(f"'{name}' is not a preset or owner/repo. Try `raptor pull --list`.")
    if not resolved:
        raise PullError(f"nothing to download for {name}")
    return {"name": name, "title": title, "repo": repo, "revision": rev, "dest": dest,
            "files": resolved, "patterns": patterns or []}


def plan_target(name: str, dest_root: Path | None = None, revision: str | None = None,
                token: str | None = None, files: list[str] | None = None,
                patterns: list[str] | None = None, endpoint: str | None = None,
                timeout: float = 30.0) -> dict[str, Any]:
    """Dry-run view of `pull_target`: resolved files, destination and required bytes."""
    t = _resolve_target(name, hf_token(token), revision, files, patterns, dest_root, endpoint, timeout)
    need = 0
    for f in t["files"]:
        size = int(f.get("size") or 0)
        target = t["dest"] / Path(str(f["path"])).name
        part = target.with_name(target.name + ".part")
        have = target.stat().st_size if (target.is_file() and target.stat().st_size == size and size) else 0
        if not have and part.is_file():
            have = min(part.stat().st_size, size) if size else part.stat().st_size
        need += max(0, size - have)
    t["needed_bytes"] = need
    return t


def pull_target(name: str, dest_root: Path | None = None, revision: str | None = None,
                token: str | None = None, files: list[str] | None = None,
                patterns: list[str] | None = None, resume: bool = True, verify: bool = True,
                force: bool = False, endpoint: str | None = None, timeout: float = 60.0,
                progress: Callable[[int, int], None] | None = None,
                log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Pull a curated preset (by id) or any `owner/repo` from Hugging Face."""
    tok = hf_token(token)
    t = _resolve_target(name, tok, revision, files, patterns, dest_root, endpoint, timeout)
    res = pull_files(t["repo"], t["files"], t["dest"], t["revision"], tok, resume=resume, verify=verify,
                     force=force, endpoint=endpoint, timeout=timeout, progress=progress, log=log)
    res["name"] = t["name"]
    res["title"] = t["title"]
    res["patterns"] = t["patterns"]
    return res


# ---------------------------------------------------------------- Hugging Face search + compatibility

HF_CATEGORIES = ("llm", "coding", "reasoning", "vision", "embedding", "speech", "security", "image", "video")

_PARAM_RE = re.compile(r"(?:^|[-_./])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_./])")
_ACTIVE_PARAM_RE = re.compile(r"[-_]?[aA](\d+(?:\.\d+)?)[bB](?:$|[-_./])")


def categorize_hf_model(repo_id: str, tags: list[str] | None = None,
                        pipeline_tag: str | None = None,
                        siblings: list[str] | None = None) -> str:
    """Classify a Hugging Face model into a RAPTOR category."""
    low_id = (repo_id or "").lower()
    low_tags = {str(t).lower() for t in (tags or [])}
    pt = (pipeline_tag or "").lower()
    files_low = " ".join(str(s).lower() for s in (siblings or []))

    if pt in ("feature-extraction", "sentence-similarity") or any(
        k in low_id for k in ("embed", "bge-", "nomic-embed", "e5-", "gte-")
    ) or "sentence-transformers" in low_tags:
        return "embedding"
    if pt in ("automatic-speech-recognition", "text-to-speech", "audio-to-audio", "text-to-audio") or any(
        k in low_id for k in ("whisper", "parakeet", "kokoro", "tts", "asr")
    ):
        return "speech"
    if pt == "text-to-video" or any(k in low_id for k in ("wan2", "hunyuan-video", "ltx-video", "cogvideo")):
        return "video"
    if pt in ("text-to-image", "image-to-image") or any(k in low_id for k in ("flux", "stable-diffusion", "sdxl", "sd3")):
        return "image"
    if pt in ("image-text-to-text", "visual-question-answering") or "mmproj" in files_low or any(
        k in low_id for k in ("-vl-", "-vl_", "llava", "pixtral", "vision", "minicpm-v")
    ) or "multimodal" in low_tags:
        return "vision"
    if any(k in low_id for k in ("coder", "codellama", "starcoder", "devstral", "codestral", "codegemma", "deepseek-coder", "agentic")) or "code" in low_tags:
        return "coding"
    if any(k in low_id for k in ("cyber", "security", "pentest", "whiterabbit", "lily-cyber")):
        return "security"
    if any(k in low_id for k in ("-r1", "qwq", "reasoning", "think", "gpt-oss")) or "reasoning" in low_tags:
        return "reasoning"
    return "llm"


_UNCENSORED_MARKERS = (
    "abliterated",
    "uncensored",
    "heretic",
    "lorablated",
    "dolphin",
    "wizard-vicuna-uncensored",
    "failspy",
)


def is_uncensored_hf(repo_id: str, tags: list[str] | None = None) -> bool:
    """Return True if a Hugging Face repo_id or tags indicate an uncensored/abliterated model."""
    low_id = (repo_id or "").lower()
    low_tags = [str(t).lower() for t in (tags or [])]
    return any(
        marker in low_id or any(marker in tag for tag in low_tags)
        for marker in _UNCENSORED_MARKERS
    )


QUANT_PRIORITY = ("Q6_K", "Q5_K_M", "Q4_K_M", "IQ4_XS", "IQ3_M", "Q4_K_S", "Q4_0", "MXFP4", "Q8_0", "BF16", "F16")

_FAMILY_PATTERNS = (
    "qwen3", "qwen2.5", "qwen2", "qwen",
    "llama-3.2", "llama-3.1", "llama-3", "llama3", "llama",
    "gemma-3", "gemma-2", "gemma",
    "deepseek", "phi-4", "phi-3", "mistral", "smollm",
)


def _model_family(name: str) -> str:
    low = (name or "").lower()
    for fam in _FAMILY_PATTERNS:
        if fam in low:
            return fam
    toks = re.findall(r"[a-z0-9]+", low)
    return toks[0] if toks else ""


def _extract_params_b(name: str, params_val: Any = None) -> float | None:
    if isinstance(params_val, (int, float)) and params_val > 0:
        return float(params_val) / 1e9 if params_val > 1e6 else float(params_val)
    m = _PARAM_RE.search(name or "")
    return float(m.group(1)) if m else None


def choose_best_quant(files: list[Any] | None, vram_mb: float | None = None,
                      ram_mb: float | None = None) -> str:
    """Pick the highest-intelligence GGUF quant that fits 100% in VRAM when known.

    `files` may contain filename strings or dicts with `rfilename`/`path` and optional `size` (bytes).
    Intelligence order: Q6_K > Q5_K_M > Q4_K_M > IQ4_XS > IQ3_M > ...
    """
    from .planner import bytes_per_param

    entries: list[tuple[str, int | None]] = []
    for item in (files or []):
        if isinstance(item, dict):
            fn = str(item.get("rfilename") or item.get("path") or item.get("name") or "")
            sz = item.get("size")
            size_bytes = int(sz) if isinstance(sz, (int, float)) and sz > 0 else None
        else:
            fn = str(item)
            size_bytes = None
        if fn.lower().endswith(".gguf") and "mmproj" not in fn.lower():
            entries.append((fn, size_bytes))

    available: list[tuple[str, str, float | None]] = []
    for q in QUANT_PRIORITY:
        ql = q.lower()
        for fn, sz in entries:
            if ql in fn.lower():
                est_mb: float | None = None
                if sz is not None:
                    est_mb = sz / MIB
                else:
                    pb = _extract_params_b(fn)
                    if pb is not None:
                        est_mb = pb * bytes_per_param(q) * 1.04 * 1024.0
                available.append((q, fn, est_mb))
                break

    if not available:
        return "Q4_K_M"

    if vram_mb is not None and vram_mb > 0:
        # 15% headroom for KV cache + runtime buffers
        vram_cap = float(vram_mb) * 0.85
        for q, _, est_mb in available:
            if est_mb is not None and est_mb <= vram_cap:
                return q
        # If none fit 100% in VRAM, check total VRAM + RAM if provided, else smallest quant
        if ram_mb is not None and ram_mb > 0:
            total_cap = (float(vram_mb) + float(ram_mb)) * 0.85
            for q, _, est_mb in available:
                if est_mb is not None and est_mb <= total_cap:
                    return q
        # Return smallest available quant (last in intelligence/size order)
        sized = [(est_mb, q) for q, _, est_mb in available if est_mb is not None]
        if sized:
            return min(sized, key=lambda x: x[0])[1]

    # No VRAM constraint known: prefer Q4_K_M if available, else highest priority present
    for q, _, _ in available:
        if q == "Q4_K_M":
            return q
    return available[0][0]


def recommend_draft_pair(target_name: str, local_models: list[Any]) -> dict[str, Any] | None:
    """Suggest a compatible small same-family drafter (0.5B-1.7B) from local_models."""
    target_fam = _model_family(target_name)
    if not target_fam:
        return None
    target_low = (target_name or "").lower()
    candidates: list[tuple[int, float, dict[str, Any]]] = []
    for m in (local_models or []):
        if isinstance(m, dict):
            name = str(m.get("name") or "")
            path = str(m.get("path") or "")
            params_val = m.get("params")
            special = str(m.get("special") or "")
            cat = str(m.get("category") or "llm")
        else:
            name = str(getattr(m, "name", "") or "")
            path = str(getattr(m, "path", "") or "")
            params_val = getattr(m, "params", None)
            special = str(getattr(m, "special", "") or "")
            cat = str(getattr(m, "category", "llm") or "llm")
        if not name or name.lower() == target_low:
            continue
        if cat not in ("llm", "coding", "reasoning", "chat"):
            continue
        if _model_family(name) != target_fam:
            continue
        pb = _extract_params_b(name, params_val)
        if pb is None or not (0.4 <= pb <= 1.8):
            continue
        is_drafter = 1 if (special == "drafter" or "draft" in name.lower()) else 0
        candidates.append((is_drafter, -pb, {"name": name, "path": path, "params_b": round(pb, 2), "family": target_fam}))
    if not candidates:
        return None
    candidates.sort(key=lambda x: (-x[0], -x[1]))
    return candidates[0][2]


def _pick_hf_quant(siblings: list[Any] | None, vram_mb: float | None = None,
                   ram_mb: float | None = None) -> str:
    """Pick the best GGUF quant available in siblings (VRAM-aware when vram_mb is given)."""
    return choose_best_quant(siblings, vram_mb=vram_mb, ram_mb=ram_mb)


def estimate_hf_model_specs(repo_id: str, gguf_meta: dict[str, Any] | None = None,
                            siblings: list[Any] | None = None,
                            vram_mb: float | None = None, ram_mb: float | None = None) -> dict[str, Any]:
    """Estimate parameter count (billions), active params, quant and GGUF size in GiB."""
    from .planner import bytes_per_param

    quant = _pick_hf_quant(siblings, vram_mb=vram_mb, ram_mb=ram_mb)
    bpp = bytes_per_param(quant)
    m_p = _PARAM_RE.search(repo_id)
    params_b = float(m_p.group(1)) if m_p else None
    m_a = _ACTIVE_PARAM_RE.search(repo_id)
    active_b = float(m_a.group(1)) if m_a else None

    gguf = gguf_meta if isinstance(gguf_meta, dict) else {}
    total_raw = gguf.get("total")
    # If HF reports exact total GGUF parameter/tensor count or totalFileSize, use it carefully
    if params_b is None and isinstance(total_raw, (int, float)) and total_raw > 1e7:
        # gguf.total is parameter count in HF API
        params_b = float(total_raw) / 1e9

    if params_b is not None:
        est_size_gb = round(params_b * bpp * 1.04, 2)  # +4% header/tokenizer overhead
    else:
        total_file = gguf.get("totalFileSize")
        if isinstance(total_file, (int, float)) and total_file > 0:
            est_size_gb = round((float(total_file) / GIB) * (bpp / 2.0), 2)
        else:
            est_size_gb = 4.5  # conservative fallback when size is unknown

    ctx_len = gguf.get("context_length")
    return {
        "params_b": params_b,
        "active_b": active_b,
        "quant": quant,
        "est_size_gb": max(0.05, est_size_gb),
        "context_length": int(ctx_len) if isinstance(ctx_len, (int, float)) and ctx_len > 0 else 32768,
        "architecture": str(gguf.get("architecture") or ""),
    }


def assess_hf_compatibility(item: dict[str, Any], profile: Any | None = None,
                            ctx: int = 8192, kv: str = "q8") -> dict[str, Any]:
    """Assess whether a Hugging Face model fits the current device and how fast it will run."""
    from .gguf import ModelInfo
    from .planner import plan_model, score_plan
    from .sysprobe import probe

    prof = profile or probe()
    repo_id = str(item.get("id") or "")
    tags = [str(t) for t in (item.get("tags") or [])]
    pt = item.get("pipeline_tag")
    siblings = [str(s.get("rfilename") or s) if isinstance(s, dict) else str(s)
                for s in (item.get("siblings") or [])]
    gguf_meta = item.get("gguf") if isinstance(item.get("gguf"), dict) else None

    cat = categorize_hf_model(repo_id, tags, pt, siblings)
    raw_siblings = item.get("siblings") or siblings
    specs = estimate_hf_model_specs(
        repo_id, gguf_meta, raw_siblings,
        vram_mb=getattr(prof, "vram_mb", None),
        ram_mb=getattr(prof, "ram_available_mb", None),
    )
    size_gib = float(specs["est_size_gb"])
    params_b = specs["params_b"]
    active_b = specs["active_b"]

    planner_cat = "llm" if cat in ("coding", "reasoning") else cat
    layers = 32
    if params_b:
        if params_b <= 2:
            layers = 24
        elif params_b <= 9:
            layers = 32
        elif params_b <= 20:
            layers = 40
        elif params_b <= 40:
            layers = 48
        else:
            layers = 64

    experts = 0
    experts_active = 0
    if active_b and params_b and active_b < params_b:
        experts = max(8, round(params_b / max(0.5, active_b)) * 2)
        experts_active = max(2, round(experts * (active_b / params_b)))

    synthetic = ModelInfo(
        id=repo_id,
        name=repo_id.split("/")[-1],
        path=repo_id,
        folder=repo_id.split("/")[0] if "/" in repo_id else "",
        size_gib=size_gib,
        kind="gguf",
        category=planner_cat,
        special=cat if cat in ("coding", "reasoning") else None,
        arch=specs["architecture"] or "llama",
        quant=specs["quant"],
        params=int(params_b * 1e9) if params_b else None,
        context_length=specs["context_length"],
        layers=layers,
        experts=experts,
        experts_active=experts_active,
    )
    plan = plan_model(synthetic, prof, ctx=ctx, kv=kv)
    placement = str(plan.get("placement") or "unsupported")
    disk_free = prof.disk_free_gb
    disk_ok = True if disk_free is None else (disk_free >= size_gib * 1.1)

    too_big_for_mem = (placement == "mmap" and size_gib > (prof.vram_gib + prof.ram_total_gb) * 1.5)
    if not disk_ok or placement == "unsupported" or too_big_for_mem:
        fit_tier = "too_large"
        compatible = False
    elif placement in ("gpu", "companion"):
        fit_tier = "ideal"
        compatible = True
    elif placement == "hybrid":
        gpu_part = float(plan.get("gpu_part_gib") or 0.0)
        fit_tier = "good" if gpu_part >= size_gib * 0.4 else "tight"
        compatible = True
    elif placement == "cpu":
        fit_tier = "ideal" if size_gib <= 1.5 else "tight"
        compatible = True
    else:
        fit_tier = "tight"
        compatible = True

    verdict = str(plan.get("verdict") or "")
    if not disk_ok and disk_free is not None:
        verdict = f"Needs ~{size_gib:.1f} GB disk, only {disk_free:.1f} GB free. " + verdict

    scored = score_plan(plan, category=cat, size_gib=size_gib)
    score = int(scored["score"])
    rating = str(scored["rating"])
    speed_plain = str(scored["speed_plain"])
    purpose_plain = str(scored["purpose_plain"])
    plain_reason = str(scored["plain_reason"])
    if not disk_ok or too_big_for_mem:
        score = min(score, 12)
        rating = "WON'T FIT"
        if not disk_ok:
            speed_plain = "Won't Run"
            plain_reason = "Not enough free disk space on your PC to download this model."
        else:
            plain_reason = "Too big for your PC's memory — will not run smoothly."

    return {
        "id": repo_id,
        "name": repo_id.split("/")[-1],
        "category": cat,
        "censored_mode": "uncensored" if is_uncensored_hf(repo_id, tags) else "censored",
        "pipeline_tag": pt or "",
        "downloads": int(item.get("downloads") or 0),
        "likes": int(item.get("likes") or 0),
        "gated": bool(item.get("gated")),
        "quant": specs["quant"],
        "params_b": params_b,
        "est_size_gb": size_gib,
        "compatible": compatible,
        "fit_tier": fit_tier,
        "placement": placement,
        "disk_ok": disk_ok,
        "est_speed": str(plan.get("speed_label") or "—"),
        "ctx_pick": plan.get("ctx_pick"),
        "verdict": verdict,
        "score": score,
        "rating": rating,
        "speed_plain": speed_plain,
        "purpose_plain": purpose_plain,
        "plain_reason": plain_reason,
        "has_gguf": any(str(s).lower().endswith(".gguf") for s in siblings) or ("gguf" in [t.lower() for t in tags]),
    }


def search_hf(query: str = "", *, category: str | None = None, compatible_only: bool = False,
              censored: str | None = None, fit_mode: str | None = None,
              sort: str = "downloads", limit: int = 15, gguf_only: bool = True,
              token: str | None = None, endpoint: str | None = None, timeout: float = 20.0,
              profile: Any | None = None, ctx: int = 8192, kv: str = "q8") -> dict[str, Any]:
    """Search Hugging Face models and score compatibility with the current device."""
    from .sysprobe import probe

    prof = profile or probe()
    ep = hf_endpoint(endpoint)
    tok = hf_token(token)
    raw_cat = category.strip().lower() if category else None
    cat_filter = "coding" if raw_cat in ("agentic", "agentic-coding") else raw_cat
    censored_norm = censored.strip().lower() if censored else None
    if censored_norm in ("", "all"):
        censored_norm = None

    fit_norm = (fit_mode or "").strip().lower() or None
    if fit_norm == "all":
        fit_norm = None

    fetch_limit = min(
        60,
        max(
            limit * (3 if (cat_filter or compatible_only or censored_norm or fit_norm or sort in ("score", "fit")) else 1),
            limit,
        ),
    )
    params: list[tuple[str, str]] = [
        ("sort", "likes" if sort == "likes" else "downloads"),
        ("direction", "-1"),
        ("limit", str(fetch_limit)),
        ("expand[]", "downloads"),
        ("expand[]", "likes"),
        ("expand[]", "tags"),
        ("expand[]", "pipeline_tag"),
        ("expand[]", "siblings"),
        ("expand[]", "gated"),
        ("expand[]", "gguf"),
    ]
    effective_query = query.strip()
    if not effective_query and cat_filter:
        if raw_cat in ("agentic", "agentic-coding"):
            effective_query = "agentic"
        else:
            effective_query = {
                "coding": "coder",
                "embedding": "embed",
                "vision": "vl",
                "speech": "whisper",
                "reasoning": "reasoning",
                "security": "cyber",
                "image": "flux",
                "video": "wan",
            }.get(cat_filter, "")
    if censored_norm == "uncensored":
        low_eq = effective_query.lower()
        if "abliterated" not in low_eq and "uncensored" not in low_eq:
            effective_query = f"{effective_query} abliterated".strip() if effective_query else "abliterated"
    if effective_query:
        params.append(("search", effective_query))
    if gguf_only:
        params.append(("filter", "gguf"))
    url = f"{ep}/api/models?{urllib.parse.urlencode(params)}"
    data, _ = _api_json(url, tok, timeout)
    if not isinstance(data, list):
        raise PullError("unexpected search response from Hugging Face")

    assessed: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        row = assess_hf_compatibility(item, prof, ctx=ctx, kv=kv)
        if cat_filter and row["category"] != cat_filter:
            continue
        if censored_norm in ("censored", "uncensored") and row["censored_mode"] != censored_norm:
            continue
        if compatible_only and not row["compatible"]:
            continue
        if fit_norm == "gpu" and row["placement"] != "gpu":
            continue
        if fit_norm == "compatible" and not row["compatible"]:
            continue
        if fit_norm == "hybrid" and row["placement"] != "hybrid":
            continue
        if fit_norm == "incompatible" and row["compatible"]:
            continue
        assessed.append(row)

    if sort in ("score", "fit"):
        assessed.sort(key=lambda r: (-int(r.get("score") or 0), -int(r.get("downloads") or 0)))
    elif sort == "likes":
        assessed.sort(key=lambda r: -int(r.get("likes") or 0))

    results = assessed[:limit]
    return {
        "ok": True,
        "query": query,
        "category": cat_filter,
        "compatible_only": compatible_only,
        "device": {
            "gpu": prof.gpu.name if prof.gpu else "CPU only",
            "vram_gb": round(prof.vram_gib, 1),
            "ram_gb": round(prof.ram_total_gb, 1),
            "ram_free_gb": round(prof.ram_available_gb, 1),
            "disk_free_gb": prof.disk_free_gb,
        },
        "count": len(results),
        "results": results,
    }
