"""One-import model importer for Ollama, LM Studio, HuggingFace cache, and local GGUF files.

Stdlib only (plus internal `raptor.gguf` and `raptor.util` helpers).
"""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from . import gguf
from .util import models_dir

_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _ollama_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("OLLAMA_MODELS")
    if env:
        roots.append(Path(env).expanduser())
    roots.append(Path.home() / ".ollama" / "models")
    roots.append(Path("/usr/share/ollama/.ollama/models"))
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        if r not in seen and r.is_dir():
            seen.add(r)
            out.append(r)
    return out


def _discover_ollama() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for root in _ollama_roots():
        manifests_dir = root / "manifests"
        blobs_dir = root / "blobs"
        if not manifests_dir.is_dir() or not blobs_dir.is_dir():
            continue
        for mf in sorted(manifests_dir.rglob("*")):
            if not mf.is_file():
                continue
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            layers = data.get("layers")
            if not isinstance(layers, list):
                continue
            model_digest = None
            for layer in layers:
                if not isinstance(layer, dict):
                    continue
                if layer.get("mediaType") == "application/vnd.ollama.image.model":
                    model_digest = layer.get("digest")
                    break
            if not model_digest or not isinstance(model_digest, str):
                continue
            blob_path = blobs_dir / model_digest.replace(":", "-")
            if not blob_path.is_file():
                continue
            rel = mf.relative_to(manifests_dir).parts
            # Typical layout: registry.ollama.ai/library/<model>/<tag>
            if len(rel) >= 2:
                model_name = f"{rel[-2]}:{rel[-1]}"
            else:
                model_name = "/".join(rel)
            try:
                size_bytes = blob_path.stat().st_size
            except OSError:
                size_bytes = 0
            found.append({
                "source": "ollama",
                "name": model_name,
                "path": str(blob_path),
                "manifest_path": str(mf),
                "size_bytes": size_bytes,
                "digest": model_digest,
            })
    return found


def _lmstudio_roots() -> list[Path]:
    roots: list[Path] = []
    env = os.environ.get("LMSTUDIO_MODELS_DIR")
    if env:
        roots.append(Path(env).expanduser())
    roots.append(Path.home() / ".lmstudio" / "models")
    roots.append(Path.home() / ".cache" / "lm-studio" / "models")
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        if r not in seen and r.is_dir():
            seen.add(r)
            out.append(r)
    return out


def _discover_lmstudio() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for root in _lmstudio_roots():
        for p in sorted(root.rglob("*.gguf")):
            if not p.is_file():
                continue
            rp = p.resolve()
            if rp in seen_paths:
                continue
            seen_paths.add(rp)
            try:
                rel = p.relative_to(root)
                name = str(rel)
                size_bytes = p.stat().st_size
            except OSError:
                name = p.name
                size_bytes = 0
            found.append({
                "source": "lmstudio",
                "name": name,
                "path": str(p),
                "size_bytes": size_bytes,
            })
    return found


def _hf_hub_roots() -> list[Path]:
    roots: list[Path] = []
    hub_env = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_env:
        roots.append(Path(hub_env).expanduser())
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home).expanduser() / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    seen: set[Path] = set()
    out: list[Path] = []
    for r in roots:
        if r not in seen and r.is_dir():
            seen.add(r)
            out.append(r)
    return out


def _discover_huggingface() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()
    for hub_root in _hf_hub_roots():
        for repo_dir in sorted(hub_root.glob("models--*")):
            if not repo_dir.is_dir():
                continue
            repo_name = repo_dir.name[len("models--"):].replace("--", "/")
            snaps = repo_dir / "snapshots"
            if not snaps.is_dir():
                continue
            for p in sorted(snaps.rglob("*.gguf")):
                if not p.is_file():
                    continue
                rp = p.resolve()
                if rp in seen_paths:
                    continue
                seen_paths.add(rp)
                try:
                    size_bytes = rp.stat().st_size
                except OSError:
                    size_bytes = 0
                found.append({
                    "source": "huggingface",
                    "name": f"{repo_name}/{p.name}",
                    "path": str(rp),
                    "snapshot_path": str(p),
                    "size_bytes": size_bytes,
                })
    return found


def discover_external_models(source: str = "auto") -> list[dict[str, Any]]:
    """Discover GGUF models from Ollama, LM Studio, and HuggingFace caches."""
    src = (source or "auto").strip().lower()
    if src in ("hf", "huggingface"):
        return _discover_huggingface()
    if src == "ollama":
        return _discover_ollama()
    if src in ("lmstudio", "lm-studio"):
        return _discover_lmstudio()
    if src == "auto":
        return _discover_ollama() + _discover_lmstudio() + _discover_huggingface()
    raise ValueError(f"unknown model source: {source}")


def _sanitize_gguf_filename(raw: str) -> str:
    cleaned = _SAFE_NAME_RE.sub("-", raw.strip()).strip("-")
    if not cleaned:
        cleaned = "imported-model"
    if not cleaned.lower().endswith(".gguf"):
        cleaned += ".gguf"
    return cleaned


def _resolve_source(source_or_path: str | Path, source: str) -> tuple[Path | None, str | None]:
    cand = Path(source_or_path).expanduser()
    if cand.is_file():
        return cand.resolve(), None
    query = str(source_or_path).strip()
    discovered = discover_external_models(source=source)
    # Exact match first
    for item in discovered:
        if item["name"] == query or Path(item["path"]).name == query:
            return Path(item["path"]).resolve(), item["name"]
    # Case-insensitive substring match
    q_low = query.lower()
    for item in discovered:
        if q_low in item["name"].lower():
            return Path(item["path"]).resolve(), item["name"]
    return None, None


def import_model(source_or_path: str | Path, cfg: Any = None, *, source: str = "auto",
                 mode: str = "link", name: str | None = None,
                 dry_run: bool = False) -> dict[str, Any]:
    """Import or register an external GGUF model after validating its GGUF header."""
    eff_mode = (mode or "link").strip().lower()
    if eff_mode not in ("link", "copy", "register"):
        return {"ok": False, "error": f"unsupported import mode: {mode}"}

    src_path, discovered_name = _resolve_source(source_or_path, source)
    if src_path is None or not src_path.is_file():
        return {"ok": False, "error": f"model not found: {source_or_path}"}

    try:
        meta = gguf.read_metadata(src_path)
    except gguf.GGUFError as e:
        return {"ok": False, "error": f"invalid GGUF file ({src_path}): {e}"}

    if eff_mode == "register":
        parent_str = str(src_path.parent)
        added = False
        if cfg is not None:
            data = cfg.data if hasattr(cfg, "data") else cfg
            roots = data.setdefault("model_roots", [])
            if parent_str not in roots:
                added = True
                if not dry_run:
                    roots.append(parent_str)
                    if hasattr(cfg, "save"):
                        cfg.save()
        return {
            "ok": True,
            "mode": "register",
            "source_path": str(src_path),
            "target_path": str(src_path),
            "registered_root": parent_str,
            "added": added,
            "metadata": meta,
            "dry_run": dry_run,
        }

    if name:
        target_filename = _sanitize_gguf_filename(name)
    elif src_path.suffix.lower() == ".gguf":
        target_filename = src_path.name
    else:
        target_filename = _sanitize_gguf_filename(discovered_name or src_path.name)

    dst_dir = models_dir()
    dst_path = dst_dir / target_filename

    if dry_run:
        return {
            "ok": True,
            "mode": eff_mode,
            "source_path": str(src_path),
            "target_path": str(dst_path),
            "metadata": meta,
            "dry_run": True,
        }

    dst_dir.mkdir(parents=True, exist_ok=True)
    if dst_path.exists() or dst_path.is_symlink():
        if dst_path.resolve() == src_path.resolve():
            return {
                "ok": True,
                "mode": eff_mode,
                "source_path": str(src_path),
                "target_path": str(dst_path),
                "metadata": meta,
                "dry_run": False,
                "already_exists": True,
            }
        return {"ok": False, "error": f"target already exists: {dst_path}"}

    link_kind = eff_mode
    if eff_mode == "link":
        try:
            os.link(src_path, dst_path)
            link_kind = "hardlink"
        except OSError:
            os.symlink(src_path, dst_path)
            link_kind = "symlink"
    else:
        shutil.copy2(src_path, dst_path)

    return {
        "ok": True,
        "mode": eff_mode,
        "link_kind": link_kind,
        "source_path": str(src_path),
        "target_path": str(dst_path),
        "metadata": meta,
        "dry_run": False,
    }
