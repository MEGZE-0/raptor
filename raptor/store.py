"""Model store maintenance: verify, duplicate detection + hardlink dedupe, gc, disk space.

Everything is conservative: dry-run by default for destructive operations,
nothing is deleted unless the caller passes apply=True, and dedupe only ever
replaces a duplicate with a hardlink to the kept copy (never deletes the last
copy of any bytes).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from .util import GIB, MIB, home_dir, models_roots

SAMPLE = 1 * MIB


def _sha(path: Path, start: int = 0, length: int | None = None, chunk: int = MIB) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if start:
            f.seek(start)
        left = length
        while True:
            want = chunk if left is None else min(chunk, left)
            if want <= 0:
                break
            b = f.read(want)
            if not b:
                break
            h.update(b)
            if left is not None:
                left -= len(b)
    return h.hexdigest()


def fingerprint(path: Path, deep: bool = False) -> str:
    """Cheap content fingerprint (size + first/middle/last MiB) or full SHA-256."""
    p = Path(path)
    st = p.stat()
    size = st.st_size
    h = hashlib.sha256()
    h.update(f"{size}:{st.st_dev if hasattr(st, 'st_dev') else 0}".encode())
    if deep or size <= 3 * SAMPLE:
        h.update(_sha(p, 0, None, 4 * MIB).encode())
        return h.hexdigest()
    h.update(_sha(p, 0, SAMPLE).encode())
    h.update(_sha(p, max(0, size // 2 - SAMPLE // 2), SAMPLE).encode())
    h.update(_sha(p, max(0, size - SAMPLE), SAMPLE).encode())
    return h.hexdigest()


def _all_files(models: list[Any]) -> list[tuple[Path, Any]]:
    out: list[tuple[Path, Any]] = []
    seen: set[str] = set()
    for m in models:
        paths = list(getattr(m, "shards", None) or []) or ([m.path] if getattr(m, "path", "") else [])
        if getattr(m, "path", "") and m.path not in paths:
            paths.append(m.path)
        for s in paths:
            p = Path(str(s))
            key = os.path.normcase(os.path.abspath(str(p)))
            if key in seen:
                continue
            seen.add(key)
            try:
                if p.is_file():
                    out.append((p, m))
            except OSError:
                continue
    return out


# ---------------------------------------------------------------- verify

def _check_manifest(folder: Path, name: str) -> tuple[dict[str, Any] | None, list[str]]:
    try:
        man = json.loads((folder / "raptor-pull.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, []
    issues: list[str] = []
    for f in man.get("files") or []:
        if str(f.get("file")) == name:
            fp = folder / name
            try:
                size = fp.stat().st_size
            except OSError:
                issues.append("manifest file missing")
                return f, issues
            exp = f.get("size")
            if isinstance(exp, int) and exp != size:
                issues.append(f"size mismatch vs manifest: {size} != {exp}")
            return f, issues
    return None, issues


def verify_one(m: Any, hash_files: bool = False) -> dict[str, Any]:
    out: dict[str, Any] = {"id": m.id, "name": m.name, "path": m.path, "kind": m.kind,
                           "size_gib": m.size_gib, "ok": True, "issues": [], "digest": None, "hashed": False}
    p = Path(str(m.path))
    if not p.is_file():
        out["ok"] = False
        out["issues"].append("model file missing")
        return out
    missing_shards = [s for s in (m.shards or []) if not Path(str(s)).is_file()]
    if missing_shards:
        out["ok"] = False
        out["issues"].append(f"{len(missing_shards)} shard file(s) missing")
    entry, man_issues = _check_manifest(p.parent, p.name)
    if man_issues:
        out["ok"] = False
        out["issues"].extend(man_issues)
    kind = (m.kind or "").lower()
    if kind == "gguf":
        try:
            from .gguf import read_metadata
            meta = read_metadata(p)
            if not meta:
                out["ok"] = False
                out["issues"].append("GGUF header is empty")
            out["arch"] = meta.get("arch") if isinstance(meta, dict) else None
        except Exception as e:  # noqa: BLE001
            out["ok"] = False
            out["issues"].append(f"corrupt GGUF header: {e}")
    elif kind == "safetensors":
        try:
            with open(p, "rb") as f:
                raw = f.read(8)
                if len(raw) != 8:
                    raise ValueError("file shorter than the safetensors header")
                n = int.from_bytes(raw, "little")
                if n <= 0 or n + 8 >= p.stat().st_size:
                    raise ValueError("invalid safetensors header length")
                head = json.loads(f.read(n).decode("utf-8"))
            if not isinstance(head, dict):
                raise ValueError("safetensors header is not an object")
        except Exception as e:  # noqa: BLE001
            out["ok"] = False
            out["issues"].append(f"corrupt safetensors header: {e}")
    elif p.stat().st_size == 0:
        out["ok"] = False
        out["issues"].append("empty file")
    want_sha = None
    if entry and isinstance(entry.get("sha256"), str):
        want_sha = entry["sha256"]
    if hash_files or (hash_files is None and want_sha):
        if m.kind == "gguf" and len(m.shards or []) > 1:
            # manifest lists per-shard entries; hash just the primary file when asked
            pass
        try:
            digest = _sha(p, 0, None, 4 * MIB)
            out["hashed"] = True
            out["digest"] = digest
            if want_sha and digest.lower() != want_sha.lower():
                out["ok"] = False
                out["issues"].append("SHA-256 mismatch vs manifest")
        except OSError as e:
            out["ok"] = False
            out["issues"].append(f"cannot hash file: {e}")
    return out


def verify_models(models: list[Any], hash_files: bool = False) -> dict[str, Any]:
    """Structural verification of every model (+ manifest hash when hash_files=True)."""
    rows = [verify_one(m, hash_files=hash_files) for m in models]
    bad = [r for r in rows if not r["ok"]]
    return {"count": len(rows), "ok": len(rows) - len(bad), "bad": len(bad), "rows": rows}


# ---------------------------------------------------------------- duplicates

def find_duplicates(models: list[Any], deep: bool = False, min_mib: float = 0.0) -> list[dict[str, Any]]:
    """Group files that are byte-identical by size + fingerprint (or full hash with deep=True)."""
    files = _all_files(models)
    by_size: dict[int, list[tuple[Path, Any]]] = {}
    for p, m in files:
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size < max(1, int(min_mib * MIB)):
            continue
        by_size.setdefault(st.st_size, []).append((p, m))
    groups: list[dict[str, Any]] = []
    for size, items in by_size.items():
        if len(items) < 2:
            continue
        buckets: dict[str, list[tuple[Path, Any]]] = {}
        for p, m in items:
            try:
                fp = fingerprint(p, deep=deep)
            except OSError:
                continue
            buckets.setdefault(fp, []).append((p, m))
        for fp, same in buckets.items():
            if len(same) < 2:
                continue
            same.sort(key=lambda item: str(item[0]).lower())
            groups.append({
                "fingerprint": fp, "size_bytes": size, "size_gib": round(size / GIB, 3),
                "files": [{"path": str(p), "model_id": getattr(m, "id", ""), "name": getattr(m, "name", "")} for p, m in same],
                "wasted_bytes": size * (len(same) - 1), "deep": bool(deep),
            })
    groups.sort(key=lambda g: g["wasted_bytes"], reverse=True)
    return groups


def _same_volume(a: Path, b: Path) -> bool:
    try:
        if os.name == "nt":
            return (os.path.splitdrive(str(a.resolve()))[0].lower() == os.path.splitdrive(str(b.resolve()))[0].lower())
        return a.stat().st_dev == b.stat().st_dev
    except OSError:
        return False


def apply_hardlinks(groups: list[dict[str, Any]], dry_run: bool = True) -> dict[str, Any]:
    """Replace every duplicate in each group with a hardlink to the first file."""
    actions: list[dict[str, Any]] = []
    reclaimed = 0
    for g in groups:
        files = g.get("files") or []
        if len(files) < 2:
            continue
        canon = Path(files[0]["path"])
        if not canon.is_file():
            continue
        for f in files[1:]:
            target = Path(f["path"])
            act: dict[str, Any] = {"keep": str(canon), "replace": str(target), "size_bytes": g.get("size_bytes", 0)}
            if not target.is_file():
                act.update(action="skip", error="missing")
            elif _same_volume(canon, target):
                # already a hardlink of the same inode?
                try:
                    already = os.path.samefile(canon, target)
                except OSError:
                    already = False
                if already:
                    act.update(action="linked", note="already shares storage")
                elif dry_run:
                    act.update(action="would-hardlink", note="same volume")
                    act["reclaims_bytes"] = 0  # filesystem frees the old blocks
                else:
                    tmp = target.with_name(target.name + ".raptorlink.tmp")
                    try:
                        if tmp.exists():
                            tmp.unlink()
                        os.link(canon, tmp)
                        os.replace(tmp, target)
                        act.update(action="hardlinked", note="same volume")
                    except OSError as e:
                        act.update(action="error", error=str(e))
                        try:
                            if tmp.exists():
                                tmp.unlink()
                        except OSError:
                            pass
            else:
                act.update(action="skip", error="different drives/volumes; hardlink impossible")
            if act.get("action") in ("would-hardlink", "hardlinked"):
                reclaimed += int(g.get("size_bytes") or 0)
            actions.append(act)
    return {"ok": all(a.get("action") not in ("error",) for a in actions), "dry_run": dry_run,
            "actions": actions, "would_reclaim_bytes": reclaimed, "reclaimed_bytes": 0 if dry_run else reclaimed}


# ---------------------------------------------------------------- gc

def _age_days(p: Path) -> float:
    try:
        return max(0.0, (time.time() - p.stat().st_mtime) / 86400.0)
    except OSError:
        return 0.0


def gc(dry_run: bool = True, days: float = 7.0, models: list[Any] | None = None) -> dict[str, Any]:
    """Find and optionally remove stale `.part` downloads, old logs and stale temp files."""
    home = home_dir()
    roots: list[Path] = list(models_roots())
    cands: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _consider(p: Path, reason: str, min_age: float) -> None:
        key = os.path.normcase(os.path.abspath(str(p)))
        if key in seen:
            return
        try:
            if not p.is_file():
                return
            age = _age_days(p)
            if age < min_age:
                return
            size = p.stat().st_size
        except OSError:
            return
        seen.add(key)
        cands.append({"path": str(p), "reason": reason, "size_bytes": size, "age_days": round(age, 1)})

    for root in roots:
        if not root.is_dir():
            continue
        try:
            for p in root.rglob("*.part"):
                _consider(p, "stale partial download", max(0.0, days))
            for p in root.rglob("*.raptorlink.tmp"):
                _consider(p, "leftover hardlink temp file", 0.0)
        except OSError:
            pass
    for sub, pattern, reason, min_age in (
        ("logs", "*.log", "old server log", max(0.0, days)),
        ("", "*.tmp", "leftover temp file", max(0.0, days)),
        ("", "*.json.tmp", "leftover temp file", max(0.0, days)),
    ):
        base = home / sub if sub else home
        if base.is_dir():
            for p in base.glob(pattern):
                _consider(p, reason, min_age)
    removed: list[str] = []
    freed = 0
    if not dry_run:
        for c in cands:
            try:
                os.unlink(c["path"])
                removed.append(c["path"])
                freed += int(c["size_bytes"])
            except OSError:
                pass
    return {"dry_run": dry_run, "days": days, "candidates": cands, "count": len(cands),
            "total_bytes": sum(int(c["size_bytes"]) for c in cands),
            "removed": removed, "freed_bytes": freed}


# ---------------------------------------------------------------- space

def _usage(path: Path) -> tuple[int | None, int | None]:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    try:
        u = shutil.disk_usage(str(p))
        return u.total, u.free
    except OSError:
        return None, None


def space_summary(models: list[Any] | None = None, duplicates: bool = True) -> dict[str, Any]:
    """Per-root model footprint and drive free space (first root is the pull target)."""
    roots = models_roots()
    if models is None:
        try:
            from .gguf import scan_models
            models = scan_models()
        except Exception:  # noqa: BLE001
            models = []
    root_rows: list[dict[str, Any]] = []
    seen_files: set[str] = set()
    total_models = 0
    total_gib = 0.0
    for r in roots:
        exists = r.is_dir()
        files = 0
        gib = 0.0
        cnt = 0
        if exists:
            try:
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    try:
                        key = os.path.normcase(os.path.realpath(str(p)))
                        if key in seen_files:
                            continue
                        seen_files.add(key)
                        sz = p.stat().st_size
                    except OSError:
                        continue
                    files += 1
                    gib += sz / GIB
            except OSError:
                pass
        for m in models:
            try:
                mp = Path(m.path).resolve()
            except OSError:
                continue
            if exists and (mp == r or r in mp.parents):
                cnt += 1
        tot, free = _usage(r)
        root_rows.append({"root": str(r), "exists": exists, "files": files, "models": cnt,
                          "used_gib": round(gib, 2), "total_gib": round(tot / GIB, 1) if tot else None,
                          "free_gib": round(free / GIB, 1) if free is not None else None,
                          "writable_target": str(r) == str(roots[0])})
        total_models += cnt
        total_gib += gib
    out: dict[str, Any] = {"roots": root_rows, "models": total_models, "footprint_gib": round(total_gib, 2),
                           "target": str(roots[0])}
    if duplicates and models:
        try:
            groups = find_duplicates(models)
            out["duplicate_groups"] = len(groups)
            out["duplicate_wasted_gib"] = round(sum(g["wasted_bytes"] for g in groups) / GIB, 2)
        except Exception:  # noqa: BLE001
            pass
    return out
