"""Model roles: auto-pairing vision projectors and serving-mode helpers."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def wants_vision(m_or_path: Any, category: str = "", arch: str = "", name: str = "") -> bool:
    """True when a model is a vision-capable LLM that may have an mmproj companion."""
    if not isinstance(m_or_path, (str, Path)):
        category = getattr(m_or_path, "category", category) or ""
        arch = getattr(m_or_path, "arch", arch) or ""
        name = getattr(m_or_path, "name", name) or ""
        path = str(getattr(m_or_path, "path", "") or "")
    else:
        path = str(m_or_path)
    low = f"{category} {arch} {name} {Path(path).name}".lower()
    if category == "vision":
        return True
    return any(tok in low for tok in ("qwen2.5-vl", "qwen2.5vl", "qwen3-vl", "qwen3vl", "qwen2-vl", "qwen2vl",
                                      "llava", "gemma-3", "gemma3", "minicpm-v", "minicpmv", "pixtral",
                                      "internvl", "smolvlm", "moondream", "vision"))


def _is_mmproj(c: Any) -> bool:
    if getattr(c, "kind", "") != "gguf":
        return False
    text = f"{getattr(c, 'name', '')} {Path(str(getattr(c, 'path', ''))).name}".lower()
    if "mmproj" in text or "projector" in text:
        return True
    return getattr(c, "category", "") == "companion" and getattr(c, "arch", "") in ("clip", "siglip")


def find_mmproj_for_plan(plan: dict[str, Any] | None = None, model_path: str | None = None,
                         category: str | None = None, name: str | None = None,
                         models: list[Any] | None = None) -> str | None:
    """Find the best mmproj-*.gguf companion for a model/plan.

    Preference: same directory, then same folder name; ignores files that are
    not GGUF projectors. Returns an absolute path string or None.
    """
    plan = plan or {}
    model_path = str(model_path or plan.get("path") or "")
    if not model_path:
        return None
    category = category if category is not None else str(plan.get("category") or "")
    name = name if name is not None else str(plan.get("model") or "")
    if not wants_vision(model_path, category=category, name=name):
        return None
    if models is None:
        try:
            from .gguf import scan_models
            models = scan_models()
        except Exception:  # noqa: BLE001
            models = []
    cands = [c for c in models if _is_mmproj(c)]
    if not cands:
        return None
    mp = Path(model_path)
    parent = mp.parent
    same_dir = [c for c in cands if Path(str(c.path)).parent == parent]
    if not same_dir:
        folder = mp.parent.name
        same_dir = [c for c in cands if getattr(c, "folder", "") == folder]
    if not same_dir:
        return None
    # prefer a single-file projector, then the smallest sane one (f16 before f32/bf16 is not guaranteed; pick lexicographically)
    same_dir.sort(key=lambda c: (len(getattr(c, "shards", []) or []), str(c.path).lower()))
    c = same_dir[0]
    p = Path(str(c.path))
    if not p.is_file():
        return None
    return str(p.resolve()) if not p.is_absolute() else str(p)
