"""GGUF metadata reader and model scanner.

Reads only the metadata header (never the tensor data), groups multi-part GGUF shards,
classifies every file (LLM, vision, image, video, speech, embedding, companion) and
caches results in ~/.raptor/scan-cache.json so repeated listings are instant.
"""
from __future__ import annotations

import os
import re
import struct
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

from .util import GIB, MIB, read_json, write_json, home_dir, models_roots

GGUF_MAGIC = b"GGUF"

_SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

# llama.cpp general.file_type -> human label (subset likely to appear)
_FTYPE = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 4: "Q5_0", 5: "Q5_1", 6: "Q8_1", 7: "Q8_0",
    8: "Q2_K", 9: "Q2_K_S", 10: "Q3_K_S", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L",
    14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS",
    20: "IQ2_XS", 21: "IQ3_XXS", 22: "IQ1_S", 23: "IQ3_XXS", 24: "IQ3_S", 25: "IQ2_S",
    26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_M", 29: "IQ4_NL", 30: "IQ4_XS", 31: "IQ1_M",
    32: "BF16", 33: "Q4_0_4_4", 34: "Q4_0_4_8", 35: "Q4_0_8_8", 36: "TQ1_0", 37: "TQ2_0",
    38: "MXFP4", 39: "NVFP4",
}

_QUANT_RE = re.compile(r"(IQ\d[_A-Z0-9]*|Q\d_K[_A-Z0-9]*|Q\d_\d[_A-Z0-9]*|BF16|FP16|F16|F32|MXFP4|NVFP4|int8|int4)", re.I)

_SPLIT_RE = re.compile(r"^(?P<base>.+?)-(?P<i>\d{5})-of-(?P<n>\d{5})\.(?:gguf|safetensors)$", re.I)
_HF_SAFE_RE = re.compile(r"^(?P<base>.+?)-(?P<i>\d{5})-of-(?P<n>\d{5})\.safetensors$", re.I)

COMPANION_ARCHS = {"clip", "vae", "t5encoder", "lora", "dflash", "silero_vad", "onnx"}
SPEECH_ARCHS = {"cohere_v2", "parakeet", "ctranslate2", "whisper", "wav2vec2"}
EMBED_ARCHS = {"nomic-bert", "bert", "bge", "roberta", "qwen3-embedding"}
VIDEO_ARCHS = {"wan", "hunyuan_video", "ltx"}
DIFFUSION_ARCHS = {"flux", "sd3", "qwen_image", "diffusion", "z_image"}
CHAT_ARCH_HINTS = ("qwen", "llama", "mistral", "deepseek", "gemma", "phi", "internlm", "yi",
                   "mixtral", "granite", "glm", "helium", "flint", "inkling", "command")


class GGUFError(Exception):
    pass


def _read_str(f, v2: bool = True) -> str:
    if v2:
        n = struct.unpack("<Q", f.read(8))[0]
    else:
        n = struct.unpack("<I", f.read(4))[0]
    if n > 64 * MIB:
        raise GGUFError("string too large (corrupt header?)")
    return f.read(n).decode("utf-8", "replace")


def read_metadata(path: str | Path, max_kv: int = 100_000) -> dict:
    """Read a GGUF header and return selected metadata. Raises GGUFError if malformed."""
    p = Path(path)
    want_exact = {
        "general.architecture", "general.name", "general.basename", "general.size_label",
        "general.file_type", "general.parameter_count", "general.quantized_by",
        "general.description", "general.version", "general.organization",
        "general.type",
        "tokenizer.ggml.model", "tokenizer.ggml.bos_token_id", "split.count",
        "split.no", "split.tensors.count",
    }
    want_suffix = (
        ".context_length", ".block_count", ".expert_count", ".expert_used_count",
        ".embedding_length", ".head_count", ".head_count_kv", ".file_type", ".parameter_count",
        ".vocab_size", ".feed_forward_length",
    )
    out: dict = {}
    try:
        with open(p, "rb") as f:
            if f.read(4) != GGUF_MAGIC:
                raise GGUFError("not a GGUF file")
            ver = struct.unpack("<I", f.read(4))[0]
            out["gguf_version"] = ver
            out["tensor_count"] = struct.unpack("<Q", f.read(8))[0]
            n_kv = struct.unpack("<Q", f.read(8))[0]
            if n_kv > max_kv:
                raise GGUFError(f"implausible metadata count {n_kv}")
            v2 = ver >= 2

            def read_value(t: int, depth: int = 0):
                if t in _SCALAR:
                    raw = f.read(_SCALAR[t])
                    if t == 0:
                        return raw[0]
                    if t == 1:
                        return struct.unpack("<b", raw)[0]
                    if t == 2:
                        return struct.unpack("<H", raw)[0]
                    if t == 3:
                        return struct.unpack("<h", raw)[0]
                    if t == 4:
                        return struct.unpack("<I", raw)[0]
                    if t == 5:
                        return struct.unpack("<i", raw)[0]
                    if t == 6:
                        return struct.unpack("<f", raw)[0]
                    if t == 7:
                        return bool(raw[0])
                    if t == 10:
                        return struct.unpack("<Q", raw)[0]
                    if t == 11:
                        return struct.unpack("<q", raw)[0]
                    if t == 12:
                        return struct.unpack("<d", raw)[0]
                if t == 8:
                    return _read_str(f, v2)
                if t == 9:
                    et = struct.unpack("<I", f.read(4))[0]
                    if v2:
                        n = struct.unpack("<Q", f.read(8))[0]
                    else:
                        n = struct.unpack("<I", f.read(4))[0]
                    # arrays we never need are skipped, not materialised
                    if et == 8:
                        return {"__array__": "strings", "n": n}
                    if et == 9 or depth > 2:
                        # nested arrays inside metadata: skip conservatively
                        raise GGUFError("nested array not supported in header")
                    size = _SCALAR.get(et, 0)
                    if size == 0:
                        raise GGUFError(f"unknown array element type {et}")
                    end = f.tell() + size * n
                    f.seek(end)
                    return {"__array__": et, "n": n}
                raise GGUFError(f"unknown value type {t}")

            for _ in range(n_kv):
                k = _read_str(f, v2)
                t = struct.unpack("<I", f.read(4))[0]
                keep = k in want_exact or k.endswith(want_suffix)
                if t == 9:
                    # read array element type & count, then skip data entirely (never needed)
                    et = struct.unpack("<I", f.read(4))[0]
                    n = struct.unpack("<Q", f.read(8))[0] if v2 else struct.unpack("<I", f.read(4))[0]
                    if et == 8:
                        # variable length: must walk
                        if k in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type"):
                            for _i in range(n):
                                ln = struct.unpack("<Q", f.read(8))[0] if v2 else struct.unpack("<I", f.read(4))[0]
                                f.seek(ln, 1)
                            if keep:
                                out[k] = f"<{n} strings>"
                        else:
                            for _i in range(n):
                                ln = struct.unpack("<Q", f.read(8))[0] if v2 else struct.unpack("<I", f.read(4))[0]
                                f.seek(ln, 1)
                            if keep:
                                out[k] = f"<{n} strings>"
                    else:
                        size = _SCALAR.get(et)
                        if size is None:
                            raise GGUFError(f"unknown array element type {et}")
                        f.seek(size * n, 1)
                        if keep:
                            out[k] = {"__array__": et, "n": n}
                else:
                    val = read_value(t)
                    if keep:
                        out[k] = val
    except GGUFError:
        raise
    except (OSError, struct.error, ValueError) as e:
        raise GGUFError(f"{type(e).__name__}: {e}") from e

    # normalise
    arch = out.get("general.architecture", "")
    if isinstance(arch, bytes):
        arch = arch.decode("utf-8", "replace")
    res: dict = {
        "gguf_version": out.get("gguf_version"),
        "tensor_count": out.get("tensor_count"),
        "arch": arch,
        "general_type": out.get("general.type", ""),
        "name": out.get("general.name") or out.get("general.basename") or "",
        "quantized_by": out.get("general.quantized_by", ""),
        "file_type": out.get("general.file_type"),
        "quant_ftype": _FTYPE.get(out.get("general.file_type")) if isinstance(out.get("general.file_type"), int) else None,
        "params": out.get("general.parameter_count"),
        "context_length": None,
        "block_count": None,
        "expert_count": None,
        "expert_used_count": None,
        "embedding_length": None,
        "head_count": None,
        "head_count_kv": None,
        "feed_forward_length": None,
        "tokenizer": out.get("tokenizer.ggml.model", ""),
        "description": out.get("general.description", ""),
        "size_label": out.get("general.size_label", ""),
    }
    if arch:
        for key in ("context_length", "block_count", "expert_count", "expert_used_count",
                    "embedding_length", "head_count", "head_count_kv", "feed_forward_length",
                    "parameter_count", "file_type", "vocab_size"):
            v = out.get(f"{arch}.{key}")
            if v is not None:
                if key == "file_type":
                    if res["quant_ftype"] is None:
                        res["quant_ftype"] = _FTYPE.get(v) if isinstance(v, int) else None
                elif key == "parameter_count":
                    res["params"] = res["params"] or v
                else:
                    res[key] = v
    if arch and not res["quant_ftype"] and out.get("general.file_type") is None:
        pass
    return res


@dataclass
class ModelInfo:
    id: str
    path: str                 # primary path (first shard for split files)
    shards: list[str] = field(default_factory=list)
    size_gib: float = 0.0
    kind: str = "file"        # gguf | safetensors | onnx | other
    category: str = "llm"     # llm | security | vision | image | video | speech | embedding | research | companion
    role: str = ""
    name: str = ""
    arch: str = ""
    quant: str = ""
    context_length: int | None = None
    layers: int | None = None
    experts: int | None = None
    experts_active: int | None = None
    params: int | None = None
    embedding_length: int | None = None
    head_count: int | None = None
    head_count_kv: int | None = None
    feed_forward_length: int | None = None
    special: str | None = None   # finetune | runner | companion | drafter | nvfp4 | kinetrex
    family: str = "?"
    folder: str = ""
    mtime: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelInfo":
        fields = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in fields})

    @property
    def size_mb(self) -> float:
        return self.size_gib * 1024

    @property
    def quant_label(self) -> str:
        if self.quant:
            return self.quant
        return "FP16/BF16" if self.kind == "safetensors" else "—"

    @property
    def is_moe(self) -> bool:
        return bool(self.experts and self.experts > 1)


def _guess_quant(filename: str, meta: dict | None) -> str:
    m = _QUANT_RE.search(filename)
    if m:
        q = m.group(1).upper()
        return {"F16": "F16", "FP16": "F16"}.get(q, q)
    if meta and meta.get("quant_ftype"):
        return str(meta["quant_ftype"])
    return ""


_FAMILY_BY_ARCH = [
    ("qwen4exp", "QW"), ("qwen35", "QW"), ("qwen3vl", "QW"), ("qwen3moe", "QW"), ("qwen3", "QW"),
    ("qwen2vl", "QW"), ("qwen2", "QW"), ("flint", "KI"), ("inkling", "KI"), ("deepseek2", "DS"),
    ("deepseek", "DS"), ("llama", "LL"), ("mistral", "MS"), ("mixtral", "MS"), ("gemma", "GM"),
    ("phi", "PH"), ("wan", "WF"), ("t5encoder", "WF"), ("clip", "VL"), ("vae", "VA"),
    ("nomic-bert", "NM"), ("cohere", "CO"), ("parakeet", "NV"), ("silero", "SI"),
    ("dflash", "QW"), ("ctranslate2", "WH"), ("onnx", "ON"), ("lora", "LR"),
]

_SECURITY_WORDS = ("security", "cyber", "exploit", "hack", "rab", "pentest", "sploit", "redteam", "forensic")
_IMAGE_WORDS = ("qwen-image", "qwen_image", "diffusion", "sd3", "flux")
_VIDEO_WORDS = ("wan2", "wan22", "ti2v", "i2v", "t2v", "hunyuan_video")
_SPEECH_WORDS = ("whisper", "transcribe", "parakeet", "vad", "cleanup", "speech", "tts")
_EMBED_WORDS = ("embed", "bge-", "e5-")
_COMPANION_WORDS = ("mmproj", "vae", "lora", "encoder", "drafter", "dflash", "head.pt", "adapter_model", "cleanup_tagger")


def classify(name: str, rel: str, meta: dict | None, kind: str, size_gib: float, shard_count: int = 1) -> tuple[str, str, str | None, str]:
    """Return (category, role, special, family)."""
    low = (name + " " + rel).lower()
    arch = (meta or {}).get("arch", "") if meta else ""
    n = (meta or {}).get("name", "") if meta else ""
    name_low = n.lower()
    quant = _guess_quant(name, meta)

    family = "?"
    for key, fam in _FAMILY_BY_ARCH:
        if arch.startswith(key):
            family = fam
            break
    if family == "?":
        if "qwen" in low:
            family = "QW"
        elif "deepseek" in low:
            family = "DS"
        elif "mistral" in low or "devstral" in low:
            family = "MS"
        elif "cohere" in low:
            family = "CO"
        elif "whisper" in low:
            family = "WH"
        elif "nomic" in low:
            family = "NM"
        elif "silero" in low:
            family = "SI"
        elif "wan" in low:
            family = "WF"

    special = None
    if "nvfp4" in quant.lower() or arch == "flint":
        special = "nvfp4"
    if arch in ("flint", "inkling2_loop") or arch.startswith("inkling"):
        special = special or "kinetrex"
    if arch in COMPANION_ARCHS or "mmproj" in low or (kind == "gguf" and "clip" in arch):
        special = "companion"
    if "lora" in low or "adapter_model" in low or "mmproj" in low or arch in ("clip", "vae", "t5encoder", "lora", "dflash", "silero_vad", "onnx"):
        special = "companion"
    if arch == "dflash":
        special = "drafter"
        cat, role = "companion", "DFlash2 speculative drafter companion"
        return cat, role, special, family

    # --- category
    if arch in EMBED_ARCHS or any(w in low for w in _EMBED_WORDS) and "image" not in low:
        cat = "embedding"
        role = "Text embeddings for RAG / semantic search"
    elif arch in SPEECH_ARCHS or any(w in low for w in _SPEECH_WORDS):
        cat = "speech"
        role = "Speech-to-text / audio utility"
        if arch in ("silero_vad", "onnx") or "cleanup" in low or "vad" in low:
            cat, special, role = "companion", "companion", "Speech pipeline utility (VAD / cleanup)"
    elif arch == "t5encoder" or arch == "vae" and "wan" in low:
        cat, special, role = "companion", "companion", "Video pipeline companion (encoder / VAE)"
    elif arch == "wan" or any(w in low for w in _VIDEO_WORDS):
        cat, special, role = "video", "runner", "Video diffusion model (text/image to video)"
    elif arch == "vae" or "vae" in low:
        cat, special, role = "companion", "companion", "VAE decoder companion"
    elif ("qwen-image" in low or "qwen_image" in low or "diffusion" in low
          or "qwen-image" in name_low or "qwen_image" in name_low) and "chat" not in low and "qwen3vl" not in arch:
        cat, special, role = "image", "runner", "Image diffusion model"
    elif arch in ("qwen3vl", "qwen2vl") and ("image" in low or "qwen-image" in low or "qwen_image" in low):
        cat, role = "vision" if special != "companion" else "companion", "Multimodal vision / chat companion"
    elif arch == "clip" or "mmproj" in low:
        cat, special, role = "companion", "companion", "Vision projector (mmproj)"
    elif arch in ("qwen3vl", "qwen2vl"):
        cat, role = "vision", "Vision-language chat model"
    elif arch in DIFFUSION_ARCHS:
        cat, special, role = "image", "runner", "Image diffusion model"
    elif kind == "safetensors" and arch in ("lora", "adapter"):
        cat, special, role = "research", "finetune", "LoRA adapter"
    elif kind == "safetensors" and ("adapter" in low or "lora" in low):
        cat, special, role = "research", "finetune", "LoRA adapter"
    elif kind == "safetensors" and shard_count >= 1 and ("model-" in low or "model.safetensors" in low):
        cat, special, role = "research", "finetune", "Full-precision Hugging Face checkpoint"
    elif any(w in low for w in _SECURITY_WORDS) and special is None:
        cat, role = "security", "Security specialist model"
    else:
        cat, role = "llm", "Language model"
        if special is None and ("qwen4" in low or "qwen3.5" in low or "qwen3.5-" in low):
            special = None
    if any(w in low for w in _COMPANION_WORDS) and cat not in ("speech",):
        special = "companion"
    return cat, role, special, family


_DRIVE_PRUNE_DIRS = frozenset({
    "windows", "$recycle.bin", "system volume information",
    "program files", "program files (x86)", "programdata", "appdata",
    ".local", ".hermes", ".config", ".cache",
    "checkpoints", "voices", "wakewords", "cutout-models",
    ".git", "node_modules", ".venv", "venv", "__pycache__", "site-packages",
    "proc", "sys", "dev", "run",
})

_NON_MODEL_PATH_PARTS = frozenset({
    ".local", ".hermes", ".config", ".cache", "appdata", "programdata",
    "checkpoints", "hf_cache", "voices", "wakewords", "cutout-models",
    "adapters", "loras", "site-packages", "node_modules", ".venv", "venv",
    "__pycache__", ".git",
})

_ADAPTER_TOKENS = ("adapter_model", "adapter.gguf", "lora", "peft")

_COMPANION_TOKENS = (
    "mmproj", "projector", "imatrix", "tokenizer", "semantic_codec",
    "w2v-bert", "realesr", "upscale", "cleanup-", "cutout", "wakeword",
    "vae", "controlnet", "unet", "diffusion_pytorch_model",
    "text_encoder", "clip_", "t5_", ".part", ".tmp",
)


def _is_non_model_file(path: Path, meta: dict | None = None, total_size: int | None = None) -> bool:
    """Return True if *path* is an adapter, companion component, stub, or app-internal file."""
    name_low = path.name.lower()
    suffix = path.suffix.lower()

    if suffix not in (".gguf", ".safetensors"):
        return True
    if any(tok in name_low for tok in _COMPANION_TOKENS):
        return True

    parent_parts_low = [p.lower() for p in path.parent.parts]
    if any(p in _NON_MODEL_PATH_PARTS for p in parent_parts_low):
        return True

    parent_low = str(path.parent).lower()
    if any(tok in name_low or tok in parent_low for tok in _ADAPTER_TOKENS):
        return True

    if meta:
        gtype = str(meta.get("general_type") or meta.get("general.type") or "").lower()
        arch = str(meta.get("arch") or "").lower()
        if gtype == "adapter" or "adapter" in arch or "lora" in arch:
            return True

    try:
        size_bytes = total_size if total_size is not None else path.stat().st_size
    except OSError:
        return True

    if size_bytes <= 0:
        return True

    if suffix == ".safetensors" and size_bytes < 100 * MIB:
        return True

    return False


def list_drives() -> list[Path]:
    """Return mounted local drive roots (Windows: C:\\, D:\\, ...; POSIX: /, /home, /mnt, /media)."""
    if os.name == "nt":
        drives: list[Path] = []
        mask = 0
        try:
            import ctypes
            mask = int(ctypes.windll.kernel32.GetLogicalDrives())
        except Exception:  # noqa: BLE001
            mask = 0
        for i in range(26):
            if mask and not (mask & (1 << i)):
                continue
            letter = chr(ord("A") + i)
            p = Path(f"{letter}:\\")
            if letter in ("A", "B"):
                # Skip unready floppy drives without triggering media prompts
                try:
                    if not p.is_dir():
                        continue
                except OSError:
                    continue
            else:
                try:
                    if not p.is_dir():
                        continue
                except OSError:
                    continue
            drives.append(p)
        return drives
    roots = [Path(d) for d in ("/", "/home", "/mnt", "/media") if Path(d).is_dir()]
    return roots or [Path("/")]


def _collect_models_from_files(
    all_files: list[Path],
    roots: list[Path],
    use_cache: bool = True,
    progress: Callable[[str], None] | None = None,
) -> list[ModelInfo]:
    """Group shards, read/cache GGUF metadata, and build sorted ModelInfo entries."""
    cache_path = home_dir() / "scan-cache.json"
    cache: dict = read_json(cache_path, {}) if use_cache else {}
    new_cache: dict = {}
    seen_real: set[str] = set()
    items: list[ModelInfo] = []

    all_files = sorted(all_files, key=lambda p: str(p).lower())

    # group split GGUF shards and skip HF blob duplicates (realpath dedupe)
    groups: dict[str, list[Path]] = {}
    for f in all_files:
        # Defer safetensors size check until shards are summed; reject non-models early
        if f.suffix.lower() != ".safetensors" and _is_non_model_file(f):
            continue
        if f.suffix.lower() == ".safetensors" and _is_non_model_file(f, total_size=100 * MIB):
            continue
        try:
            real = os.path.realpath(f)
        except OSError:
            real = str(f)
        m = _SPLIT_RE.match(f.name)
        if m:
            key = f"S:{f.parent}|{(m.group('base') + '.' + f.suffix.lower().lstrip('.')).lower()}"
        else:
            key = f"F:{real.lower()}"
        if key in groups:
            continue
        if key.startswith("F:"):
            if key in seen_real:
                continue
            seen_real.add(key)
        groups[key] = [f]

    # attach remaining shards of split sets
    for f in all_files:
        m = _SPLIT_RE.match(f.name)
        if not m:
            continue
        key = f"S:{f.parent}|{(m.group('base') + '.' + f.suffix.lower().lstrip('.')).lower()}"
        if key in groups and f not in groups[key] and len(groups[key]) < int(m.group("n")):
            groups[key].append(f)

    for _key, files in groups.items():
        files.sort()
        primary = files[0]
        total_size = 0
        for f in files:
            try:
                total_size += f.stat().st_size
            except OSError:
                pass
        size_gib = round(total_size / GIB, 2)
        rel = _rel(primary, roots)
        kind = primary.suffix.lower().lstrip(".")
        meta = None
        try:
            st_size = primary.stat().st_size if primary.exists() else 0
            st_mtime = primary.stat().st_mtime if primary.exists() else 0.0
        except OSError:
            st_size = 0
            st_mtime = 0.0
        ck = f"{os.path.realpath(primary)}|{st_size}"
        prev = cache.get(ck)
        if prev:
            meta = prev
        elif kind == "gguf":
            try:
                meta = read_metadata(primary)
            except GGUFError:
                meta = None
            except OSError:
                meta = None
        if _is_non_model_file(primary, meta=meta, total_size=total_size):
            continue
        new_cache[ck] = meta
        if progress:
            progress(str(primary))
        cat, role, special, family = classify(primary.name, rel + " " + primary.parent.name, meta, kind, size_gib, len(files))
        quant = _guess_quant(primary.name, meta)
        name = (meta or {}).get("name") or _pretty_name(primary.name)
        if len(name.strip()) <= 2:
            name = _pretty_name(primary.name)
        if kind == "safetensors":
            name = _safetensors_label(primary) + " [safetensors]"
        mid = re.sub(r"[^a-z0-9]+", "-", (primary.stem + "-" + str(len(files))).lower()).strip("-")[:48]
        items.append(ModelInfo(
            id=mid, path=str(primary), shards=[str(f) for f in files], size_gib=size_gib,
            kind=kind, category=cat, role=role, name=name, arch=(meta or {}).get("arch", ""),
            quant=quant, context_length=(meta or {}).get("context_length"),
            layers=(meta or {}).get("block_count"), experts=(meta or {}).get("expert_count"),
            experts_active=(meta or {}).get("expert_used_count"),
            params=(meta or {}).get("params"), embedding_length=(meta or {}).get("embedding_length"),
            head_count=(meta or {}).get("head_count"), head_count_kv=(meta or {}).get("head_count_kv"),
            feed_forward_length=(meta or {}).get("feed_forward_length"),
            special=special, family=family, folder=primary.parent.name,
            mtime=st_mtime,
        ))
    items.sort(key=lambda m: (-m.size_gib, m.name.lower()))
    if use_cache:
        try:
            write_json(cache_path, new_cache)
        except OSError:
            pass
    return items


def scan_models(roots: list[Path] | None = None, use_cache: bool = True, progress=None) -> list[ModelInfo]:
    """Scan model roots for GGUF / safetensors files and return ModelInfo entries."""
    roots = roots or models_roots()
    exts = {".gguf", ".safetensors"}
    all_files: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [
                d for d in dirnames
                if d.lower() not in _DRIVE_PRUNE_DIRS and d not in ("temp", ".no_exist", "blobs", "refs")
            ]
            for fn in filenames:
                if Path(fn).suffix.lower() in exts:
                    all_files.append(Path(dirpath) / fn)
    return _collect_models_from_files(all_files, roots, use_cache=use_cache, progress=progress)


def scan_drives(
    drives: list[Path] | None = None,
    *,
    max_depth: int = 7,
    progress: Callable[[str, int, int], None] | None = None,
) -> tuple[list[ModelInfo], list[Path]]:
    """Safely walk mounted drives for model files and return (models, unique_parent_folders)."""
    target_drives = drives if drives is not None else list_drives()
    exts = {".gguf", ".safetensors"}
    all_files: list[Path] = []
    dirs_scanned = 0

    for drive in target_drives:
        dpath = Path(drive)
        try:
            if not dpath.is_dir():
                continue
        except OSError:
            continue
        base_depth = len(dpath.parts)
        for dirpath, dirnames, filenames in os.walk(
            dpath,
            topdown=True,
            onerror=lambda _err: None,
            followlinks=False,
        ):
            dirs_scanned += 1
            cur_depth = len(Path(dirpath).parts) - base_depth
            if cur_depth >= max_depth:
                dirnames[:] = []
            else:
                dirnames[:] = [d for d in dirnames if d.lower() not in _DRIVE_PRUNE_DIRS]
            for fn in filenames:
                if Path(fn).suffix.lower() in exts:
                    all_files.append(Path(dirpath) / fn)
            if progress and (dirs_scanned == 1 or dirs_scanned % 40 == 0):
                progress(dirpath, dirs_scanned, len(all_files))

    models = _collect_models_from_files(all_files, [Path(d) for d in target_drives], use_cache=True)
    folders = sorted({Path(m.path).parent for m in models}, key=lambda p: str(p).lower())
    if progress:
        progress("", dirs_scanned, len(models))
    return models, folders


def _safetensors_label(primary: Path) -> str:
    """Human name for a .safetensors file: HF snapshot repo name or cleaned file name."""
    parts = primary.parts
    stem = _SPLIT_RE.sub(lambda mm: mm.group("base"), primary.name)
    stem = re.sub(r"\.safetensors$", "", stem, flags=re.I)
    stem_pretty = _pretty_name(stem + ".gguf")
    generic = ("model", "model safetensors", "diffusion pytorch model", "diffusion pytorch lora")
    if "snapshots" in parts:
        i = parts.index("snapshots")
        repo = parts[i - 1] if i > 0 else primary.parent.name
        if stem.lower().startswith("adapter"):
            return f"{repo} adapter"
        return repo
    if stem_pretty.lower() in generic:
        folder = primary.parent.name
        is_hash = bool(re.fullmatch(r"[0-9a-f]{16,}", folder.lower() or ""))
        return stem_pretty.title() if (is_hash or not folder) else folder
    return stem_pretty


def _rel(p: Path, roots: list[Path]) -> str:
    for r in roots:
        try:
            return str(p.relative_to(r))
        except ValueError:
            continue
    return p.name


def _pretty_name(filename: str) -> str:
    s = Path(filename).stem
    s = _SPLIT_RE.sub(lambda m: m.group("base"), s + ".gguf") if _SPLIT_RE.match(filename) else s
    s = re.sub(r"[-_.]+", " ", s).strip()
    return s


def auto_pick(infos: list[ModelInfo]) -> ModelInfo | None:
    """Pick the most useful chat model for the hardware (largest GGUF chat model that fits 100% in VRAM, else smallest spill)."""
    from .sysprobe import probe
    from .planner import plan_for_model
    prof = probe()
    best = None
    best_key = None
    for m in infos:
        if m.kind != "gguf" or m.category not in ("llm", "security"):
            continue
        if m.special in ("companion", "runner", "drafter"):
            continue
        plan = plan_for_model(m, prof, 8192)
        order = {"gpu": 0, "hybrid": 1, "ram": 2, "mmap": 3, "unsupported": 9}.get(plan["placement"], 9)
        score = 0.0
        if m.category == "llm":
            score += 2.0
        # prefer models in the 7-15 GB sweet spot for local chat
        if plan["placement"] == "gpu":
            score += 1.5 + m.size_gib / 20
        key = (order, -score, m.size_gib)
        if best_key is None or key < best_key:
            best, best_key = m, key
    return best
