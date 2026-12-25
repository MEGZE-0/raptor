"""Placement planner and throughput estimates for local models.

Given a ModelInfo and a sysprobe.Profile, estimate:
  * KV-cache size for a context length and cache type
  * how weights split across VRAM / system RAM / SSD mmap
  * suggested context window and engine flags
  * throughput range (tok/s, images, video clips, xRT) - labelled as estimates

These are analytical estimates (bandwidth / active-bytes model), not benchmarks.
They are calibrated against typical llama.cpp numbers on RTX 3060-class GPUs.
"""
from __future__ import annotations

import math
from typing import Any

from .gguf import ModelInfo
from .sysprobe import Profile

MIB = 1 << 20
GIB = 1024.0  # MiB

KV_BYTES = {"f16": 2.0, "q8": 1.0625, "q8_0": 1.0625, "lowloss": 0.8, "q5": 0.6875, "q4": 0.5625}
KV_ALIASES = {"q8_0": "q8", "f16": "f16", "q8": "q8", "lowloss": "lowloss", "q5": "q5", "q4": "q4", "q4_0": "q4"}

_QUANT_BYTES_PER_PARAM = [
    ("IQ3_XXS", 0.26), ("IQ3_XS", 0.30), ("IQ3_S", 0.36), ("IQ3_M", 0.42),
    ("IQ2", 0.24), ("IQ4_XS", 0.50), ("IQ4_NL", 0.53), ("Q2_K", 0.31), ("Q3_K_S", 0.41),
    ("Q3_K_M", 0.43), ("Q3_K_L", 0.46), ("Q4_K_S", 0.53), ("Q4_K_M", 0.58), ("Q5_K_S", 0.61),
    ("Q5_K_M", 0.66), ("Q6_K", 0.78), ("Q8_0", 1.06), ("BF16", 2.0), ("FP16", 2.0), ("F16", 2.0),
    ("F32", 4.0), ("NVFP4", 0.56), ("MXFP4", 0.56),
]


def bytes_per_param(quant: str) -> float:
    q = (quant or "").upper()
    for key, val in _QUANT_BYTES_PER_PARAM:
        if q.startswith(key):
            return val
    if "Q4" in q:
        return 0.6
    if "Q8" in q:
        return 1.06
    if "Q3" in q:
        return 0.43
    if "Q5" in q:
        return 0.66
    if "Q6" in q:
        return 0.78
    if "IQ" in q:
        return 0.42
    return 0.6


def _norm_kv(kv: str | None) -> str:
    return KV_ALIASES.get((kv or "q8").lower(), "q8")


def is_moe(m: ModelInfo) -> bool:
    return bool(m.experts and m.experts > 1)


def active_fraction(m: ModelInfo) -> float:
    """Rough fraction of weights read per token (MoE: active experts share)."""
    if is_moe(m):
        used = m.experts_active or max(1, round((m.experts or 1) / 8))
        share = used / max(1, m.experts or 1)
        return min(0.6, max(0.03, 0.03 + 0.92 * share))
    return 1.0


def est_total_params_b(m: ModelInfo) -> float:
    if m.params and m.params > 0:
        return m.params / 1e9
    if m.kind == "safetensors":
        return m.size_gib / 2.0
    return m.size_gib / bytes_per_param(m.quant)


def kv_mb(m: ModelInfo, ctx: int, kv: str = "q8") -> float:
    """Estimated KV-cache size in MiB."""
    bpe = KV_BYTES[_norm_kv(kv)]
    layers = m.layers or 32
    emb = m.embedding_length
    # head_count / head_count_kv are not stored on ModelInfo; derive typical GQA from params
    if emb:
        # typical modern models: head_dim 128; kv heads often 1/4..1/8 of attention heads
        kv_heads = 8 if emb <= 4096 else 8
        head_dim = 128
        per_token = 2 * layers * kv_heads * head_dim * bpe
    else:
        per_token = layers * 1024 * bpe
    return ctx * per_token / MIB * 1.06  # +6% allocator overhead


def usable_vram_mb(p: Profile) -> float:
    if p.vram_mb <= 0:
        return 0.0
    g = p.gpu
    if g and g.unified:
        # Apple unified memory: models can use roughly 65% of RAM as GPU-wired memory
        return max(0.0, p.ram_total_mb * 0.65)
    return p.vram_mb * 0.93 - 160  # driver + desktop reserve


def ram_budget_mb(p: Profile) -> float:
    """System RAM that may hold model weights (spill / expert pool).

    Uses a blend of currently-available RAM and what would be available if the
    user closed heavy apps, keeping a reserve for the OS, the desktop and the
    KV cache. Conservative on purpose: exceeding it turns into SSD mmap.
    """
    if p.ram_total_mb <= 0:
        return 0.0
    if p.is_hybrid:
        return max(0.0, p.ram_available_mb * 0.55)
    reserve = max(1536.0, min(3072.0, p.ram_total_mb * 0.16))
    idle_budget = max(0.0, p.ram_total_mb * 0.80 - reserve)
    avail = p.ram_available_mb if p.ram_available_mb else p.ram_total_mb * 0.6
    now_budget = max(0.0, avail - reserve)
    if idle_budget > now_budget:
        return now_budget + 0.55 * (idle_budget - now_budget)
    return now_budget


def _ram_bw_gbs(p: Profile) -> float:
    g = p.gpu
    if p.is_hybrid and g and g.bandwidth_gbs:
        return g.bandwidth_gbs * 0.55
    return 24.0  # effective DDR4/DDR5 dual-channel bandwidth for CPU inference


def _disk_bw_gbs(p: Profile, measured: float | None = None) -> float:
    """Raw sequential read speed (GB/s) of the model disk.

    A fresh `ktx doctor --disk` measurement (diskprobe.json) wins; otherwise
    the conservative kind table is used.
    """
    if measured and measured > 0:
        return float(measured)
    kind = (p.disk_kind or "").lower()
    if "usb" in kind:
        # USB mass storage: UAS ~400 MB/s, USB2/bridge chips far less
        return 0.40 if ("ssd" in kind or "nvme" in kind) else 0.08
    if "nvme" in kind:
        return 2.6
    if "hdd" in kind:
        return 0.12
    if "ssd" in kind:
        return 0.9
    return 1.0  # unknown: assume SATA-class SSD


def _gpu_bw_gbs(p: Profile) -> float:
    g = p.gpu
    if not g:
        return 0.0
    if g.bandwidth_gbs:
        return float(g.bandwidth_gbs)
    if p.vram_mb:
        return p.vram_mb / 1024 * 30.0
    return 0.0


def _fmt_tps_range(lo: float, hi: float) -> str:
    def f(x: float) -> str:
        if x >= 100:
            return f"{x:.0f}"
        if x >= 10:
            return f"{x:.0f}"
        if x >= 1:
            return f"{x:.1f}"
        return f"{x:.2f}"
    return f"~{f(lo)}–{f(hi)} tok/s"


def _plan_estimate_speed(m: ModelInfo, p: Profile, gpu_bytes: float, ram_bytes: float,
                         disk_bytes: float, total_bytes: float,
                         disk_bw: float | None = None) -> tuple[float, float, str] | None:
    """Return (low, high, label) or None when not applicable."""
    if total_bytes <= 0:
        return None
    bw_gpu_raw = _gpu_bw_gbs(p)
    bw_ram = _ram_bw_gbs(p)
    bw_disk = _disk_bw_gbs(p, disk_bw)
    moe = is_moe(m)
    f = active_fraction(m)
    # Achievable fractions of peak bandwidth (memory bound decode):
    # GPU ~80% for dense, MoE gathers are less efficient; RAM ~70%, MoE ~50%;
    # disk streaming pays seek/scheduling overhead.
    t = 0.004  # fixed per-token overhead (sampling, scheduling, server)
    if gpu_bytes > 0:
        eff_gpu = bw_gpu_raw * (0.55 if moe else 0.80)
        if eff_gpu > 0:
            t += (gpu_bytes / 1024.0) * f / eff_gpu          # GB / (GB/s)
    if ram_bytes > 0:
        eff_ram = bw_ram * (0.50 if moe else 0.70)
        t += (ram_bytes / 1024.0) * f / eff_ram
    if disk_bytes > 0:
        eff_disk = bw_disk * (0.45 if moe else 0.35)
        t += (disk_bytes / 1024.0) * f / eff_disk
    if t <= 0:
        return None
    tps = 1.0 / t
    params_b = est_total_params_b(m)
    if not moe and params_b and params_b < 4:
        tps *= 0.85  # small dense models are limited by overhead, not bandwidth
    tps = min(tps, 420.0)
    lo, hi = tps * 0.75, tps * 1.28
    return round(lo, 2), round(hi, 2), _fmt_tps_range(lo, hi)


def _choose_ctx(m: ModelInfo, p: Profile, prefer: int, kv: str, buf_mb: float,
                parallel: int = 1) -> tuple[int, list[int]]:
    """Pick the context that fits best (prefer given ctx), plus the list of GPU-only ctx options."""
    usable = usable_vram_mb(p)
    grid = [2048, 4096, 8192, 16384, 32768, 65536, 131072]
    if m.context_length:
        grid = [g for g in grid if g <= max(m.context_length, 2048)]
    slots = max(1, int(parallel or 1))
    gpu_opts = []
    if usable > 0:
        for g in grid:
            if m.size_gib * 1024 + kv_mb(m, g, kv) * slots + buf_mb <= usable:
                gpu_opts.append(g)
    want = prefer if prefer in grid else min(grid, key=lambda g: abs(g - prefer))
    # prefer: largest grid value <= prefer that still fits in VRAM-only; if none, keep want but note spill
    fits_le = [g for g in gpu_opts if g <= want]
    pick = max(fits_le) if fits_le else want
    return pick, gpu_opts


def plan_for_model(m: ModelInfo, p: Profile, ctx: int | None = None, kv: str = "q8",
                   parallel: int = 1, disk_bw_gbs: float | None = None,
                   measured: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a full placement plan dict.

    This is the pure/deterministic core. `plan_model()` adds the measured
    benchmark and disk-probe lookups used by the CLI and dashboard.
    """
    ctx_pref = ctx or 8192
    kv = _norm_kv(kv)
    slots = max(1, int(parallel or 1))
    size_mb = m.size_gib * 1024
    usable = usable_vram_mb(p)
    ram_budget = ram_budget_mb(p)
    is_vl = m.category == "vision"
    buf_mb = 420.0 + (260.0 if is_vl else 0.0)

    out: dict[str, Any] = {
        "model": m.name, "path": m.path, "size_gib": m.size_gib, "category": m.category,
        "special": m.special, "quant": m.quant_label, "arch": m.arch, "layers": m.layers,
        "experts": m.experts, "moe": is_moe(m), "ctx_requested": ctx_pref, "kv": kv,
        "vram_total_gib": round(p.vram_mb / 1024, 1), "vram_usable_gib": round(usable / 1024, 2),
        "ram_total_gib": round(p.ram_total_mb / 1024, 1), "ram_budget_gib": round(ram_budget / 1024, 2),
        "placement": "gpu", "verdict": "", "gpu_layers": m.layers or 0, "total_layers": m.layers or 0,
        "gpu_part_gib": 0.0, "ram_part_gib": 0.0, "disk_part_gib": 0.0,
        "kv_gib_at_ctx": round(kv_mb(m, ctx_pref, kv) * slots / 1024, 2), "compute_gib": round(buf_mb / 1024, 2),
        "ctx_pick": ctx_pref, "ctx_gpu_fits": [], "speed_label": "—", "speed_low": None, "speed_high": None,
        "speed_source": "estimate", "measured": None, "parallel": slots,
        "note": "", "flags": [], "estimated": True,
    }

    # --- non-chat special categories
    if m.special == "nvfp4" and not _is_blackwell(p):
        out.update(placement="unsupported",
                   verdict=f"NVFP4 needs Blackwell-class tensor cores; {p.gpu.name if p.gpu else 'this GPU'} is not supported natively",
                   note="Requires a Blackwell GPU (RTX 50-series or newer) and the KineT-rex runtime.")
        return out
    if m.category == "research" or m.special == "finetune":
        if m.kind == "safetensors":
            if m.size_gib * 1024 + 900 <= usable:
                out.update(placement="gpu", verdict="Full-precision checkpoint fits in VRAM for FP16 inference",
                           gpu_part_gib=m.size_gib, note="For LoRA/QLoRA training budget ~1.5–2× VRAM; QLoRA (4-bit) needs less.")
            elif size_mb <= ram_budget + usable:
                out.update(placement="hybrid" if usable > 0 else "cpu",
                           verdict="Checkpoint spills to system RAM for inference; use 4-bit QLoRA for training")
            else:
                out.update(placement="mmap", verdict="Checkpoint exceeds VRAM + RAM; use GGUF quantised inference instead")
        else:
            out.update(placement="companion", verdict="Adapter file — load on top of its base model")
        return out
    if m.special in ("companion", "drafter"):
        f = "companion"
        out.update(placement=f, verdict="Companion file — loaded alongside its main model, not standalone")
        if m.category == "companion" and m.arch in ("clip",):
            out["note"] = "Vision projector: add roughly this size to the main model's VRAM usage."
        return out
    if m.category == "image":
        # diffusion pipeline: weights + vae + text encoder run sequentially
        pipeline_mb = size_mb + 700  # VAE decode + latents
        fits = pipeline_mb <= max(usable, 512)
        out.update(placement="runner", verdict="Diffusion model — needs a diffusion runner (ComfyUI-GGUF / sd.cpp)",
                   gpu_part_gib=m.size_gib, ctx_pick=0)
        base_s = 18.0 if p.vram_mb >= 11000 else (38.0 if p.vram_mb >= 7000 else 120.0)
        if not fits:
            base_s *= 3.0
        lo, hi = base_s * 0.7, base_s * 1.4
        out.update(speed_low=round(lo, 1), speed_high=round(hi, 1),
                   speed_label=f"~{lo:.0f}–{hi:.0f} s/img (est.)" if p.vram_mb >= 6000 else "very slow / low-VRAM mode")
        return out
    if m.category == "video":
        g6 = p.vram_mb >= 6000
        base_s = 150.0 if p.vram_mb >= 11000 else (240.0 if g6 else 600.0)
        out.update(placement="runner", verdict="Video diffusion — needs ComfyUI Wan 2.2 stack + sequential offload",
                   ctx_pick=0, speed_low=round(base_s * .65, 0), speed_high=round(base_s * 1.5, 0),
                   speed_label=f"~{int(base_s * .65)}–{int(base_s * 1.5)} s per short clip (est.)" if g6 else "needs 6+ GB VRAM")
        return out
    if m.category == "speech":
        xrt = 8.0 if p.vram_mb >= 4000 else 2.5
        if m.arch in ("parakeet", "ctranslate2"):
            xrt *= 2.0
        out.update(placement="runner", verdict="Speech-to-text — run with an STT runner (whisper.cpp-compatible)",
                   ctx_pick=0, speed_low=round(xrt * .7, 1), speed_high=round(xrt * 1.4, 1),
                   speed_label=f"~{xrt * 0.7:.0f}–{xrt * 1.4:.0f}× real-time (est.)")
        return out
    if m.category == "embedding":
        out.update(placement="gpu" if usable > 300 else "cpu", verdict="Embedding model — runs comfortably on CPU or GPU",
                   speed_label="~250–400 embeddings/s", speed_low=250, speed_high=400)
        return out

    # --- chat / LLM models
    # ctx pick (KV cache scales with the number of parallel slots)
    ctx_pick, gpu_opts = _choose_ctx(m, p, ctx_pref, kv, buf_mb, parallel=slots)
    kvm = kv_mb(m, ctx_pick, kv) * slots
    out["ctx_pick"] = ctx_pick
    out["ctx_gpu_fits"] = gpu_opts
    out["kv_gib_at_ctx"] = round(kvm / 1024, 2)
    need_mb = size_mb + kvm + buf_mb

    if usable > 0 and need_mb <= usable:
        placement = "gpu"
        gpu_part, ram_part, disk_part = size_mb, 0.0, 0.0
        verdict = f"Fits fully in {p.vram_gib:.0f} GB VRAM at {ctx_pick:,} ctx ({kv} cache), {max(0.0, (usable - need_mb) / 1024):.1f} GB headroom"
    elif usable > 0 and size_mb <= usable + ram_budget:
        placement = "hybrid"
        gpu_part = max(0.0, min(size_mb, usable - kvm - buf_mb))
        ram_part = min(size_mb - gpu_part, ram_budget)
        disk_part = max(0.0, size_mb - gpu_part - ram_part)
        if disk_part > 0:
            placement = "mmap"
            verdict = f"Weights exceed VRAM + RAM budget by {disk_part / 1024:.1f} GB — partial SSD mmap"
        else:
            verdict = f"Spills {ram_part / 1024:.1f} GB of weights to system RAM ({ctx_pick:,} ctx)"
    elif usable > 0:
        placement = "mmap"
        gpu_part = max(0.0, min(size_mb, usable - kvm - buf_mb))
        ram_part = min(size_mb - gpu_part, ram_budget)
        disk_part = max(0.0, size_mb - gpu_part - ram_part)
        verdict = f"Only {gpu_part / 1024:.1f} GB on GPU; {ram_part / 1024:.1f} GB RAM + {disk_part / 1024:.1f} GB SSD mmap"
    else:
        # CPU-only
        if size_mb <= ram_budget:
            placement, gpu_part, ram_part, disk_part = "cpu", 0.0, size_mb, 0.0
            verdict = f"CPU / RAM only ({m.size_gib:.1f} GB in {p.ram_total_gb:.0f} GB system RAM)"
        else:
            placement = "mmap"
            gpu_part = 0.0
            ram_part = min(size_mb, ram_budget)
            disk_part = max(0.0, size_mb - ram_part)
            verdict = f"CPU + SSD mmap ({disk_part / 1024:.1f} GB streamed from disk)"

    layers = m.layers or 32
    gpu_frac = (gpu_part / size_mb) if size_mb else 0.0
    gpu_layers = layers if placement == "gpu" else max(0, min(layers, int(math.floor(layers * gpu_frac))))
    spill_gib = (ram_part + disk_part) / 1024

    flags = []
    if placement == "gpu":
        flags = [f"-ngl {layers}", f"-c {ctx_pick}", "-fa on", f"-ctk {kv}", f"-ctv {kv}"]
    elif placement in ("hybrid", "mmap"):
        flags = [f"-ngl {gpu_layers}", f"-c {ctx_pick}", "-fa on", f"-ctk {kv}", f"-ctv {kv}"]
        if is_moe(m):
            n_cpu = max(1, min(layers, int(round(layers * (1 - gpu_frac)))))
            flags.append(f"--n-cpu-moe {n_cpu}")
        if placement == "mmap":
            flags.append("--load-mode mmap")
    elif placement == "cpu":
        flags = [f"-c {ctx_pick}", "-fa on", f"-ctk {kv}", f"-ctv {kv}"]

    sp = _plan_estimate_speed(m, p, gpu_part, ram_part, disk_part, size_mb, disk_bw=disk_bw_gbs)
    speed_label = sp[2] if sp else "—"
    if placement == "mmap":
        speed_label += " (SSD-bound, est.)"
    elif placement == "cpu":
        speed_label += " (CPU, est.)"

    note = ""
    if placement == "mmap" and disk_part > ram_part:
        note = ("Model is larger than the RAM budget: keep mmap ON, use an NVMe SSD, and keep the pagefile/swap on the SSD. "
                "Expect heavy paging and system stutter during load.")
    elif placement == "hybrid" and is_moe(m):
        note = "MoE model: only active experts are read per token, so RAM spill hurts far less than for a dense model."
    elif placement == "hybrid":
        note = "Dense model spill: every token reads the RAM-resident layers too — expect a large slowdown."
    if p.on_ac is False and placement in ("hybrid", "mmap", "cpu"):
        note = (note + " " if note else "") + "Laptop is on battery: plug in to avoid power-limit throttling."
    if m.context_length and ctx_pick > m.context_length:
        note = (note + " " if note else "") + f"Requested ctx exceeds model's trained context ({m.context_length:,})."

    out.update(
        placement=placement, verdict=verdict, gpu_layers=gpu_layers, total_layers=layers,
        gpu_part_gib=round(gpu_part / 1024, 2), ram_part_gib=round(ram_part / 1024, 2),
        disk_part_gib=round(disk_part / 1024, 2), spill_gib=round(spill_gib, 2),
        speed_label=speed_label, speed_low=sp[0] if sp else None, speed_high=sp[1] if sp else None,
        speed_source="estimate", note=note.strip(), flags=flags,
    )
    if measured:
        apply_measured(out, measured)
    return out


def apply_measured(plan: dict[str, Any], rec: dict[str, Any] | None) -> dict[str, Any]:
    """Replace the analytical speed range with a llama-bench measurement when present."""
    if not rec:
        return plan
    try:
        tg = float(rec.get("tg_tps") or 0)
        pp = float(rec.get("pp_tps") or 0)
    except (TypeError, ValueError):
        return plan
    if tg <= 0 and pp <= 0:
        return plan
    if tg > 0:
        plan["speed_low"] = round(tg * 0.9, 2)
        plan["speed_high"] = round(tg * 1.1, 2)
        label = f"{tg:.1f} tok/s measured"
        if pp > 0:
            label += f" · prompt {pp:.0f} t/s"
        plan["speed_label"] = label
        plan["speed_source"] = "measured"
        plan["estimated"] = False
    else:
        plan["speed_label"] = f"prompt {pp:.0f} t/s measured"
        plan["speed_source"] = "measured"
        plan["estimated"] = False
    plan["measured"] = {
        "tg_tps": tg if tg > 0 else None, "pp_tps": pp if pp > 0 else None,
        "ctx": rec.get("ctx"), "kv": rec.get("kv"), "at": rec.get("at"), "when": rec.get("when"),
    }
    return plan


def plan_model(m: ModelInfo, p: Profile, ctx: int | None = None, kv: str = "q8",
               parallel: int = 1, use_measured: bool = True) -> dict[str, Any]:
    """Plan a model using measured data when available.

    * disk read bandwidth from a fresh `ktx doctor --disk` probe for the model volume
    * generation/prompt throughput from `ktx bench` for this model / ctx / kv
    """
    kvn = _norm_kv(kv)
    disk_bw = None
    if use_measured:
        try:
            from . import diskbench
            disk_bw = diskbench.lookup_for(p.disk_path)
        except Exception:  # noqa: BLE001
            disk_bw = None
    pl = plan_for_model(m, p, ctx, kvn, parallel=parallel, disk_bw_gbs=disk_bw)
    if use_measured:
        try:
            from . import benchstore
            rec = benchstore.lookup(m.id, int(pl.get("ctx_pick") or ctx or 8192), kvn)
            if rec:
                apply_measured(pl, rec)
        except Exception:  # noqa: BLE001
            pass
    return pl


def _is_blackwell(p: Profile) -> bool:
    g = p.gpu
    name = g.name if g else ""
    import re
    return bool(re.search(r"RTX\s*5\d{3}|Blackwell|B200|GB200", name, re.I))


def fit_summary(models: list[ModelInfo], p: Profile, ctx: int | None = None, kv: str = "q8") -> list[dict]:
    rows = []
    for m in models:
        plan = plan_for_model(m, p, ctx, kv)
        rows.append(plan)
    return rows
