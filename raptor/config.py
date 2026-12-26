"""Configuration for RAPTOR (raptor): ~/.raptor/config.json.

Cross-platform, stdlib only. Unknown keys are preserved; invalid values fall back
to defaults with a warning recorded in `Config.warnings`.
"""
from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from typing import Any

from .util import home_dir, write_json, read_json

DEFAULTS: dict[str, Any] = {
    "model": "",              # preferred default model (substring or path); empty = auto pick
    "kv": "q8",               # f16 | q8 | q8_q4 | lowloss | q4
    "ctx": 8192,
    "turbo_profile": "auto",  # auto | speed | smart | max-ctx
    "flash_attn": True,       # pass -fa on supported backends
    "batch_size": None,       # optional llama-server -b override (int | None)
    "ubatch_size": None,      # optional llama-server -ub override (int | None)
    "draft_model": None,      # optional speculative decoding drafter GGUF path (str | None)
    "layout": "auto",         # auto | fast | strict (passed to the original chat UI)
    "host": "127.0.0.1",
    "port": 8080,             # llama-server port
    "parallel": 1,            # llama-server slots (--parallel); KV cache scales with it
    "jinja": True,            # pass --jinja (tool calling / chat templates)
    "vision": True,           # auto-pair mmproj-*.gguf for vision models
    "free_ram_on_launch": True,  # silent safe RAM clean before starting a server
    "dashboard_port": 8095,   # web dashboard / atlas live API
    "engine_dir": "",         # directory holding llama-server; empty = auto-discover
    "model_roots": [],        # extra directories to scan for models
    "atlas": "",              # path to MODEL-ATLAS.html; empty = auto-discover
    "results_dir": "",        # RAM clean log directory; empty = <home>/results
    "search": {"provider": "duckduckgo", "tavily_key": "", "brave_key": ""},
    "think": {"low": 1024, "mid": 2048, "high": 4096, "max": 8192},
    "ram": {"reserve_mib": 2560, "allow": []},
    "ui": {"mode": "auto"},
    "image": {"max_side": 768, "reader": "auto"},  # upstream chat image reader (ocr | vision | auto)
    "learn": {                # self-learning harness (raptor run / raptor learn)
        "enabled": True,      # learn after each raptor run task
        "inject": True,       # put learned skills into the system prompt
        "enhance": True,      # draft → refined final answer (higher-scoring one wins)
        "reflect": True,      # ask the model for one lesson after each task
        "max_skills": 24,
        "max_prompt_chars": 1400,
        "rate_window": 20,    # rolling window for the "smart rate"
    },
    "train": {                # fine-tuning layer (raptor train): optional venv, never used by the base runtime
        "venv": "",           # training virtualenv dir; empty = <home>/train/venv
        "python": "",         # explicit python with torch/transformers/peft (overrides venv)
        "base_model": "",     # default HF safetensors dir or hub id for `raptor train run`
        "backend": "peft",    # trainer backend (peft = embedded QLoRA/LoRA script)
        "epochs": 3,
        "lora_r": 16,
        "lora_alpha": 32,
        "lr": 0.0002,
        "max_seq": 1024,
        "batch": 1,
        "grad_accum": 8,      # effective batch = batch * grad_accum
        "min_score": 50,      # export: minimum task quality for SFT/DPO examples
        "val_fraction": 0.1,  # export: deterministic held-out fraction (also used for the eval gate)
        "min_gain": 1.0,      # eval gate: activate only if adapter_mean >= base_mean + min_gain
        "eval_prompts": 12,   # held-out prompts compared base vs adapter after training
        "load_in_4bit": True, # 4-bit QLoRA (bitsandbytes) on CUDA; falls back to 16-bit/CPU automatically
        "seed": 42,
        "merge": False,       # also save a merged HF model under adapters/<id>/merged (large)
    },
}

KV_CHOICES = ("f16", "q8", "q8_q4", "lowloss", "q4")
LAYOUT_CHOICES = ("auto", "fast", "strict")
TURBO_PROFILE_CHOICES = ("auto", "speed", "smart", "max-ctx")


def config_path() -> Path:
    return home_dir() / "config.json"


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class Config:
    def __init__(self, data: dict | None = None):
        self.data = _merge(DEFAULTS, data or {})
        self.warnings: list[str] = []
        self._validate()

    def _validate(self) -> None:
        d = self.data
        if not isinstance(d.get("ctx"), int) or d["ctx"] < 512:
            self.warnings.append("ctx: expected an integer >= 512, using 8192")
            d["ctx"] = 8192
        if d.get("kv") not in KV_CHOICES:
            self.warnings.append(f"kv: expected one of {KV_CHOICES}, using q8")
            d["kv"] = "q8"
        if d.get("layout") not in LAYOUT_CHOICES:
            self.warnings.append(f"layout: expected one of {LAYOUT_CHOICES}, using auto")
            d["layout"] = "auto"
        if d.get("turbo_profile") not in TURBO_PROFILE_CHOICES:
            self.warnings.append(f"turbo_profile: expected one of {TURBO_PROFILE_CHOICES}, using auto")
            d["turbo_profile"] = "auto"
        for key in ("batch_size", "ubatch_size"):
            v = d.get(key)
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 1):
                self.warnings.append(f"{key}: expected a positive integer or null, using None")
                d[key] = None
        dm = d.get("draft_model")
        if dm is not None and not isinstance(dm, str):
            self.warnings.append("draft_model: expected a string or null, using None")
            d["draft_model"] = None
        for key in ("port", "dashboard_port"):
            if not isinstance(d.get(key), int) or not (1 <= d[key] <= 65535):
                self.warnings.append(f"{key}: expected 1..65535")
                d[key] = DEFAULTS[key]
        if not isinstance(d.get("parallel"), int) or not (1 <= d["parallel"] <= 64):
            self.warnings.append("parallel: expected an integer 1..64, using 1")
            d["parallel"] = 1
        for key in ("jinja", "vision", "free_ram_on_launch", "flash_attn"):
            if not isinstance(d.get(key), bool):
                self.warnings.append(f"{key}: expected true/false, using {DEFAULTS[key]}")
                d[key] = DEFAULTS[key]
        if not isinstance(d.get("ram"), dict):
            self.warnings.append("ram: expected an object, using defaults")
            d["ram"] = copy.deepcopy(DEFAULTS["ram"])
        if not isinstance(d["ram"].get("allow", []), list):
            self.warnings.append("ram.allow: expected a list of process names")
            d["ram"]["allow"] = []
        if not isinstance(d.get("model_roots"), list):
            self.warnings.append("model_roots: expected a list of directories")
            d["model_roots"] = []
        if not isinstance(d.get("image"), dict):
            self.warnings.append("image: expected an object, using defaults")
            d["image"] = copy.deepcopy(DEFAULTS["image"])
        if not isinstance(d.get("learn"), dict):
            self.warnings.append("learn: expected an object, using defaults")
            d["learn"] = copy.deepcopy(DEFAULTS["learn"])
        else:
            lc = d["learn"]
            for key in ("enabled", "inject", "enhance", "reflect"):
                if not isinstance(lc.get(key), bool):
                    self.warnings.append(f"learn.{key}: expected true/false, using {DEFAULTS['learn'][key]}")
                    lc[key] = DEFAULTS["learn"][key]
            for key, lo, hi in (("max_skills", 1, 200), ("max_prompt_chars", 200, 8000), ("rate_window", 3, 200)):
                v = lc.get(key)
                if not isinstance(v, int) or isinstance(v, bool) or not (lo <= v <= hi):
                    self.warnings.append(f"learn.{key}: expected an integer {lo}..{hi}, using {DEFAULTS['learn'][key]}")
                    lc[key] = DEFAULTS["learn"][key]
        if not isinstance(d.get("train"), dict):
            self.warnings.append("train: expected an object, using defaults")
            d["train"] = copy.deepcopy(DEFAULTS["train"])
        else:
            tc = d["train"]
            for key in ("venv", "python", "base_model", "backend"):
                if not isinstance(tc.get(key), str):
                    self.warnings.append(f"train.{key}: expected a string, using {DEFAULTS['train'][key]!r}")
                    tc[key] = DEFAULTS["train"][key]
            if tc.get("backend") not in ("peft",):
                self.warnings.append("train.backend: expected 'peft', using 'peft'")
                tc["backend"] = "peft"
            for key, lo, hi in (("epochs", 1, 50), ("lora_r", 1, 256), ("lora_alpha", 1, 512),
                                ("max_seq", 128, 65536), ("batch", 1, 64), ("grad_accum", 1, 256),
                                ("min_score", 0, 100), ("eval_prompts", 1, 200), ("seed", 0, 2 ** 31 - 1)):
                v = tc.get(key)
                if not isinstance(v, int) or isinstance(v, bool) or not (lo <= v <= hi):
                    self.warnings.append(f"train.{key}: expected an integer {lo}..{hi}, using {DEFAULTS['train'][key]}")
                    tc[key] = DEFAULTS["train"][key]
            for key, lo, hi in (("lr", 1e-7, 0.1), ("val_fraction", 0.0, 0.5), ("min_gain", 0.0, 100.0)):
                v = tc.get(key)
                ok = isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                if not ok or not (lo <= float(v) <= hi):
                    self.warnings.append(f"train.{key}: expected a number {lo}..{hi}, using {DEFAULTS['train'][key]}")
                    tc[key] = DEFAULTS["train"][key]
                else:
                    tc[key] = float(v)
            for key in ("load_in_4bit", "merge"):
                if not isinstance(tc.get(key), bool):
                    self.warnings.append(f"train.{key}: expected true/false, using {DEFAULTS['train'][key]}")
                    tc[key] = DEFAULTS["train"][key]

    def __getitem__(self, key: str) -> Any:
        return self.data.get(key)

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def save(self) -> Path:
        p = config_path()
        write_json(p, self.data)
        return p

    def results_dir(self) -> Path:
        rd = self.data.get("results_dir") or str(home_dir() / "results")
        p = Path(rd).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p


def load_config(path: Path | None = None) -> Config:
    p = path or config_path()
    raw = read_json(p, None)
    if raw is None:
        cfg = Config()
    elif isinstance(raw, dict):
        cfg = Config(raw)
    else:
        cfg = Config()
        cfg.warnings.append("config file is not a JSON object; defaults used")
    # environment overrides
    if os.environ.get("RAPTOR_CTX", "").isdigit():
        cfg.data["ctx"] = int(os.environ["RAPTOR_CTX"])
    if os.environ.get("RAPTOR_KV") in KV_CHOICES:
        cfg.data["kv"] = os.environ["RAPTOR_KV"]
    if os.environ.get("RAPTOR_PORT", "").isdigit():
        cfg.data["port"] = int(os.environ["RAPTOR_PORT"])
    if os.environ.get("RAPTOR_ENGINE_DIR"):
        cfg.data["engine_dir"] = os.environ["RAPTOR_ENGINE_DIR"]
    return cfg


def ensure_config(cfg: Config) -> Path | None:
    """Write the config file if it does not exist yet."""
    p = config_path()
    if not p.exists():
        cfg.save()
        return p
    return None
