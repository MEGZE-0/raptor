"""Tests for model discovery filtering (rejecting adapters, ONNX, stubs, and app-internal dirs)."""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import pytest

from raptor import cli, gguf
from raptor.config import Config


def _write_minimal_gguf(path: Path, kv: dict | None = None, pad: int = 64) -> Path:
    """Write a minimal valid GGUF v3 file with optional string KV pairs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    kv = kv or {"general.architecture": "qwen3", "general.name": "Qwen3 Test"}
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<I", 3)       # version
    buf += struct.pack("<Q", 0)       # tensor_count
    buf += struct.pack("<Q", len(kv)) # n_kv
    for k, v in kv.items():
        kb = k.encode("utf-8")
        buf += struct.pack("<Q", len(kb)) + kb
        buf += struct.pack("<I", 8)   # string type
        vb = str(v).encode("utf-8")
        buf += struct.pack("<Q", len(vb)) + vb
    buf += b"\x00" * pad
    path.write_bytes(bytes(buf))
    return path


def _write_sparse_file(path: Path, size_bytes: int, header: bytes = b"") -> Path:
    """Create a file of exact *size_bytes* without allocating huge buffers in RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        if header:
            f.write(header)
        if size_bytes > len(header):
            f.seek(size_bytes - 1)
            f.write(b"\x00")
    return path


def test_is_non_model_file_rejects_adapters_companions_and_stubs(tmp_path):
    # 0-byte .gguf stub
    zero_gguf = tmp_path / "empty.gguf"
    zero_gguf.write_bytes(b"")
    assert gguf._is_non_model_file(zero_gguf) is True

    # Corrupt .gguf with non-zero size is kept so store.verify() can report it
    bad_gguf = tmp_path / "not_real.gguf"
    bad_gguf.write_bytes(b"NOT_GGUF" + b"\x00" * 128)
    assert gguf._is_non_model_file(bad_gguf) is False

    # LoRA / PEFT adapters
    adapter_st = _write_sparse_file(tmp_path / "adapter_model.safetensors", 120 * 1024 * 1024)
    assert gguf._is_non_model_file(adapter_st) is True

    adapter_gguf = _write_minimal_gguf(tmp_path / "adapter.gguf")
    assert gguf._is_non_model_file(adapter_gguf) is True

    lora_gguf = _write_minimal_gguf(tmp_path / "my-lora-v1.gguf")
    assert gguf._is_non_model_file(lora_gguf) is True

    peft_gguf = _write_minimal_gguf(tmp_path / "peft" / "weights.gguf")
    assert gguf._is_non_model_file(peft_gguf) is True

    # GGUF metadata indicating adapter
    meta_adapter = _write_minimal_gguf(
        tmp_path / "custom-weights.gguf",
        kv={"general.architecture": "llama", "general.type": "adapter"},
    )
    meta = gguf.read_metadata(meta_adapter)
    assert gguf._is_non_model_file(meta_adapter, meta=meta) is True

    meta_arch_adapter = _write_minimal_gguf(
        tmp_path / "custom-weights-2.gguf",
        kv={"general.architecture": "lora_adapter"},
    )
    meta2 = gguf.read_metadata(meta_arch_adapter)
    assert gguf._is_non_model_file(meta_arch_adapter, meta=meta2) is True

    # Companion / non-LLM / ONNX files
    onnx_file = _write_sparse_file(tmp_path / "wakeword.onnx", 150 * 1024 * 1024)
    assert gguf._is_non_model_file(onnx_file) is True

    for name in (
        "semantic_codec.safetensors",
        "realesrgan.safetensors",
        "w2v-bert-2.0.safetensors",
        "cleanup-model.safetensors",
        "cutout-net.safetensors",
        "mmproj-F16.gguf",
        "tokenizer.gguf",
        "model.gguf.part",
    ):
        p = _write_sparse_file(
            tmp_path / name,
            120 * 1024 * 1024,
            header=b"GGUF" if name.endswith(".gguf") else b"",
        )
        assert gguf._is_non_model_file(p) is True, name

    # Small (< 100 MB) safetensors rejected
    small_st = _write_sparse_file(tmp_path / "small_weights.safetensors", 10 * 1024 * 1024)
    assert gguf._is_non_model_file(small_st) is True

    # Valid >= 100 MB safetensors accepted
    real_st = _write_sparse_file(tmp_path / "models" / "Qwen3-8B.safetensors", 120 * 1024 * 1024)
    assert gguf._is_non_model_file(real_st) is False

    # Valid .gguf accepted
    real_gguf = _write_minimal_gguf(tmp_path / "models" / "Qwen3-8B-Q4_K_M.gguf")
    assert gguf._is_non_model_file(real_gguf) is False


def test_scan_drives_and_scan_models_filter_app_internals_and_non_models(monkeypatch, tmp_path):
    monkeypatch.setattr(gguf, "home_dir", lambda: tmp_path / ".raptor-home")

    # Valid runnable models
    real_gguf = _write_minimal_gguf(tmp_path / "AI" / "Qwen3-8B-Q4_K_M.gguf")
    real_st = _write_sparse_file(tmp_path / "AI" / "Llama-3-8B.safetensors", 120 * 1024 * 1024)

    # Non-models that must NEVER be discovered
    _write_sparse_file(tmp_path / "AI" / "adapter_model.safetensors", 120 * 1024 * 1024)
    _write_minimal_gguf(tmp_path / "AI" / "adapter.gguf")
    _write_sparse_file(tmp_path / "AI" / "wakeword.onnx", 120 * 1024 * 1024)
    _write_sparse_file(tmp_path / "AI" / "semantic_codec.safetensors", 120 * 1024 * 1024)
    _write_sparse_file(tmp_path / "AI" / "realesrgan.safetensors", 120 * 1024 * 1024)
    (tmp_path / "AI" / "empty-stub.gguf").write_bytes(b"")
    _write_minimal_gguf(
        tmp_path / "AI" / "meta-adapter.gguf",
        kv={"general.architecture": "qwen3", "general.type": "adapter"},
    )

    # Files inside app-internal / pruned directories
    _write_minimal_gguf(tmp_path / ".local" / "share" / "app" / "internal.gguf")
    _write_minimal_gguf(tmp_path / ".hermes" / "models" / "hermes-internal.gguf")
    _write_minimal_gguf(tmp_path / "wakewords" / "hey.gguf")
    _write_minimal_gguf(tmp_path / "cutout-models" / "seg.gguf")
    _write_sparse_file(tmp_path / "checkpoints" / "ckpt.safetensors", 120 * 1024 * 1024)

    drive_models, drive_folders = gguf.scan_drives([tmp_path])
    drive_paths = {Path(m.path).resolve() for m in drive_models}
    assert drive_paths == {real_gguf.resolve(), real_st.resolve()}
    assert drive_folders == [real_gguf.parent]

    root_models = gguf.scan_models(roots=[tmp_path], use_cache=False)
    root_paths = {Path(m.path).resolve() for m in root_models}
    assert root_paths == {real_gguf.resolve(), real_st.resolve()}


def test_cli_setup_and_save_discovered_roots_prune_app_internal_paths(monkeypatch, tmp_path):
    raptor_home = tmp_path / "raptor-home"
    raptor_home.mkdir(parents=True)
    monkeypatch.setenv("RAPTOR_HOME", str(raptor_home))

    good_dir = tmp_path / "local-models"
    good_dir.mkdir()
    bad_local = tmp_path / ".local" / "share" / "foo"
    bad_local.mkdir(parents=True)
    bad_hermes = tmp_path / ".hermes" / "cache"
    bad_hermes.mkdir(parents=True)
    bad_wake = tmp_path / "wakewords"
    bad_wake.mkdir()
    bad_cutout = tmp_path / "cutout-models"
    bad_cutout.mkdir()
    bad_ckpt = tmp_path / "checkpoints"
    bad_ckpt.mkdir()

    cfg = Config({
        "model_roots": [
            str(good_dir),
            str(bad_local),
            str(bad_hermes),
            str(bad_wake),
            str(bad_cutout),
            str(bad_ckpt),
        ]
    })
    cfg.save()

    # _save_discovered_roots prunes existing bad roots and ignores new bad folders
    new_good = tmp_path / "extra-models"
    new_good.mkdir()
    added = cli._save_discovered_roots(cfg, [new_good, bad_local])
    assert added == [str(new_good)]
    assert cfg.data["model_roots"] == [str(good_dir), str(new_good)]

    # cmd_setup --yes also prunes previously-saved app-internal roots
    cfg2 = Config({
        "model_roots": [
            str(bad_local),
            str(bad_hermes),
            str(bad_wake),
            str(bad_cutout),
            str(bad_ckpt),
            str(good_dir),
        ]
    })
    cfg2.save()
    monkeypatch.chdir(tmp_path)
    rc = cli.main(["setup", "--yes", "--json"])
    assert rc == 0
    saved = json.loads((raptor_home / "config.json").read_text(encoding="utf-8"))
    roots = saved.get("model_roots", [])
    assert str(good_dir.resolve()) in roots
    for bad in (bad_local, bad_hermes, bad_wake, bad_cutout, bad_ckpt):
        assert str(bad) not in roots
        assert str(bad.resolve()) not in roots
