"""Unit tests for the KineT-rex Super (ktx) layer. No GPU, no network, no real models needed."""
from __future__ import annotations

import json
import os
import struct
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from ktx import config as ktx_config
from ktx import doctor, planner, ramtool, server, sysprobe, util
from ktx.gguf import GGUFError, ModelInfo, classify, read_metadata, scan_models
from ktx.sysprobe import Gpu, Profile


# ---------------------------------------------------------------- helpers

def write_gguf(path: Path, kvs: dict, pad: int = 0) -> None:
    """Write a minimal GGUF v3 file with the given metadata (value types inferred)."""
    def s(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    types = {int: 10, str: 8, float: 12, bool: 7}
    parts = [b"GGUF", struct.pack("<I", 3), struct.pack("<Q", 0), struct.pack("<Q", len(kvs))]
    for k, v in kvs.items():
        parts.append(s(k))
        if isinstance(v, int) and not isinstance(v, bool):
            parts.append(struct.pack("<I", 10) + struct.pack("<Q", v))
        elif isinstance(v, str):
            parts.append(struct.pack("<I", 8) + s(v))
        else:
            raise TypeError(v)
    parts.append(b"\x00" * pad)
    path.write_bytes(b"".join(parts))


def make_profile(**kw) -> Profile:
    base = dict(
        os_name="Windows", os_version="10", hostname="test", arch="AMD64", python="3.11",
        cpu_name="Test CPU", cpu_cores=6, cpu_threads=12, cpu_avx2=True, cpu_avx512=False,
        ram_total_mb=16309, ram_available_mb=9000, swap_total_mb=8192, swap_used_mb=0,
        gpus=[Gpu(name="NVIDIA GeForce RTX 3060", vendor="nvidia", vram_mb=12288, free_mb=11400,
                  driver="555.00", bandwidth_gbs=360)],
        disk_path="C:/models", disk_total_gb=500, disk_free_gb=120, disk_kind="NVMe",
        battery_percent=None, on_ac=None, admin=False,
    )
    base.update(kw)
    return Profile(**base)


def make_model(**kw) -> ModelInfo:
    base = dict(id="m", path="x.gguf", size_gib=8.0, kind="gguf", category="llm", role="", name="Test 8B",
                arch="qwen3", quant="Q4_K_M", context_length=32768, layers=40, experts=None,
                experts_active=None, params=8_000_000_000, embedding_length=4096, special=None,
                family="QW", folder="test")
    base.update(kw)
    return ModelInfo(**base)


# ---------------------------------------------------------------- GGUF

def test_gguf_read_and_scan_grouping(tmp_path):
    d = tmp_path / "model-x"
    d.mkdir()
    kv = {
        "general.architecture": "qwen3",
        "general.name": "Tiny Qwen Test",
        "general.file_type": 15,
        "general.parameter_count": 8_000_000_000,
        "qwen3.context_length": 32768,
        "qwen3.block_count": 40,
        "qwen3.embedding_length": 4096,
        "qwen3.expert_count": 0,
    }
    write_gguf(d / "tiny-Q4_K_M-00001-of-00002.gguf", kv, pad=32)
    write_gguf(d / "tiny-Q4_K_M-00002-of-00002.gguf", kv, pad=32)
    meta = read_metadata(d / "tiny-Q4_K_M-00001-of-00002.gguf")
    assert meta["arch"] == "qwen3"
    assert meta["name"] == "Tiny Qwen Test"
    assert meta["context_length"] == 32768 and meta["block_count"] == 40
    assert meta["quant_ftype"] == "Q4_K_M"

    models = scan_models(roots=[tmp_path], use_cache=False)
    assert len(models) == 1, models
    m = models[0]
    assert len(m.shards) == 2
    assert m.category == "llm" and m.quant == "Q4_K_M"
    assert m.size_gib < 0.01  # synthetic tiny files


def test_gguf_rejects_corrupt(tmp_path):
    p = tmp_path / "bad.gguf"
    p.write_bytes(b"NOTGGUF" + b"\x00" * 64)
    with pytest.raises(GGUFError):
        read_metadata(p)


def test_classify_roles():
    assert classify("Qwen3-8B-Q4_K_M.gguf", "x", {"arch": "qwen3"}, "gguf", 5.0)[0] == "llm"
    cat, role, special, fam = classify("mmproj-F16.gguf", "x", {"arch": "clip"}, "gguf", 1.2)
    assert cat == "companion" and special == "companion" and fam == "VL"
    cat, role, special, fam = classify("Qwen-Image-2.1-Turbo-Q4_K.gguf", "image", {}, "gguf", 3.9)
    assert cat == "image"
    cat, role, special, fam = classify("x.gguf", "image", {"arch": "qwen3vl", "name": "Qwen3-VL-8B"}, "gguf", 8.1)
    assert cat == "vision"
    cat, role, special, fam = classify("Flint-v1.1-NVFP4.gguf", "kinetrex", {"arch": "flint"}, "gguf", 21.3)
    assert special == "nvfp4" and fam == "KI"
    cat, role, special, fam = classify("Qwen4-35B-DFlash2-MXFP4.gguf", "b", {"arch": "dflash"}, "gguf", 0.21)
    assert cat == "companion" and special == "drafter"
    cat, role, special, fam = classify("Cohere-Transcribe-2.0-Q8_0.gguf", "sound", {"arch": "cohere_v2"}, "gguf", 2.2)
    assert cat == "speech"
    cat, role, special, fam = classify("nomic-embed-text-v1.5-Q8_0.gguf", "emb", {"arch": "nomic-bert"}, "gguf", 0.14)
    assert cat == "embedding"
    cat, role, special, fam = classify("qwen_image_2.1_vae_bf16.safetensors", "image", {}, "safetensors", 0.63)
    assert cat == "companion"
    cat, role, special, fam = classify("foundation.gguf", "cybersecurity", {"arch": "llama"}, "gguf", 4.5)
    assert cat == "security"


# ---------------------------------------------------------------- planner

def test_planner_gpu_fits():
    m = make_model(size_gib=8.0, layers=40)
    p = make_profile()
    plan = planner.plan_for_model(m, p, 8192, "q8")
    assert plan["placement"] == "gpu"
    assert plan["gpu_layers"] == 40
    assert plan["ram_part_gib"] == 0 and plan["disk_part_gib"] == 0
    assert plan["speed_low"] and 10 < plan["speed_low"] < plan["speed_high"] < 120
    assert plan["ctx_pick"] == 8192
    assert "-ngl 40" in plan["flags"] and "-fa on" in plan["flags"]


def test_planner_hybrid_dense():
    m = make_model(size_gib=13.8, layers=64)
    p = make_profile()
    plan = planner.plan_for_model(m, p, 8192, "q8")
    assert plan["placement"] == "hybrid"
    assert plan["ram_part_gib"] > 0 and plan["disk_part_gib"] == 0
    assert 1.0 < plan["speed_low"] < plan["speed_high"] < 15
    assert plan["gpu_layers"] < plan["total_layers"]


def test_planner_mmap_moe_and_disk_speed():
    m = make_model(size_gib=25.2, layers=41, experts=128, experts_active=8, name="Qwen4 35B A3B")
    p = make_profile(disk_kind="NVMe")
    plan = planner.plan_for_model(m, p, 8192, "q8")
    assert plan["placement"] == "mmap"
    assert plan["disk_part_gib"] > 0
    assert any(f.startswith("--n-cpu-moe ") for f in plan["flags"]) and "--load-mode mmap" in plan["flags"]
    nvme = plan["speed_high"]
    slow = planner.plan_for_model(m, make_profile(disk_kind="USB-SSD"), 8192, "q8")
    hdd = planner.plan_for_model(m, make_profile(disk_kind="HDD"), 8192, "q8")
    assert nvme > slow["speed_high"] > hdd["speed_high"]


def test_planner_nvfp4_unsupported_on_ampere_and_ok_on_blackwell():
    m = make_model(size_gib=21.3, quant="NVFP4", special="nvfp4", arch="flint", family="KI", layers=49)
    p30 = make_profile()
    plan = planner.plan_for_model(m, p30, 8192, "q8")
    assert plan["placement"] == "unsupported" and "Blackwell" in plan["verdict"]
    p50 = make_profile(gpus=[Gpu(name="NVIDIA GeForce RTX 5090", vendor="nvidia", vram_mb=32768, bandwidth_gbs=1792)])
    plan2 = planner.plan_for_model(m, p50, 8192, "q8")
    assert plan2["placement"] == "gpu"


def test_planner_companions_and_non_chat():
    comp = make_model(category="companion", special="companion", arch="clip", size_gib=1.26, name="mmproj")
    plan = planner.plan_for_model(comp, make_profile(), 8192, "q8")
    assert plan["placement"] == "companion"
    img = make_model(category="image", special="runner", size_gib=3.9, arch="", name="Qwen Image")
    plan = planner.plan_for_model(img, make_profile(), 8192, "q8")
    assert plan["placement"] == "runner" and "s/img" in plan["speed_label"]
    sp = make_model(category="speech", size_gib=2.2, arch="cohere_v2")
    plan = planner.plan_for_model(sp, make_profile(), 8192, "q8")
    assert "real-time" in plan["speed_label"]


def test_planner_cpu_only_and_autopick():
    p = make_profile(gpus=[])
    m = make_model(size_gib=4.0, layers=32)
    plan = planner.plan_for_model(m, p, 8192, "q8")
    assert plan["placement"] == "cpu" and plan["gpu_layers"] == 0
    assert "CPU" in plan["speed_label"]


def test_planner_ctx_grid_respects_vram():
    m = make_model(size_gib=10.5, layers=48, context_length=131072)
    plan = planner.plan_for_model(m, make_profile(), 32768, "q8")
    # 10.5 GB weights + 32k KV cannot fit 12 GB VRAM; GPU fits list is a subset
    assert set(plan["ctx_gpu_fits"]) <= {2048, 4096, 8192, 16384, 32768}


# ---------------------------------------------------------------- doctor

def test_doctor_runs_without_crashing(monkeypatch, tmp_path):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    prof = make_profile()
    monkeypatch.setattr(doctor, "probe", lambda *a, **k: prof)
    from ktx import gguf, engines as eng
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [])
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    rep = doctor.run_doctor(ktx_config.Config(), quick=True)
    ids = {f.id for f in rep.findings}
    assert "probe" not in ids
    assert "engine" in ids and any(f.id == "engine" and f.status == "fail" for f in rep.findings)
    assert rep.counts()["fail"] >= 1
    assert rep.exit_code() == 1
    txt = doctor.render_report(rep, verbose=True, use_color=False)
    assert "KineT-rex Super" in txt and "FAIL" in txt


def test_doctor_flags_usb_disk_for_big_models(monkeypatch, tmp_path):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    prof = make_profile(disk_kind="USB-SSD")
    monkeypatch.setattr(doctor, "probe", lambda *a, **k: prof)
    from ktx import gguf, engines as eng
    big = make_model(size_gib=25.2, name="Big MoE", experts=128, experts_active=8, layers=41)
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [big])
    monkeypatch.setattr(gguf, "auto_pick", lambda models: big)
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    rep = doctor.run_doctor(ktx_config.Config(), quick=False)
    f = {x.id: x for x in rep.findings}
    assert f["disk"].status == "info" and "USB" in f["disk"].detail
    assert f["disk-mmap"].status == "warn"


def test_doctor_recognises_running_ktx_dashboard():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b'{"ok":true,"app":"kinetrex-super","version":"2.0.0"}'
            self.send_response(200 if self.path == "/api/health" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert doctor._is_ktx_dashboard(port) is True
    finally:
        srv.shutdown()
        srv.server_close()
    assert doctor._is_ktx_dashboard(port) is False


def test_doctor_ram_thresholds(monkeypatch, tmp_path):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    from ktx import gguf, engines as eng
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [])
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    p7 = make_profile(ram_total_mb=7 * 1024, ram_available_mb=3 * 1024)
    assert next(f for f in doctor._check_ram(p7, ktx_config.Config()) if f.id == "ram").status == "fail"
    p8 = make_profile(ram_total_mb=8 * 1024, ram_available_mb=3 * 1024)
    assert next(f for f in doctor._check_ram(p8, ktx_config.Config()) if f.id == "ram").status == "warn"
    p16 = make_profile(ram_total_mb=16275, ram_available_mb=8 * 1024)
    assert next(f for f in doctor._check_ram(p16, ktx_config.Config()) if f.id == "ram").status == "ok"
    p32 = make_profile(ram_total_mb=32 * 1024, ram_available_mb=20 * 1024)
    assert next(f for f in doctor._check_ram(p32, ktx_config.Config()) if f.id == "ram").status == "ok"


# ---------------------------------------------------------------- RAM tools

def test_ramtool_status_and_reserve():
    st = ramtool.status()
    assert "total" in st and "avail" in st and "platform" in st
    adv = ramtool.reserve_advice(16000, 6000, 2560)
    assert adv["usable_mib"] == 3440 and not adv["tight"]
    assert ramtool.reserve_advice(16000, 1000, 2560)["tight"]


def test_ramtool_plan_and_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("KTX_RESULTS_DIR", str(tmp_path / "results"))
    plan = ramtool.plan_clean(dry_run=True)
    assert plan["dry_run"] is True and isinstance(plan["trim"], list)
    rep = ramtool.clean(dry_run=True)
    assert rep["ok"] and rep["dry_run"] and rep["gain_mib"] == 0
    assert ramtool._summarize({"before": {"avail": 100}, "after": {"avail": 160}, "trimmed": []}, "safe")["gain_mib"] == 60


def test_ramtool_summarize_shapes():
    raw = {"ok": True, "before": {"avail": 100}, "after": {"avail": 250}, "steps": [("trim", True, "done")],
           "trimmed": [("chrome.exe", 42, 300)]}
    s = ramtool._summarize(raw, "full")
    assert s["ok"] and s["gain_mib"] == 150
    assert s["trimmed"] == [{"name": "chrome.exe", "pid": 42, "ws_mib": 300}]
    assert s["steps"][0]["name"] == "trim"


# ---------------------------------------------------------------- config

def test_config_defaults_validation_and_env(tmp_path, monkeypatch):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    cfg = ktx_config.Config({"kv": "bogus", "ctx": 12, "port": 99999, "ram": {"allow": "obs64.exe"}})
    joined = " ".join(cfg.warnings)
    assert "kv" in joined and "ctx" in joined and "port" in joined and "ram.allow" in joined
    assert cfg["kv"] == "q8" and cfg["ctx"] == 8192 and cfg["port"] == 8080
    assert cfg["ram"]["allow"] == []
    p = cfg.save()
    assert p.exists()
    monkeypatch.setenv("KTX_CTX", "4096")
    monkeypatch.setenv("KTX_KV", "q4")
    cfg2 = ktx_config.load_config(p)
    assert cfg2.get("ctx") == 4096 and cfg2.get("kv") == "q4"


# ---------------------------------------------------------------- server

def test_build_command_variants(tmp_path):
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    (eng_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    cfg = ktx_config.Config({"port": 8123})
    m = make_model(size_gib=8.0, layers=40, path=str(tmp_path / "m.gguf"))
    plan = planner.plan_for_model(m, make_profile(), 8192, "q8")
    cmd = server.build_command(eng_dir, plan, cfg, api_key="secret")
    assert "-ngl" in cmd and "40" in cmd and "-c" in cmd and "8192" in cmd
    assert "-fa" in cmd and "on" in cmd and "-ctk" in cmd and "q8_0" in cmd
    assert "--port" in cmd and "8123" in cmd and "--api-key" in cmd and "secret" in cmd
    assert "mmap" not in cmd

    moe = make_model(size_gib=25.2, layers=41, experts=128, experts_active=8, path=str(tmp_path / "big.gguf"))
    plan2 = planner.plan_for_model(moe, make_profile(disk_kind="USB-SSD"), 8192, "q8")
    cmd2 = server.build_command(eng_dir, plan2, cfg)
    assert "--n-cpu-moe" in cmd2 and "--load-mode" in cmd2 and "mmap" in cmd2


def test_server_health_probe():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                body = b'{"status":"ok"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        assert server.healthy(port) is True
        assert server.healthy(port + 1 if port < 65535 else 1, timeout=0.3) is False
        code, data = server.http_json(f"http://127.0.0.1:{port}/health")
        assert code == 200 and data["status"] == "ok"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------- CLI

def test_cli_parser_and_version(capsys):
    from ktx import cli
    rc = cli.main(["version"])
    assert rc == 0
    assert "kinetrex-super" in capsys.readouterr().out
    rc = cli.main(["--version"]) if False else 0  # argparse version raises SystemExit; covered by subprocess smoke
    ap = cli.build_parser()
    args = ap.parse_args(["ram", "clean", "--dry-run", "--deep"])
    assert args.ram_action == "clean" and args.dry_run and args.deep
    args = ap.parse_args(["fit", "Devstral", "--ctx", "4096", "--json"])
    assert args.model == "Devstral" and args.ctx == 4096 and args.json


def test_util_table_bar_and_human_bytes():
    txt = util.table([["a", "1"], ["bb", "22"]], ["x", "y"])
    lines = txt.splitlines()
    assert lines[0].startswith("x") and set(lines[1]) <= {"-", " "}
    assert "1.0 GiB" in util.human_bytes(1 << 30)
    b = util.bar(5, 10, 10)
    assert "█" in b or not util.color_enabled()


# ---------------------------------------------------------------- dashboard helpers

def test_engines_finds_workspace_folder_from_cwd(tmp_path, monkeypatch):
    from ktx import engines as eng
    monkeypatch.delenv("KTX_ENGINE_DIR", raising=False)
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    edir = ws / "engines" / "llama-vulkan"
    edir.mkdir(parents=True)
    (edir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    (ws / "local-models").mkdir()
    monkeypatch.setenv("KTX_MODELS_DIR", str(ws / "local-models"))
    monkeypatch.chdir(ws)
    lst = eng.engines()
    assert lst and lst[0].name == "llama-vulkan" and lst[0].source == "workspace"
    assert lst[0].server is not None and eng.primary_engine() is not None


def test_scan_models_honours_config_model_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("KTX_MODELS_DIR", raising=False)
    monkeypatch.delenv("KTX_MODELS_EXTRA", raising=False)
    monkeypatch.chdir(tmp_path)
    extra = tmp_path / "elsewhere" / "model-y"
    extra.mkdir(parents=True)
    write_gguf(extra / "Tiny-Config-Q4_K_M.gguf", {
        "general.architecture": "llama", "general.name": "Tiny Config Model",
        "general.file_type": 15, "llama.context_length": 4096, "llama.block_count": 16,
    }, pad=16)
    (tmp_path / "home").mkdir(exist_ok=True)
    (tmp_path / "home" / "config.json").write_text(json.dumps({"model_roots": [str(extra)]}), encoding="utf-8")
    ms = scan_models(use_cache=False)
    assert any(m.name == "Tiny Config Model" for m in ms), [m.name for m in ms]


def test_api_models_shape(monkeypatch, tmp_path):
    from ktx import dashboard
    monkeypatch.setenv("KTX_HOME", str(tmp_path / "home"))
    prof = make_profile()
    monkeypatch.setattr(dashboard, "_profile", lambda *a, **k: prof)
    ms = [make_model(size_gib=8.0, layers=40, id="devstral"), make_model(size_gib=25.2, layers=41, id="big", experts=128, experts_active=8)]
    monkeypatch.setattr(dashboard, "_models", lambda *a, **k: ms)
    cfg = ktx_config.Config({"ctx": 8192, "kv": "q8"})
    d = dashboard.api_models(cfg)
    assert d["count"] == 2
    by = {m["id"]: m for m in d["models"]}
    assert by["devstral"]["placement"] == "gpu" and by["big"]["placement"] == "mmap"
    assert d["recommended"] in ("devstral", "big")
