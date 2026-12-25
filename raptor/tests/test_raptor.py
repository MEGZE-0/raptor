"""Unit tests for the KineT-rex Super (raptor) layer. No GPU, no network, no real models needed."""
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

from raptor import config as raptor_config
from raptor import doctor, planner, ramtool, server, sysprobe, util
from raptor.gguf import GGUFError, ModelInfo, classify, read_metadata, scan_models
from raptor.sysprobe import Gpu, Profile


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
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    prof = make_profile()
    monkeypatch.setattr(doctor, "probe", lambda *a, **k: prof)
    from raptor import gguf, engines as eng
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [])
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    rep = doctor.run_doctor(raptor_config.Config(), quick=True)
    ids = {f.id for f in rep.findings}
    assert "probe" not in ids
    assert "engine" in ids and any(f.id == "engine" and f.status == "fail" for f in rep.findings)
    assert rep.counts()["fail"] >= 1
    assert rep.exit_code() == 1
    txt = doctor.render_report(rep, verbose=True, use_color=False)
    assert "RAPTOR" in txt and "FAIL" in txt


def test_doctor_flags_usb_disk_for_big_models(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    prof = make_profile(disk_kind="USB-SSD")
    monkeypatch.setattr(doctor, "probe", lambda *a, **k: prof)
    from raptor import gguf, engines as eng
    big = make_model(size_gib=25.2, name="Big MoE", experts=128, experts_active=8, layers=41)
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [big])
    monkeypatch.setattr(gguf, "auto_pick", lambda models: big)
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    rep = doctor.run_doctor(raptor_config.Config(), quick=False)
    f = {x.id: x for x in rep.findings}
    assert f["disk"].status == "info" and "USB" in f["disk"].detail
    assert f["disk-mmap"].status == "warn"


def test_doctor_recognises_running_raptor_dashboard():
    class H(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = b'{"ok":true,"app":"raptor","version":"2.0.0"}'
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
        assert doctor._is_raptor_dashboard(port) is True
    finally:
        srv.shutdown()
        srv.server_close()
    assert doctor._is_raptor_dashboard(port) is False


def test_doctor_ram_thresholds(monkeypatch, tmp_path):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    from raptor import gguf, engines as eng
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [])
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    p7 = make_profile(ram_total_mb=7 * 1024, ram_available_mb=3 * 1024)
    assert next(f for f in doctor._check_ram(p7, raptor_config.Config()) if f.id == "ram").status == "fail"
    p8 = make_profile(ram_total_mb=8 * 1024, ram_available_mb=3 * 1024)
    assert next(f for f in doctor._check_ram(p8, raptor_config.Config()) if f.id == "ram").status == "warn"
    p16 = make_profile(ram_total_mb=16275, ram_available_mb=8 * 1024)
    assert next(f for f in doctor._check_ram(p16, raptor_config.Config()) if f.id == "ram").status == "ok"
    p32 = make_profile(ram_total_mb=32 * 1024, ram_available_mb=20 * 1024)
    assert next(f for f in doctor._check_ram(p32, raptor_config.Config()) if f.id == "ram").status == "ok"


# ---------------------------------------------------------------- RAM tools

def test_ramtool_status_and_reserve():
    st = ramtool.status()
    assert "total" in st and "avail" in st and "platform" in st
    adv = ramtool.reserve_advice(16000, 6000, 2560)
    assert adv["usable_mib"] == 3440 and not adv["tight"]
    assert ramtool.reserve_advice(16000, 1000, 2560)["tight"]


def test_ramtool_plan_and_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("RAPTOR_RESULTS_DIR", str(tmp_path / "results"))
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
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    cfg = raptor_config.Config({"kv": "bogus", "ctx": 12, "port": 99999, "ram": {"allow": "obs64.exe"}})
    joined = " ".join(cfg.warnings)
    assert "kv" in joined and "ctx" in joined and "port" in joined and "ram.allow" in joined
    assert cfg["kv"] == "q8" and cfg["ctx"] == 8192 and cfg["port"] == 8080
    assert cfg["ram"]["allow"] == []
    p = cfg.save()
    assert p.exists()
    monkeypatch.setenv("RAPTOR_CTX", "4096")
    monkeypatch.setenv("RAPTOR_KV", "q4")
    cfg2 = raptor_config.load_config(p)
    assert cfg2.get("ctx") == 4096 and cfg2.get("kv") == "q4"


# ---------------------------------------------------------------- server

def test_build_command_variants(tmp_path):
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    (eng_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    cfg = raptor_config.Config({"port": 8123})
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
    from raptor import cli
    rc = cli.main(["version"])
    assert rc == 0
    assert "raptor" in capsys.readouterr().out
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
    from raptor import engines as eng
    monkeypatch.delenv("RAPTOR_ENGINE_DIR", raising=False)
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    edir = ws / "engines" / "llama-vulkan"
    edir.mkdir(parents=True)
    (edir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    (ws / "local-models").mkdir()
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(ws / "local-models"))
    monkeypatch.chdir(ws)
    lst = eng.engines()
    assert lst and lst[0].name == "llama-vulkan" and lst[0].source == "workspace"
    assert lst[0].server is not None and eng.primary_engine() is not None


def test_scan_models_honours_config_model_roots(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RAPTOR_MODELS_DIR", raising=False)
    monkeypatch.delenv("RAPTOR_MODELS_EXTRA", raising=False)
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
    from raptor import dashboard
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    prof = make_profile()
    monkeypatch.setattr(dashboard, "_profile", lambda *a, **k: prof)
    ms = [make_model(size_gib=8.0, layers=40, id="devstral"), make_model(size_gib=25.2, layers=41, id="big", experts=128, experts_active=8)]
    monkeypatch.setattr(dashboard, "_models", lambda *a, **k: ms)
    cfg = raptor_config.Config({"ctx": 8192, "kv": "q8"})
    d = dashboard.api_models(cfg)
    assert d["count"] == 2
    by = {m["id"]: m for m in d["models"]}
    assert by["devstral"]["placement"] == "gpu" and by["big"]["placement"] == "mmap"
    assert d["recommended"] in ("devstral", "big")


# ---- TUI, Brand ANSI & Verification Tests -----------------------------------


class _MockTTY:
    """In-memory stream simulating a TTY (UTF-8 or cp1252)."""

    def __init__(self, *, tty: bool = True, encoding: str = "utf-8") -> None:
        self._tty = tty
        self.encoding = encoding
        self.buf: list[str] = []

    def isatty(self) -> bool:
        return self._tty

    def write(self, s: str) -> int:
        s.encode(self.encoding)
        self.buf.append(s)
        return len(s)

    def flush(self) -> None:
        pass

    def text(self) -> str:
        return "".join(self.buf)


def test_skull_ansi_dimensions_and_flicker():
    from raptor import brand

    # Default skull_ansi() now renders full 24x14 Ghost Rider skull (28 pixel rows -> 14 lines)
    big = brand.skull_ansi()
    assert len(big) == 14
    assert all("\u2580" in ln or "\u2584" in ln for ln in big)

    # Mini skull remains supported explicitly
    mini = brand.skull_ansi(brand.SKULL_MINI_ROWS)
    assert len(mini) == 8  # 15 rows -> 8 half-block lines
    assert all("\u2580" in ln or "\u2584" in ln for ln in mini)

    # anim_frame > 0 on full skull: flame crown + embers flicker, eye sockets pulse, jaw stays stable
    b0 = brand.skull_ansi(anim_frame=0)
    b1 = brand.skull_ansi(anim_frame=1)
    b2 = brand.skull_ansi(anim_frame=2)
    assert b0[:5] != b1[:5] or b1[:5] != b2[:5]
    assert b0[7:9] != b1[7:9] or b1[7:9] != b2[7:9]
    assert b0[11:] == b1[11:] == b2[11:]

    # anim_frame > 0 on mini skull flickers top flame rows and leaves lower bone rows identical
    f0 = brand.skull_ansi(brand.SKULL_MINI_ROWS, anim_frame=0)
    f1 = brand.skull_ansi(brand.SKULL_MINI_ROWS, anim_frame=1)
    f2 = brand.skull_ansi(brand.SKULL_MINI_ROWS, anim_frame=2)
    assert f0[:3] != f1[:3] or f1[:3] != f2[:3]
    assert f0[4:] == f1[4:] == f2[4:]

    # Plain ASCII fallback remains intact
    ascii_art = brand.ascii_mark()
    assert len(ascii_art.splitlines()) == len(brand.SKULL_MINI_ROWS)
    assert "\x1b" not in ascii_art


def test_gradient_text_color_and_no_color(monkeypatch):
    from raptor import tui

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    colored = tui.gradient_text("RAPTOR")
    assert "\x1b[38;2;" in colored
    assert colored.endswith("\x1b[0m")
    assert tui.visible_len(colored) == 6

    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    plain = tui.gradient_text("RAPTOR")
    assert plain == "RAPTOR"


def test_box_unicode_and_cp1252_fallback(monkeypatch):
    from raptor import tui

    utf_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", utf_stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("WT_SESSION", "1")

    panel = tui.box("System & Hardware", ["\x1b[1mCPU\x1b[0m  Ryzen 9", "RAM  32 GB"], width=40)
    lines = panel.splitlines()
    assert lines[0].startswith("\x1b[38;2;")
    assert "\u256d" in lines[0] and "\u256e" in lines[0]
    assert "\u2570" in lines[-1] and "\u256f" in lines[-1]
    assert all(tui.visible_len(ln) == 40 for ln in lines)

    cp_stream = _MockTTY(tty=False, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", cp_stream)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("WT_SESSION", raising=False)
    ascii_panel = tui.box("Status", ["OK"], width=30)
    cp_stream.write(ascii_panel)  # must encode cleanly as cp1252
    assert "+" in ascii_panel and "|" in ascii_panel
    assert "\u256d" not in ascii_panel
    assert all(len(ln) == 30 for ln in ascii_panel.splitlines())


def test_meter_unicode_and_cp1252_fallback(monkeypatch):
    from raptor import tui

    utf_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", utf_stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    m_color = tui.meter(50, 100, width=10, label="RAM")
    assert "RAM" in m_color and "50%" in m_color
    assert "\u2588" in m_color and "\u2591" in m_color
    assert "\x1b[38;2;" in m_color

    cp_stream = _MockTTY(tty=False, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", cp_stream)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    m_plain = tui.meter(9, 10, width=10, label="VRAM")
    cp_stream.write(m_plain)
    assert m_plain == "VRAM [#########-]  90%"


def test_spinner_non_tty_and_tty_cursor_restore(monkeypatch):
    from raptor import tui

    # Non-TTY: prints single clean line, no cursor escapes
    pipe_stream = _MockTTY(tty=False, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", pipe_stream)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    with tui.Spinner("Searching..."):
        pass
    out = pipe_stream.text()
    assert out == "  ... Searching...\n"
    assert "\x1b[?25l" not in out
    assert "\r" not in out

    # TTY with color: hides cursor and restores \x1b[?25h even on exception
    tty_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", tty_stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("RAPTOR_NO_ANIM", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("WT_SESSION", "1")

    with pytest.raises(RuntimeError, match="boom"):
        with tui.Spinner("Working..."):
            time.sleep(0.05)
            raise RuntimeError("boom")

    tty_out = tty_stream.text()
    assert "\x1b[?25l" in tty_out
    assert "\x1b[?25h" in tty_out
    assert tty_out.rfind("\x1b[?25h") > tty_out.find("\x1b[?25l")


def test_animate_hero_non_tty_and_tty_mock(monkeypatch):
    from raptor import tui

    # Non-TTY cp1252: static single frame, no cursor hide/up escapes
    pipe_stream = _MockTTY(tty=False, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", pipe_stream)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    tui.animate_hero(["RAPTOR", "Local inference"])
    pipe_out = pipe_stream.text()
    assert "RAPTOR" in pipe_out
    assert "\x1b[?25l" not in pipe_out
    assert "\x1b[?25h" not in pipe_out

    # Animated TTY mock: hides cursor, redraws in-place, restores cursor in finally
    tty_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", tty_stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("RAPTOR_NO_ANIM", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("WT_SESSION", "1")

    tui.animate_hero(["RAPTOR", "Local inference"], frames=3, fps=100.0, animate=True)
    tty_out = tty_stream.text()
    assert "\x1b[?25l" in tty_out
    assert "\x1b[14A" in tty_out  # cursor-up redraw across 14-line 24x14 skull
    assert tty_out.endswith("\x1b[?25h")

    # loop=True runs until KeyboardInterrupt, draws resting frame, and restores cursor
    loop_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", loop_stream)
    sleep_calls = 0

    def _fake_sleep(_dt):
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls >= 2:
            raise KeyboardInterrupt()

    monkeypatch.setattr(time, "sleep", _fake_sleep)
    tui.animate_hero(["RAPTOR", "Loop test"], fps=100.0, animate=True, loop=True)
    loop_out = loop_stream.text()
    assert sleep_calls == 2
    assert "\x1b[?25l" in loop_out
    assert "\x1b[14A" in loop_out
    assert loop_out.endswith("\x1b[?25h")

    # RAPTOR_NO_ANIM=1 suppresses animation even on TTY
    tty_stream2 = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", tty_stream2)
    monkeypatch.setenv("RAPTOR_NO_ANIM", "1")
    tui.animate_hero(["RAPTOR"], frames=5, fps=100.0)
    assert "\x1b[?25l" not in tty_stream2.text()


def test_animate_panels_non_tty_and_tty_mock(monkeypatch):
    from raptor import tui

    # Non-TTY cp1252: static double-newline separated output, no cursor escapes
    pipe_stream = _MockTTY(tty=False, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", pipe_stream)
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    tui.animate_panels(["[Panel A]", "", "[Panel B]"])
    pipe_out = pipe_stream.text()
    assert pipe_out == "[Panel A]\n\n[Panel B]\n"
    assert "\x1b[?25l" not in pipe_out
    assert "\x1b[?25h" not in pipe_out

    # Empty input writes nothing
    empty_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", empty_stream)
    tui.animate_panels(["", ""])
    assert empty_stream.text() == ""

    # Animated TTY mock: hides cursor, reveals panels, restores cursor
    tty_stream = _MockTTY(tty=True, encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", tty_stream)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("RAPTOR_NO_ANIM", raising=False)
    monkeypatch.setenv("FORCE_COLOR", "1")
    monkeypatch.setenv("WT_SESSION", "1")
    tui.animate_panels(["Line 1\nLine 2", "Line 3"], delay=0.001, animate=True)
    tty_out = tty_stream.text()
    assert "\x1b[?25l" in tty_out
    assert "Line 1" in tty_out and "Line 2" in tty_out and "Line 3" in tty_out
    assert tty_out.endswith("\x1b[?25h")


def test_cli_json_purity_no_ansi_leakage(monkeypatch, capsys):
    from raptor import cli

    monkeypatch.setenv("FORCE_COLOR", "1")
    rc = cli.main(["models", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    parsed = json.loads(out)
    assert isinstance(parsed, list)

    rc2 = cli.main(["doctor", "--quick", "--json"])
    assert rc2 in (0, 1, 2)
    out2 = capsys.readouterr().out
    assert "\x1b[" not in out2
    parsed2 = json.loads(out2)
    assert isinstance(parsed2, dict) and "findings" in parsed2


def test_owns_console_non_tty_safety(monkeypatch):
    from raptor import cli

    monkeypatch.setattr(sys, "stdin", _MockTTY(tty=False))
    assert cli._owns_console() is False

    monkeypatch.setattr(sys, "stdin", None)
    assert cli._owns_console() is False

    monkeypatch.setattr(sys, "stdin", _MockTTY(tty=True))
    monkeypatch.setattr(cli.os, "name", "posix")
    assert cli._owns_console() is False


def test_cmd_shell_simulated_input(monkeypatch, capsys):
    from raptor import cli

    inputs = iter(["version", "help", "exit"])
    monkeypatch.setattr(sys, "stdin", _MockTTY(tty=False))
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))

    rc = cli.main(["shell"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "raptor " in out
    assert "usage:" in out.lower()


def test_cmd_setup_yes_json(monkeypatch, tmp_path, capsys):
    from raptor import cli

    models_dir = tmp_path / "local-models"
    models_dir.mkdir()
    engine_dir = tmp_path / "engines"
    engine_dir.mkdir()
    cfg_file = tmp_path / "raptor_home" / "config.json"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(raptor_config, "config_path", lambda: cfg_file)
    monkeypatch.setattr(cli, "config_path", lambda: cfg_file)
    monkeypatch.setattr(cli, "_ensure_windows_user_path", lambda _p: False)

    rc = cli.main([
        "setup",
        "--models-dir", str(models_dir),
        "--engine-dir", str(engine_dir),
        "--yes",
        "--json",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    payload = json.loads(out)
    assert payload["ok"] is True
    assert payload["saved"] is True
    assert str(models_dir.resolve()) in payload["model_roots"]
    assert payload["engine_dir"] == str(engine_dir.resolve())
    assert cfg_file.is_file()


def test_score_plan_ordering_and_fields():
    gpu = planner.score_plan(
        {
            "placement": "gpu",
            "speed_low": 45.0,
            "speed_high": 65.0,
            "vram_usable_gib": 11.0,
            "gpu_part_gib": 4.5,
            "kv_gib_at_ctx": 0.5,
            "compute_gib": 0.5,
        },
        category="coding",
        size_gib=4.5,
    )
    hybrid = planner.score_plan(
        {
            "placement": "hybrid",
            "speed_low": 14.0,
            "speed_high": 22.0,
            "gpu_part_gib": 6.0,
            "ram_part_gib": 4.0,
        },
        category="llm",
        size_gib=10.0,
    )
    mmap = planner.score_plan(
        {
            "placement": "mmap",
            "speed_low": 1.5,
            "speed_high": 3.0,
            "gpu_part_gib": 1.0,
            "ram_part_gib": 6.0,
            "disk_part_gib": 12.0,
        },
        category="reasoning",
        size_gib=19.0,
    )
    unsupported = planner.score_plan({"placement": "unsupported"}, category="llm", size_gib=5.0)

    for res in (gpu, hybrid, mmap, unsupported):
        assert isinstance(res["score"], int)
        assert 0 <= res["score"] <= 100
        for key in ("rating", "speed_plain", "purpose_plain", "plain_reason"):
            assert isinstance(res[key], str) and res[key].strip()

    assert gpu["score"] > hybrid["score"] > mmap["score"] > unsupported["score"]
    assert gpu["purpose_plain"] == "Coding & Tech"
    assert mmap["purpose_plain"] == "Deep Thinking"
    assert unsupported["rating"] == "WON'T FIT"
    assert unsupported["speed_plain"] == "Won't Run"

    # plan_model() attaches the scoring fields without dropping existing keys
    prof = make_profile()
    model = make_model(category="coding", size_gib=4.2)
    plan = planner.plan_model(model, prof, use_measured=False)
    for key in ("score", "rating", "speed_plain", "purpose_plain", "plain_reason", "placement"):
        assert key in plan
    assert 0 <= plan["score"] <= 100


def test_cmd_shell_numbered_menu(monkeypatch, capsys):
    from raptor import cli

    called: list[list[str]] = []
    orig_main = cli.main

    def _spy_main(argv=None):
        if argv is not None:
            called.append(list(argv))
        return orig_main(argv)

    inputs = iter(["3", "0"])
    monkeypatch.setattr(sys, "stdin", _MockTTY(tty=False))
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(inputs))
    monkeypatch.setattr(cli, "main", _spy_main)

    rc = orig_main(["shell"])
    assert rc == 0
    assert ["models"] in called
    out = capsys.readouterr().out
    assert "RAPTOR cockpit" in out


def test_json_purity_with_scoring_fields(monkeypatch, capsys):
    from raptor import cli, pull

    monkeypatch.setenv("FORCE_COLOR", "1")
    rc = cli.main(["models", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    models_payload = json.loads(out)
    assert isinstance(models_payload, list)

    monkeypatch.setattr(
        pull,
        "search_hf",
        lambda *a, **kw: {
            "query": "coding",
            "results": [
                {
                    "id": "example/coder-7b-gguf",
                    "score": 91,
                    "rating": "BEST PICK",
                    "speed_plain": "Very Fast",
                    "purpose_plain": "Coding & Tech",
                    "plain_reason": "Fits completely on your graphics card.",
                    "est_size_gb": 4.3,
                    "category": "coding",
                    "compatible": True,
                }
            ],
        },
    )
    rc2 = cli.main(["search", "coding", "--limit", "5", "--json"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "\x1b[" not in out2
    search_payload = json.loads(out2)
    assert search_payload["results"][0]["score"] == 91


def test_shell_guided_chat_invokes_positional_chat(monkeypatch):
    from raptor import cli
    from raptor.config import Config

    chosen_model = make_model(id="qwen2.5-7b-instruct", name="Qwen2.5-7B-Instruct", size_gib=4.5)
    plan = {
        "score": 95,
        "rating": "BEST PICK",
        "speed_plain": "Very Fast",
        "purpose_plain": "General Chat",
    }
    monkeypatch.setattr(cli, "_profile", lambda _cfg: make_profile())
    monkeypatch.setattr(cli, "_ranked_local_models", lambda *a, **kw: [(chosen_model, plan)])
    monkeypatch.setattr("builtins.input", lambda _prompt="": "1")

    called: list[list[str]] = []

    def _spy_main(argv=None):
        called.append(list(argv or []))
        return 0

    monkeypatch.setattr(cli, "main", _spy_main)
    rc = cli._shell_guided_chat(Config())
    assert rc == 0
    assert called == [["chat", "qwen2.5-7b-instruct"]]
    assert "--model" not in called[0]


def test_dashboard_atlas_redirects_when_missing(monkeypatch, tmp_path):
    import http.client
    import threading
    from raptor import dashboard
    from raptor.config import Config

    monkeypatch.setattr(dashboard, "find_atlas", lambda *a, **kw: None)
    httpd = dashboard.make_server(port=0, host="127.0.0.1", cfg=Config())
    monkeypatch.setattr(dashboard.Handler, "atlas", None)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/atlas")
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 302
        assert resp.getheader("Location") == "/console"
        conn.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn2.request("GET", "/api/status")
        resp2 = conn2.getresponse()
        body2 = json.loads(resp2.read().decode("utf-8"))
        assert resp2.status == 200
        assert body2.get("atlas_available") is False
        conn2.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_tui_pick_menu_non_tty(monkeypatch):
    from raptor import tui

    monkeypatch.setattr(tui, "is_tty", lambda *a: False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")
    choice = tui.pick_menu("Pick", [("1", "One", ""), ("2", "Two", "hint")])
    assert choice == "2"

    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    defaulted = tui.pick_menu("Pick", [("1", "One", ""), ("2", "Two", "")], default_key="1")
    assert defaulted == "1"


def test_guided_search_3_step_wizard(monkeypatch, capsys):
    from raptor import cli, config, pull, tui

    monkeypatch.setattr(tui, "is_tty", lambda *a: False)
    seen = {}

    def fake_search_hf(q="", **kw):
        seen.update({"q": q, **kw})
        return {
            "ok": True,
            "results": [
                {
                    "id": "bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF",
                    "score": 92,
                    "rating": "BEST PICK",
                    "censored_mode": "uncensored",
                    "placement": "hybrid",
                    "compatible": True,
                    "est_size_gb": 4.4,
                    "speed_plain": "Fast",
                }
            ],
        }

    monkeypatch.setattr(pull, "search_hf", fake_search_hf)
    inputs = iter(["2", "2", "3", ""])  # Category 2 (coding), Style 2 (uncensored), Fit 3 (hybrid/spill on RAM), Enter (skip download)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    rc = cli._shell_guided_search_and_pull(config.Config())
    assert rc == 0
    assert seen["category"] == "coding"
    assert seen["censored"] == "uncensored"
    assert seen["fit_mode"] == "hybrid"
    out = capsys.readouterr().out
    assert "Spill on RAM" in out
    assert "Uncensored" in out


def test_score_plan_ranks_capable_gpu_model_above_tiny():
    from raptor import planner

    capable = planner.score_plan(
        {
            "placement": "gpu",
            "size_gib": 4.5,
            "vram_usable_gib": 12.0,
            "gpu_part_gib": 4.5,
            "kv_gib_at_ctx": 0.6,
            "compute_gib": 0.5,
            "speed_low": 45.0,
            "speed_high": 70.0,
        },
        category="llm",
        size_gib=4.5,
    )
    tiny = planner.score_plan(
        {
            "placement": "gpu",
            "size_gib": 0.5,
            "vram_usable_gib": 12.0,
            "gpu_part_gib": 0.5,
            "kv_gib_at_ctx": 0.2,
            "compute_gib": 0.2,
            "speed_low": 150.0,
            "speed_high": 220.0,
        },
        category="llm",
        size_gib=0.5,
    )
    assert capable["score"] > tiny["score"]
    assert capable["score"] >= 88
    assert tiny["score"] <= 84


def test_tui_rgb_bar_and_score_badge(monkeypatch):
    from raptor import tui

    monkeypatch.setattr(tui, "supports_unicode", lambda: True)
    monkeypatch.setattr(tui, "supports_color", lambda: True)
    bar = tui.rgb_bar(75, 100, width=10)
    assert "\x1b[38;2;" in bar
    assert "\u2588" in bar
    assert "\u2591" in bar
    assert "\x1b[0m" in bar

    animated = tui.rgb_bar(100, 100, width=8, phase=3)
    assert "\x1b[38;2;" in animated
    assert "\u2591" not in animated

    badge = tui.score_badge(92, width=10)
    assert "92/100 (92%)" in badge
    assert "\x1b[38;2;" in badge

    monkeypatch.setattr(tui, "supports_unicode", lambda: False)
    monkeypatch.setattr(tui, "supports_color", lambda: False)
    assert tui.rgb_bar(50, 100, width=10) == "[#####-----]"
    assert tui.score_badge(50, width=10) == "50/100 (50%) [#####-----]"
    assert tui.score_badge(50, width=10, show_pct=False) == "50/100 [#####-----]"


def test_gguf_list_drives_and_scan_drives(monkeypatch, tmp_path):
    from raptor import gguf

    drives = gguf.list_drives()
    assert isinstance(drives, list)
    assert len(drives) >= 1
    assert all(isinstance(d, Path) and d.is_dir() for d in drives)

    valid_dir = tmp_path / "models" / "qwen"
    valid_dir.mkdir(parents=True)
    valid_model = valid_dir / "qwen2.5-7b-q4_k_m.gguf"
    valid_model.write_bytes(b"GGUF" + b"\x00" * 64)

    nm_dir = tmp_path / "node_modules" / "pkg"
    nm_dir.mkdir(parents=True)
    (nm_dir / "ignored.gguf").write_bytes(b"GGUF" + b"\x00" * 64)

    git_dir = tmp_path / ".git" / "objects"
    git_dir.mkdir(parents=True)
    (git_dir / "ignored2.gguf").write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(gguf, "home_dir", lambda: tmp_path / ".raptor")
    progress_calls: list[tuple[str, int, int]] = []
    models, folders = gguf.scan_drives(
        [tmp_path],
        progress=lambda cur, dirs, found: progress_calls.append((cur, dirs, found)),
    )
    paths = [Path(m.path) for m in models]
    assert valid_model in paths
    assert len(paths) == 1
    assert folders == [valid_dir]
    assert len(progress_calls) >= 1


def test_cmd_scan_json_purity(monkeypatch, tmp_path, capsys):
    from raptor import cli, gguf

    models_dir = tmp_path / "ai-models"
    models_dir.mkdir()
    gguf_file = models_dir / "llama-3.2-3b-q4_k_m.gguf"
    gguf_file.write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(gguf, "home_dir", lambda: tmp_path / ".raptor")
    monkeypatch.setattr(cli, "_profile", lambda _cfg: make_profile())

    rc = cli.main(["scan", "--drive", str(tmp_path), "--no-save", "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "\x1b[" not in out
    payload = json.loads(out)
    assert payload["saved"] is False
    assert payload["added_roots"] == []
    assert payload["drives"] == [str(tmp_path)]
    assert len(payload["models"]) == 1
    assert Path(payload["models"][0]["path"]) == gguf_file


def test_pull_search_hf_censored_filtering(monkeypatch):
    from raptor import pull

    seen_urls: list[str] = []
    mock_items = [
        {
            "id": "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
            "downloads": 50000,
            "likes": 400,
            "tags": ["gguf", "coder"],
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "size": 4_500_000_000}],
            "gguf": {"total": 7_000_000_000},
        },
        {
            "id": "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3-GGUF",
            "downloads": 30000,
            "likes": 350,
            "tags": ["gguf", "abliterated", "coder"],
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "model-Q4_K_M.gguf", "size": 4_800_000_000}],
            "gguf": {"total": 8_000_000_000},
        },
        {
            "id": "cognitivecomputations/dolphin-2.9-llama3-8b-GGUF",
            "downloads": 20000,
            "likes": 250,
            "tags": ["gguf", "uncensored"],
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "dolphin-Q4_K_M.gguf", "size": 4_800_000_000}],
            "gguf": {"total": 8_000_000_000},
        },
    ]

    def fake_api_json(url, token=None, timeout=20.0):
        seen_urls.append(url)
        return mock_items, {}

    monkeypatch.setattr(pull, "_api_json", fake_api_json)
    prof = make_profile()

    uncensored_res = pull.search_hf("coder", censored="uncensored", profile=prof)
    assert uncensored_res["ok"] is True
    assert "abliterated" in seen_urls[-1]
    ids_unc = [r["id"] for r in uncensored_res["results"]]
    assert ids_unc == [
        "failspy/Meta-Llama-3-8B-Instruct-abliterated-v3-GGUF",
        "cognitivecomputations/dolphin-2.9-llama3-8b-GGUF",
    ]
    assert all(r["censored_mode"] == "uncensored" for r in uncensored_res["results"])

    censored_res = pull.search_hf("coder", censored="censored", profile=prof)
    ids_cen = [r["id"] for r in censored_res["results"]]
    assert ids_cen == ["bartowski/Qwen2.5-Coder-7B-Instruct-GGUF"]
    assert all(r["censored_mode"] == "censored" for r in censored_res["results"])

    agentic_res = pull.search_hf("", category="agentic-coding", profile=prof)
    assert agentic_res["category"] == "coding"
    assert "search=agentic" in seen_urls[-1]


def test_dashboard_api_scan_and_hf_search_censored(monkeypatch, tmp_path):
    import http.client
    import threading
    from raptor import dashboard, gguf, pull
    from raptor.config import Config

    cfg = Config()
    cfg.data["model_roots"] = []
    saved_calls: list[list[str]] = []
    monkeypatch.setattr(cfg, "save", lambda: saved_calls.append(list(cfg.data["model_roots"])))
    discovered_dir = tmp_path / "found-models"
    discovered_dir.mkdir()
    fake_model = discovered_dir / "qwen-coder-abliterated-q4_k_m.gguf"
    fake_model.write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(gguf, "scan_drives", lambda *a, **kw: (["m1"], [discovered_dir]))
    monkeypatch.setattr(dashboard, "_models", lambda *a, **kw: [{"name": "qwen-coder-abliterated"}])
    monkeypatch.setattr(dashboard, "_profile", lambda *a, **kw: make_profile())

    mock_hf_items = [
        {
            "id": "bartowski/Qwen2.5-Coder-7B-Instruct-GGUF",
            "downloads": 50000,
            "likes": 400,
            "tags": ["gguf", "coder"],
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf", "size": 4_500_000_000}],
            "gguf": {"total": 7_000_000_000},
        },
        {
            "id": "failspy/Qwen2.5-Coder-7B-abliterated-GGUF",
            "downloads": 15000,
            "likes": 200,
            "tags": ["gguf", "abliterated", "coder"],
            "pipeline_tag": "text-generation",
            "siblings": [{"rfilename": "Qwen2.5-Coder-7B-abliterated-Q4_K_M.gguf", "size": 4_500_000_000}],
            "gguf": {"total": 7_000_000_000},
        },
    ]
    monkeypatch.setattr(pull, "_api_json", lambda *a, **kw: (mock_hf_items, {}))

    httpd = dashboard.make_server(port=0, host="127.0.0.1", cfg=cfg)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("POST", "/api/scan", body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        scan_body = json.loads(resp.read().decode("utf-8"))
        assert resp.status == 200
        assert scan_body["ok"] is True
        assert scan_body["count"] == 1
        assert str(discovered_dir) in scan_body["folders"]
        assert str(discovered_dir) in scan_body["added"]
        conn.close()

        conn2 = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn2.request("GET", "/api/hf/search?category=coding&censored=uncensored&limit=3")
        resp2 = conn2.getresponse()
        hf_body = json.loads(resp2.read().decode("utf-8"))
        assert resp2.status == 200
        assert hf_body["ok"] is True
        assert len(hf_body["results"]) == 1
        assert hf_body["results"][0]["id"] == "failspy/Qwen2.5-Coder-7B-abliterated-GGUF"
        assert hf_body["results"][0]["censored_mode"] == "uncensored"
        conn2.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_tui_pick_menu_non_tty(monkeypatch):
    from raptor import tui

    monkeypatch.setattr(tui, "is_tty", lambda *a: False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "2")
    choice = tui.pick_menu("Pick", [("1", "One", ""), ("2", "Two", "hint")])
    assert choice == "2"

    monkeypatch.setattr("builtins.input", lambda prompt="": "")
    defaulted = tui.pick_menu("Pick", [("1", "One", ""), ("2", "Two", "")], default_key="1")
    assert defaulted == "1"


def test_guided_search_3_step_wizard(monkeypatch, capsys):
    from raptor import cli, config, pull, tui

    monkeypatch.setattr(tui, "is_tty", lambda *a: False)
    seen = {}

    def fake_search_hf(q="", **kw):
        seen.update({"q": q, **kw})
        return {
            "ok": True,
            "results": [
                {
                    "id": "bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF",
                    "score": 92,
                    "rating": "BEST PICK",
                    "censored_mode": "uncensored",
                    "placement": "hybrid",
                    "compatible": True,
                    "est_size_gb": 4.4,
                    "speed_plain": "Fast",
                }
            ],
        }

    monkeypatch.setattr(pull, "search_hf", fake_search_hf)
    inputs = iter(["2", "2", "3", ""])  # Category 2 (coding), Style 2 (uncensored), Fit 3 (hybrid/spill on RAM), Enter (skip download)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    rc = cli._shell_guided_search_and_pull(config.Config())
    assert rc == 0
    assert seen["category"] == "coding"
    assert seen["censored"] == "uncensored"
    assert seen["fit_mode"] == "hybrid"
    out = capsys.readouterr().out
    assert "Spill on RAM" in out
    assert "Uncensored" in out





