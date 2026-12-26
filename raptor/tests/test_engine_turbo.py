"""Unit tests for engine-builder Turbo acceleration upgrades."""
from __future__ import annotations

import os
from pathlib import Path

from raptor import engines as eng
from raptor import gguf, planner, server
from raptor.config import Config
from raptor.gguf import ModelInfo
from raptor.sysprobe import Gpu, Profile


def _model(**kw) -> ModelInfo:
    defaults = dict(
        id="m-test",
        path="/tmp/m-test.gguf",
        size_gib=4.0,
        kind="gguf",
        category="llm",
        name="Test 7B",
        arch="qwen2",
        quant="Q4_K_M",
        context_length=32768,
        layers=32,
        family="QW",
    )
    defaults.update(kw)
    return ModelInfo(**defaults)


def _profile(**kw) -> Profile:
    defaults = dict(
        os_name="Linux",
        cpu_cores=6,
        cpu_threads=12,
        ram_total_mb=32768,
        ram_available_mb=24000,
        gpus=[Gpu(name="NVIDIA GeForce RTX 3060", vendor="nvidia", vram_mb=12288, bandwidth_gbs=360.0)],
        disk_kind="NVMe",
    )
    defaults.update(kw)
    return Profile(**defaults)


def test_gguf_modelinfo_head_and_ffn_fields(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    p = tmp_path / "qwen-test-Q4_K_M.gguf"
    p.write_bytes(b"GGUF" + b"\x00" * 64)

    monkeypatch.setattr(
        gguf,
        "read_metadata",
        lambda _path: {
            "arch": "qwen2",
            "name": "Qwen Test",
            "context_length": 32768,
            "block_count": 28,
            "embedding_length": 3584,
            "head_count": 28,
            "head_count_kv": 4,
            "feed_forward_length": 18944,
            "params": 7_000_000_000,
        },
    )
    models = gguf._collect_models_from_files([p], [tmp_path], use_cache=False)
    assert len(models) == 1
    m = models[0]
    assert m.head_count == 28
    assert m.head_count_kv == 4
    assert m.feed_forward_length == 18944


def test_planner_gqa_kv_mb_and_asymmetric_kv():
    # Exact GQA: head_dim = 4096 // 32 = 128, kv_heads = 4 -> half of fallback kv_heads=8
    m_gqa = _model(layers=32, embedding_length=4096, head_count=32, head_count_kv=4)
    m_fallback = _model(layers=32, embedding_length=4096, head_count=None, head_count_kv=None)
    kv_gqa = planner.kv_mb(m_gqa, 8192, "q8")
    kv_fb = planner.kv_mb(m_fallback, 8192, "q8")
    assert abs(kv_gqa * 2.0 - kv_fb) < 1e-6

    # Asymmetric q8_q4 KV cache (~0.78 bytes/elem) is between q4 and q8
    assert planner.KV_BYTES["q4"] < planner.KV_BYTES["q8_q4"] < planner.KV_BYTES["q8"]
    kv_q4 = planner.kv_mb(m_gqa, 8192, "q4")
    kv_asym = planner.kv_mb(m_gqa, 8192, "q8_q4")
    assert kv_q4 < kv_asym < kv_gqa


def test_usable_vram_mb_caps_by_free_mb():
    p_full = _profile(gpus=[Gpu(name="RTX 3060", vendor="nvidia", vram_mb=12288, free_mb=None)])
    p_busy = _profile(gpus=[Gpu(name="RTX 3060", vendor="nvidia", vram_mb=12288, free_mb=4000)])
    assert planner.usable_vram_mb(p_full) > 10000
    capped = planner.usable_vram_mb(p_busy)
    assert 3500 < capped <= 4000 * 0.95


def test_planner_moe_hybrid_emits_ot_and_full_ngl():
    # 16 GiB MoE on 12 GB VRAM + 32 GB RAM -> hybrid placement, attention+KV fit in VRAM
    moe = _model(
        size_gib=16.0,
        layers=40,
        experts=64,
        experts_active=4,
        embedding_length=2048,
        head_count=16,
        head_count_kv=4,
        name="Qwen3 MoE 30B A3B",
    )
    p = _profile()
    plan = planner.plan_for_model(moe, p, ctx=8192, kv="q8")
    assert plan["placement"] == "hybrid"
    assert plan["gpu_layers"] == 40
    assert "-ngl 40" in plan["flags"]
    assert "-ot .ffn_.*_exps.=CPU" in plan["flags"]
    assert "--no-mmap" in plan["flags"]


def test_tune_runtime_flags_vram_tiers_and_no_mmap():
    m = _model(size_gib=4.0)
    p = _profile(cpu_cores=8, cpu_threads=16, ram_total_mb=32768, ram_available_mb=24000)

    f4 = planner.tune_runtime_flags(m, p, "gpu", usable_mb=3800.0)
    assert "-t 8" in f4 and "-tb 16" in f4
    assert "-b 512" in f4 and "-ub 128" in f4
    assert "--no-mmap" not in f4

    f6 = planner.tune_runtime_flags(m, p, "gpu", usable_mb=5600.0)
    assert "-b 1024" in f6 and "-ub 256" in f6

    f12 = planner.tune_runtime_flags(m, p, "hybrid", usable_mb=11000.0, ram_part_gib=4.0)
    assert "-b 2048" in f12 and "-ub 512" in f12
    assert "--no-mmap" in f12


def test_find_drafter_matches_same_family_and_headroom():
    target = _model(path="/models/qwen-7b.gguf", size_gib=4.5, family="QW", arch="qwen2", params=7_000_000_000)
    small_qwen = _model(path="/models/qwen-0.5b.gguf", size_gib=0.4, family="QW", arch="qwen2", params=500_000_000)
    wrong_fam = _model(path="/models/llama-1b.gguf", size_gib=0.7, family="LL", arch="llama", params=1_000_000_000)
    too_big = _model(path="/models/qwen-3b.gguf", size_gib=2.1, family="QW", arch="qwen2", params=3_000_000_000)
    dflash = _model(path="/models/dflash.gguf", size_gib=0.3, family="QW", arch="dflash", special="drafter", category="companion")

    p = _profile()
    # Small chat drafter selected when no dedicated drafter present
    found = planner.find_drafter(target, [target, wrong_fam, too_big, small_qwen], p, headroom_mb=1500.0)
    assert found is not None and found.path == small_qwen.path

    # Dedicated drafter takes priority over small chat model
    found2 = planner.find_drafter(target, [target, small_qwen, dflash], p, headroom_mb=1500.0)
    assert found2 is not None and found2.path == dflash.path

    # Integrated into plan_for_model when models list is passed
    plan = planner.plan_for_model(target, p, ctx=8192, kv="q8", models=[target, small_qwen])
    assert plan["draft_model"] == small_qwen.path


def test_server_build_command_draft_q8_q4_and_strip_flag(tmp_path):
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    (eng_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    m = _model(path=str(tmp_path / "m.gguf"), size_gib=4.0, layers=32)
    plan = planner.plan_for_model(m, _profile(), ctx=8192, kv="q8_q4")
    cmd = server.build_command(eng_dir, plan, Config(), draft_model="/models/draft.gguf")

    assert "-ctk" in cmd and cmd[cmd.index("-ctk") + 1] == "q8_0"
    assert "-ctv" in cmd and cmd[cmd.index("-ctv") + 1] == "q4_0"
    assert "--model-draft" in cmd and cmd[cmd.index("--model-draft") + 1] == "/models/draft.gguf"
    assert "-ngld" in cmd and cmd[cmd.index("-ngld") + 1] == "99"
    assert "--spec-draft-n-max" in cmd and cmd[cmd.index("--spec-draft-n-max") + 1] == "8"
    assert "--spec-draft-n-min" in cmd and cmd[cmd.index("--spec-draft-n-min") + 1] == "1"
    assert "--spec-draft-p-min" in cmd and cmd[cmd.index("--spec-draft-p-min") + 1] == "0.5"

    for f in ("-ot", "--override-tensor", "-b", "--batch-size", "-ub", "--ubatch-size",
              "-t", "--threads", "-tb", "--threads-batch", "--model-draft", "-ngld",
              "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min"):
        assert f in server._FLAGS_WITH_VALUE

    assert server._strip_flag(["--no-mmap", "-c", "4096"], "--no-mmap") == ["-c", "4096"]
    assert server._strip_flag(["-ot", ".ffn_.*_exps.=CPU", "-c", "4096"], "-ot") == ["-c", "4096"]


def test_engines_backend_ranking_and_version(tmp_path, monkeypatch):
    monkeypatch.delenv("RAPTOR_ENGINE_DIR", raising=False)
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    ws = tmp_path / "ws"
    srv_name = "llama-server.exe" if os.name == "nt" else "llama-server"

    for name in ("llama-cpu", "llama-vulkan-old", "llama-vulkan-new", "llama-cuda"):
        d = ws / "engines" / name
        d.mkdir(parents=True)
        (d / srv_name).write_bytes(b"")

    (ws / "local-models").mkdir()
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(ws / "local-models"))
    monkeypatch.chdir(ws)

    versions = {
        "llama-cpu": "b6000",
        "llama-vulkan-old": "b4000",
        "llama-vulkan-new": "b5500",
        "llama-cuda": "b5000",
    }
    monkeypatch.setattr(eng, "engine_version", lambda srv: versions.get(Path(srv).parent.name, ""))

    all_eng = eng.discover_engines()
    assert len(all_eng) >= 4
    best = eng.primary_engine()
    assert best is not None
    assert best.name == "llama-cuda"
    assert best.backend == "cuda"

    # Without CUDA, newer Vulkan wins over older Vulkan and CPU
    cuda_dir = ws / "engines" / "llama-cuda"
    (cuda_dir / srv_name).unlink()
    best2 = eng.primary_engine()
    assert best2 is not None
    assert best2.name == "llama-vulkan-new"
    assert best2.backend == "vulkan"


def test_no_mmap_ram_available_gating_prio_and_hybrid_moe_drafter():
    m = _model(size_gib=16.0, layers=40, experts=64, experts_active=4, family="QW", arch="qwen2")
    # Tight available RAM (4 GB available even though 32 GB total) -> NO --no-mmap
    p_tight = _profile(ram_total_mb=32768, ram_available_mb=4096)
    f_tight = planner.tune_runtime_flags(m, p_tight, "hybrid", usable_mb=11000.0, ram_part_gib=4.0)
    assert "--no-mmap" not in f_tight
    assert "--prio 2" in f_tight

    # Plenty of available RAM (16 GB available) -> --no-mmap emitted
    p_ok = _profile(ram_total_mb=32768, ram_available_mb=16384)
    f_ok = planner.tune_runtime_flags(m, p_ok, "hybrid", usable_mb=11000.0, ram_part_gib=4.0)
    assert "--no-mmap" in f_ok

    # lowloss maps to q8_0 in _kv_flags
    assert planner._kv_flags("lowloss") == ["-ctk q8_0", "-ctv q8_0"]

    # Hybrid MoE pairs with same-family drafter when attention+KV+drafter fit in VRAM
    drafter = _model(path="/models/qwen-0.5b.gguf", size_gib=0.4, family="QW", arch="qwen2", params=500_000_000)
    plan = planner.plan_for_model(m, p_ok, ctx=8192, kv="q8", models=[m, drafter])
    assert plan["placement"] == "hybrid"
    assert plan["draft_model"] == drafter.path


def test_server_flash_attn_false_multi_ot_cache_reuse_and_batch_cfg(tmp_path):
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    (eng_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    plan = {
        "path": str(tmp_path / "m.gguf"),
        "placement": "hybrid",
        "gpu_layers": 32,
        "total_layers": 32,
        "ctx_pick": 4096,
        "kv": "q8",
        "category": "llm",
        "flags": ["-ot blk.0..15.ffn_.*_exps.=CPU", "-ot blk.16..31.ffn_.*_exps.=CPU"],
    }
    cfg = Config({"flash_attn": False, "batch_size": 1024, "ubatch_size": 256})
    cmd = server.build_command(eng_dir, plan, cfg)
    assert "-fa" not in cmd
    assert cmd[cmd.index("-b") + 1] == "1024"
    assert cmd[cmd.index("-ub") + 1] == "256"
    assert cmd[cmd.index("--cache-reuse") + 1] == "256"
    assert "--no-warmup" in cmd
    ot_vals = [cmd[i + 1] for i, t in enumerate(cmd) if t == "-ot"]
    assert ot_vals == ["blk.0..15.ffn_.*_exps.=CPU", "blk.16..31.ffn_.*_exps.=CPU"]
    assert server._strip_flag(["--no-warmup", "-c", "4096"], "--no-warmup") == ["-c", "4096"]
    assert server._strip_flag(["--cache-reuse", "256", "-c", "4096"], "--cache-reuse") == ["-c", "4096"]


def test_server_start_oom_drops_draft_model_first(tmp_path, monkeypatch):
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "home"))
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    (eng_dir / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"")
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF")

    cmds: list[list[str]] = []

    class FakeProc:
        pid = 99999

        def poll(self):
            return 1

    def fake_popen(cmd, **kw):
        cmds.append(list(cmd))
        return FakeProc()

    monkeypatch.setattr(server, "running_state", lambda: None)
    monkeypatch.setattr(server, "stop_quiet", lambda: None)
    monkeypatch.setattr(server.subprocess, "Popen", fake_popen)
    # First attempt fails with OOM, second attempt succeeds
    ready_calls = {"n": 0}

    def fake_wait_ready(*a, **kw):
        ready_calls["n"] += 1
        return ready_calls["n"] >= 2

    monkeypatch.setattr(server, "wait_ready", fake_wait_ready)
    monkeypatch.setattr(server, "tail_log", lambda *a, **k: ["CUDA error: out of memory"])

    plan = {
        "model": "Test",
        "path": str(model_file),
        "placement": "gpu",
        "gpu_layers": 32,
        "total_layers": 32,
        "ctx_pick": 8192,
        "kv": "q8",
        "category": "llm",
        "flags": [],
        "draft_model": "/models/draft.gguf",
    }
    res = server.start(eng_dir, plan, Config({"free_ram_on_launch": False}), wait=True, max_attempts=3)
    assert res["ok"] is True
    assert len(cmds) == 2
    assert "--model-draft" in cmds[0]
    assert "--model-draft" not in cmds[1]
    # GPU layers and ctx were preserved because dropping draft_model resolved the first OOM
    assert cmds[1][cmds[1].index("-ngl") + 1] == "32"
    assert cmds[1][cmds[1].index("-c") + 1] == "8192"


def test_engines_fit_params_fallback_and_parse(tmp_path, monkeypatch):
    eng_dir = tmp_path / "eng"
    eng_dir.mkdir()
    e = eng.Engine(eng_dir, "llama-cuda", "workspace")
    model_file = tmp_path / "m.gguf"
    model_file.write_bytes(b"GGUF")

    # Missing llama-fit-params binary -> None
    assert eng.fit_params(e, model_file, 8192, "q8") is None

    # Present binary returning parsed flags
    fp_bin = eng_dir / ("llama-fit-params.exe" if os.name == "nt" else "llama-fit-params")
    fp_bin.write_bytes(b"")
    monkeypatch.setattr(eng, "run_capture", lambda cmd, timeout=8.0: (0, "-ngl 28 -c 4096", ""))
    parsed = eng.fit_params(e, model_file, 8192, "q8")
    assert parsed is not None and parsed["gpu_layers"] == 28 and parsed["ctx"] == 4096

    # Failing binary -> None
    monkeypatch.setattr(eng, "run_capture", lambda cmd, timeout=8.0: (1, "", "error"))
    assert eng.fit_params(e, model_file, 8192, "q8") is None


def test_engines_install_engine_and_pick_assets(tmp_path, monkeypatch):
    import io
    import tarfile
    import zipfile

    assets_linux = [
        {"name": "llama-b9999-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://example.invalid/main.tar.gz"},
        {"name": "cudart-llama-b9999-bin-ubuntu-cuda-12.8-x64.tar.gz", "browser_download_url": "https://example.invalid/cudart.tar.gz"},
        {"name": "llama-b9999-bin-ubuntu-vulkan-x64.tar.gz", "browser_download_url": "https://example.invalid/vulkan.tar.gz"},
    ]
    if not eng.IS_WIN:
        m_a, c_a = eng._pick_llamacpp_assets(assets_linux, "cuda")
        assert m_a and m_a["name"].startswith("llama-b9999-bin-ubuntu-cuda")
        assert c_a and c_a["name"].startswith("cudart-llama-b9999-bin-ubuntu-cuda")

    # Build a tiny fake archive containing llama-server[.exe]
    srv_name = "llama-server.exe" if eng.IS_WIN else "llama-server"
    buf = io.BytesIO()
    if eng.IS_WIN:
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"nested/{srv_name}", b"MZ")
        ext_name = "llama-b9999-bin-win-cpu-x64.zip"
    else:
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo(f"nested/{srv_name}")
            data = b"#!/bin/sh\necho 'version: 9999'\n"
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
        ext_name = "llama-b9999-bin-ubuntu-x64.tar.gz"
    archive_bytes = buf.getvalue()

    monkeypatch.setattr(eng, "_fetch_llamacpp_releases", lambda timeout=15.0: [{
        "tag_name": "b9999",
        "assets": [{"name": ext_name, "browser_download_url": f"https://example.invalid/{ext_name}"}],
    }])

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=180.0: FakeResp(archive_bytes))
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: type("P", (), {"returncode": 0, "stdout": "version: b9999", "stderr": ""})())

    res = eng.install_engine(backend="cpu", dest_root=tmp_path / "engines")
    assert res["ok"] is True
    assert res["tag"] == "b9999"
    assert (tmp_path / "engines" / "llama-b9999-cpu" / srv_name).is_file()
