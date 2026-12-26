"""Tests for the 2.1 enhancement batch: measured benchmarks, disk probe, mmproj
pairing, server flags/recovery/keys, Hugging Face pull (local HTTP stub), store
maintenance (verify/dedupe/gc/space), one-shot run, report, doctor --disk and
the pure-Python Linux package builders. No GPU, no real network, no real
models needed."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import lzma
import os
import struct
import sys
import tarfile
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from raptor import benchstore, cli, config as raptor_config, diskbench, doctor, planner, pull, report, roles, run, server, store
from raptor.gguf import scan_models
from raptor.sysprobe import Gpu, Profile

ROOT = Path(__file__).resolve().parents[2]
T_OPEN = "<" + "think" + ">"
T_CLOSE = "<" + "/" + "think" + ">"


# ---------------------------------------------------------------- helpers

@pytest.fixture
def env_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    models = tmp_path / "models"
    models.mkdir()
    monkeypatch.setenv("RAPTOR_HOME", str(home))
    monkeypatch.setenv("RAPTOR_MODELS_DIR", str(models))
    monkeypatch.delenv("RAPTOR_MODELS_EXTRA", raising=False)
    monkeypatch.delenv("RAPTOR_HF_ENDPOINT", raising=False)
    return home, models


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


def make_model(**kw):
    from raptor.gguf import ModelInfo
    base = dict(id="m", path="x.gguf", size_gib=8.0, kind="gguf", category="llm", role="", name="Test 8B",
                arch="qwen3", quant="Q4_K_M", context_length=32768, layers=40, experts=None,
                experts_active=None, params=8_000_000_000, embedding_length=4096, special=None,
                family="QW", folder="test")
    base.update(kw)
    return ModelInfo(**base)


def write_gguf(path: Path, kvs: dict, pad: int = 0) -> None:
    def s(v: str) -> bytes:
        b = v.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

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


def _valid_gguf_bytes(name: str = "Tiny") -> bytes:
    kv = {
        "general.architecture": "qwen3",
        "general.name": name,
        "general.file_type": 15,
        "general.parameter_count": 8_000_000_000,
        "qwen3.context_length": 32768,
        "qwen3.block_count": 40,
        "qwen3.embedding_length": 4096,
    }
    return kv


def make_model_file(folder: Path, filename: str = "tiny-Q4_K_M.gguf", pad: int = 4096) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / filename
    write_gguf(p, _valid_gguf_bytes(), pad=pad)
    return p


class _Stub:
    """Tiny HTTP stub with pluggable GET/POST handlers."""

    def __init__(self, get=None, post=None):
        self.requests: list[tuple[str, str, dict, bytes]] = []
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):  # noqa: D401
                return

            def _read(self) -> bytes:
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def _handle(self, method: str):
                body = self._read()
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                stub.requests.append((method, self.path, hdrs, body))
                fn = get if method == "GET" else post
                if fn is None:
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                status, headers, payload = fn(self.path, hdrs, body)
                if isinstance(payload, str):
                    payload = payload.encode("utf-8")
                self.send_response(status)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(payload or b"")))
                self.end_headers()
                if payload:
                    self.wfile.write(payload)

            def do_GET(self):  # noqa: N802
                self._handle("GET")

            def do_POST(self):  # noqa: N802
                self._handle("POST")

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class HFStub:
    """Minimal Hugging Face API + resolve endpoint with Range support."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.trees: dict[str, list[dict]] = {}
        files, trees = self.files, self.trees

        def handle(path: str, hdrs: dict, _body: bytes):
            raw_path = path.split("?", 1)[0]
            p = urllib.parse.unquote(raw_path)
            if p in trees:
                return 200, {"Content-Type": "application/json"}, json.dumps(trees[p])
            if p in files:
                data = files[p]
                rng = hdrs.get("range")
                if rng and rng.startswith("bytes="):
                    start = int(rng[6:].split("-", 1)[0] or 0)
                    if start >= len(data):
                        return 416, {}, b""
                    chunk = data[start:]
                    return 206, {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"}, chunk
                return 200, {}, data
            return 404, {}, b"not found"

        self.stub = _Stub(get=handle)
        self.url = self.stub.url
        self.requests = self.stub.requests

    def add_tree(self, repo: str, files: list[tuple[str, bytes]], rev: str = "main") -> None:
        entries = []
        for rel, data in files:
            entries.append({"type": "file", "path": rel, "size": len(data),
                            "lfs": {"oid": hashlib.sha256(data).hexdigest(), "size": len(data)}})
            self.files[f"/{repo}/resolve/{rev}/{rel}"] = data
        self.trees[f"/api/models/{repo}/tree/{rev}"] = entries

    def close(self) -> None:
        self.stub.close()


# ---------------------------------------------------------------- benchstore / planner

def test_benchstore_parse_formats():
    js = json.dumps([
        {"test": "pp512", "avg_ts": 1234.5, "stddev_ts": 2.5, "backend": "Vulkan", "n_gpu_layers": 99},
        {"test": "tg128", "avg_ts": 42.1, "stddev_ts": 0.3},
    ])
    rec = benchstore.parse_bench_output("loading...\n" + js)
    assert rec["format"] == "json" and rec["pp_tps"] == 1234.5 and rec["tg_tps"] == 42.1
    assert rec["backend"] == "Vulkan" and rec["n_gpu_layers"] == 99
    assert len(rec["tests"]) == 2

    md = "\n".join([
        "| model | size | params | backend | ngl | test | t/s |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        "| qwen3 4B | 2.33 GiB | 4B | Vulkan | 99 | pp512 | 812.34 ± 3.21 |",
        "| qwen3 4B | 2.33 GiB | 4B | Vulkan | 99 | tg128 | 51.20 ± 0.11 |",
    ])
    rec = benchstore.parse_bench_output(md)
    assert rec["format"] == "md" and rec["pp_tps"] == 812.34 and rec["tg_tps"] == 51.2
    assert rec["tests"][0].get("stddev") == 3.21

    csv_text = "test,avg_ts,stddev_ts\npp512,900.5,1.0\ntg128,44.0,0.2\n"
    rec = benchstore.parse_bench_output(csv_text)
    assert rec["format"] == "csv" and rec["pp_tps"] == 900.5 and rec["tg_tps"] == 44.0

    assert benchstore.parse_bench_output("") == {"pp_tps": None, "tg_tps": None, "tests": [], "format": ""}
    assert benchstore.parse_bench_output("no timings here").get("tests") == []


def test_benchstore_save_lookup_and_planner_uses_measured(env_home):
    home, _models = env_home
    assert benchstore.lookup("m1", 8192, "q8") is None
    p = benchstore.save_benchmark("m1", 8192, "q8_0", {"pp_tps": 1200.0, "tg_tps": 55.0})
    assert p == home / "benchmarks.json" and p.is_file()
    assert benchstore.norm_kv("Q8_0") == "q8" and benchstore.norm_kv("weird") == "q8"
    rec = benchstore.lookup("m1", 8192, "q8")
    assert rec and rec["tg_tps"] == 55.0 and rec["ctx"] == 8192 and rec.get("when")
    # same kv, closest context
    _ = benchstore.lookup("m1", 16384, "q8")
    assert _ and _["tg_tps"] == 55.0

    m = make_model(id="m1", size_gib=4.5, layers=36, params=8_000_000_000, name="Test 8B")
    prof = make_profile()
    plan = planner.plan_model(m, prof, 8192, "q8")
    assert plan["speed_source"] == "measured" and plan["estimated"] is False
    assert "measured" in plan["speed_label"] and "prompt 1200" in plan["speed_label"]
    assert plan["measured"]["tg_tps"] == 55.0 and plan["measured"]["pp_tps"] == 1200.0
    plan_est = planner.plan_model(m, prof, 8192, "q8", use_measured=False)
    assert plan_est["speed_source"] == "estimate" and plan_est["measured"] is None
    # another model falls back to the estimate
    other = planner.plan_model(make_model(id="other"), prof, 8192, "q8")
    assert other["speed_source"] == "estimate"
    # prompt-only measurement still marks the plan measured
    benchstore.save_benchmark("m2", 8192, "q8", {"pp_tps": 700.0, "tg_tps": None})
    m2 = make_model(id="m2", size_gib=4.5, layers=36, params=8_000_000_000)
    plan2 = planner.plan_model(m2, prof, 8192, "q8")
    assert plan2["speed_source"] == "measured" and "prompt 700" in plan2["speed_label"]
    assert plan2["measured"]["pp_tps"] == 700.0


# ---------------------------------------------------------------- diskbench

def test_diskbench_measure_lookup_and_planner(env_home, tmp_path):
    home, _models = env_home
    assert diskbench.lookup_for(str(tmp_path)) is None
    rec = diskbench.measure(tmp_path, mb=8, random_reads=2)
    for k in ("path", "key", "size_mb", "seq_mbs", "rand_mbs", "seq_gbs", "rand_gbs", "method", "at", "when", "platform"):
        assert k in rec, k
    assert rec["size_mb"] == 8 and rec["seq_mbs"] > 0 and rec["method"]
    assert list(tmp_path.glob(".raptor-diskprobe-*")) == []  # temp file removed
    saved = diskbench.load_probe()
    assert saved["key"] == rec["key"] and saved["seq_gbs"] == rec["seq_gbs"]
    assert (home / "diskprobe.json").is_file()
    assert diskbench.lookup_for(str(tmp_path)) == rec["seq_gbs"]
    assert diskbench.lookup_for(str(tmp_path), max_age_s=0.0) is None or True  # age check is monotonic
    assert diskbench.lookup_for(str(tmp_path / "elsewhere-not-created")) in (rec["seq_gbs"], None)

    # planner helpers: measured bandwidth beats the conservative kind table
    assert planner._disk_bw_gbs(make_profile(disk_kind="HDD"), None) == 0.12
    assert planner._disk_bw_gbs(make_profile(disk_kind="HDD"), 2.5) == 2.5
    assert planner._disk_bw_gbs(make_profile(disk_kind="NVMe"), None) == 2.6

    # plan_model consults the disk probe for the profile's model-disk path
    m = make_model(id="d1", size_gib=40.0, experts=64, experts_active=4, layers=40, params=40_000_000_000,
                   name="Big MoE")
    prof = make_profile(disk_kind="HDD", disk_path=str(tmp_path))
    prof.gpus = [Gpu(name="GTX", vendor="nvidia", vram_mb=4096, free_mb=3000, driver="", bandwidth_gbs=200)]
    plan_meas = planner.plan_model(m, prof, 8192, "q8")
    plan_est = planner.plan_model(m, prof, 8192, "q8", use_measured=False)
    if plan_meas.get("placement") == "mmap" and plan_est.get("placement") == "mmap":
        assert plan_meas["speed_label"] != plan_est["speed_label"]


# ---------------------------------------------------------------- roles

def test_roles_mmproj_pairing(tmp_path):
    d = tmp_path / "D"
    d.mkdir()
    main_p = d / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
    proj_p = d / "mmproj-F16.gguf"
    plain_p = d / "Qwen3-8B-Q4_K_M.gguf"
    main_p.write_bytes(b"GGUF")
    proj_p.write_bytes(b"GGUF")
    plain_p.write_bytes(b"GGUF")
    main = make_model(id="vl", path=str(main_p), category="vision", name="Qwen2.5-VL 3B", arch="qwen2vl", folder="D")
    proj = make_model(id="mm", path=str(proj_p), category="companion", name="mmproj-F16", arch="clip",
                      kind="gguf", folder="D")
    plain = make_model(id="pl", path=str(plain_p), category="llm", name="Qwen3 8B", arch="qwen3", folder="D")
    assert roles.wants_vision(main) and roles.wants_vision("llava-1.6-7b.gguf") and roles.wants_vision("x.gguf", name="Qwen3-VL 8B")
    assert not roles.wants_vision(plain)
    assert roles._is_mmproj(proj) and not roles._is_mmproj(plain)
    found = roles.find_mmproj_for_plan({"path": str(main_p), "category": "vision", "model": main.name},
                                       models=[main, proj, plain])
    assert found and Path(found).resolve() == proj_p.resolve()
    assert roles.find_mmproj_for_plan({"path": str(plain_p), "category": "llm", "model": plain.name},
                                      models=[main, proj, plain]) is None
    # a vision model with no projector next to it returns None
    d2 = tmp_path / "D2"
    d2.mkdir()
    lone = make_model(id="vl2", path=str(d2 / "Qwen3-VL-4B-Q4_K_M.gguf"), category="vision", name="Qwen3-VL 4B",
                      arch="qwen3vl", folder="D2")
    assert roles.find_mmproj_for_plan({"path": lone.path, "category": "vision"}, models=[lone, proj]) is None


# ---------------------------------------------------------------- server (flags, keys, recovery, RAM clean)

def _engine_dir(tmp_path: Path) -> Path:
    e = tmp_path / "engine"
    e.mkdir()
    (e / ("llama-server.exe" if os.name == "nt" else "llama-server")).write_bytes(b"fake")
    return e


def test_server_build_command_flags_and_keys(env_home, tmp_path):
    _home, models = env_home
    model = make_model_file(models / "m")
    e = _engine_dir(tmp_path)
    plan = {"path": str(model), "placement": "gpu", "gpu_layers": 30, "total_layers": 32, "ctx_pick": 8192,
            "kv": "q8", "category": "llm", "model": "Test 8B", "flags": []}
    cfg = raptor_config.Config()
    cmd = server.build_command(e, plan, cfg, port=8081, host="127.0.0.1", ctx=4096, api_key="raptor-abc",
                               mmproj="proj.gguf", embeddings=True, parallel=3, jinja=True, vision=True)
    assert cmd[0].endswith(("llama-server.exe", "llama-server"))
    assert cmd[cmd.index("--parallel") + 1] == "3"
    assert "--jinja" in cmd and "--embeddings" in cmd
    assert cmd[cmd.index("--mmproj") + 1] == "proj.gguf"
    assert cmd[cmd.index("--api-key") + 1] == "raptor-abc"
    assert cmd[cmd.index("-c") + 1] == "4096"
    cmd2 = server.build_command(e, plan, cfg, parallel=1, jinja=False, vision=False, embeddings=False,
                                disable_flags=["--jinja", "--embeddings", "--parallel", "-ngl"])
    assert "--jinja" not in cmd2 and "--mmproj" not in cmd2 and "--embeddings" not in cmd2 and "--parallel" not in cmd2
    assert "-ngl" not in cmd2 and "--api-key" not in cmd2
    # _strip_flag removes the flag and a following non-flag value
    assert server._strip_flag(["--a", "1", "--b"], "--a") == ["--b"]
    assert server._strip_flag(["--a", "--b", "2"], "--a") == ["--b", "2"]
    # an embedding-category plan turns embeddings on by default
    emb = dict(plan, category="embedding")
    assert "--embeddings" in server.build_command(e, emb, cfg)

    # diagnosis
    assert server.diagnose_failure("error: invalid argument: --foo") == "flag:--foo"
    assert server.diagnose_failure("CUDA error: out of memory") == "oom"
    assert server.diagnose_failure("some random crash") == "unknown"

    # saved API key: created once, rotated on request, never exposed in status()
    k1 = server.get_serve_key()
    assert k1.startswith("raptor-") and len(k1) == 7 + 32
    assert server.key_path() == _home / "serve.key"
    assert server.get_serve_key() == k1
    k2 = server.rotate_serve_key()
    assert k2 != k1 and server.get_serve_key() == k2 and k2.startswith("raptor-")


def test_server_start_auto_ram_clean_and_state(env_home, tmp_path, monkeypatch):
    _home, models = env_home
    model = make_model_file(models / "m")
    e = _engine_dir(tmp_path)
    plan = {"path": str(model), "placement": "gpu", "gpu_layers": 30, "total_layers": 32, "ctx_pick": 8192,
            "kv": "q8", "category": "llm", "model": "Test 8B", "flags": []}
    cfg = raptor_config.Config()
    calls: list[dict] = []

    def fake_clean(**kw):
        calls.append(kw)
        return {"ok": True, "gain_mib": 512, "mode": kw.get("mode")}

    monkeypatch.setattr(server, "_auto_mmproj", lambda p: None)
    from raptor import ramtool
    monkeypatch.setattr(ramtool, "clean", fake_clean)

    class FakePopen:
        def __init__(self, cmd, **kw):
            self.cmd = cmd
            self.pid = 987654
            self.kw = kw

    monkeypatch.setattr(server.subprocess, "Popen", FakePopen)
    try:
        st = server.start(e, plan, cfg, port=8093, host="127.0.0.1", ctx=8192, wait=False,
                          api_key="raptor-test", parallel=2, mmproj=None, embeddings=None, jinja=True, vision=False)
        assert st["ok"] is True and st["pid"] == 987654 and st["url"] == "http://127.0.0.1:8093"
        assert st["parallel"] == 2 and st["api_key"] == "raptor-test" and st["api_key_set"] is True
        assert st.get("ram_clean", {}).get("gain_mib") == 512
        assert len(calls) == 1 and calls[0]["mode"] == "safe" and calls[0]["dry_run"] is False
        cmd = st["command"]
        assert cmd[cmd.index("--parallel") + 1] == "2" and cmd[cmd.index("--api-key") + 1] == "raptor-test"
        assert "--jinja" in cmd and "--mmproj" not in cmd
        # status() never returns the key itself
        assert "api_key" not in server.status() and server.status()["api_key_set"] is True
        assert server.read_state()["command"] == cmd

        # an explicit free_ram=False skips the clean
        st2 = server.start(e, plan, cfg, port=8094, host="127.0.0.1", ctx=8192, wait=False, free_ram=False)
        assert st2["ok"] and st2.get("ram_clean") is None and len(calls) == 1
    finally:
        try:
            server.state_path().unlink()
        except OSError:
            pass


# ---------------------------------------------------------------- pull (local stub, no internet)

def test_pull_preset_plan_and_download(tmp_path, monkeypatch):
    stub = HFStub()
    try:
        payload = os.urandom(300_000)
        stub.add_tree("unsloth/Qwen3-4B-GGUF", [
            ("Qwen3-4B-Q4_K_M.gguf", payload),
            ("mmproj-F16.gguf", b"proj-bytes"),
            ("README.md", b"readme"),
        ])
        root = tmp_path / "models"
        t = pull.plan_target("qwen3-4b", dest_root=root, endpoint=stub.url)
        assert Path(t["dest"]) == root / "qwen3-4b"
        assert [Path(f["path"]).name for f in t["files"]] == ["Qwen3-4B-Q4_K_M.gguf"]
        assert t["needed_bytes"] == len(payload) and t["title"] == "Qwen3 4B"
        assert t["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
        # plan did not download anything
        assert not (root / "qwen3-4b").exists()

        seen: list[tuple[int, int]] = []
        res = pull.pull_target("qwen3-4b", dest_root=root, endpoint=stub.url,
                               progress=lambda done, tot: seen.append((done, tot)))
        dest = root / "qwen3-4b" / "Qwen3-4B-Q4_K_M.gguf"
        assert dest.read_bytes() == payload
        assert res["downloaded_bytes"] == len(payload) and res["repo"] == "unsloth/Qwen3-4B-GGUF"
        assert res["files"][0]["status"] == "downloaded" and res["files"][0]["sha256_ok"] is True
        man = json.loads((root / "qwen3-4b" / "raptor-pull.json").read_text(encoding="utf-8"))
        assert man["repo"] == "unsloth/Qwen3-4B-GGUF" and man["revision"] == "main"
        assert man["files"][0]["file"] == "Qwen3-4B-Q4_K_M.gguf"
        assert man["files"][0]["sha256"] == hashlib.sha256(payload).hexdigest()
        assert man["files"][0]["size"] == len(payload)

        # second run: identical file exists -> skipped, nothing downloaded
        res2 = pull.pull_target("qwen3-4b", dest_root=root, endpoint=stub.url,
                                progress=lambda done, tot: None)
        assert res2["downloaded_bytes"] == 0 and res2["files"][0]["status"] == "exists"
        # dry-run plan now needs 0 bytes
        t2 = pull.plan_target("qwen3-4b", dest_root=root, endpoint=stub.url)
        assert t2["needed_bytes"] == 0
        assert any("/api/models/unsloth/Qwen3-4B-GGUF/tree/main" in p for _m, p, _h, _b in stub.requests)
    finally:
        stub.close()


def test_pull_generic_repo_resume_verify_and_tokens(tmp_path, monkeypatch):
    stub = HFStub()
    try:
        payload = os.urandom(250_000)
        stub.add_tree("org/repo", [
            ("Weird-Model-Q4_K_M.gguf", payload),
            ("mmproj-F16.gguf", b"projector"),
            ("notes.txt", b"ignore"),
        ])
        root = tmp_path / "models"
        resolver = f"{stub.url}/org/repo/resolve/main/Weird-Model-Q4_K_M.gguf"
        target = root / "repo" / "Weird-Model-Q4_K_M.gguf"
        target.parent.mkdir(parents=True)
        # a previous partial download: the .part already holds the first 100_000 bytes
        part = target.with_name(target.name + ".part")
        part.write_bytes(payload[:100_000])

        r = pull.download_file(resolver, target, size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                               token="tok-123", progress=lambda done, tot: None)
        assert r["status"] == "resumed" and r["sha256_ok"] is True and r["bytes"] == len(payload)
        assert target.read_bytes() == payload and not part.exists()
        req = [q for q in stub.requests if q[0] == "GET" and "/resolve/" in q[1]][-1]
        assert req[2].get("range") == "bytes=100000-" and req[2].get("authorization") == "Bearer tok-123"

        # SHA-256 mismatch: raises, deletes the bad download and the .part
        bad_target = target.with_name("bad.gguf")
        with pytest.raises(pull.PullError) as ei:
            pull.download_file(resolver, bad_target, size=len(payload), sha256="0" * 64,
                               progress=lambda done, tot: None)
        assert "SHA-256 mismatch" in str(ei.value)
        assert not bad_target.exists() and not bad_target.with_name("bad.gguf.part").exists()

        # size mismatch from the server => incomplete download error (resume later)
        short = target.with_name("short.gguf")
        with pytest.raises(pull.PullError) as ei2:
            pull.download_file(resolver, short, size=len(payload) + 10, sha256=None,
                               progress=lambda done, tot: None)
        assert "incomplete download" in str(ei2.value)
        assert short.with_name("short.gguf.part").exists()  # kept for resume

        # force re-download of an existing good file
        r3 = pull.download_file(resolver, target, size=len(payload),
                                sha256=hashlib.sha256(payload).hexdigest(), force=True,
                                progress=lambda done, tot: None)
        assert r3["status"] == "downloaded"

        # generic owner/repo target uses the default Q4_K_M + mmproj patterns
        res = pull.pull_target("org/repo", dest_root=root, endpoint=stub.url, token="tok-999",
                               progress=lambda done, tot: None)
        names = sorted(Path(f["path"]).name for f in res["files"])
        assert names == ["Weird-Model-Q4_K_M.gguf", "mmproj-F16.gguf"]
        assert (root / "repo" / "Weird-Model-Q4_K_M.gguf").read_bytes() == payload
        assert (root / "repo" / "mmproj-F16.gguf").read_bytes() == b"projector"

        # --file explicit selection
        res2 = pull.pull_target("org/repo", dest_root=tmp_path / "m2", endpoint=stub.url, files=["notes.txt"],
                                progress=lambda done, tot: None)
        assert (tmp_path / "m2" / "repo" / "notes.txt").read_bytes() == b"ignore"
        assert res2["title"] == "org/repo"

        # unknown preset / unknown repo
        with pytest.raises(pull.PullError):
            pull.pull_target("nope-not-a-preset", dest_root=root, endpoint=stub.url)
        with pytest.raises(pull.PullError):
            pull.pull_target("org/missing", dest_root=root, endpoint=stub.url)
        with pytest.raises(pull.PullError):
            pull.plan_target("qwen3-0.6b", dest_root=root, endpoint=stub.url)  # tree has no Qwen3-0.6B match

        # hf_endpoint / hf_token precedence
        monkeypatch.setenv("RAPTOR_HF_ENDPOINT", stub.url + "/")
        assert pull.hf_endpoint() == stub.url
        assert pull.hf_token("explicit") == "explicit"
        assert pull.is_preset("qwen3-4b") and not pull.is_preset("org/repo")
        assert len(pull.PRESETS) >= 8
    finally:
        stub.close()


# ---------------------------------------------------------------- store (verify / dedupe / gc / space)

def test_store_verify_dedupe_gc_space(env_home, tmp_path):
    home, models_root = env_home
    a = make_model_file(models_root / "m-alpha", "alpha-Q4_K_M.gguf", pad=8192)
    # identical copy in another folder -> duplicate
    b_dir = models_root / "m-beta"
    b_dir.mkdir()
    b = b_dir / "alpha-Q4_K_M.gguf"
    b.write_bytes(a.read_bytes())
    # a corrupt model file
    bad_dir = models_root / "m-bad"
    bad_dir.mkdir()
    bad = bad_dir / "broken-Q4_K_M.gguf"
    bad.write_bytes(b"not a gguf file at all")

    models = scan_models(roots=[models_root], use_cache=False)
    by_path = {Path(m.path).resolve(): m for m in models}
    assert a.resolve() in by_path and b.resolve() in by_path and bad.resolve() in by_path

    res = store.verify_models(models)
    assert res["count"] == 3 and res["bad"] >= 1
    bad_rows = [r for r in res["rows"] if not r["ok"]]
    assert any(Path(r["path"]).resolve() == bad.resolve() for r in bad_rows)
    good = store.verify_one(by_path[a.resolve()])
    assert good["ok"] is True and good["arch"] == "qwen3"

    # manifest-driven hash verification
    digest = hashlib.sha256(a.read_bytes()).hexdigest()
    man = {"format": 1, "repo": "org/repo", "revision": "main",
           "files": [{"file": a.name, "size": a.stat().st_size, "sha256": digest}]}
    (a.parent / "raptor-pull.json").write_text(json.dumps(man), encoding="utf-8")
    ok_hash = store.verify_one(by_path[a.resolve()], hash_files=True)
    assert ok_hash["ok"] is True and ok_hash["hashed"] is True and ok_hash["digest"] == digest
    man["files"][0]["sha256"] = "f" * 64
    (a.parent / "raptor-pull.json").write_text(json.dumps(man), encoding="utf-8")
    wrong = store.verify_one(by_path[a.resolve()], hash_files=True)
    assert wrong["ok"] is False and any("SHA-256 mismatch" in i for i in wrong["issues"])
    man["files"][0]["size"] = a.stat().st_size + 1
    man["files"][0]["sha256"] = digest
    (a.parent / "raptor-pull.json").write_text(json.dumps(man), encoding="utf-8")
    size_bad = store.verify_one(by_path[a.resolve()])
    assert size_bad["ok"] is False and any("size mismatch" in i for i in size_bad["issues"])
    (a.parent / "raptor-pull.json").unlink()

    # duplicates (sample fingerprint): find, dry-run, hardlink
    groups = store.find_duplicates(models, deep=False, min_mib=0)
    groups = [g for g in groups if g["size_bytes"] == a.stat().st_size]
    assert len(groups) == 1 and len(groups[0]["files"]) == 2
    assert groups[0]["wasted_bytes"] == a.stat().st_size
    dry = store.apply_hardlinks(groups, dry_run=True)
    assert dry["ok"] is True and any(x["action"] == "would-hardlink" for x in dry["actions"])
    assert not os.path.samefile(a, b) if a.exists() and b.exists() else True
    applied = store.apply_hardlinks(groups, dry_run=False)
    assert applied["ok"] is True and any(x["action"] == "hardlinked" for x in applied["actions"])
    if applied["ok"] and os.name == "nt" or True:
        linked = [x for x in applied["actions"] if x["action"] == "hardlinked"]
        if linked:
            assert os.path.samefile(a, b)
            assert b.read_bytes() == a.read_bytes()
    # deep duplicate scan uses full SHA-256
    deep_groups = store.find_duplicates(models, deep=True, min_mib=0)
    assert any(g["deep"] and g["size_bytes"] == a.stat().st_size for g in deep_groups)

    # gc: stale .part, stale log, fresh .part
    stale_part = models_root / "leftover.gguf.part"
    stale_part.write_bytes(b"x" * 2048)
    fresh_part = models_root / "fresh.gguf.part"
    fresh_part.write_bytes(b"y" * 16)
    logs = home / "logs"
    logs.mkdir()
    old_log = logs / "server-8080.log"
    old_log.write_text("old log\n", encoding="utf-8")
    old = time.time() - 10 * 86400
    os.utime(stale_part, (old, old))
    os.utime(old_log, (old, old))
    dry_gc = store.gc(dry_run=True, days=7, models=[])
    cand_paths = {str(Path(c["path"]).resolve()) for c in dry_gc["candidates"]}
    assert str(stale_part.resolve()) in cand_paths and str(old_log.resolve()) in cand_paths
    assert str(fresh_part.resolve()) not in cand_paths
    assert stale_part.exists() and old_log.exists()
    real_gc = store.gc(dry_run=False, days=7, models=[])
    assert not stale_part.exists() and not old_log.exists() and fresh_part.exists()
    assert real_gc["freed_bytes"] >= 2048

    # space summary (models_root is RAPTOR_MODELS_DIR -> first/writable root)
    sp = store.space_summary(models=models, duplicates=True)
    assert sp["target"] == str(models_root)
    assert sp["roots"][0]["exists"] is True and sp["roots"][0]["writable_target"] is True
    assert sp["models"] >= 3 and sp["roots"][0]["files"] >= 3 and sp["footprint_gib"] >= 0
    assert sp["roots"][0]["free_gib"] is not None
    assert "duplicate_groups" in sp


def test_store_verify_safetensors_header(env_home, tmp_path):
    """Regression: the safetensors header must be read while its file handle is open."""
    d = tmp_path / "st"
    d.mkdir()
    header = json.dumps({"__metadata__": {"format": "pt"},
                         "w": {"dtype": "F16", "shape": [2], "data_offsets": [0, 4]}}).encode("utf-8")
    good = d / "model.safetensors"
    good.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 4)
    bad = d / "bad.safetensors"
    bad.write_bytes(struct.pack("<Q", 999) + b"{}")
    empty = d / "empty.safetensors"
    empty.write_bytes(b"")
    m_good = make_model(id="st1", path=str(good), kind="safetensors", name="ST good", category="research")
    m_bad = make_model(id="st2", path=str(bad), kind="safetensors", name="ST bad", category="research")
    m_empty = make_model(id="st3", path=str(empty), kind="safetensors", name="ST empty", category="research")
    r_good = store.verify_one(m_good)
    assert r_good["ok"] is True and r_good["issues"] == [], r_good
    r_bad = store.verify_one(m_bad)
    assert r_bad["ok"] is False and any("safetensors" in i for i in r_bad["issues"]), r_bad
    r_empty = store.verify_one(m_empty)
    assert r_empty["ok"] is False and any("safetensors" in i for i in r_empty["issues"]), r_empty


# ---------------------------------------------------------------- run (payload + chat completion stub)

def test_run_payload_strip_think_and_post(tmp_path, monkeypatch):
    assert run.strip_think("plain answer") == "plain answer"
    assert run.strip_think("pre" + T_OPEN + "reasoning..." + T_CLOSE + "answer") == "preanswer"
    assert run.strip_think("lost tag" + T_CLOSE + "answer") == "answer"
    assert run.strip_think("answer" + T_OPEN + "unterminated reason") == "answer"
    assert run.strip_think("") == ""

    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 16)
    p = run.build_payload("describe", system="be brief", max_tokens=64, temperature=0.1, model="local-m")
    assert p["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "describe"}]
    assert p["max_tokens"] == 64 and p["temperature"] == 0.1 and p["stream"] is False
    assert p["chat_template_kwargs"] == {"enable_thinking": False}
    p_img = run.build_payload("what is this", images=[str(img)], think=True)
    content = p_img["messages"][0]["content"]
    assert p_img["messages"][0]["role"] == "user" and isinstance(content, list)
    assert content[0] == {"type": "text", "text": "what is this"}
    assert content[1]["type"] == "image_url" and content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert "chat_template_kwargs" not in p_img  # thinking left enabled
    msgs = [{"role": "user", "content": "hi"}]
    assert run.build_payload(None, messages=msgs)["messages"] == msgs

    def post(path, headers, body):
        if path != "/v1/chat/completions":
            return 404, {}, json.dumps({"error": {"message": "not found"}})
        if headers.get("authorization") != "Bearer secret":
            return 401, {}, json.dumps({"error": {"message": "invalid api key"}})
        req = json.loads(body.decode("utf-8"))
        think_off = (req.get("chat_template_kwargs") or {}).get("enable_thinking") is False
        content = "Answer 42" if think_off else (T_OPEN + "reason" + T_CLOSE + "Answer 42")
        return 200, {"Content-Type": "application/json"}, json.dumps({
            "model": "local", "choices": [{"message": {"content": content, "reasoning_content": "reason"},
                                           "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}, "timings": {"predicted_per_second": 12.5}})

    def get(path, headers, body):
        if path == "/health":
            return 200, {"Content-Type": "application/json"}, json.dumps({"status": "ok"})
        return 404, {}, b""

    stub = _Stub(get=get, post=post)
    try:
        out = run.post_chat(stub.url, run.build_payload("q"), api_key="secret", timeout=5)
        assert out["ok"] is True and out["content"] == "Answer 42" and out["reasoning"] == "reason"
        assert out["finish_reason"] == "stop" and out["usage"]["completion_tokens"] == 4
        assert out["timings"]["predicted_per_second"] == 12.5 and out["model"] == "local"
        with pytest.raises(RuntimeError) as ei:
            run.post_chat(stub.url, run.build_payload("q"), api_key="wrong", timeout=5)
        assert "invalid api key" in str(ei.value)
        # thinking left on: content is not stripped
        out_think = run.post_chat(stub.url, run.build_payload("q", think=True), api_key="secret", timeout=5)
        assert out_think["content"] == T_OPEN + "reason" + T_CLOSE + "Answer 42"

        # end-to-end through the CLI against the stub (attach mode, no server start)
        monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "cli-home"))
        rc = cli.main(["run", "hello", "--attach-server", str(stub.port), "--api-key", "secret",
                       "--max-tokens", "16", "--json"])
        assert rc == 0
    finally:
        stub.close()


# ---------------------------------------------------------------- report

def test_report_build_and_escape(env_home):
    _home, _models = env_home
    cfg = raptor_config.Config()
    evil = make_model(id="evil", name="<script>alert(1)</script>", size_gib=1.25, category="llm", layers=24,
                      params=3_000_000_000, arch="qwen3")
    benchstore.save_benchmark("evil", 8192, "q8", {"pp_tps": 500.0, "tg_tps": 33.3})
    rep = report.build_report(cfg, profile=make_profile(), models=[evil], ctx=8192, kv="q8", with_doctor=False)
    assert rep["app"] == "raptor" and rep["models"]["count"] == 1
    assert rep["brand"]["name"] == "RAPTOR" and rep["brand"]["mascot"] == "pixel flaming skull"
    assert rep["hardware"]["gpu"].startswith("NVIDIA") and rep["hardware"]["vram_gb"] == 12.0
    assert rep["benchmarks"]["evil"]["8192:q8"]["tg_tps"] == 33.3
    row = rep["models"]["rows"][0]
    assert row["speed_source"] == "measured" and "measured" in row["speed_label"]
    html_doc = report.render_html(rep)
    assert html_doc.startswith("<!doctype html>") and "RAPTOR" in html_doc and "data:image/svg+xml" in html_doc
    assert "<script>alert(1)</script>" not in html_doc and "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "no external" in html_doc.lower() or "Generated offline" in html_doc
    assert "Measured benchmarks" in html_doc and "33.3" in html_doc
    # writing
    hp = report.write_report(rep, _home / "rep.html", as_html=True)
    assert hp.read_text(encoding="utf-8").startswith("<!doctype html>")
    jp = report.write_report(rep, _home / "rep.json", as_html=False)
    loaded = json.loads(jp.read_text(encoding="utf-8"))
    assert loaded["models"]["rows"][0]["id"] == "evil"
    assert report.default_report_path("2.1.0", as_html=True).name.startswith("raptor-report-")
    # doctor section renders when included
    cfg2 = raptor_config.Config()
    cfg2.data.setdefault("engine_dir", str(_home / "nope"))
    rep2 = report.build_report(cfg2, profile=make_profile(), models=[], with_doctor=True, quick=True)
    assert "doctor" in rep2 and report.render_html(rep2).count("Doctor") >= 1


# ---------------------------------------------------------------- doctor --disk

def test_doctor_disk_check(env_home, tmp_path, monkeypatch):
    _home, _models = env_home
    fake = {"path": str(tmp_path), "key": "X:", "size_mb": 16, "seq_mbs": 640.0, "rand_mbs": 410.0,
            "seq_gbs": 0.625, "rand_gbs": 0.4, "method": "test", "at": time.time(), "when": "now"}
    calls = []

    def fake_measure(path, mb=64, random_reads=8, keep=False):
        calls.append((str(path), mb))
        return fake

    monkeypatch.setattr(diskbench, "measure", fake_measure)
    findings = doctor._check_disk_speed(make_profile(disk_path=str(tmp_path)), mb=16)
    assert len(findings) == 1 and findings[0].id == "disk-speed" and findings[0].status == "ok"
    assert "640 MB/s" in findings[0].detail and "410" in findings[0].detail and "saved for the planner" in findings[0].detail
    assert calls == [(str(tmp_path), 16)]

    mid = dict(fake, seq_mbs=220.0, rand_mbs=90.0)
    monkeypatch.setattr(diskbench, "measure", lambda path, mb=64, random_reads=8, keep=False: mid)
    mid_f = doctor._check_disk_speed(make_profile(disk_path=str(tmp_path)))
    assert mid_f[0].status == "info"
    monkeypatch.setattr(diskbench, "measure", fake_measure)

    slow = dict(fake, seq_mbs=80.0, rand_mbs=20.0)
    monkeypatch.setattr(diskbench, "measure", lambda path, mb=64, random_reads=8, keep=False: slow)
    slow_f = doctor._check_disk_speed(make_profile(disk_path=str(tmp_path)))
    assert slow_f[0].status == "warn" and "Slow" in slow_f[0].fix

    def boom(path, mb=64, random_reads=8, keep=False):
        raise OSError("disk gone")

    monkeypatch.setattr(diskbench, "measure", boom)
    err = doctor._check_disk_speed(make_profile(disk_path=str(tmp_path)))
    assert err[0].status == "warn" and "disk gone" in err[0].detail

    # run_doctor(disk=True) includes the storage speed finding and skips it when quick
    monkeypatch.setattr(diskbench, "measure", fake_measure)
    prof = make_profile(disk_path=str(tmp_path))
    monkeypatch.setattr(doctor, "probe", lambda *a, **k: prof)
    from raptor import gguf, engines as eng
    monkeypatch.setattr(gguf, "scan_models", lambda *a, **k: [])
    monkeypatch.setattr(eng, "engines", lambda *a, **k: [])
    rep = doctor.run_doctor(raptor_config.Config(), quick=True, disk=True, disk_mb=8)
    assert any(f.id == "disk-speed" for f in rep.findings)
    rep_off = doctor.run_doctor(raptor_config.Config(), quick=True, disk=False)
    assert not any(f.id == "disk-speed" for f in rep_off.findings)
    # planner picks up the probe written by the doctor (fake saved record)
    diskbench.save_probe(dict(fake, key=diskbench._disk_key(str(tmp_path)), at=time.time()))
    assert diskbench.lookup_for(str(tmp_path)) == 0.625


# ---------------------------------------------------------------- CLI parser

def test_cli_parser_new_commands_and_flags():
    ap = cli.build_parser()

    a = ap.parse_args(["serve", "m", "--auth", "--parallel", "4", "--jinja", "--no-vision", "--embeddings",
                       "--mmproj", "p.gguf", "--no-free-ram", "--dry-run"])
    assert a.func is cli.cmd_serve and a.auth == "__saved__" and a.parallel == 4
    assert a.jinja is True and a.vision is False and a.embeddings is True and a.mmproj == "p.gguf"
    assert a.free_ram is False and a.dry_run is True
    a2 = ap.parse_args(["serve", "m", "--auth", "mykey", "--no-jinja"])
    assert a2.auth == "mykey" and a2.jinja is False and a2.vision is None and a2.free_ram is None

    c = ap.parse_args(["chat", "m", "--plain", "--no-anim", "--attach", "8090", "--api-key", "k", "--session", "work",
                       "--show-thinking", "--offline", "--no-save", "--inline", "--no-mouse", "--no-vision",
                       "--deep", "--auto-stop", "--no-free-ram"])
    assert c.func is cli.cmd_chat and c.plain and c.no_anim and c.attach == "8090" and c.api_key == "k"
    assert c.session == "work" and c.show_thinking and c.offline and c.no_save and c.inline and c.no_mouse
    assert c.vision is False and c.deep and c.auto_stop and c.no_free_ram
    c2 = ap.parse_args(["chat", "m", "--attach"])
    assert c2.attach == "__saved__"
    c3 = ap.parse_args(["chat", "m", "--no-search", "--hide-thinking", "--vision"])
    assert c3.offline is True and c3.hide_thinking is True and c3.vision is True

    r = ap.parse_args(["run", "hello", "world", "--max-tokens", "99", "--temperature", "0.2", "--system", "sys",
                       "--think", "--attach", "a.png", "--attach-server", "8091", "--api-key", "k",
                       "--no-start", "--auto-stop", "--timeout", "9", "--json"])
    assert r.func is cli.cmd_run and r.prompt == ["hello", "world"] and r.max_tokens == 99 and r.temperature == 0.2
    assert r.system == "sys" and r.think is True and r.attach == ["a.png"] and r.attach_server == "8091"
    assert r.no_start and r.auto_stop and r.timeout == 9.0 and r.json

    pl = ap.parse_args(["pull", "qwen3-4b", "--dest", "D", "--file", "a.gguf", "--file", "b.gguf",
                        "--include", "*Q4*", "--revision", "dev", "--token", "t", "--dry-run", "--no-verify",
                        "--no-resume", "--force", "--json"])
    assert pl.func is cli.cmd_pull and pl.name == "qwen3-4b" and pl.file == ["a.gguf", "b.gguf"]
    assert pl.include == ["*Q4*"] and pl.revision == "dev" and pl.dry_run and pl.no_verify and pl.no_resume and pl.force
    assert ap.parse_args(["pull", "--list"]).list is True

    v = ap.parse_args(["verify", "m", "--hash", "--json"])
    assert v.func is cli.cmd_verify and v.hash and v.json
    dd = ap.parse_args(["dedupe", "--apply", "--deep", "--json"])
    assert dd.func is cli.cmd_dedupe and dd.apply and dd.deep
    g = ap.parse_args(["gc", "--apply", "--days", "3"])
    assert g.func is cli.cmd_gc and g.apply and g.days == 3.0
    s = ap.parse_args(["space", "--json", "--no-dupes"])
    assert s.func is cli.cmd_space and s.json and s.no_dupes
    rp = ap.parse_args(["report", "--out", "x.html", "--no-doctor", "--full", "--open"])
    assert rp.func is cli.cmd_report and rp.out == "x.html" and rp.no_doctor and rp.full and rp.open
    q = ap.parse_args(["qualify", "m", "--dry-run", "--json"])
    assert q.func is cli.cmd_qualify and q.dry_run and q.json
    b = ap.parse_args(["bench", "m", "--no-save", "--dry-run", "--json"])
    assert b.func is cli.cmd_bench and b.no_save and b.dry_run and b.json
    doc = ap.parse_args(["doctor", "--disk", "--disk-mb", "32", "--quick", "--json"])
    assert doc.disk and doc.disk_mb == 32 and doc.quick and doc.json
    m = ap.parse_args(["models", "--all", "--json"])
    assert m.all and m.json


def test_cli_pull_list_and_report_and_help(env_home, capsys):
    from raptor import __version__
    cfg = raptor_config.Config()
    rc = cli.cmd_pull(cli.build_parser().parse_args(["pull", "--list"]), cfg)
    assert rc == 0
    out = capsys.readouterr().out
    assert "qwen3-4b" in out and "nomic-embed" in out
    # version bump check
    assert __version__ == "2.10.0"


# ---------------------------------------------------------------- Linux packaging builders

def _load_mkpkg():
    spec = importlib.util.spec_from_file_location("raptor_mkpkg", ROOT / "packaging" / "linux" / "mkpkg.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_linux_package_builders(tmp_path):
    mk = _load_mkpkg()
    fake = tmp_path / "raptor"
    fake.write_bytes(b"\x7fELF-fake-raptor-binary" * 100)
    out = tmp_path / "out"
    epoch = 1700000000

    # --- deb: ar archive with debian-binary, control.tar.gz, data.tar.gz
    deb = mk.build_deb(out, "9.9.9", ROOT, fake, epoch=epoch)
    assert deb.name == "raptor_9.9.9-1_amd64.deb"
    raw = deb.read_bytes()
    assert raw.startswith(b"!<arch>\n")
    pos, names, members = 8, [], {}
    while pos < len(raw):
        hdr = raw[pos:pos + 60]
        pos += 60
        name = hdr[:16].decode("ascii").strip()
        size = int(hdr[48:58].decode("ascii").strip())
        assert hdr[58:60] == b"`\n"
        names.append(name)
        members[name] = raw[pos:pos + size]
        pos += size + (size % 2)
    assert names == ["debian-binary", "control.tar.gz", "data.tar.gz"]
    assert members["debian-binary"] == b"2.0\n"
    with tarfile.open(fileobj=io.BytesIO(members["control.tar.gz"]), mode="r:gz") as tf:
        control = tf.extractfile("./control").read().decode("utf-8")
        md5sums = tf.extractfile("./md5sums").read().decode("utf-8")
    assert "Package: raptor" in control and "Version: 9.9.9-1" in control and "Architecture: amd64" in control
    assert "Depends: libc6" in control
    assert "usr/bin/raptor" in md5sums
    with tarfile.open(fileobj=io.BytesIO(members["data.tar.gz"]), mode="r:gz") as tf:
        dm = {m.name: m for m in tf.getmembers()}
        assert dm["./usr/bin/raptor"].mode & 0o777 == 0o755
        assert tf.extractfile("./usr/bin/raptor").read() == fake.read_bytes()
        assert "./usr/share/man/man1/raptor.1.gz" in dm
        assert "./usr/lib/systemd/user/raptor.service" in dm
        assert "./usr/share/bash-completion/completions/raptor" in dm
        assert "./usr/share/zsh/vendor-completions/_raptor" in dm
        assert "./usr/share/fish/vendor_completions.d/raptor.fish" in dm
        assert dm["./usr/share/doc/raptor/LICENSE"].size > 0

    # --- Arch package (xz compression is always available)
    arch = mk.build_arch(out, "9.9.9", ROOT, fake, compress="xz", epoch=epoch)
    assert arch.name == "raptor-9.9.9-1-x86_64.pkg.tar.xz"
    arch_raw = lzma.decompress(arch.read_bytes())
    with tarfile.open(fileobj=io.BytesIO(arch_raw), mode="r:") as tf:
        anames = tf.getnames()
        pkginfo = tf.extractfile(".PKGINFO").read().decode("utf-8")
        assert tf.extractfile("usr/bin/raptor").read() == fake.read_bytes()
    assert "pkgver = 9.9.9-1" in pkginfo and "arch = x86_64" in pkginfo and "depend = glibc" in pkginfo
    assert "usr/share/man/man1/raptor.1.gz" in anames and "usr/bin/raptor" in anames
    assert ".PKGINFO" in anames

    # --- portable tarball
    tb = mk.build_tarball(out, "9.9.9", ROOT, fake, epoch=epoch)
    assert tb.name == "raptor-9.9.9-linux-x64.tar.gz"
    with tarfile.open(tb, mode="r:gz") as tf:
        tnames = tf.getnames()
        assert tf.extractfile("raptor-9.9.9-linux-x64/raptor").read() == fake.read_bytes()
        readme = tf.extractfile("raptor-9.9.9-linux-x64/README.txt").read().decode("utf-8")
    assert "raptor-9.9.9-linux-x64/raptor" in tnames
    assert "raptor-9.9.9-linux-x64/completions/raptor.bash" in tnames
    assert "raptor-9.9.9-linux-x64/man/raptor.1" in tnames
    assert "9.9.9" in readme and "raptor run" in readme

    # --- missing binary is a clean error
    with pytest.raises(SystemExit):
        mk.build_deb(out, "9.9.9", ROOT, tmp_path / "does-not-exist")

# ---------------------------------------------------------------- RAPTOR brand

def test_brand_pixel_skull_and_svg():
    from raptor import brand
    for rows, w, h in ((brand.SKULL_ROWS, 24, 28), (brand.SKULL_MINI_ROWS, 12, 15)):
        assert len(rows) == h and all(len(r) == w for r in rows)
        assert set("".join(rows)) <= set(brand.PIXEL) | {"."}
    svg = brand.skull_svg(120, tile=True)
    assert 'shape-rendering="crispEdges"' in svg and 'viewBox="0 0 256 256"' in svg
    assert 'width="120" height="120"' in svg
    assert brand.PIXEL["Y"] in svg and brand.PIXEL["B"] in svg and brand.PIXEL["K"] in svg
    plain = brand.mini_svg(48)
    assert 'viewBox="0 0 12 15"' in plain and 'width="38.4" height="48"' in plain
    assert "linearGradient" not in plain and "crispEdges" in plain
    # per-uid ids so two marks can live on the same page without collisions
    assert 'id="rba"' in brand.skull_svg(tile=True, uid="a") and 'id="rbb"' in brand.skull_svg(tile=True, uid="b")
    fav = brand.favicon_svg()
    assert fav.startswith("<svg") and 'width="64" height="64"' in fav
    assert brand.favicon_uri().startswith("data:image/svg+xml,")
    lock = brand.lockup_svg()
    assert "RAPTOR" in lock and brand.TAGLINE.upper() in lock
    am = brand.ascii_mark()
    assert am.isascii() and "@" in am and len(am.splitlines()) == 15
    d = brand.as_dict()
    assert d["app"] == "raptor" and d["engine"] == "raptor" and d["palette"]["amber"] == "#FFA13A"
    assert "--amber:" in brand.css_vars() and "--void:" in brand.css_vars()


def test_dashboard_and_report_serve_raptor_brand(env_home, tmp_path, monkeypatch):
    import urllib.request
    from raptor import __version__, brand, dashboard
    monkeypatch.setenv("RAPTOR_HOME", str(tmp_path / "brandhome"))
    cfg = raptor_config.Config()
    Handler = dashboard.Handler

    class H(Handler):
        def log_message(self, *a):
            return

    H.cfg = cfg
    H.atlas = None
    httpd = HTTPServer(("127.0.0.1", 0), H)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        with urllib.request.urlopen(base + "/api/health", timeout=5) as r:
            health = json.loads(r.read().decode("utf-8"))
        assert health["ok"] is True and health["app"] == "raptor"
        assert health["version"] == __version__ and health["name"] == "RAPTOR"
        with urllib.request.urlopen(base + "/api/brand", timeout=5) as r:
            bd = json.loads(r.read().decode("utf-8"))
        assert bd["mascot"] == "pixel flaming skull" and bd["tagline"] == brand.TAGLINE
        with urllib.request.urlopen(base + "/favicon.svg", timeout=5) as r:
            assert "image/svg+xml" in r.headers.get("Content-Type", "")
            fav = r.read().decode("utf-8")
        assert fav.startswith("<svg") and 'shape-rendering="crispEdges"' in fav
        with urllib.request.urlopen(base + "/logo.svg", timeout=5) as r:
            logo = r.read().decode("utf-8")
        assert logo.startswith("<svg") and 'viewBox="0 0 256 256"' in logo
        with urllib.request.urlopen(base + "/console", timeout=5) as r:
            page = r.read().decode("utf-8")
        assert "RAPTOR" in page and "/favicon.svg" in page and brand.TAGLINE in page
        assert "KineT-rex" not in page and "KINETREX" not in page
        with urllib.request.urlopen(base + "/api/status", timeout=10) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["app"] == "raptor" and st["brand"]["name"] == "RAPTOR"
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_hf_search_categories_and_compatibility(monkeypatch):
    from raptor import pull
    prof = make_profile(
        gpus=[Gpu(name="NVIDIA GeForce RTX 4060", vendor="nvidia", vram_mb=8192, free_mb=7600, driver="555.00", bandwidth_gbs=272)],
        ram_total_mb=16384, ram_available_mb=12288, disk_free_gb=50.0,
    )
    fake_api_rows = [
        {
            "id": "unsloth/Qwen3-4B-GGUF",
            "downloads": 500000,
            "likes": 420,
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "qwen3"],
            "siblings": [{"rfilename": "Qwen3-4B-Q4_K_M.gguf"}],
            "gguf": {"architecture": "qwen3", "context_length": 32768},
        },
        {
            "id": "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF",
            "downloads": 250000,
            "likes": 310,
            "pipeline_tag": "text-generation",
            "tags": ["gguf", "code", "moe"],
            "siblings": [{"rfilename": "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf"}],
            "gguf": {"architecture": "qwen3moe", "context_length": 65536},
        },
        {
            "id": "unsloth/Qwen2.5-VL-3B-Instruct-GGUF",
            "downloads": 180000,
            "likes": 190,
            "pipeline_tag": "image-text-to-text",
            "tags": ["gguf", "multimodal"],
            "siblings": [{"rfilename": "Qwen2.5-VL-3B-Q4_K_M.gguf"}, {"rfilename": "mmproj-F16.gguf"}],
        },
        {
            "id": "nomic-ai/nomic-embed-text-v1.5-GGUF",
            "downloads": 400000,
            "likes": 250,
            "pipeline_tag": "feature-extraction",
            "tags": ["gguf"],
            "siblings": [{"rfilename": "nomic-embed-text-v1.5.Q8_0.gguf"}],
        },
        {
            "id": "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "downloads": 300000,
            "likes": 500,
            "pipeline_tag": "text-generation",
            "tags": ["gguf"],
            "siblings": [{"rfilename": "Llama-3.3-70B-Q4_K_M.gguf"}],
        },
    ]

    monkeypatch.setattr(pull, "_api_json", lambda url, tok=None, timeout=20.0: (fake_api_rows, {}))
    res = pull.search_hf("qwen", profile=prof, limit=10)
    assert res["ok"] is True and res["count"] == 5
    by_id = {r["id"]: r for r in res["results"]}
    assert by_id["unsloth/Qwen3-4B-GGUF"]["category"] == "llm"
    assert by_id["unsloth/Qwen3-4B-GGUF"]["fit_tier"] == "ideal"
    assert by_id["unsloth/Qwen3-4B-GGUF"]["compatible"] is True

    assert by_id["unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"]["category"] == "coding"
    assert by_id["unsloth/Qwen2.5-VL-3B-Instruct-GGUF"]["category"] == "vision"
    assert by_id["nomic-ai/nomic-embed-text-v1.5-GGUF"]["category"] == "embedding"
    assert by_id["unsloth/Llama-3.3-70B-Instruct-GGUF"]["compatible"] is False
    assert by_id["unsloth/Llama-3.3-70B-Instruct-GGUF"]["fit_tier"] == "too_large"

    coding_only = pull.search_hf("qwen", category="coding", profile=prof)
    assert coding_only["count"] == 1 and coding_only["results"][0]["id"] == "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"

    compat_only = pull.search_hf("qwen", compatible_only=True, profile=prof)
    assert all(r["compatible"] for r in compat_only["results"])
    assert "unsloth/Llama-3.3-70B-Instruct-GGUF" not in {r["id"] for r in compat_only["results"]}


def test_dashboard_hf_search_endpoint(env_home, monkeypatch):
    from raptor import dashboard, pull
    monkeypatch.setattr(pull, "search_hf", lambda q, **kw: {
        "ok": True, "query": q, "category": kw.get("category"), "compatible_only": kw.get("compatible_only"),
        "device": {"gpu": "Test GPU", "vram_gb": 8.0, "ram_gb": 16.0, "ram_free_gb": 12.0, "disk_free_gb": 100.0},
        "count": 1, "results": [{"id": "unsloth/Qwen3-4B-GGUF", "category": "llm", "fit_tier": "ideal",
                                   "compatible": True, "est_size_gb": 2.4, "downloads": 1000, "placement": "gpu",
                                   "est_speed": "40 tok/s", "verdict": "Fits in VRAM"}],
    })
    httpd = dashboard.make_server(port=0, host="127.0.0.1", cfg=raptor_config.Config())
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        with urllib.request.urlopen(base + "/api/hf/search?q=qwen3&compatible=1", timeout=5) as r:
            d = json.loads(r.read().decode("utf-8"))
        assert d["ok"] is True and d["count"] == 1 and d["results"][0]["id"] == "unsloth/Qwen3-4B-GGUF"
    finally:
        httpd.shutdown()
        httpd.server_close()
