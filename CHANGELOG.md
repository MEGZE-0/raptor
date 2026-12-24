# Changelog

All notable changes to the KineT-rex Super (`ktx`) layer are listed here. Upstream KineT-rex changes come from [Blaze-Workshop/KineT-rex](https://github.com/Blaze-Workshop/KineT-rex).

## 2.0.0 — 2026-12-25

First release of the `ktx` layer on top of the upstream open-core repository (upstream HEAD `c57ada1`, KineT-rex v1.0.2 public layer). Upstream `tools/kinetrex/` is unmodified.

### Added

- **Model scanner and classifier** (`ktx/gguf.py`): reads GGUF metadata headers directly, groups multi-shard files, summarises safetensors model folders, ignores zero-byte files and `blobs`/`refs` cache trees, classifies LLMs, MoE models, vision models, security/research models, speech, image and video runners, embeddings, companions (mmproj/VAE/text encoders), drafters, LoRAs, adapters and duplicates. Cached results under the ktx home; honours `model_roots` from config plus env/workspace discovery. On the reference machine it finds 43 models totalling 219.8 GB.
- **Fit planner** (`ktx/planner.py`): per-model placement (`gpu`, `hybrid`, `mmap`, `cpu`, `runner`, `companion`, `unsupported`), VRAM/RAM/disk split, context grid that fits in VRAM, KV-cache sizing, GPU layer count, MoE `--n-cpu-moe`, `--load-mode mmap`, and transparent speed ranges that account for disk tier (NVMe / SATA SSD / USB-SSD / HDD), dense spills and MoE active-expert fractions. Correctly rejects NVFP4 on non-Blackwell GPUs.
- **Cross-platform RAM tooling** (`ktx/ramtool.py`, `ktx ram ...`): `status`, `top`, `plan`, `clean` (`--safe`, `--full`, `--deep`, `--dry-run`), `log`; JSON output; JSONL history. Windows wraps the upstream `kt_ram` cleaner; Linux reads `/proc/meminfo`, flushes dirty pages with `sync`, and supports root `drop_caches` in `--deep`; macOS is advisory.
- **Doctor** (`ktx/doctor.py`, `ktx doctor`): ~20 grouped checks covering runtime/packages, privileges, config, CPU/AVX2, RAM thresholds and reserve, page file/swap, GPU and driver, VRAM/RAM balance, disk kind/free space, engine discovery and device listing, model counts and corrupt/zero files, orphan projectors, ports (aware of the running dashboard and managed server), power plan/battery, environment and model recommendations. `--quick`, `--json`, `--strict`, `--verbose`; exit codes 0 (clean), 1 (failures), 2 (warnings under `--strict`).
- **Engine discovery** (`ktx/engines.py`): finds `llama-server` in an explicit dir, the nearest `engines/` folder (walking up from cwd, repo and models folder, so it works from the frozen exe), repo `engines`/`bin`, `PATH`, and installed KineT-rex as a last resort; reports version, binaries and `--list-devices`.
- **Server lifecycle** (`ktx/server.py`, `ktx serve|stop|ps`): builds the launch command from the planner, starts `llama-server` in the background, waits for `/health`, tracks PID/state in `~/.kinetrex-super/server.json`, writes logs to `~/.kinetrex-super/logs/`, refuses `unsupported` plans unless `--force`, and stops the whole process tree gracefully.
- **Terminal chat** (`ktx chat`): reuses the upstream KineT-rex TUI modules against the managed server, starting it on demand; `--auto-stop` stops it on exit; a bare `ktx <model>` is shorthand for chat.
- **Web dashboard and local API** (`ktx/dashboard.py`, `ktx dashboard`): stdlib HTTP server on `127.0.0.1:8095` serving `MODEL-ATLAS.html` at `/`, a built-in `/console` control panel, and JSON endpoints `/api/health`, `/api/status`, `/api/models`, `/api/doctor`, `/api/ram`, `/api/server`, plus POST `/api/ram/clean` (safe mode only), `/api/server/start`, `/api/server/stop`, `/api/chat`. Cross-origin POSTs are rejected; GET carries CORS headers for the atlas.
- **Live model atlas bridge**: `MODEL-ATLAS.html` now has an optional "KTX live" pill/panel (GPU, RAM bar, server state, RAM preview/clean, doctor, console link) that appears only when the dashboard is reachable. It stays dormant offline, backs off on CSP-blocked previews, and can be pointed elsewhere with `?api=` or `window.KTX_API`.
- **Benchmarking** (`ktx bench`): runs `llama-bench` from the discovered engine with the planned layer offload to replace estimates with measured numbers.
- **Config and CLI** (`ktx/config.py`, `ktx/cli.py`): `~/.kinetrex-super/config.json` with validation and dot-notation editing, environment overrides, coloured tables/bars, JSON output on listing commands, `--version`.
- **Packaging**: `pyproject.toml` (wheel includes upstream `tools/kinetrex` modules), PyInstaller spec producing a single-file `ktx.exe` (~14 MB) or `ktx` binary, `build.ps1`, `build.sh`, `install.ps1`, `install.sh`, GitHub Actions workflow with Windows + Linux test/build jobs and tag-driven release assets.
- **Tests**: `ktx/tests/test_ktx.py` (25 tests) covering synthetic GGUF parsing and shard grouping, classification, planner placements (GPU, dense hybrid, MoE mmap with disk tiers, NVFP4, companions, speech/image, CPU-only, context grid), doctor behaviours (failure paths, RAM thresholds, USB-disk warning, own-port and running-dashboard detection), RAM tool summarisation and dry-run, config validation/env overrides, server command building and health probing, engine discovery from the workspace, config `model_roots`, dashboard model API shape, and CLI parsing.
- **Docs**: `KTX_README.md` (features, commands, planner method, RAM modes, doctor, API, atlas bridge, config/env, engine discovery, limitations) and `docs/BUILD.md`.

### Changed from upstream (in this fork)

- New package `ktx/` (version 2.0.0, `APP_NAME = "kinetrex-super"`); **no upstream files in `tools/kinetrex/` were modified**.
- Windows RAM cleaning now delegates to the upstream `kt_ram` implementation instead of duplicating it; a summary bug where upstream reports without an `ok` key were treated as failures was fixed in the wrapper.
- Windows disk-kind probing understands USB bridges (`USB-SSD` / `USB-NVMe` / `USB-HDD`) and `Get-PhysicalDisk` media types, so external SSDs no longer look like HDDs or unknown disks; the planner and doctor use the refined kinds.
- Engine discovery from a frozen executable now walks up from the current directory and the models folder to find a sibling `engines/` tree.
- `model_roots` in config is honoured by model scanning.

### Verification notes

- 25/25 unit tests pass on Windows with Python 3.11.0.
- `doctor` (full) reports 0 failed; the only warnings on the reference machine are expected, action-oriented ones: the model disk is a USB-attached SSD used for a model larger than VRAM+RAM, and the dashboard port is busy while `ktx dashboard` is running. When doctor runs inside the dashboard (or when the dashboard answers `/api/health`) its own port is reported as OK.
- Dashboard smoke-tested end to end: atlas served with live bridge, status/models/ram/doctor endpoints, safe RAM clean dry-run, CORS guard, start server via API, chat completion (measured ~39 tok/s on the 0.5B test model), stop.
- Live atlas bridge verified in a browser: pill shows RAM/server state, preview RAM clean and quick doctor run from the panel, no console errors on the HTTP page; opened from a sandboxed `file://` preview without network it shows the original atlas with no retry spam.
- Frozen `dist\ktx.exe` (13.9 MB) smoke-tested: `version`, `home`, `models --json`, `ram status`, `engines`, `serve --dry-run`, `doctor --quick --json` (exit 0).
- `ktx chat` verified in plain mode against the managed server (`/exit`, `--auto-stop`).
- Wheel build verified to contain `ktx/` and the upstream `tools/kinetrex/` modules.
