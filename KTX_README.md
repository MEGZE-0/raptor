# KineT-rex Super (`ktx`) 2.0.0

A cross-platform (Windows + Linux) launcher, fit planner, RAM toolkit, doctor, model server manager and local web dashboard for llama.cpp models — built as a fork of the open layer of [KineT-rex](https://github.com/Blaze-Workshop/KineT-rex).

The upstream Apache-2.0 terminal modules (`tools/kinetrex/kt_*.py`: chat TUI, markdown/code renderer, RAM cleaner, search, console input) are kept intact and reused. Everything new lives in the `ktx/` package, which is pure Python (standard library only at runtime; `psutil` and `pillow` are optional extras and are bundled in the single-file builds).

> **What this is — and is not.** KineT-rex Super does not ship an inference engine. It discovers and drives `llama-server` / `llama.cpp` binaries you already have (CUDA, Vulkan, Metal, HIP, SYCL or CPU) and gives them a better cockpit: model scanning, VRAM/RAM placement planning, real measured benchmarking, lifecycle management, diagnostics, memory tools and a dashboard. Upstream KineT-rex's proprietary native runtime is closed-source and is not part of this repository; if it is the only engine installed it is used as a last-resort fallback.

## Why switch from KineT-rex to KineT-rex Super

| | KineT-rex (upstream open layer) | KineT-rex Super (`ktx`) |
|---|---|---|
| Platforms | Windows-focused (native runtime Windows-only) | Windows + Linux (+ macOS best-effort); builds for both in CI |
| Engine management | bundled/closed runtime | discovers `KTX_ENGINE_DIR`, `<workspace>/engines/*`, `<repo>/engines`, `PATH`, then installs; reports versions and devices |
| Model view | local app catalog | scans GGUF/safetensors on disk (43 models here), groups shards, classifies LLM / vision / MoE / speech / image / video / embedding / companions / drafters / LoRA / duplicates |
| Fit planning | `fit` for the selected model | `ktx fit [model]` for one or all, with VRAM/RAM/disk split, context grid (`ctx_gpu_fits`), KV-cache size, GPU layer count, MoE `--n-cpu-moe`, `--load-mode mmap`, context auto-reduction |
| Speed estimates | proprietary planner | transparent analytical model: bandwidth × efficiency, active-expert discount for MoE, dense spill penalty, SSD/NVMe/USB/HDD tiers + `ktx bench` for measured numbers |
| RAM tools | `kt_ram` (Windows only) | `ktx ram status|top|plan|clean|log` — Windows wraps upstream `kt_ram`; Linux uses `/proc/meminfo` + `sync` + `/proc/sys/vm/drop_caches`; safe / full / deep modes, `--dry-run`, JSON, JSONL log |
| Doctor | `doctor [--disk] [-v]` | `ktx doctor` — ~20 checks (Python/deps, admin, config, RAM + reserve, page file/swap, GPU + driver, VRAM/RAM balance, disk, engines, models, corrupt/zero files, orphan projectors, ports, power plan, env, model recommendations) with `--json`, `--quick`, `--strict` |
| Server lifecycle | `kinetrex serve` | `ktx serve / stop / ps` built from the plan, waits for `/health`, PID/state tracking, log capture, `--dry-run`, `--print-only` |
| Chat | full TUI | `ktx chat` reuses the upstream TUI against the managed server (plus `/exit`, `/help`, …); bare `ktx <model>` is shorthand |
| Web UI | none in the open layer | `ktx dashboard`: local JSON API + `/console` control panel; serves `MODEL-ATLAS.html` at `/` |
| Model atlas | static HTML | `MODEL-ATLAS.html` gains an optional "KTX live" pill showing RAM/GPU/server and one-click RAM preview/clean + doctor, only when the dashboard answers; stays fully offline otherwise |
| Footprint | compiled binaries | `ktx/` is ~180 KB of Python, zero required third-party packages, single-file exe ≈ 14 MB (includes upstream TUI + psutil + pillow) |

## Install

### From source (any OS)

```bash
git clone <your fork> kinetrex-super
cd kinetrex-super
python -m pip install -e .          # provides the `ktx` command (Python 3.10+)
# optional extras:
python -m pip install -e ".[full]"  # psutil + pillow (better probes, upstream TUI features)
```

Run without installing: `python -m ktx ...`.

### Single-file build

```powershell
# Windows (PowerShell 5.1+)
.\build.ps1
.\dist\ktx.exe version
```

```bash
# Linux / macOS
chmod +x build.sh && ./build.sh
./dist/ktx version
```

See [docs/BUILD.md](docs/BUILD.md) for details and the CI workflow (`.github/workflows/build.yml`).

Convenience installers that copy the built binary into your user profile:

```powershell
.\install.ps1                 # builds if dist\ktx.exe is missing, installs to %LOCALAPPDATA%\Programs\ktx
.\install.ps1 -AddToPath      # also adds it to your user PATH
```

```bash
./install.sh                  # builds if dist/ktx is missing, installs to ~/.local/bin/ktx
```

## Quick start

```text
$ ktx home
  KINET-REX · SUPER  v2.0.0
  Machine Windows 10 · AMD Ryzen 5 5600X 6-Core Processor (12 threads) · 15.9 GB RAM (7.2 GB free)
  GPU     NVIDIA GeForce RTX 3060 · 12.0 GB VRAM (10.8 GB free)
  Disk    USB-SSD · 51.2 GB free · J:\ai model from windwos\local-models
  Models  43 found · 219.8 GB
  Server  stopped

  Recommended for your machine
    Devstral Small 2507  9.69 GB   gpu   ~20–34 tok/s
```

Typical flow:

```bash
ktx models                               # 43 models with placement + estimated speed
ktx fit "Devstral Small 2507"            # full breakdown for one model
ktx fit "Qwen4 35B A3B"                  # larger-than-VRAM MoE: mmap plan, --n-cpu-moe, disk tier
ktx doctor                               # health check (exit 1 on failures, 2 on warnings with --strict)
ktx ram status                           # RAM breakdown + pool budget
ktx ram plan                             # what a safe clean would trim
ktx ram clean --dry-run                  # preview, changes nothing
ktx ram clean                            # safe trim of your own background apps
ktx serve "Devstral Small 2507"          # launch llama-server from the plan, wait for /health
ktx ps                                   # state, URL, uptime, log path
ktx chat                                 # terminal TUI against the managed server
ktx dashboard                            # http://127.0.0.1:8095/  (atlas + /console + API)
ktx stop
```

> Estimates are analytical, not benchmarks. Use `ktx bench <model>` for measured prompt/generation speed with `llama-bench` from the same engine folder.

## Command reference

| Command | What it does |
|---|---|
| `ktx` / `ktx home` | Machine summary, recommended model with plan, quick commands |
| `ktx models [filter] [--json] [--refresh] [--ctx N] [--kv f16\|q8\|lowloss\|q4]` | Scan and classify local models; show placement, GPU layers and estimated speed |
| `ktx fit [model] [--ctx N] [--kv ...] [--json]` | Plan one model (by id, name substring, path, or folder) or every model; alias for a detailed breakdown |
| `ktx doctor [--json] [--quick] [--strict] [-v/--verbose]` | Diagnostics with grouped findings and suggested fixes |
| `ktx ram status\|top\|plan\|clean\|log [--json]` | Memory status, top processes by working set, safe-clean plan, clean, JSONL history |
| `ktx ram clean [--dry-run] [--safe\|--full\|--deep] [--mode safe\|full\|deep] [--min-mib N]` | Trim working sets. Default/`--safe`: only your own user-mode apps, no elevation. `--full`: elevated full clean on Windows (~RAMMap Empty menu); on Linux only `sync` unless combined with `--deep` as root. `--deep`: full plus standby/page-cache purge (Linux: writes `3` to `/proc/sys/vm/drop_caches` when root; without root it reports that root is needed) |
| `ktx serve [model] [--ctx N] [--kv ...] [--port P] [--host H] [--api-key K] [--dry-run] [--print-only] [--wait] [--timeout S] [--force] [-- extra llama-server flags]` | Start `llama-server` in the background using the planner's flags; refuses unsupported placements unless `--force` |
| `ktx stop` | Stop the managed server (graceful, then kill process tree) |
| `ktx ps [--json]` | Managed server state and health |
| `ktx chat [model] [--ctx N] [--kv ...] [--auto-stop]` (alias `ktx c`) | Start the server if needed, then open the upstream KineT-rex chat TUI. `ktx <model>` is shorthand for `ktx chat <model>` |
| `ktx dashboard [--port P] [--host H]` (aliases `web`, `dash`) | Local web console + JSON API, serving `MODEL-ATLAS.html` at `/` |
| `ktx engines [--json]` | List discovered llama.cpp engine folders, version, binaries |
| `ktx bench [model] [--ctx N] [--kv ...] [--prompt-tokens N] [--gen-tokens N] [--repeat N] [-- extra flags]` | Run `llama-bench` for measured numbers |
| `ktx config [--json] [--init] [--set key.path=value ...]` | Show/edit `~/.kinetrex-super/config.json` (dot notation, e.g. `--set ram.reserve_mib=2048`) |
| `ktx atlas` | Print the resolved `MODEL-ATLAS.html` path |
| `ktx version` / `--version` | Version string |

Model lookup accepts an exact id, a path, a folder name, or a case-insensitive substring of the name/path/folder. Ambiguous matches prefer chat models, then smaller files.

## How the planner decides

For each chat model at the requested context:

1. **VRAM budget** — GPU VRAM × 0.93, minus a fixed driver/desktop reserve, minus KV cache (layers × KV heads × (head dims) × ctx × bytes/element × 2) and a small activation buffer.
2. **Weights placement**
   - `gpu` — weights + KV fit in VRAM.
   - `hybrid` — weights split between VRAM and system RAM budget.
   - `mmap` — weights exceed VRAM + RAM budget; remainder is streamed from disk with mmap.
   - `cpu` — no usable GPU, model fits in RAM.
   - `runner` — non-LLM generators (image/video) that need their own runtime.
   - `companion` — helper files (mmproj projectors, VAE, text encoders, LoRAs, drafters, duplicates) that are not standalone chat models.
   - `unsupported` — e.g. NVFP4 weights on non-Blackwell GPUs, or a modality this tool cannot launch.
3. **RAM budget** — `min(available RAM, total RAM × 0.6)` minus a reserve (default 2560 MiB, configurable `ram.reserve_mib`), minus the resident GPU-working-set estimate.
4. **Context** — requested `ctx` is reduced to fit if necessary; `ctx_gpu_fits` lists the tested contexts that fit entirely in VRAM.
5. **Flags** — emits `-ngl`, `-c`, `-fa on`, `-ctk/-ctv`, `--n-cpu-moe N` for MoE hybrid/mmap, `--load-mode mmap` for mmap.
6. **Speed estimate** — memory-bandwidth bound: `min(weights bytes actually touched per token / effective bandwidth)` across GPU/RAM/disk tiers, plus token overhead, with dense spills penalised harder than MoE active-expert spills. Reported as a low–high range.

Disk tier comes from the probe: `NVMe` 2.6 GB/s, `USB-NVMe` 0.4, `SSD` 0.9, `USB-SSD` 0.4, `HDD`/`USB-HDD` 0.12, unknown 1.0 GB/s (sequential reference numbers; the estimator applies its own efficiency factor).

These are planning aids. Real throughput depends on engine build, drivers, quant kernels and the prompt.

## RAM tooling

| Mode | Windows | Linux | macOS |
|---|---|---|---|
| `status`, `top`, `plan`, `log` | psutil + upstream `kt_ram` planning | `/proc/meminfo` + `/proc/<pid>/status` | `vm_stat` + `top`/`ps` |
| `clean` (safe) | upstream `kt_ram.safe_clean` via `EmptyWorkingSet` on your own apps | flushes dirty pages with `sync` and lists candidates; the kernel already reclaims file-backed pages itself | `sync` + advisory; no privileged purge |
| `clean --full` / `--deep` | runs upstream `kt_ram.smart_clean` / `full_clean` (UAC elevation when needed; Empty Standby List / page-cache purge as available) | still only `sync` unless `--deep` is run as root, where `--deep` writes `3` to `/proc/sys/vm/drop_caches` (page cache + reclaimable slab); run `sudo ktx ram clean --deep` | not supported (reports only) |

Safety rules (safe mode): the current process and its ancestors (shell/terminal), any running `llama-*` model server and its children, the foreground app, system processes (the upstream `NEVER` list), processes owned by another user, and names listed in `ram.allow` (config) are never touched; processes with a working set below `--min-mib` (default 16 MiB) are skipped. Windows uses `EmptyWorkingSet`, so pages move to standby and return on demand — nothing is killed. Every clean appends a JSONL record to `~/.kinetrex-super/results/ram-clean.jsonl` (or `results_dir`). On Windows and Linux the kernel reclaims standby/page cache on demand, so a "small gain" note is normal.

## Doctor

`ktx doctor` runs ~20 checks grouped as Runtime, Hardware, Memory, GPU, Storage, Engine, Models, Network, Power, Configuration and Recommendation. Every finding has a severity (`ok`, `info`, `warn`, `fail`), a detail line and a suggested fix. Exit codes: `0` all good, `1` at least one failure, `2` warnings when `--strict` is given (failures still return `1`).

Checks include: Python version and optional packages, administrator/root status, config validity, CPU (threads, AVX2), RAM thresholds (under 7.5 GB fail, under 15 GB warn; free RAM vs reserve), page file/swap, GPU presence and NVIDIA driver age, VRAM vs RAM balance, model-disk kind and free space (USB or HDD with oversized models adds a warning), engine discovery and a `--list-devices` run, model counts / zero-byte / corrupt GGUF / orphan projectors, `port` and `dashboard_port` (a port used by this dashboard or the managed server counts as OK), Windows power plan / laptop battery, and which models are likely to thrash VRAM+RAM.

## Dashboard and API (`ktx dashboard`)

Binds to `127.0.0.1:8095` by default (`dashboard_port`). No third-party dependencies.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | `MODEL-ATLAS.html` when found, otherwise the built-in console |
| `/atlas` | GET | `MODEL-ATLAS.html` (404 with a hint if missing) |
| `/console` | GET | Built-in live control panel (hardware, RAM, models table, doctor, server) |
| `/api/health` | GET | `{ok, app, version}` |
| `/api/status` | GET | Hardware, RAM breakdown, pool budget, top processes, server status, model count |
| `/api/models?ctx=8192&kv=q8` | GET | Scanned models with planner fields |
| `/api/doctor?quick=1` | GET | Doctor report (`quick` skips recommendations) |
| `/api/ram` | GET | RAM status, safe-clean plan, top processes, last clean log |
| `/api/ram/clean` | POST | `{dry_run: true}` preview; `{dry_run: false}` safe clean. Never elevates |
| `/api/server` | GET | Managed server status |
| `/api/server/start` | POST | `{model, ctx, kv, port?}` — resolves the model, starts `llama-server` in the background |
| `/api/server/stop` | POST | Stops the managed server |
| `/api/chat` | POST | Proxies `messages` (and optional `max_tokens`, `temperature`, …) to the running server's `/v1/chat/completions` |

CORS is permissive for GET (so `MODEL-ATLAS.html` opened from `file://` can read status). POST requests from non-local `Origin` headers are rejected with 403. The API never self-elevates. State files: `~/.kinetrex-super/server.json`; logs: `~/.kinetrex-super/logs/server-<port>.log`.

### Live model atlas

`MODEL-ATLAS.html` includes a self-contained "KTX live" bridge at the end of the file. It tries `GET http://127.0.0.1:8095/api/health` with a short timeout:

- If the dashboard is running, a small pill appears bottom-right. Expanding it shows GPU, RAM bar, pool budget, server state, and buttons for **Preview RAM clean**, **Clean RAM (safe)**, **Doctor**, plus a link to `/console`.
- If the dashboard is not running, the fetch is retried quietly every 30 s and the atlas behaves exactly as before, fully offline.
- Inside sandboxed previews whose Content Security Policy blocks `connect-src`, the bridge detects `securitypolicyviolation` and stops trying, leaving the page untouched.
- Override the API location with `?api=http://host:port` or `window.KTX_API`.

## Configuration and environment

Config file: `~/.kinetrex-super/config.json` (override the folder with `KTX_HOME`). Manage with `ktx config --set key=value ...`; unknown keys are preserved and invalid values fall back to defaults with a warning.

| Key | Default | Notes |
|---|---|---|
| `model` | `""` | Preferred default model (substring/id/path); empty = auto pick |
| `kv` | `q8` | `f16`, `q8`, `lowloss` (maps to q8_0), `q4` |
| `ctx` | `8192` | Requested context (>= 512) |
| `host` / `port` | `127.0.0.1` / `8080` | `llama-server` bind address |
| `dashboard_port` | `8095` | Web console / API port |
| `engine_dir` | `""` | Force an engine folder |
| `model_roots` | `[]` | Extra directories to scan for models (merged with env/workspace discovery) |
| `atlas` | `""` | Path to `MODEL-ATLAS.html`; empty = auto-discover (cwd, repo, home, `KTX_ATLAS`) |
| `results_dir` | `""` | RAM log directory; empty = `<home>/results` |
| `ram.reserve_mib` | `2560` | RAM kept free for the OS/desktop |
| `ram.allow` | `[]` | Process names never trimmed |
| `ui.mode` | `auto` | Passed to the upstream chat UI (`auto`, or via `KT_UI`) |
| `layout` | `auto` | `auto`, `fast`, `strict` for the chat UI |
| `search`, `think` | — | Search-provider and thinking-budget settings passed through to the upstream UI |

Environment: `KTX_ENGINE_DIR`, `KTX_MODELS_DIR`, `KTX_MODELS_EXTRA` (path-separated), `KTX_CTX`, `KTX_KV`, `KTX_PORT`, `KTX_HOME`, `KTX_ATLAS`, `KTX_API` (atlas bridge), `NO_COLOR`. Upstream UI variables (`KT_UI`, etc.) are honoured by `ktx chat`.

Model discovery order: `--models-dir` (API) → `KTX_MODELS_DIR` → `./local-models` walking up from cwd → `<home>/models`; plus `KTX_MODELS_EXTRA`, `model_roots` from config, and sibling workspace folders (`agentic-coding`, `coding`, `cybersecurity`, `general-and-summarization`, `image`, `video`, `sound`, `qwen4-bundle`) when present. Zero-byte files and `blobs`/`refs` cache folders are ignored; multi-shard files are grouped; safetensors folders are summarised as one entry. Scan results are cached under the ktx home.

Engine discovery order: `engine_dir`/`KTX_ENGINE_DIR` → `<nearest>/engines/*` (walking up from cwd, repo, and the models folder) → `<repo>/engines`, `<repo>/bin` → `PATH` → user install locations (`%LOCALAPPDATA%\Programs\KineT-rex`, `~/.kinetrex`, `~/.local/share/kinetrex`, `/opt/kinetrex`). The first engine with `llama-server` wins.

## Upstream compatibility

- `tools/kinetrex/` is unmodified upstream code (Apache-2.0); see `LICENSE` and `packaging/THIRD_PARTY_NOTICES.md`.
- `ktx chat` loads those modules and instantiates `kt_chat.Chat` against the managed server. Upstream's `kt_ram` is used on Windows by `ktx ram`.
- Upstream `config.toml` settings are not read by `ktx`; `ktx` keeps its own JSON config. Pass UI layout via `ktx config --set layout=fast` and think/search values are available for future passthrough.
- The upstream CLI (proprietary runtime features such as `pull`, `pack`, `unpack`, and its model presets) is not reimplemented. `ktx` is additive.

## Limitations and notes

- Speed and fit numbers are estimates from a transparent model, not benchmarks.
- `llama-server` may disable Flash Attention for some architectures on some backends (for example Vulkan with fused MoE operations). The planner's speed estimate does not model that kernel-level detail.
- NVFP4 checkpoints need a Blackwell-class GPU; on an RTX 3060 the planner marks them `unsupported`.
- Streaming weights from a USB-bridged SSD or HDD is slow; `ktx doctor` warns when oversized models live on such a disk.
- `ktx ram clean --full/--deep` requires elevation; the dashboard API intentionally exposes only safe mode.
- Linux support is implemented from kernel interfaces (`/proc`, `/sys`) and covered by unit tests, but this fork was built and smoke-tested on Windows. Linux binaries are produced by the included CI workflow and `build.sh`.
- `ktx serve` and `ktx chat` need an actual `llama-server` binary and enough memory for the model you pick. Starting a 25 GB model on a 12 GB GPU + 16 GB RAM machine will work only through slow mmap paging.

## License

Apache-2.0 for the open layer, including all new `ktx/` code. Upstream files retain their original license and notices. See `LICENSE`, `packaging/THIRD_PARTY_NOTICES.md`, and `packaging/LICENSE-BINARY.txt` (upstream binary notice, shipped for reference with the upstream files).
