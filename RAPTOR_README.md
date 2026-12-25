# RAPTOR (`raptor`) 2.4.0

![RAPTOR — Local inference, evolved.](branding/raptor-banner.png)

**Local inference, evolved.** RAPTOR is a cross-platform (Windows + Linux) local AI cockpit: launcher, fit planner, RAM toolkit, doctor, model server manager, model catalog, self-learning harness, optional LoRA fine-tuning layer and local web dashboard for llama.cpp models — with an original 8-bit pixel flaming-skull mascot. It is the branding layer of this fork (formerly **KineT-rex Super**; the `raptor` command, package paths and `~/.raptor` stay the same) built on the open layer of [KineT-rex](https://github.com/Blaze-Workshop/KineT-rex).

The upstream Apache-2.0 terminal modules (`tools/kinetrex/kt_*.py`: chat TUI, markdown/code renderer, RAM cleaner, search, console input) are kept intact and reused. Everything new lives in the `raptor/` package, which is pure Python (standard library only at runtime; `psutil` and `pillow` are optional extras and are bundled in the single-file builds). Fine-tuning dependencies (PyTorch, transformers, PEFT, bitsandbytes) live only in an optional separate trainer virtualenv created by `raptor train setup` — never in the base runtime or the single-file binary.

> **What this is — and is not.** RAPTOR does not ship an inference engine. It discovers and drives `llama-server` / `llama.cpp` binaries you already have (CUDA, Vulkan, Metal, HIP, SYCL or CPU) and gives them a better cockpit: model scanning, VRAM/RAM placement planning, real measured benchmarking, lifecycle management, diagnostics, memory and disk tools, model downloads and a dashboard. Upstream KineT-rex's proprietary native runtime is closed-source and is not part of this repository; if it is the only engine installed it is used as a last-resort fallback.

## Why switch from KineT-rex to RAPTOR

| | KineT-rex (upstream open layer) | RAPTOR (`raptor`) |
|---|---|---|
| Platforms | Windows-focused (native runtime Windows-only) | Windows + Linux (+ macOS best-effort); single-file builds and Linux packages in CI |
| Engine management | bundled/closed runtime | discovers `RAPTOR_ENGINE_DIR`, `<workspace>/engines/*`, `<repo>/engines`, `PATH`, then installs; reports versions and devices (engines ship `llama-server` and optionally `llama-bench` in the same folder) |
| Model view | local app catalog | scans GGUF/safetensors on disk (43 models here), groups shards, classifies LLM / vision / MoE / speech / image / video / embedding / companions / drafters / LoRA / duplicates |
| Fit planning | `fit` for the selected model | `raptor fit [model]` for one or all, with VRAM/RAM/disk split, context grid (`ctx_gpu_fits`), KV-cache size (× parallel slots), GPU layer count, MoE `--n-cpu-moe`, `--load-mode mmap`, context auto-reduction, measured-speed and measured-disk overrides |
| Speed estimates | proprietary planner | transparent analytical model: bandwidth × efficiency, active-expert discount for MoE, dense spill penalty, disk tiers, plus **measured** `llama-bench` numbers (`raptor bench` / `raptor qualify`) that replace the estimate and persist in `benchmarks.json` |
| Local models | app catalog + download | `raptor pull` downloads 9 curated presets or any Hugging Face `owner/repo` GGUF, resumable `.part` files, SHA-256 verification from LFS metadata, `raptor-pull.json` manifest, gated-repo tokens |
| Disk tools | — | `raptor doctor --disk` measures real model-disk read bandwidth and feeds the planner; `raptor verify`, `raptor dedupe` (hardlinks), `raptor gc`, `raptor space` |
| RAM tools | `kt_ram` (Windows only) | `raptor ram status|top|plan|clean|log` — Windows wraps upstream `kt_ram`; Linux uses `/proc/meminfo` + `sync` + drop_caches; safe / full / deep modes, `--dry-run`, JSON, JSONL log |
| Doctor | `doctor [--disk]` | `raptor doctor` — ~20 checks (Python/deps, admin, config, RAM + reserve, page file/swap, GPU + driver, VRAM/RAM balance, disk + measured disk speed, engines, models, corrupt/zero files, orphan projectors, ports, power plan, env, model recommendations) with `--json`, `--quick`, `--disk`, `--strict` |
| Server lifecycle | `kinetrex serve` | `raptor serve / stop / ps` built from the plan, waits for `/health`, PID/state tracking, logs, `--auth` API keys (saved `serve.key`, rotation), `--parallel`, `--jinja`, `--mmproj`, `--embeddings`, automatic safe RAM clean before launch, failure diagnosis with flag-drop / GPU-layer / context retries |
| Chat | full TUI | `raptor chat` reuses the upstream TUI against the managed server (plus `/exit`, `/help`, …), `--plain`, sessions, thinking toggles, offline search, attach mode; bare `raptor <model>` is shorthand |
| One-shot prompts | — | `raptor run "prompt" [--attach image ...] [--json]`: starts the planned server if needed, sends one chat completion, strips thinking tags by default |
| Self-learning harness | none | `raptor run` scores each answer (0–100), can rewrite a stronger final answer from a plain draft, extracts one reusable lesson from the local model, saves it as a skill in a versioned prompt playbook, injects the playbook into later prompts, prints before → after with a rolling "smart rate", and lets you `raptor learn undo` / `revert <version>` at any time. `raptor learn` itself does not train weights |
| Fine-tuning layer | none | Optional `raptor train` (2.3): export scored journal tasks to SFT/DPO JSONL (`raptor learn export`), create a separate trainer venv (`raptor train setup`), train a PEFT LoRA / 4-bit QLoRA adapter on a local Hugging Face model (`raptor train run`), score base vs adapter on held-out prompts, convert to GGUF and attach through `llama-server --lora` only when the eval gate passes (`raptor train use` / `off` / `remove` / `eval`). Base weights are never modified; the base `raptor` binary stays stdlib |
| Web UI | none in the open layer | `raptor dashboard`: local JSON API + `/console` control panel; serves `MODEL-ATLAS.html` at `/`; measured speeds in `/api/models` |
| Reports | — | `raptor report`: self-contained offline HTML (or JSON) with hardware, settings, per-model plans, benchmarks, disk probe, doctor findings |
| Model atlas | static HTML | `MODEL-ATLAS.html` gains an optional "RAPTOR live" pill showing RAM/GPU/server and one-click RAM preview/clean + doctor, only when the dashboard answers; stays fully offline otherwise |
| Footprint | compiled binaries | `raptor/` is pure Python, zero required third-party packages, single-file exe ≈ 14 MB (includes upstream TUI + psutil + pillow) |

## Install

### From source (any OS)

```bash
git clone <your fork> raptor
cd raptor
python -m pip install -e .          # provides the `raptor` command (Python 3.10+)
# optional extras:
python -m pip install -e ".[full]"  # psutil + pillow (better probes, upstream TUI features)
```

Run without installing: `python -m raptor ...`.

### Single-file build

```powershell
# Windows (PowerShell 5.1+)
.\build.ps1
.\dist\raptor.exe version
```

```bash
# Linux / macOS
chmod +x build.sh && ./build.sh
./dist/raptor version
```

### Linux packages

On a Linux build host with `dist/ktx` already built:

```bash
bash packaging/linux/build-packages.sh
# -> dist/packages/
#    raptor_2.4.0-1_amd64.deb
#    raptor-2.4.0-1-x86_64.pkg.tar.zst     (Arch; .pkg.tar.xz if zstd is missing)
#    raptor-2.4.0-1.x86_64.rpm             (when rpmbuild is installed)
#    raptor-2.4.0-linux-x64.tar.gz         (portable)
```

- `packaging/linux/mkpkg.py` builds the deb and Arch package with the Python standard library alone (pure-Python `ar` writer, control/data tarballs, `.PKGINFO`); it needs no `dpkg-deb`, `makepkg` or root.
- RPM is built by `rpmbuild` when present (`RAPTOR_RPM=0` skips it).
- All packages install `/usr/bin/ktx`, the `raptor.1` man page, bash/zsh/fish completions, the systemd **user** unit `raptor.service`, and license files.
- `packaging/linux/PKGBUILD` (+ `.SRCINFO`) builds `raptor` from the published release tarball for `makepkg`.
- `spectool`/`rpmbuild` users can point `rpmbuild -bb packaging/linux/raptor.spec` at a `dist/ktx` via `--define "ktx_binary /abs/path/dist/ktx" --define "ktx_root /abs/path/repo"`.

Dashboard as a user service (installed by the packages):

```bash
systemctl --user enable --now raptor.service
# or from a portable tarball:
mkdir -p ~/.config/systemd/user && cp raptor.service ~/.config/systemd/user/
systemctl --user daemon-reload && systemctl --user enable --now raptor.service
```

The unit runs `raptor dashboard --host 127.0.0.1 --port 8095`; inspect it with `journalctl --user -u raptor`. `raptor serve` and `raptor chat` stay interactive; the user unit intentionally does not run `serve` so it can read your `$HOME` model folders without extra sandboxing.

See [docs/BUILD.md](docs/BUILD.md) for details and the CI workflow (`.github/workflows/build.yml`).

Convenience installers that copy the built binary into your user profile:

```powershell
.\install.ps1                 # builds if dist\raptor.exe is missing, installs to %LOCALAPPDATA%\Programs\ktx
.\install.ps1 -AddToPath      # also adds it to your user PATH
```

```bash
./install.sh                  # builds if dist/raptor is missing, installs to ~/.local/bin/ktx
```

## Quick start

```text
$ raptor home
  RAPTOR  v2.4.0
  Local inference, evolved. — self-learning local LLM cockpit with RAM tools & doctor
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
raptor models                               # 43 models with placement + speed (measured when known)
raptor fit "Devstral Small 2507"            # full breakdown for one model
raptor fit "Qwen4 35B A3B"                  # larger-than-VRAM MoE: mmap plan, --n-cpu-moe, disk tier
raptor doctor --disk                        # health check + measured model-disk read speed for the planner
raptor qualify "Devstral Small 2507"        # llama-bench, saved so planner shows "measured" speed
raptor pull qwen3-4b                        # download a preset (resumable, SHA-256 verified)
raptor ram status                           # RAM breakdown + pool budget
raptor ram clean --dry-run                  # preview, changes nothing
raptor ram clean                            # safe trim of your own background apps
raptor serve "Devstral Small 2507" --auth --parallel 2   # launch llama-server, wait for /health
raptor ps                                   # state, URL, uptime, log path
raptor run "Explain MoE routing in two sentences" --json   # one-shot prompt against the managed server (learns + shows before/after)
raptor learn status                          # learned playbook version, smart rate, switches
raptor learn diff                            # before → after of the last learned change
raptor learn undo                            # revert the last learned change anytime
raptor learn export --out ./my-dataset       # SFT/DPO JSONL from the scored journal (+ eval_prompts.jsonl)
raptor train setup --dry-run                 # optional trainer venv plan (run without --dry-run once)
raptor train run --model "J:/models/Qwen2.5-Coder-3B-Instruct" --dry-run   # LoRA plan, nothing trained
raptor train list                            # adapters, eval gate result, activation state
raptor chat                                 # terminal TUI against the managed server
raptor dashboard                            # http://127.0.0.1:8095/  (atlas + /console + API)
raptor report --open                        # self-contained HTML report of the machine
raptor verify && raptor dedupe && raptor gc       # check files, preview hardlink dedupe, preview GC
raptor stop
```

> Speed values are analytical estimates until you measure them. `raptor bench <model>` / `raptor qualify <model>` run `llama-bench` from the same engine folder, print the measured prompt/generation throughput, and store it in `~/.raptor/benchmarks.json`; the planner then replaces its estimate with the measured figure for that model at the nearest context and KV type. `raptor doctor --disk` does the same for the model disk's real read bandwidth (`diskprobe.json`).

## Command reference

| Command | What it does |
|---|---|
| `raptor` / `raptor home` | Machine summary, recommended model with plan, quick commands |
| `raptor models [filter] [--all] [--json] [--refresh] [--ctx N] [--kv f16\|q8\|lowloss\|q4]` | Scan and classify local models; show placement, GPU layers and speed (measured when stored). `--all` also lists downloadable presets and whether they are installed |
| `raptor fit [model] [--ctx N] [--kv ...] [--json]` | Plan one model (by id, name substring, path, or folder) or every model; alias for a detailed breakdown |
| `raptor doctor [--json] [--quick] [--disk] [--disk-mb N] [--strict] [-v/--verbose]` | Diagnostics with grouped findings and suggested fixes. `--disk` writes a temporary file to the model folder, measures sequential + random read speed, saves the probe for the planner and warns below 120 MB/s read |
| `raptor ram status\|top\|plan\|clean\|log [--json]` | Memory status, top processes by working set, safe-clean plan, clean, JSONL history |
| `raptor ram clean [--dry-run] [--safe\|--full\|--deep] [--mode safe\|full\|deep] [--min-mib N]` | Trim working sets. Default/`--safe`: only your own user-mode apps, no elevation. `--full`: elevated full clean on Windows (~RAMMap Empty menu); on Linux only `sync` unless combined with `--deep` as root. `--deep`: full plus standby/page-cache purge (Linux: writes `3` to `/proc/sys/vm/drop_caches` when root; without root it reports that root is needed) |
| `raptor serve [model] [--ctx N] [--kv ...] [--port P] [--host H] [--auth [KEY]] [--api-key K] [--new-key] [--parallel N] [--jinja\|--no-jinja] [--mmproj FILE] [--vision\|--no-vision] [--embeddings] [--lora FILE] [--no-lora] [--no-free-ram] [--dry-run] [--print-only] [--wait] [--timeout S] [--force] [-- extra llama-server flags]` | Start `llama-server` in the background using the planner's flags; refuses unsupported placements unless `--force`. `--lora FILE` passes a GGUF adapter to `llama-server --lora`; without it the active adapter for the selected model's family is attached when `adapter.gguf` exists, and `--no-lora` disables that auto-attach. See [Server flags and recovery](#server-flags-and-recovery) and [Fine-tuning layer](#fine-tuning-layer-ktx-train) |
| `raptor stop` | Stop the managed server (graceful, then kill process tree) |
| `raptor ps [--json]` | Managed server state and health |
| `raptor chat [model] [--ctx N] [--kv ...] [--attach [PORT]] [--api-key K] [--auto-stop] [--no-free-ram] [--plain] [--no-anim] [--inline] [--no-mouse] [--session NAME] [--show-thinking\|--hide-thinking] [--offline\|--no-search] [--no-save] [--deep] [--vision\|--no-vision] [--port P] [--host H]` (alias `raptor c`) | Start the server if needed, then open the upstream KineT-rex chat TUI. `--plain` disables the full-screen UI; `--attach` uses a running server (bare = saved state's host/port or config); `--auto-stop` stops the server when chat exits; `raptor <model>` is shorthand for `raptor chat <model>` |
| `raptor run [prompt ...] [--model M] [--ctx N] [--kv ...] [--max-tokens N] [--temperature F] [--system S] [--think] [--attach IMAGE ...] [--attach-server PORT] [--api-key K] [--no-start] [--auto-stop] [--no-lora] [--no-free-ram] [--timeout S] [--json] [--no-learn] [--enhance\|--no-enhance] [--no-reflect] [--explain]` | One-shot prompt. Uses the prompt arguments or stdin; starts the planned server when nothing healthy is running on the port (stopping a server that serves a different model first; when it starts the server, the active LoRA adapter for the model is attached unless `--no-lora` is passed). Thinking is disabled by default and any think blocks are stripped from `content` (use `--think` to keep them and show `reasoning` separately); `--attach` sends images as data URIs (needs a vision model + mmproj); output can be JSON with `content`, `reasoning`, `usage`, `timings` and `learning` (when enabled). With learning on (default) each task is scored, optionally rewritten from a plain draft with the learned playbook (the higher-scoring answer is kept), one lesson is extracted, the playbook is updated and a dim before/after footer is printed on stderr. `--no-learn` disables everything for that call; `--no-enhance` skips the rewrite; `--no-reflect` records without asking for a lesson; `--explain` adds lesson detail. The server keeps running unless `--auto-stop` |
| `raptor learn [status\|explain\|history\|log\|show V\|diff [FROM [TO]]\|skills\|teach TEXT\|forget SKILL\|undo\|revert V\|reset --yes\|train [--dry-run]\|export [--out DIR] [--format sft\|dpo\|both] [--min-score N] [--val-fraction F]\|enable\|disable] [--json]` | Self-learning harness control: inspect the versioned playbook and smart rate, see before/after diffs, add/reinforce (`teach`), remove (`forget`), undo the last change, revert any earlier version, reset, consolidate skills offline (`train`), or export the scored journal as SFT/DPO JSONL datasets with a held-out split (`export`, default `train/datasets/<stamp>/`). See [Self-learning harness](#self-learning-harness-ktx-learn) and [Fine-tuning layer](#fine-tuning-layer-ktx-train) |
| `raptor train [status\|list\|run\|use ID\|off [ID]\|remove ID --yes\|eval [ID]\|setup\|explain] [options] [--json]` | Optional LoRA fine-tuning layer: `setup` creates a separate trainer venv (PyTorch/transformers/PEFT/bitsandbytes); `run --model <HF dir or hub id> [--data DIR] [--dry-run]` trains an adapter from the latest (or auto-exported) dataset, scores base vs adapter on held-out prompts, converts it to GGUF and activates it only if the eval gate passed (`--force` on `use` overrides); `list`/`status`/`eval` inspect adapters, `use`/`off` attach/detach, `remove ID --yes` deletes. Tunables: `--epochs`, `--lora-r`, `--lora-alpha`, `--lr`, `--max-seq`, `--batch`, `--grad-accum`, `--seed`, `--eval-prompts`, `--min-gain`, `--min-score`, `--val-fraction`, `--no-4bit`, `--merge`, `--no-gguf`, `--torch-index`. See [Fine-tuning layer](#fine-tuning-layer-ktx-train) |
| `raptor pull [name] [--list] [--dest DIR] [--file PATH ...] [--include GLOB ...] [--revision REF] [--token T] [--dry-run] [--no-verify] [--no-resume] [--force] [--json]` | Download a preset id (see `--list`) or any Hugging Face `owner/repo`; resumable, SHA-256 verified, writes `raptor-pull.json`. See [Model catalog and downloads](#model-catalog-and-downloads) |
| `raptor verify [model] [--hash] [--json]` | Structural check of every model (or one): file/shard presence, GGUF header parse, safetensors header length/JSON, zero-byte files, `raptor-pull.json` size. `--hash` also computes whole-file SHA-256 and compares it with the manifest. Exit 1 when problems are found |
| `raptor dedupe [--apply\|--hardlink] [--deep] [--json]` | Find byte-identical model files (size + sampled fingerprint first/middle/last MiB; full SHA-256 with `--deep`) and, with `--apply`, replace duplicates with hardlinks to the kept copy (same volume only; never deletes the last copy). Default is a dry run |
| `raptor gc [--apply] [--days N] [--json]` | Find stale `*.part` downloads, `*.ktxlink.tmp` leftovers, `logs/*.log` older than `--days` (default 7) and home `*.tmp` files; deletes them only with `--apply` |
| `raptor space [--no-dupes] [--json]` | Per-root model footprint (files, models, used/free space, which root is the pull target) and duplicate reclaim potential |
| `raptor report [--out PATH] [--json] [--no-doctor] [--full] [--ctx N] [--kv ...] [--open]` | Write a self-contained HTML report (default `./raptor-report-<timestamp>.html`) with hardware, settings, model plans, stored benchmarks, disk probe and doctor findings. `--json` (or an `.json` output suffix) writes JSON and prints nothing but the path; `--open` opens the HTML in a browser |
| `raptor dashboard [--port P] [--host H]` (aliases `web`, `dash`) | Local web console + JSON API, serving `MODEL-ATLAS.html` at `/` |
| `raptor engines [--json]` | List discovered llama.cpp engine folders, version, binaries |
| `raptor bench [model] [--ctx N] [--kv ...] [--prompt-tokens N] [--gen-tokens N] [--repeat N] [--no-save] [--dry-run] [--json] [-- extra llama-bench flags]` | Run `llama-bench` (`-ngl <planned layers> -fa on -p N -n N -r R -o json`) and store the parsed result for the planner; `--no-save` leaves the planner untouched |
| `raptor qualify [model] [...]` | Same measurement as `raptor bench` (always saved; no `--no-save`), labelled as qualifying the model's planner speed |
| `raptor config [--json] [--init] [--set key.path=value ...]` | Show/edit `~/.raptor/config.json` (dot notation, e.g. `--set ram.reserve_mib=2048`) |
| `raptor atlas` | Print the resolved `MODEL-ATLAS.html` path |
| `raptor version` / `--version` | Version string |

Model lookup accepts an exact id, a path, a folder name, or a case-insensitive substring of the name/path/folder. Ambiguous matches prefer chat models, then smaller files.

## Server flags and recovery

`raptor serve` (and `raptor chat` / `raptor run` when they start the server) builds the command from the plan and these settings:

- `--auth [KEY]` — require an API key. Bare `--auth` uses the saved key in `~/.raptor/serve.key` (created on first use); `--auth KEY` / `--api-key KEY` uses an explicit key; add `--new-key` to rotate the saved key first. Passing a key adds `--api-key <key>` to `llama-server`; the state file keeps the key so `raptor chat`/`raptor ps`/`raptor run` can authenticate, while `server.status()` (used by `raptor ps` output and `/api/server`) only reports `api_key_set`.
- `--parallel N` — `llama-server --parallel N` slots. The planner multiplies its KV-cache estimate by `N` when choosing context (`config parallel`, default `1`, 1–64).
- `--jinja` / `--no-jinja` — pass `--jinja` (config `jinja`, default true) so chat templates and tool/reasoning parsers work.
- `--mmproj FILE` — explicit vision projector. By default the planner auto-pairs `mmproj*.gguf` next to a vision/LLM model (`roles.find_mmproj_for_plan`), and `--no-vision` disables the projector (config `vision`).
- `--embeddings` — add `--embeddings`; automatically enabled for models classified as `embedding`.
- `--lora FILE` — pass `--lora <file>` to `llama-server` (repeatable at the API/command level). Without an explicit file, `raptor serve` auto-attaches the active adapter for the selected model's family when `train/active.json` maps a family to an adapter that has an existing `adapter.gguf`; `--no-lora` disables auto-attach. `raptor run` resolves the same active adapter when it starts a server (it does not change the command of a server that is already running). See [Fine-tuning layer](#fine-tuning-layer-ktx-train).
- `--no-free-ram` — skip the silent safe RAM clean before launch. By default (`config free_ram_on_launch`, true) `serve` runs `ramtool.clean(mode="safe", dry_run=False, allow=cfg.ram.allow, min_mib=16)` before starting, and records the freed MiB in state (`ram_clean`).
- `--load-mode mmap` is added for `mmap` placements; `-ngl` is set to the planned layer count (`-ngl 0` for CPU/unsupported plans).

When `/health` does not answer in time, the log tail is classified (`server.diagnose_failure`):

1. `flag:<token>` — an unknown/unsupported option: the flag is stripped (`--jinja`, `--embeddings`, `--mmproj`, `--parallel`, `--api-key`, `-ngl`, …) and the server is retried.
2. `oom` — allocation / device-memory failure: GPU layers are scaled by 0.7 and the server is retried.
3. Otherwise the context is scaled by 0.75 and retried once more.

Each attempt is recorded in the server state (`recovery`), and failures carry `why` plus the log path.

## Chat TUI options

`raptor chat` loads the upstream `tools/kinetrex/kt_chat.py` and feeds it real RAPTOR data: the model list comes from the local catalog with tiers, sizes and planned speeds; the context menu shows, per KV type, the largest context that still fits; vision models get the projector loader. Passed-through options include:

- `--plain` (plain scrollback output, no fullscreen even on a TTY), `--inline`, `--no-anim`, `--no-mouse`, `--deep`
- `--session NAME` (named transcript folder), `--no-save` (no autosave), `--show-thinking` / `--hide-thinking`, `--offline` / `--no-search`
- `--attach [PORT]` to talk to an already running server; `--auto-stop` stops the managed server on exit; `--no-free-ram`; `--vision` / `--no-vision`
- `--ctx`, `--kv`, `--port`, `--host`

`Ctrl+C` inside chat exits cleanly (the server is only stopped when chat started it and `--auto-stop` is set).

## Measured speeds (`bench`, `qualify`) and the disk probe

- `benchstore.py` defines the stored format (`~/.raptor/benchmarks.json`): records keyed by model id, normalised KV type (`f16`, `q8`, `q4`) and context, holding `pp_tps` (prompt), `tg_tps` (generation), standard deviations, backend and extra `tests`. Parsing accepts `llama-bench` JSON (`-o json`, fields `avg_ts`/`stddev_ts`), CSV, and markdown tables.
- `raptor bench MODEL` builds `llama-bench -m <path> -ngl <planned> -fa on -p 512 -n 128 -r 2 -o json` (note: `-fa on|off|auto`, not `1`), runs it with the engine's environment, parses the output and saves it unless `--no-save`. Extra arguments after `--` are appended.
- `raptor qualify MODEL` does the same and always saves. Both print the estimated plan first so you can compare.
- The planner (`plan_model`) looks up the record for the model at the nearest stored context and same KV type. When found, `speed_low`/`speed_high` become `tg × 0.9 … tg × 1.1`, `speed_label` reads `"<tg> tok/s measured · prompt <pp> t/s"`, `speed_source` is `"measured"` and `estimated` is `False`; the record is echoed under `plan["measured"]`. `models`, `fit`, `/api/models` and `report` all show measured values. A prompt-only measurement still marks the plan measured; `plan["measured"]` echoes `{tg_tps, pp_tps, ctx, kv, at, when}`.
- `raptor doctor --disk [--disk-mb N]` (default 64 MiB) writes a temporary `.ktx-diskprobe-*` file in the model folder, flushes it, measures sequential and random reads (Windows unbuffered reads with a 1 MiB aligned buffer and 2 MiB random reads via `FILE_FLAG_NO_BUFFERING`; Linux uses `posix_fadvise(DONTNEED)` where available), deletes the file and saves `~/.raptor/diskprobe.json`. It reports `<seq> MB/s sequential · <rand> MB/s random (seq 2.00 GB/s)` and warns below 120 MB/s. `/api/doctor?disk=1` exposes the same check.
- `plan_model` looks up the saved probe for `profile.disk_path` (up to 30 days old) and uses its sequential throughput instead of the disk-kind table when estimating speed for `mmap` and hybrid plans; `plan_for_model(..., disk_bw_gbs=None, measured=None)` stays pure and testable.

Caveats: `llama-bench` numbers depend on the quant, backend, GPU offload and build; a single `-ngl` measurement does not model prompt-processing differences from `llama-server` batching, Flash Attention kernel fallbacks or KV-cache quantization overhead. A `benchmarks.json` entry is only reused for the same KV type and context bucket — re-run `raptor qualify` after changing engine builds or quant files.

## Model catalog and downloads

`raptor pull --list` shows the curated presets (references, not guarantees — the resolver matches files in each repo's tree at run time):

| id | Title | Kind | ~Size |
|---|---|---|---|
| `qwen2.5-0.5b` | Qwen2.5 0.5B Instruct | llm | 0.46 GB |
| `qwen3-0.6b` | Qwen3 0.6B | llm | 0.37 GB |
| `qwen3-4b` | Qwen3 4B | llm | 2.33 GB |
| `qwen3-8b` | Qwen3 8B | llm | 4.68 GB |
| `qwen2.5-vl-3b` | Qwen2.5-VL 3B Instruct (vision) | vision | 3.05 GB |
| `nomic-embed` | nomic-embed-text v1.5 | embedding | 0.14 GB |
| `qwen3-coder-30b` | Qwen3 Coder 30B A3B Instruct | llm | 18.60 GB |
| `gpt-oss-20b` | gpt-oss 20B (MXFP4) | llm | 12.10 GB |
| `devstral-small` | Devstral Small 2507 | llm | 13.35 GB |

How a download is resolved and stored:

- `raptor pull <preset>` asks the Hugging Face API for the repo tree at the revision (default `main`), picks the preset's quant pattern(s) (e.g. `*Q4_K_M.gguf`, `mmproj*.gguf` for vision, `nomic-embed*.gguf` / `*.gguf` for embeddings), and lists files with sizes and SHA-256 from the LFS metadata.
- `raptor pull owner/repo` treats the argument as a Hugging Face repo (default revision `main`) and looks for files matching the default GGUF patterns; `--file PATH` (repeatable) names exact files, `--include GLOB` (repeatable) widens or narrows the match.
- Files are written under `<dest or models dir>/<preset id or repo folder>/`, each as `<name>.part` while downloading then renamed into place. Existing identical files (same size and SHA-256) are skipped, `--force` re-downloads, `--no-resume` starts over instead of sending a `Range: bytes=<offset>-` request, `--no-verify` skips SHA-256 checking (not recommended). A SHA-256 mismatch deletes the bad file and the `.part`; an incomplete response keeps the `.part` so a later run resumes.
- `raptor-pull.json` in the destination folder records the repo, revision, URL, size and SHA-256 of each pulled file. `raptor verify --hash` cross-checks it, and `raptor dedupe` / `raptor gc` can reclaim duplicates and stale partials.
- `--dry-run` resolves and prints the file plan and needed bytes without downloading; `--json` prints machine-readable output.
- Gated repositories: accept the license on the website and pass `--token` or set `HF_TOKEN` (also `HUGGING_FACE_HUB_TOKEN`, `HUGGINGFACE_TOKEN`). `RAPTOR_HF_ENDPOINT` overrides the Hugging Face base (used by tests with a local HTTP stub).
- Downloads are HTTP(S) via `urllib` only; there is no model-file code execution and no closed-runtime `.ktpack` pack/unpack reimplementation.

## Model store maintenance

- `raptor verify [model] [--hash]` — every model row in `models` is checked: file exists, shards exist, GGUF metadata parses, safetensors header length and JSON are valid, non-GGUF files are not empty, and `raptor-pull.json` sizes match. `--hash` computes SHA-256 of the whole file (4 MiB chunks) and compares it with the manifest. Exit code 1 if anything is wrong.
- `raptor dedupe [--apply] [--deep]` — groups files by size and a fingerprint (for files ≤ 3 MiB: the whole file; otherwise first MiB + middle MiB + last MiB SHA-256), or by full SHA-256 with `--deep`. Dry run by default. `--apply` creates a hardlink to the kept copy (alphabetically first path) through a temporary `.ktxlink.tmp` + atomic replace, only within the same volume; already-linked files are reported as `linked`, cross-volume duplicates are skipped, and the kept copy is never removed.
- `raptor gc [--apply] [--days N]` — lists stale `*.part` downloads under model roots, `*.ktxlink.tmp` leftovers, `<home>/logs/*.log` older than N days and `<home>/*.tmp` / `*.json.tmp`; only `--apply` deletes.
- `raptor space` — per model root: existence, model count (resolved under that root), all files, bytes used, drive total/free, and which root is the pull target (the first root); plus duplicate groups and reclaimable GiB unless `--no-dupes`.

## Self-learning harness (`raptor learn`)

`raptor run` learns after every task. No model weights are trained or fine-tuned: learning is a scored task journal plus a versioned prompt playbook (skills) that is injected into later system prompts and evaluated against the plain draft.

What happens on each `raptor run` (defaults; see the `learn` config block):

1. **Draft ("before")** — a plain chat completion with only your `--system` prompt (and images, if any).
2. **Enhanced final ("after")** — a second call rewrites the draft using the active playbook plus a polish directive at lower temperature. Both answers get a heuristic quality score (0–100) and the higher-scoring one is kept; if the rewrite is worse the draft wins (`kept_draft`).
3. **Reflection** — the local model reviews the task and returns strict JSON with at most one reusable lesson (`{"keep": true, "name": ..., "lesson": ..., "tags": [...], "confidence": 0..1}`) or `{"keep": false}`. If it cannot answer in JSON (or the call fails), a deterministic fallback derives a lesson from the quality signals (empty answer, truncation, refusal, repetition, missing structure, off-topic); a good answer simply yields no lesson. A reflection failure never fails the run.
4. **Playbook update** — the lesson becomes a skill, or reinforces a similar one (same name or Jaccard ≥ 0.7). Adding a skill writes a new playbook version (`learn/history/NNNN.json`); reinforcement, stats and hit/use counters update in place. Skills beyond `learn.max_skills` are pruned from the weakest, never the lesson just taught.
5. **Journal + smart rate** — the task (prompt, answer, draft, quality signals, usage, lesson, version before/after, injected skill ids) is appended to `learn/tasks.jsonl`. The **smart rate** is the rolling mean quality of the last `learn.rate_window` tasks (default 20); baseline is the mean of the first five; `gain` is smart rate − baseline.
6. **Footer** — `raptor run` prints a dim stderr line, e.g. `raptor learn · quality 58.0 → 74.0 (+16.0) · smart rate 61.2 → 63.5 (+2.3) · playbook v2 → v3 (+1 skill: name) · undo: raptor learn undo`. `--json` adds a `learning` object with `before`/`after`, `quality`, `lesson`, `change`, `task` and `revert`. `--explain` adds lesson detail.
7. **Injection** — before each task the highest-confidence skills that fit `learn.max_prompt_chars` (default 1400) and `learn.max_skills` are appended to the system prompt as a `## Learned playbook (vN)` block; each injected skill's `uses` counter is incremented.

Quality score (heuristic, no model): coverage/length up to the prompt's needs (30), structure — sentences, list/code/heading, paragraphs (15), lexical diversity (15), prompt-topic keyword/bigram relevance (20), directness / non-refusal (20); minus penalties for truncation (`finish_reason=length`, −12), repeated sentences, word loops, prompt echoing and abrupt endings. It is a proxy for improvement, not a judge.

Revert anything at any time — history snapshots are never deleted:

```bash
raptor learn status            # version, skills, smart rate, switches, files
raptor learn diff              # previous → current playbook (default)
raptor learn diff 1 3          # any two versions (or --from 1 --to 3)
raptor learn history           # every version with its +/- change
raptor learn show 2            # full snapshot of a version
raptor learn skills            # skills, confidence, hits, uses, source task
raptor learn teach "Always give a worked example for abstract concepts." --tag style
raptor learn forget <name|id>
raptor learn undo              # back to the state before the last change (new version)
raptor learn revert 1          # restore version 1's skills (new version)
raptor learn reset --yes       # empty playbook (history kept; still revertible)
raptor learn train [--dry-run] # merge near-duplicate skills, prune, refresh stats (offline)
raptor learn enable | disable  # toggle learning in config
raptor learn explain           # short self-description
```

Files (under `~/.raptor/learn/`, or `RAPTOR_HOME`): `playbook.json` (current skills + stats), `history/NNNN.json` (every version), `tasks.jsonl` (append-only journal).

Config (`learn`): `enabled` (true), `inject` (true), `enhance` (true), `reflect` (true), `max_skills` (24, 1–200), `max_prompt_chars` (1400, 200–8000), `rate_window` (20, 3–200). Example: `raptor config --set learn.enhance=false --set learn.max_skills=12`. Per-run flags: `--no-learn`, `--enhance` / `--no-enhance`, `--no-reflect`, `--explain`.

Honest limits: the weights and base model are untouched, so "smarter" means better-prompted answers from the same model; the quality score is heuristic; enhancement and reflection add 2 extra model calls per `raptor run` (skip with `--no-enhance` / `--no-reflect` or `--no-learn`); lessons come from the local model itself and can be wrong — review with `raptor learn skills`, drop bad ones with `forget`, and revert freely. `raptor learn` works offline; the dashboard exposes `/api/learn` and `raptor report` includes the learning summary.

## Fine-tuning layer (`raptor train`)

2.3 adds an optional, separate LoRA fine-tuning path for when prompt-playbook learning is not enough. `raptor` still never imports torch or trains in-process: `raptor train run` writes a standalone trainer script (`train/peft_trainer.py`) and launches it with a training Python (by default a dedicated venv under `train/venv`). The base `raptor` runtime and frozen binary remain pure stdlib; PyTorch, transformers, PEFT and bitsandbytes (~5 GB, more with CUDA PyTorch) exist only in that optional venv.

Pipeline:

1. **Journal** — `raptor run` (learning enabled) appends scored tasks to `learn/tasks.jsonl`, including the plain draft and whether the refined final replaced it.
2. **Export (`raptor learn export`)** — writes SFT rows `{"messages": [user, assistant]}` and DPO rows `{"prompt": [user], "chosen": final, "rejected": draft}`. Empty answers, refusals, tasks below `--min-score` (default `train.min_score` 50) and duplicate rows are skipped; a DPO pair is only written when the refined final beat the draft and the draft was not kept (`enhance` on). Rows are split by a deterministic hash into `*_train.jsonl` / `*_val.jsonl` (`--val-fraction`, default 0.1; when fewer than two rows exist there is no validation split), and held-out prompts go to `eval_prompts.jsonl` (up to 200). `--format sft|dpo|both` (default both), `--out DIR` (default `train/datasets/<stamp>/`); `meta.json` records counts and skip reasons. `raptor train run` needs an SFT file, so export at least SFT (or use the default `both`). DPO files are for external DPO trainers — the bundled trainer trains SFT only.
3. **Setup (`raptor train setup`)** — one-time creation of the optional trainer venv: `python -m venv <train.venv>` then pip installs `torch`, `transformers>=4.40`, `peft>=0.10`, `accelerate>=0.30`, `bitsandbytes>=0.43`, `safetensors`, `sentencepiece`, `protobuf`, `gguf` and `huggingface_hub`. `--dry-run` prints the commands and installs nothing. A plain `pip install torch` may fetch a CPU-only wheel; pass `--torch-index URL` (for example `https://download.pytorch.org/whl/cu124`) to install a CUDA build matching your driver/Python. Set `train.venv` to a roomy drive before setup if your system drive is small, or point `train.python` at an existing interpreter (no venv is created then). Logs go to `train/runs/setup-*.log`.
4. **Train, evaluate, convert (`raptor train run`)** —
   - **Dataset**: `--data DIR` (or any file inside it), otherwise the newest `train/datasets/*` containing `sft_train.jsonl`, otherwise an automatic export from the journal (`--min-score`, `--val-fraction`).
   - **Base model**: `--model` or `train.base_model` — a local Hugging Face safetensors folder (`config.json` + weights) or a Hugging Face hub id. GGUF files cannot be fine-tuned here.
   - **Trainer**: PEFT LoRA on all linear layers (defaults `lora_r` 16, `lora_alpha` 32, `lr` 0.0002, 3 epochs, `max_seq` 1024, batch 1 × 8 gradient accumulation, seed 42) with 4-bit nf4 QLoRA via bitsandbytes when CUDA is available; `--no-4bit` selects 16-bit LoRA instead. The loss is masked to answer tokens and the schedule is cosine. Output: `adapter_config.json` + `adapter_model.safetensors` under `train/adapters/<id>/`. `--merge` additionally saves merged HF weights in `merged/` (large). Without CUDA it falls back to CPU fp32, which is only useful for a tiny smoke test.
   - **Eval gate**: the trainer generates answers for the `eval_prompts.jsonl` prompts (up to `train.eval_prompts`, default 12; temperature 0.7, top-p 0.9, max 256 new tokens) with the base model and with the adapter, saving `eval_generations.json`. `score_eval` scores both sides with the same heuristic as `raptor learn`; the adapter is auto-activated only if `adapter_mean >= base_mean + train.min_gain` (default +1.0 quality point). Missing or unusable generations are a failed gate, not a pass.
   - **GGUF conversion**: `convert_lora_to_gguf.py` from llama.cpp turns the PEFT adapter into `adapter.gguf` so `llama-server --lora` can load it. The converter source is taken from `train/llama.cpp` (or `KTX_LLAMA_SRC`); on first use the llama.cpp master source archive is downloaded there (network needed once). A conversion failure is non-fatal: the adapter stays saved and evaluated but simply has no GGUF.
   - **Activation**: a passing adapter is recorded in `train/active.json` as `base-model family → adapter id` (for example `qwen25coder3b`, derived from the model folder/hub name up to its size token, matching GGUF names such as `Qwen2.5-Coder-3B-Instruct-Q4_K_M.gguf`).
5. **Use / detach** — when `raptor serve` or `raptor run` (if it has to start a server) launches `llama-server` for a matching model, the active adapter's `adapter.gguf` is passed as `--lora <file>`; `--no-lora` opts out and `--lora FILE` names one explicitly. `raptor train off [ID]` detaches (one adapter or all) instantly, and the base model files are never modified. `raptor train remove ID --yes` deletes the adapter directory.

```bash
raptor config --set train.venv=D:/ktx-train-venv          # optional: keep ~5 GB+ off a small system drive
raptor learn export --out D:/ktx-data/run1                # SFT + DPO JSONL + eval prompts from the journal
raptor learn export --format sft --min-score 60           # defaults to train/datasets/<stamp>/
raptor train setup --dry-run                              # show the venv / pip commands
raptor train setup --torch-index https://download.pytorch.org/whl/cu124
raptor train run --model "D:/models/Qwen2.5-Coder-3B-Instruct" --dry-run   # plan + exact trainer command
raptor train run --model "D:/models/Qwen2.5-Coder-3B-Instruct"             # train, gate, convert, activate on pass
raptor train run --data D:/ktx-data/run1 --epochs 2 --lora-r 8 --min-gain 1.5
raptor train list                                         # adapters, eval delta, gate pass/fail, GGUF, ACTIVE
raptor train status                                       # runtime, active mappings, latest adapter, files
raptor train use <id> [--force] [--min-gain N]            # check the saved gate and activate (or force)
raptor train eval [<id>]                                  # rescore saved generations with the current scorer
raptor train off [<id>]                                   # detach one adapter, or all (base model untouched)
raptor train remove <id> --yes                            # delete adapter files (asks for --yes)
raptor train explain                                      # short self-description
```

`raptor train run` never installs packages; if no trainer Python exists it fails at stage `setup` with the hint `raptor train setup`. `raptor train use` reads the saved eval: it refuses with `no_eval` when there are no generations or `failed` when the delta is below `min_gain`, unless `--force` is given. `raptor train eval` rewrites `eval_scores.json` and `meta.json` with today's scorer; re-run `raptor train use <id>` afterwards.

Files under `~/.raptor/train/` (or `RAPTOR_HOME`): `datasets/<stamp>/` (`sft_{train,val}.jsonl`, `dpo_{train,val}.jsonl`, `eval_prompts.jsonl`, `meta.json`), `adapters/<id>/` (`adapter_config.json`, `adapter_model.safetensors`, `meta.json`, `result.json`, `eval_generations.json`, `eval_scores.json`, `adapter.gguf`, optional `merged/`), `active.json` (family → adapter id), `peft_trainer.py`, `runs/*.log`, `llama.cpp/`.

Config (`train`): `venv` `""` (empty = `<home>/train/venv`), `python` `""` (existing interpreter; skips the venv), `base_model` `""` (default `--model`), `backend` `"peft"` (only supported backend), `epochs` 3 (1–50), `lora_r` 16 (1–256), `lora_alpha` 32 (1–512), `lr` 0.0002 (1e-7–0.1), `max_seq` 1024 (128–65536), `batch` 1 (1–64), `grad_accum` 8 (1–256), `min_score` 50 (0–100), `val_fraction` 0.1 (0–0.5), `min_gain` 1.0 (0–100), `eval_prompts` 12 (1–200), `load_in_4bit` true, `seed` 42, `merge` false. Example: `raptor config --set train.epochs=2 --set train.load_in_4bit=false`. `raptor report` includes a `training` summary, the HTML report a "Fine-tuning adapters" section, and the dashboard exposes `GET /api/train`.

Honest limits: the test suite stubs the trainer subprocess — no real GPU training was executed as part of it. Real fine-tuning needs a CUDA PyTorch install in the trainer venv (see `--torch-index`), a locally available Hugging Face base model (or hub access) and enough VRAM/disk; CPU fp32 training is only a smoke test. The bundled trainer is SFT + LoRA only (no DPO loss, no full fine-tuning, only backend `peft`), and DPO export is provided for external trainers. The eval gate is a heuristic guardrail scored on a handful of prompts (possibly in-domain when the journal is tiny), not a guarantee of quality — inspect `eval_generations.json` / `eval_scores.json` and keep `raptor train off` handy. GGUF conversion depends on llama.cpp's converter supporting the architecture and needs one network download unless `KTX_LLAMA_SRC` points at a checkout. `llama-server` must support `--lora` for the model architecture; an adapter without `adapter.gguf` can be active in `active.json` but will not be attached. Nothing here modifies the base model or `tools/kinetrex/`.

## Report (`raptor report`)

`build_report` collects the current profile (OS, CPU, RAM, swap, GPU, disk kind/free space), settings, every model with its plan (speed source, measured data, placement, flags), stored benchmarks, the last disk probe, server status, the self-learning summary (`learning`: version, skills, tasks, smart rate, baseline, gain, enabled, revert hint), the fine-tuning summary (`training`: adapters, active mappings, latest adapter with eval delta/pass, trainer runtime ready, revert hint) and doctor findings (quick by default; `--full` adds recommendation checks, `--no-doctor` skips them). `render_html` produces one self-contained HTML document: inline CSS only, no scripts, no external fonts/images, all dynamic text HTML-escaped. `--json` or `--out file.json` writes the raw JSON instead. Default output: `./raptor-report-<YYYYMMDD-HHMMSS>.html`; `--json` prints just the written path.

## How the planner decides

For each chat model at the requested context (`ctx`) and KV type (`kv`):

1. **VRAM budget** — GPU VRAM × 0.93, minus a fixed driver/desktop reserve, minus KV cache (layers × KV heads × (head dims) × ctx × bytes/element × 2 × `parallel`) and a small activation buffer.
2. **Weights placement**
   - `gpu` — weights + KV fit in VRAM.
   - `hybrid` — weights split between VRAM and system RAM budget.
   - `mmap` — weights exceed VRAM + RAM budget; remainder is streamed from disk with mmap (`--load-mode mmap`).
   - `cpu` — no usable GPU, model fits in RAM.
   - `runner` — non-LLM generators (image/video) that need their own runtime.
   - `companion` — helper files (mmproj projectors, VAE, text encoders, LoRAs, drafters, duplicates) that are not standalone chat models.
   - `unsupported` — e.g. NVFP4 weights on non-Blackwell GPUs, or a modality this tool cannot launch.
3. **RAM budget** — `min(available RAM, total RAM × 0.6)` minus a reserve (default 2560 MiB, configurable `ram.reserve_mib`), minus the resident GPU-working-set estimate.
4. **Context** — requested `ctx` is reduced to fit if necessary; `ctx_gpu_fits` lists the tested contexts that fit entirely in VRAM; KV-cache size scales with `parallel`.
5. **Flags** — emits `-ngl`, `-c`, `-fa on`, `-ctk/-ctv`, `--n-cpu-moe N` for MoE hybrid/mmap, `--load-mode mmap` for mmap.
6. **Speed estimate** — memory-bandwidth bound: `min(weights bytes actually touched per token / effective bandwidth)` across GPU/RAM/disk tiers, plus token overhead, with dense spills penalised harder than MoE active-expert spills. Reported as a low–high range.
7. **Measured overrides** — if `benchmarks.json` has a record for this model at a nearby context and the same KV type, the speed range and label are replaced by the measurement (`speed_source="measured"`). If `diskprobe.json` has a recent probe for the model volume, its sequential read speed replaces the disk-kind table for mmap models (`disk_source="measured"`).

Disk tier fallback (when no probe exists): `NVMe` 2.6 GB/s, `USB-NVMe` 0.4, `SSD` 0.9, `USB-SSD` 0.4, `HDD`/`USB-HDD` 0.12, unknown 1.0 GB/s (sequential reference numbers; the estimator applies its own efficiency factor). A measured probe is always preferred when present and fresh (30 days).

These are planning aids. Real throughput depends on engine build, drivers, quant kernels and the prompt.

## RAM tooling

| Mode | Windows | Linux | macOS |
|---|---|---|---|
| `status`, `top`, `plan`, `log` | psutil + upstream `kt_ram` planning | `/proc/meminfo` + `/proc/<pid>/status` | `vm_stat` + `top`/`ps` |
| `clean` (safe) | upstream `kt_ram.safe_clean` via `EmptyWorkingSet` on your own apps | flushes dirty pages with `sync` and lists candidates; the kernel already reclaims file-backed pages itself | `sync` + advisory; no privileged purge |
| `clean --full` / `--deep` | runs upstream `kt_ram.smart_clean` / `full_clean` (UAC elevation when needed; Empty Standby List / page-cache purge as available) | still only `sync` unless `--deep` is run as root, where `--deep` writes `3` to `/proc/sys/vm/drop_caches` (page cache + reclaimable slab); run `sudo raptor ram clean --deep` | not supported (reports only) |

Safety rules (safe mode): the current process and its ancestors (shell/terminal), any running `llama-*` model server and its children, the foreground app, system processes (the upstream `NEVER` list), processes owned by another user, and names listed in `ram.allow` (config) are never touched; processes with a working set below `--min-mib` (default 16 MiB) are skipped. Windows uses `EmptyWorkingSet`, so pages move to standby and return on demand — nothing is killed. `raptor serve` / `raptor chat` / `raptor run` run a silent safe clean before launching the server unless `--no-free-ram` / `free_ram_on_launch=false`. Every clean appends a JSONL record to `~/.raptor/results/ram-clean.jsonl` (or `results_dir`). On Windows and Linux the kernel reclaims standby/page cache on demand, so a "small gain" note is normal.

## Doctor

`raptor doctor` runs ~20 checks grouped as Runtime, Hardware, Memory, GPU, Storage, Engine, Models, Network, Power, Configuration and Recommendation. Every finding has a severity (`ok`, `info`, `warn`, `fail`), a detail line and a suggested fix. Exit codes: `0` all good, `1` at least one failure, `2` warnings when `--strict` is given (failures still return `1`).

Checks include: Python version and optional packages, administrator/root status, config validity, CPU (threads, AVX2), RAM thresholds (under 7.5 GB fail, under 15 GB warn; free RAM vs reserve), page file/swap, GPU presence and NVIDIA driver age, VRAM vs RAM balance, model-disk kind and free space (USB or HDD with oversized models adds a warning), engine discovery and a `--list-devices` run, model counts / zero-byte / corrupt GGUF / orphan projectors, `port` and `dashboard_port` (a port used by this dashboard or the managed server counts as OK), Windows power plan / laptop battery, and which models are likely to thrash VRAM+RAM.

`--disk` adds a Storage finding from `diskbench.measure` on the model disk: sequential and random read throughput, GB/s conversion, the saved probe path, and a warning when sequential throughput is below 120 MB/s (with a note to prefer GPU/hybrid placement or a local SSD). `--disk-mb N` sets the test file size (default 64). Quick mode skips recommendations; `--disk` works with or without `--quick`.

## Dashboard and API (`raptor dashboard`)

Binds to `127.0.0.1:8095` by default (`dashboard_port`). No third-party dependencies.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | `MODEL-ATLAS.html` when found, otherwise the built-in console |
| `/atlas` | GET | `MODEL-ATLAS.html` (404 with a hint if missing) |
| `/console` | GET | Built-in live control panel (hardware, RAM, models table, doctor, server) with the RAPTOR pixel-skull header |
| `/favicon.ico`, `/favicon.svg` | GET | Mini pixel-skull tile (SVG), also linked from `/console` and reports |
| `/logo.svg` | GET | Big pixel-skull tile (SVG, 256-unit rounded tile with ember glow) |
| `/api/health` | GET | `{ok, app: "raptor", version, name, tagline}` |
| `/api/brand` | GET | Brand facts: name, tagline, descriptor, legacy name, upstream, mascot, palette |
| `/api/status` | GET | Hardware, RAM breakdown, pool budget, top processes, server status, model count |
| `/api/models?ctx=8192&kv=q8` | GET | Scanned models with planner fields, including `speed_source` (`estimate` or `measured`) and `measured` |
| `/api/doctor?quick=1&disk=1` | GET | Doctor report (`quick` skips recommendation checks, `disk=1` measures the model disk) |
| `/api/ram` | GET | RAM status, safe-clean plan, top processes, last clean log |
| `/api/ram/clean` | POST | `{dry_run: true}` preview; `{dry_run: false}` safe clean. Never elevates |
| `/api/server` | GET | Managed server status (never includes the API key) |
| `/api/learn` | GET | Self-learning status: playbook version, skills, smart rate, switches, task count, files |
| `/api/train` | GET | Fine-tuning status: adapters, active family → adapter mappings, latest adapter (eval delta, gate, GGUF, activation), trainer runtime, files |
| `/api/server/start` | POST | `{model, ctx, kv, port?}` — resolves the model and starts `llama-server` in the background with the configured parallel/jinja/vision settings |
| `/api/server/stop` | POST | Stops the managed server |
| `/api/chat` | POST | Proxies `messages` (and optional `max_tokens`, `temperature`, …) to the running server's `/v1/chat/completions` |

CORS is permissive for GET (so `MODEL-ATLAS.html` opened from `file://` can read status). POST requests from non-local `Origin` headers are rejected with 403. The API never self-elevates. State files: `~/.raptor/server.json`, `serve.key`, `benchmarks.json`, `diskprobe.json`; logs: `~/.raptor/logs/server-<port>.log`.

### Live model atlas

`MODEL-ATLAS.html` includes a self-contained "RAPTOR live" bridge at the end of the file. It tries `GET http://127.0.0.1:8095/api/health` with a short timeout:

- If the dashboard is running, a small pill appears bottom-right. Expanding it shows GPU, RAM bar, pool budget, server state, and buttons for **Preview RAM clean**, **Clean RAM (safe)**, **Doctor**, plus a link to `/console`.
- If the dashboard is not running, the fetch is retried quietly every 30 s and the atlas behaves exactly as before, fully offline.
- Inside sandboxed previews whose Content Security Policy blocks `connect-src`, the bridge detects `securitypolicyviolation` and stops trying, leaving the page untouched.
- Override the API location with `?api=http://host:port` or `window.KTX_API`.

## Configuration and environment

Config file: `~/.raptor/config.json` (override the folder with `RAPTOR_HOME`). Manage with `raptor config --set key=value ...`; unknown keys are preserved and invalid values fall back to defaults with a warning.

| Key | Default | Notes |
|---|---|---|
| `model` | `""` | Preferred default model (substring/id/path); empty = auto pick |
| `kv` | `q8` | `f16`, `q8`, `lowloss` (maps to q8_0), `q4` |
| `ctx` | `8192` | Requested context (>= 512) |
| `host` / `port` | `127.0.0.1` / `8080` | `llama-server` bind address |
| `parallel` | `1` | `llama-server --parallel` slots (1–64); KV-cache estimate multiplies by this |
| `jinja` | `true` | Pass `--jinja` to `llama-server` |
| `vision` | `true` | Auto-pair `mmproj*.gguf` for vision-capable plans |
| `free_ram_on_launch` | `true` | Run a silent safe RAM clean before `serve`/`chat`/`run` start a server |
| `dashboard_port` | `8095` | Web console / API port |
| `engine_dir` | `""` | Force an engine folder |
| `model_roots` | `[]` | Extra directories to scan for models (merged with env/workspace discovery) |
| `atlas` | `""` | Path to `MODEL-ATLAS.html`; empty = auto-discover (cwd, repo, home, `RAPTOR_ATLAS`) |
| `results_dir` | `""` | RAM log directory; empty = `<home>/results` |
| `image` | `{max_side: 768, reader: auto}` | Upstream chat image settings passed to the TUI (`reader`: `auto`, `ocr`, or `vision`) |
| `ram.reserve_mib` | `2560` | RAM kept free for the OS/desktop |
| `ram.allow` | `[]` | Process names never trimmed |
| `ui.mode` | `auto` | Passed to the upstream chat UI (`auto`, or via `KT_UI`) |
| `layout` | `auto` | `auto`, `fast`, `strict` for the chat UI |
| `search`, `think` | — | Search-provider and thinking-budget settings passed through to the upstream UI |
| `learn.enabled` / `learn.inject` / `learn.enhance` / `learn.reflect` | `true` | Self-learning harness switches: learn on `raptor run`, inject skills into prompts, draft → refined final pass, ask for a reflection lesson |
| `learn.max_skills` | `24` | Maximum skills kept in the playbook (1–200); weakest pruned |
| `learn.max_prompt_chars` | `1400` | Character budget for the injected playbook block (200–8000) |
| `learn.rate_window` | `20` | Rolling window for the smart rate (3–200) |
| `train.venv` / `train.python` | `""` / `""` | Optional trainer environment: venv directory (empty = `<home>/train/venv`) or an existing Python interpreter (skips venv creation) |
| `train.base_model` | `""` | Default base model for `raptor train run`: local Hugging Face safetensors folder or hub id |
| `train.backend` | `peft` | Trainer backend; only `peft` (embedded LoRA/QLoRA script) is supported |
| `train.epochs` / `train.lora_r` / `train.lora_alpha` | `3` / `16` / `32` | Training epochs (1–50), LoRA rank (1–256), LoRA alpha (1–512) |
| `train.lr` / `train.max_seq` / `train.seed` | `0.0002` / `1024` / `42` | Learning rate (1e-7–0.1), max sequence length (128–65536), random seed |
| `train.batch` / `train.grad_accum` | `1` / `8` | Per-device batch (1–64) × gradient accumulation (1–256) |
| `train.min_score` / `train.val_fraction` | `50` / `0.1` | Export threshold for task quality (0–100) and deterministic validation split (0–0.5) |
| `train.min_gain` / `train.eval_prompts` | `1.0` / `12` | Eval gate: required adapter quality delta over base (0–100) and held-out prompts compared (1–200) |
| `train.load_in_4bit` / `train.merge` | `true` / `false` | 4-bit QLoRA via bitsandbytes on CUDA (false = 16-bit LoRA) / also save merged HF weights under `adapters/<id>/merged` |

Environment: `RAPTOR_ENGINE_DIR`, `RAPTOR_MODELS_DIR`, `RAPTOR_MODELS_EXTRA` (path-separated), `KTX_CTX`, `KTX_KV`, `RAPTOR_PORT`, `RAPTOR_HOME`, `RAPTOR_ATLAS`, `KTX_API` (atlas bridge), `RAPTOR_HF_ENDPOINT` (Hugging Face base URL), `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` / `HUGGINGFACE_TOKEN` (download tokens), `KTX_LLAMA_SRC` (existing llama.cpp checkout for `convert_lora_to_gguf.py`), `SOURCE_DATE_EPOCH` (reproducible package builds), `NO_COLOR`. Upstream UI variables (`KT_UI`, etc.) are honoured by `raptor chat`.

Model discovery order: `--models-dir` (API) → `RAPTOR_MODELS_DIR` → `./local-models` walking up from cwd → `<home>/models`; plus `RAPTOR_MODELS_EXTRA`, `model_roots` from config, and sibling workspace folders (`agentic-coding`, `coding`, `cybersecurity`, `general-and-summarization`, `image`, `video`, `sound`, `qwen4-bundle`) when present. Zero-byte files and `blobs`/`refs` cache folders are ignored; multi-shard files are grouped; safetensors folders are summarised as one entry. Scan results are cached under the raptor home.

Engine discovery order: `engine_dir`/`RAPTOR_ENGINE_DIR` → `<nearest>/engines/*` (walking up from cwd, repo, and the models folder) → `<repo>/engines`, `<repo>/bin` → `PATH` → user install locations (`%LOCALAPPDATA%\Programs\KineT-rex`, `~/.kinetrex`, `~/.local/share/kinetrex`, `/opt/kinetrex`). The first engine with `llama-server` wins; `raptor bench` and `raptor qualify` look for `llama-bench` inside that same engine folder (point `engine_dir` at an engine that ships both).

## Brand and mascot

RAPTOR's mascot is an original 8-bit pixel flaming skull (Ghost Rider-style fire crown, glowing amber eye sockets, fanged jaw) drawn on character grids in `raptor/brand.py`:

- **Big sprite** `SKULL_ROWS` (24×28) — dashboard/report logo tile, identity icon and banner.
- **Mini sprite** `SKULL_MINI_ROWS` (12×15) — favicon (`/favicon.svg`, `<link rel="icon">` data URI in reports).
- **Palette** `PIXEL` (`Y` glow, `A` amber, `O` ember, `R` red tips, `B` bone, `S`/`T` bone shadows, `K` sockets) and UI palette `COLORS` (also exposed as `css_vars()` / `/api/brand`).

The runtime renders the sprites as crisp-edge SVG (`shape-rendering="crispEdges"`, horizontal runs merged into `<rect>`s) using only the standard library, so the console, reports and favicons share one source of truth and need no asset files. Static art for docs and the Windows executable icon lives in [branding/](./branding/README.md) and is regenerated with Pillow at build time (`python branding/build_brand.py`); `branding/raptor-icon.ico` is embedded into `dist/raptor.exe` by `packaging/raptor.spec`. See [branding/README.md](./branding/README.md) for every output and the palette table.

Identity facts: `brand.NAME = "RAPTOR"`, `brand.TAGLINE = "Local inference, evolved."`, `brand.APP = "raptor"` (health/status/report `app` field), `brand.LEGACY_NAME = "KineT-rex Super"`. The `raptor` command, Python package `raptor`, `~/.raptor` state folder and `RAPTOR_HOME` keep their names; attribution to upstream KineT-rex (Apache-2.0, Blaze-Workshop) is unchanged.

## Upstream compatibility

- `tools/kinetrex/` is unmodified upstream code (Apache-2.0); see `LICENSE` and `packaging/THIRD_PARTY_NOTICES.md`.
- `raptor chat` loads those modules and instantiates `kt_chat.Chat` against the managed server with the upstream keyword arguments (model list/loaders, KV context fitting, RAM settings, thinking/search/autosave toggles, layout, mouse, fullscreen).
- Upstream's `kt_ram` is used on Windows by `raptor ram`.
- Upstream `config.toml` settings are not read by `raptor`; `raptor` keeps its own JSON config.
- `raptor pull` covers the upstream catalog/download workflow with local presets, any Hugging Face GGUF repo, resume and SHA-256 verification. The closed-runtime `.ktpack` pack/unpack format is intentionally **not** reimplemented (it targets a closed binary; only plain GGUF/safetensors models are handled).
- `raptor serve` exposes equivalent flags to upstream `kinetrex serve` (`--ctx`, `--port`, `--host`, `--parallel`, `--jinja`, `--mmproj`, `--embeddings`, `--auth`, `--dry-run`/`--print-only`, `--wait`) and prints the plan before launching.

## Limitations and notes

- Speed and fit numbers are estimates from a transparent model unless marked `measured` (via `raptor bench` / `raptor qualify` / `doctor --disk`); even measured `llama-bench` numbers are a single-model, single-quant snapshot.
- `llama-server` may disable Flash Attention for some architectures on some backends (for example Vulkan with fused MoE operations). Neither the estimator nor `llama-bench -fa on` necessarily reflects that kernel-level fallback.
- NVFP4 checkpoints need a Blackwell-class GPU; on an RTX 3060 the planner marks them `unsupported`.
- Streaming weights from a USB-bridged SSD or HDD is slow; `raptor doctor` warns when oversized models live on such a disk, and `raptor doctor --disk` measures the real bandwidth.
- `raptor ram clean --full/--deep` requires elevation; the dashboard API intentionally exposes only safe mode.
- `raptor dedupe --apply` only hardlinks files on the same volume and never removes the kept copy; cross-volume duplicates are reported as skipped. `raptor gc` and `raptor dedupe` are dry runs unless `--apply` is passed.
- `raptor pull` depends on the public Hugging Face API and on each repo's actual file names; presets are resolved via glob patterns at run time and can fail if an upstream repo is renamed or gated. Gated repos need `--token` / `HF_TOKEN`.
- Linux support is implemented from kernel interfaces (`/proc`, `/sys`) and covered by unit tests; the Linux binary and `.deb` / Arch / RPM / tarball packages are built in CI. The pure-Python package builders (deb `ar` archive, Arch `.pkg.tar.*`, portable tarball) are unit-tested on Windows too, but `rpmbuild`/`dpkg-deb`/`makepkg` installation was not available on the development machine, so package installation itself is validated by CI rather than locally.
- `raptor serve` and `raptor chat` need an actual `llama-server` binary and enough memory for the model you pick. Starting a 25 GB model on a 12 GB GPU + 16 GB RAM machine will work only through slow mmap paging.
- `raptor bench`/`raptor qualify` need `llama-bench` in the selected engine folder; a different engine without it fails with a clear message.
- `raptor learn` is a prompt/playbook + evaluation harness, not training: weights never change, the quality score is heuristic, and enhancement/reflection add two model calls per `raptor run`. `learn/tasks.jsonl` grows with every learned task (it is plain JSONL; trim it if you want).
- `raptor train` is optional and never bundled into the base runtime: real training requires installing PyTorch/transformers/PEFT/bitsandbytes into a separate trainer venv (`raptor train setup`, ~5 GB, more for CUDA PyTorch) and a Hugging Face safetensors base model. The included test suite stubs the trainer subprocess and does not run real GPU training. The bundled trainer does SFT LoRA/QLoRA only; DPO JSONL is exported for external trainers. The eval gate compares a small set of held-out prompts using the heuristic scorer, so treat it as a guardrail, not proof of quality. GGUF conversion uses llama.cpp's `convert_lora_to_gguf.py` (auto-downloaded once) and requires `llama-server --lora` support for the architecture.

## License

Apache-2.0 for the open layer, including all new `raptor/` code. Upstream files retain their original license and notices. See `LICENSE`, `packaging/THIRD_PARTY_NOTICES.md`, and `packaging/LICENSE-BINARY.txt` (upstream binary notice, shipped for reference with the upstream files).
