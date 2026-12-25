# Changelog

All notable changes to the KineT-rex Super (`ktx`) layer are listed here. Upstream KineT-rex changes come from [Blaze-Workshop/KineT-rex](https://github.com/Blaze-Workshop/KineT-rex).

## 2.2.0 — 2026-12-25

Self-learning harness (`ktx learn`) on top of 2.1.0: every `ktx run` task is scored, optionally rewritten into a stronger final answer, reflected on for one reusable lesson, stored in a versioned prompt playbook and fed back into later prompts — with before/after output and one-command revert. No model weights are trained and upstream `tools/kinetrex/` stays unmodified.

### Added

- **`ktx/learn.py`** — stdlib-only harness:
  - `score_answer(text, prompt, finish_reason)` heuristic quality 0–100 with transparent signals (coverage/presence 30, structure 15, lexical diversity 15, prompt-keyword relevance 20, directness/non-refusal 20; penalties for truncation, repeated sentences, word loops, prompt echoing, abrupt end). CJK-aware tokens.
  - Versioned playbook (`learn/playbook.json` + `learn/history/NNNN.json` for every version): skills with `id`, `name`, `instruction`, `tags`, `confidence`, `source`, `hits`, `uses`.
  - `add_skill` / `teach` (reinforce a similar skill at Jaccard ≥ 0.7 or same name, else add; prune weakest above `max_skills`, never the lesson just learned), `forget`, `undo`, `revert <version>`, `reset`, `train` (offline merge of near-duplicates / prune / refresh stats, `--dry-run`), `diff_skills` before/after, `history_list`.
  - Reflection: `ask_reflection` posts a strict-JSON critique prompt through `run.post_chat`; `parse_reflection` handles fenced or prose-wrapped JSON and `keep:false`; `heuristic_lesson` derives a deterministic lesson from poor quality signals when the model returns no JSON or the call fails.
  - Injection/enhancement: `select_skills` / `system_for` / `refine_system` append a `## Learned playbook (vN)` block (and polish directive for the rewrite) inside `learn.max_prompt_chars` / `learn.max_skills`; `finish_task` records the task, updates hits/uses and the rolling smart rate (window `learn.rate_window`, baseline = first five tasks), and commits a new version only when a skill is added.
- **`ktx run`** now learns by default: plain draft ("before") → refined final ("after", playbook-injected, lower temperature, higher score wins; `kept_draft` if the rewrite is worse) → reflection lesson → playbook update → journal. Prints a dim footer (`ktx learn · quality 58.0 → 74.0 (+16.0) · smart rate 61.2 → 63.5 (+2.3) · playbook v2 → v3 (+1 skill: …) · undo: ktx learn undo`); `--json` gains a `learning` object (`before`, `after`, `quality`, `lesson`, `change`, `task`, `revert`). New flags: `--no-learn`, `--enhance` / `--no-enhance`, `--no-reflect`, `--explain`. Reflection runs before a `--auto-stop` server is stopped; a reflection failure never fails the run.
- **`ktx learn`** CLI (`status`, `explain`, `history`/`log`, `show [V]`, `diff [FROM [TO]]` / `--from`/`--to`, `skills`, `teach TEXT [--name] [--tag] [--confidence]`, `forget SKILL`, `undo`, `revert V`, `reset --yes`, `train [--dry-run]`, `enable`, `disable`; all with `--json`).
- **Config `learn` block** (validated with warnings): `enabled`, `inject`, `enhance`, `reflect` (all true), `max_skills` 24 (1–200), `max_prompt_chars` 1400 (200–8000), `rate_window` 20 (3–200).
- **Report + dashboard**: `report.build_report` adds a `learning` summary and the HTML report a "Self-learning playbook" line; `GET /api/learn` on `ktx dashboard` returns `learn.status_dict`.
- **Tests**: `ktx/tests/test_learn.py` (16 tests) — scorer, smart-rate window, reflection parsing + heuristic, playbook lifecycle (teach/reinforce/forget/undo/revert/reset/history), budget/pruning, train merge + dry-run, `finish_task`, config validation, `ktx run` end-to-end against a local chat stub (draft → refine → reflect, injection on the next task, footer, undo), draft kept when the rewrite is worse, `--no-learn` / `--no-enhance` / `--no-reflect` / disabled config, reflection failure fallback, `ktx learn` CLI actions, report + `/api/learn`. Full suite: **57 passed** (~17 s).

### Changed

- Version bumped to **2.2.0** (`ktx/__init__.py`, `pyproject.toml`, `KTX_README.md`, `README.md`, `docs/BUILD.md`, man page, PKGBUILD/.SRCINFO, RPM spec, mkpkg example).
- Man page (`packaging/man/ktx.1`) and bash/zsh/fish completions document `ktx learn` and the new `run` flags.
- `README.md` fork note and `KTX_README.md` (new "Self-learning harness" section, command table row, config keys, `/api/learn`, limitations, honest note that no weights are trained).

## 2.1.0 — 2026-12-25

Parity with upstream KineT-rex's user-facing workflows (serve/chat flags, model pull + presets, `--jinja`, auto `mmproj`, API-key auth) plus measured tooling and Linux packaging. Upstream `tools/kinetrex/` is still unmodified.

### Added

- **Measured benchmarks feed the planner** (`ktx/benchstore.py`, `ktx bench`, `ktx qualify`): runs the local engine's real `llama-bench` (`-ngl <planned> -fa on -p N -n N -r R -o json`; JSON/CSV/markdown parsing) and stores results in `~/.kinetrex-super/benchmarks.json` keyed by model id, KV type and context. `plan_model` replaces its analytical speed range with the nearest matching measurement (`speed_source="measured"`, label `"<tg> tok/s measured · prompt <pp> t/s"`, `plan["measured"]`). `--no-save` keeps `bench` ephemeral; `--dry-run` prints the bench command.
- **Measured disk speed** (`ktx/diskbench.py`, `ktx doctor --disk [--disk-mb N]`): writes and deletes a temporary file in the model folder, measures sequential/random read throughput (unbuffered on Windows, `posix_fadvise` on Linux), stores `diskprobe.json`, reports a warning below 120 MB/s, and feeds the planner's disk tier. `/api/doctor?disk=1` exposes it; the doctor text check is covered by tests.
- **Model catalog and downloads** (`ktx/pull.py`, `ktx pull`): nine curated presets (`qwen2.5-0.5b`, `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`, `qwen2.5-vl-3b`, `nomic-embed`, `qwen3-coder-30b`, `gpt-oss-20b`, `devstral-small`) or any Hugging Face `owner/repo`; resolves the repo tree, matches GGUF presets/`--file`/`--include`, downloads with `.part` resume (`Range`), verifies LFS SHA-256 (deleting bad files, keeping partials), skips already-identical files, writes `ktx-pull.json`, supports `--dry-run`, `--revision`, `--token`/`HF_TOKEN`, gated-repo messages and `KTX_HF_ENDPOINT`. `ktx models --all` lists presets with installed status.
- **Model store maintenance** (`ktx/store.py`): `ktx verify [--hash]` (GGUF header, safetensors header, shards, zero-byte files, manifest sizes, optional full SHA-256 vs `ktx-pull.json`), `ktx dedupe [--apply] [--deep]` (size + sampled fingerprint or full SHA-256, same-volume hardlink replacement, dry run by default), `ktx gc [--apply] [--days N]` (stale `.part`, `.ktxlink.tmp`, old logs, temp files), `ktx space` (per-root footprint, drive free, duplicate reclaim potential).
- **One-shot prompts** (`ktx/run.py`, `ktx run`): builds a chat-completion payload (system prompt, images as data URIs, `enable_thinking=false` unless `--think`), strips `think` blocks from `content` unless `--think`, starts the planned server if needed (stopping a different model on the same port), supports `--attach-server`, `--no-start`, `--auto-stop`, `--json`, timeouts and stdin prompts.
- **Self-contained report** (`ktx/report.py`, `ktx report`): HTML (inline CSS, no scripts or external assets, escaped text) or JSON with hardware, settings, per-model plans, benchmarks, disk probe, server state and doctor findings. `--json`/`.json` output, `--out PATH`, `--open`, `--no-doctor`, `--full`.
- **Serve enhancements** (`ktx/server.py`, `ktx serve`): `--auth [KEY]` with saved `serve.key` (auto-created, `--new-key` rotation), `--api-key`, `--parallel N` (KV estimate scales with slots), `--mmproj FILE`, `--vision/--no-vision`, auto-pairing `mmproj*.gguf` via `ktx/roles.py`, `--embeddings` (auto for embedding models), `--jinja/--no-jinja`, `--no-free-ram`. `serve`/`chat`/`run` run a silent safe RAM clean before starting and record `ram_clean` in state. Health failures are classified (`diagnose_failure`) and retried by dropping an unsupported flag, scaling GPU layers ×0.7, then context ×0.75; attempts are stored under `recovery`.
- **Full chat wiring** (`ktx chat`): passes the complete upstream `Chat` keyword set — model list (`model_list` with tier/size/speed), `model_loader`, KV loader with per-KV max-context that fits (`_ctx_fits`), vision loader + projector pairing, RAM config, thinking/search/autosave/deep/mouse/layout settings, `--plain`, `--inline`, `--no-anim`, `--no-mouse`, `--session`, `--show-thinking`/`--hide-thinking`, `--offline`/`--no-search`, `--no-save`, `--deep`, `--attach [PORT]`, `--no-vision`, `--no-free-ram`. `Ctrl+C` exits cleanly; `--auto-stop` stops only a server the chat started.
- **Config keys**: `parallel` (1–64, default 1), `jinja` (true), `vision` (true), `free_ram_on_launch` (true), `image` (`{max_side: 768, reader: auto}`), with validation and fallbacks. Dashboard `/api/models` and `/api/server/start` now use `plan_model` (measured data) and the configured parallel setting.
- **Linux packaging**: `packaging/linux/mkpkg.py` (pure-Python `.deb` via `ar` + control/data tar.gz + md5sums; Arch `.pkg.tar.zst` via `zstd`, falling back to `.xz`; portable `ktx-<ver>-linux-x64.tar.gz`), `build-packages.sh` (deb/Arch/tarball + RPM via `rpmbuild` when present), `PKGBUILD` + `.SRCINFO`, `kinetrex-super.spec`, systemd **user** unit `kinetrex-super.service` (dashboard on 127.0.0.1:8095), man page `ktx.1`, and bash/zsh/fish completions. CI's Linux build job runs the packagers and uploads `ktx-linux-packages`; the release job attaches them.
- **Tests**: `ktx/tests/test_extras.py` (15 tests) covering benchmark parsing/persistence/planner override, disk probe measurement + planner disk lookup, mmproj pairing, server flags/diagnosis/key management/free-RAM clean/status redaction, pull via a local Hugging Face HTTP stub (tree, plan, resume via Range, SHA-256 mismatch, tokens, presets, explicit files), verify/dedupe/gc/space, run payload/strip_think/post_chat + CLI against a stub, report build/escaping, doctor `--disk`, new CLI parser options, and the deb/Arch/tarball builders (ar layout, control fields, file modes, `.PKGINFO`, tarball contents).

### Changed

- Version bumped to **2.1.0** (`ktx/__init__.py`, `pyproject.toml`, docs, man page, packaging).
- `ktx doctor` accepts `--disk`/`--disk-mb`; `ktx models` accepts `--all`; `ktx serve` and `ktx chat` gained the flags listed above. Dry-run `serve` prints the resolved API key and its saved path.
- `ktx serve` always emits `--parallel`, adds `--jinja` by default, adds `--embeddings` for embedding models and `-ngl 0` for CPU/unsupported plans, and uses `--load-mode mmap` for mmap plans.
- Planner: `plan_for_model` accepts `parallel`, `disk_bw_gbs` and `measured`; new `plan_model` wraps it with `benchmarks.json`/`diskprobe.json` lookups; `plan["parallel"]`, `plan["measured"]`, `plan["speed_source"]` added. `--ctx` fitting multiplies KV by parallel slots.
- `ktx chat` treats a non-TTY or `--plain`/`--inline` invocation as non-fullscreen, keeps the saved layout, and reports chat errors without a traceback.
- README, `KTX_README.md`, `docs/BUILD.md`, man page and completions document the new commands and packaging.

### Fixed

- `ktx verify` reads the safetensors header inside the open file handle (previously raised "read of closed file" for real model files).
- `ktx dedupe --apply` reports already-linked duplicates as `linked` without rewriting them.
- Server state no longer exposes the API key through `status()`; only `api_key_set` is reported.

### Verification notes

- 40/40 unit tests pass on Windows with Python 3.11.0 (25 existing + 15 new).
- Real-model checks on the reference machine: `ktx verify` → 43/43 ok; `ktx verify --hash` not run on the full 219.8 GB library; `ktx space`, `ktx gc` (no candidates), `ktx report` (HTML ~ escaped, JSON build), `ktx doctor --quick --json` (0 fail / 0 warn), `ktx serve --dry-run --auth --parallel 2` (saved key, `--jinja`, `--parallel`), `ktx qualify --dry-run` (llama-bench command), `ktx pull --list`.
- Hardware probe, Hugging Face API and llama-bench output parsing are exercised with local stubs/synthetic data; no real download or GPU benchmark was run for this release on the development machine.
- Linux packaging: deb and Arch builders validated in unit tests (ar/tar structure, modes, metadata) and shell syntax via `bash -n`; `rpmbuild`/`dpkg-deb`/`makepkg` were not available locally, so installability is validated by the CI job that builds with `zstd`/`rpm` installed.
- Frozen Windows `dist\ktx.exe` (14.0 MiB, rebuilt with PyInstaller) smoke-tested under an isolated `KTX_HOME`: `version`/`--version` report 2.1.0, `home`, `models --json` (43 rows, `parallel: 1`), `models --all --json` (37 chat-capable rows + 9 presets), `fit "Devstral" --json`, `doctor --quick --json` (13 ok / 0 warn / 0 fail / 6 info), `doctor --disk --disk-mb 16 --quick --json` (wrote `diskprobe.json`, measured the USB-SSD at 42 MB/s sequential/2 MiB random, `windows-unbuffered`, reported the expected low-speed warning and the mmap plan for the 35B MoE model dropped to ~0.03–0.04 tok/s), `ram status`, `serve "Devstral" --dry-run --auth --parallel 2` (saved key + `--jinja --parallel 2 --api-key`), `serve --dry-run` after `config --set parallel=4 --set jinja=false` (`--parallel 4`, no `--jinja`), invalid `parallel=999` falling back to 1 with a warning, `pull --list`, `verify --json` (43 ok, 0 bad), `dedupe --json` (0 groups, dry run), `gc --json` (0 candidates), `space --json --no-dupes`, `report --json/--no-doctor` and HTML (20 KB, no `<script>`, no external URLs), `run --help`, `qualify --dry-run`. No leftover probe files, no listeners on 8080/8095 afterwards.
- `tools/kinetrex/` and the installed KineT-rex program folder were not modified.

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
