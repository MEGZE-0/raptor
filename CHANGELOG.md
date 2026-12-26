# Changelog

All notable changes to the RAPTOR (`raptor`) layer are listed here (the project was
named KineT-rex Super up to 2.3.0). Upstream KineT-rex changes come from
[Blaze-Workshop/KineT-rex](https://github.com/Blaze-Workshop/KineT-rex).

## 2.10.0 — 2026-12-26

Live Internet Tools by Default & Web-Grounded Self-Learning.

### Added

- **Live Internet Search & Default `smart` Tools in Chat** (`raptor/tools.py`, `raptor/run.py`, `raptor/dashboard.py`, `raptor/ui.py`):
  - Added `web_search(query)` (DuckDuckGo HTML + Instant Answer JSON fallback, stdlib-only) and the `"smart"` profile (`read_file`, `list_dir`, `search_files`, `system_info`, `web_search`, `web_fetch`) with `allow_net=True` enabled automatically.
  - `Chat & Agent` defaults to `Tools: smart (Files + Web)`, injects learned playbook rules (`learn.system_for()`), logs every turn (`learn.finish_task()`), and renders `tool_trace` pills above assistant replies.
- **Web-Grounded Self-Learning** (`raptor/learn.py`, `raptor/dashboard.py`, `raptor/ui.py`, `raptor/cli.py`):
  - Added `learn.research_and_learn(topic)`, `POST /api/learn/research`, `raptor learn research <topic>`, and the **"Learn from Internet (2026 Web Research)"** control in `Self-Learning` to distill fresh 2026 web facts into `web-fact` playbook rules and training journal rows (`tasks.jsonl`).

## 2.9.0 — 2026-12-26

Full Windows/Linux Setup Integration & Strict Runnable Model Filtering.

### Added

- **Full Windows Setup & Discoverable Shortcuts** (`packaging/setup_win.py`, `raptor/app.py`):
  - `RAPTOR-Setup.exe` creates Desktop, `Start Menu\Programs\RAPTOR.lnk`, and `Start Menu\Programs\RAPTOR\RAPTOR.lnk` (`raptor app`, `WindowStyle = 7`), writes `uninstall.ps1`, registers RAPTOR in Windows Add/Remove Programs (`HKCU\Software\Microsoft\Windows\CurrentVersion\Uninstall\RAPTOR`), and supports `--uninstall`.
  - Launching `raptor-windows-x64.exe` directly on Windows automatically installs a copy to `%LOCALAPPDATA%\Programs\raptor\raptor.exe` and creates Start Menu & Desktop shortcuts on first run (`ensure_windows_shortcuts()`).

### Fixed

- **Strict Runnable Model Filtering** (`raptor/gguf.py`, `raptor/cli.py`):
  - Excludes `.onnx` files, LoRA/PEFT adapters (`adapter_model*`, `adapter.gguf`, `lora*`, `peft*`, `general.type == "adapter"`), `0`-byte stubs, `< 100 MB` `.safetensors`, and companion/non-LLM components (`mmproj`, `semantic_codec`, `w2v-bert`, `realesr`, `upscale`, `cleanup-`, `cutout`, `wakeword`, `vae`, `controlnet`, `unet`, `diffusion_pytorch_model`, `text_encoder`, `tokenizer`).
  - Prunes app-internal directories (`.local`, `.hermes`, `.config`, `.cache`, `appdata`, `programdata`, `checkpoints`, `voices`, `wakewords`, `cutout-models`, `site-packages`, `node_modules`, `.venv`) during drive scans and `raptor setup --yes`.

## 2.8.0 — 2026-12-26

Native Windows/Linux App Installers, Real-Time Streaming Chat, Command Palette & Zero-Idle-CPU Performance.

### Added

- **Native Installers & Desktop Integration** (`packaging/setup_win.py`, `packaging/linux/mkpkg.py`, `packaging/linux/raptor.spec`, `.github/workflows/build.yml`):
  - `RAPTOR-Setup.exe` is now built and attached to every GitHub Release alongside `raptor-windows-x64.exe`, creating Desktop & Start Menu shortcuts pointing to `raptor app` (`WindowStyle = 7`) and launching the Desktop App automatically.
  - Linux `.deb`, `.rpm`, `.pkg.tar.zst`, and `.tar.gz` packages now install `/usr/share/applications/raptor.desktop` (`Exec=raptor app`, `Terminal=false`) and `/usr/share/icons/hicolor/256x256/apps/raptor.png`.
- **Real-Time SSE Streaming Chat & Quick Benchmark** (`raptor/dashboard.py`, `raptor/ui.py`):
  - `POST /api/chat/stream` streams tokens live into the assistant bubble with a **Stop** (`AbortController`) button and real-time `tok/s` updates.
  - `POST /api/bench` + **Benchmark** buttons in `My Models & PC` and `Engine & System` measure `pp`/`tg` tok/s and save to `benchstore`.
- **Command Palette (`Ctrl+K` / `Cmd+K`) & Zero-Idle-CPU Polling** (`raptor/ui.py`, `raptor/app.py`):
  - `Ctrl+K` modal palette + `Ctrl+1..6` view shortcuts; pauses background polling when `document.hidden` is `true` for 0% idle CPU; hides the Windows helper console window when launched as a GUI app.

## 2.7.0 — 2026-12-26

Lightweight Native Desktop App for Linux & Windows (`raptor app` / default launch).

### Added

- **Native Desktop App Launcher** (`raptor/app.py`, `raptor/cli.py`, `install.sh`): Opens RAPTOR as a standalone app-mode window (Microsoft Edge/Chrome/Brave `--app` on Windows; Chrome/Chromium/Edge/Brave/Vivaldi on Linux) backed by the lightweight local Python server (~20 MB RAM, zero Electron bloat). Launching `raptor` with no arguments or clicking the Linux desktop entry opens the Desktop App directly; `raptor shell` / `raptor home` / `RAPTOR_CLI=1` remain available for terminal users.
- **RAPTOR Dark Forge 6-View UI** (`raptor/ui.py`, `raptor/dashboard.py`): 100% offline, zero-CDN desktop interface with `Chat & Agent` (mode, verify, tools, mistake-teaching), `My Models & PC` (VRAM/RAM/Disk meters, Clean RAM, Scan Full PC, Import), `Model Store` (Hugging Face categories, Standard/Uncensored, 0–100 fit), `Self-Learning` (Reflect on Mistakes, Auto Fine-Tune), `Connect & Tools` (1-click Hermes/Claude Code/Codex/Cline/Roo/Continue/OpenCode/OpenAI + built-in tools tester), and `Engine & System` (1-click CUDA/Vulkan/CPU Engine Installer, Turbo Optimizer, PC Health Doctor, 1-click Auto-Update).

## 2.6.0 — 2026-12-26

Zero-Lag Engine, Mistake-Driven Self-Learning, Tool Runner, Universal Harness Connector & 1-Click Auto-Updater.

### Added

- **Mistake-Driven Self-Learning & Auto-Fine-Tuning** (`raptor/learn.py`, `raptor/finetune.py`, `raptor/run.py`):
  - `run_with_verify()` captures `initial_output` and `initial_error` on JSON/code repair or failure.
  - `learn.record_mistake()`, `learn.list_mistakes()`, and `raptor learn reflect` (`reflect_mistakes()`) mine low-scoring/failed/repaired runs into `anti-bug` playbook rules.
  - `finetune.export_dataset()` prioritizes verified-repair `(chosen, rejected)` pairs in `sft_train.jsonl` and `dpo_train.jsonl`; `raptor train auto` (`auto_train()`) runs reflect → export → base-model inference → train → eval gate → GGUF conversion → adapter activation.
- **Built-In Tool Runner & MCP Bridge** (`raptor/tools.py`, `raptor/run.py`, `raptor/cli.py`):
  - Stdlib tool registry (`read_file`, `list_dir`, `search_files`, `system_info`, `web_fetch`, `run_python`, `run_shell`) with profiles (`safe|web|dev|all`), MCP stdio JSON-RPC 2.0 client (`raptor tools mcp-add`), and small-model-resilient tool-call extraction + JSON repair/retry (`raptor run --tools`).
- **One-Connect Harness Exporter & One-Import Model Importer** (`raptor/connect.py`, `raptor/importer.py`, `raptor/dashboard.py`):
  - `raptor connect <target>` (Hermes Agent, Claude Code, Codex/Colix, Cline, Roo Code, Continue, OpenCode, OpenAI) with `--apply` and `--project` + `.raptor.bak` backup.
  - `raptor import <source>` discovers and imports models from Ollama manifests/blobs, LM Studio, HuggingFace cache, or local paths (`link|copy|register`).
- **Auto-Update Notifier & 1-Click Self-Updater** (`raptor/updater.py`, `raptor/cli.py`, `raptor/dashboard.py`):
  - Non-blocking 6h-cached GitHub Releases check, `raptor home`/`raptor shell` update banner, `raptor update [--check] [--yes]`, and Web Dashboard `#updateBadge` + `/api/update/check` + `/api/update/apply` with atomic binary replacement on Linux & Windows.
- **Zero-Lag Small-GPU Fixes** (`raptor/planner.py`, `raptor/server.py`, `raptor/engines.py`):
  - `--cache-reuse 256`, `--no-warmup`, `--prio 2` on hybrid/CPU, `fit_params()` (`llama-fit-params`), `ram_available_mb`-gated `--no-mmap`, hybrid MoE drafter pairing, multi-`-ot` forwarding, `flash_attn`/`batch_size` config wiring, and drafter-first OOM recovery.

## 2.5.0 — 2026-12-26

Small-GPU Turbo Engine & Intelligence-Preserving Tools release.

### Added

- **Exact GQA KV-Cache Math & Free-VRAM Headroom** (`raptor/gguf.py`, `raptor/planner.py`): Reads `head_count`, `head_count_kv`, and `feed_forward_length` from GGUF metadata for exact KV-cache sizing, and caps `usable_vram_mb()` by `gpu.free_mb` with safety margin.
- **MoE Selective Tensor Offload & Asymmetric KV** (`raptor/planner.py`, `raptor/server.py`): Emits `-ot .ffn_.*_exps.=CPU` with full attention/KV `-ngl` on MoE hybrid models so attention and KV stay on GPU; adds asymmetric `"q8_q4"` KV (`-ctk q8_0 -ctv q4_0`).
- **Hardware-Aware Runtime Tuning** (`raptor/planner.py`, `raptor/server.py`): `tune_runtime_flags()` auto-tunes `-t` (physical cores), `-tb` (threads), VRAM-tiered `-b`/`-ub` (`1024/256` on <=6GB, `512/128` on <=4GB), and `--no-mmap` on hybrid models.
- **Speculative Decoding Auto-Pairing** (`raptor/planner.py`, `raptor/server.py`): `find_drafter()` matches small same-family drafters in remaining VRAM headroom and launches with `--model-draft ... -ngld 99 --draft-max 8`.
- **Backend-Ranked Engine Selection** (`raptor/engines.py`): Ranks discovered `llama-server` engines by backend (`cuda` > `rocm`/`hip` > `vulkan` > `metal` > `sycl` > `cpu`) and version.
- **`raptor turbo` & Shell Menu Integration** (`raptor/cli.py`, `raptor/config.py`): `raptor turbo [auto|speed|smart|max-ctx] [--apply] [--clean-ram] [--json]` probes hardware and configures optimal small-GPU defaults.
- **Intelligence-Preserving `raptor run` & Topic-Aware `learn`** (`raptor/run.py`, `raptor/learn.py`, `raptor/cli.py`): Adds `--mode <chat|code|reason>` and `--verify <none|code|json|self-consistency>`, plus prompt topic-key skill boosting in `learn.select_skills()`.
- **Smart Quant Recommender & Dashboard Turbo Controls** (`raptor/pull.py`, `raptor/dashboard.py`): `choose_best_quant()` picks the highest-intelligence quant fitting 100% in VRAM; `recommend_draft_pair()` suggests same-family drafters; Web Dashboard exposes Turbo preset, Flash-Attn, `q8_q4` KV, and Draft Model controls.

## 2.4.0 — 2026-12-25

Pure branding release: the `raptor` layer is now **RAPTOR — Local inference, evolved.**, with an original 8-bit pixel flaming-skull mascot. The CLI command (`raptor`), package name (`raptor`), paths (`~/.raptor`, `RAPTOR_HOME`), config keys and upstream `tools/kinetrex/` modules are unchanged, so existing installs keep working.

### Added

- **`raptor/brand.py`** — stdlib-only brand module: name/tagline/descriptor constants, UI palette `COLORS`, pixel legend `PIXEL`, and two original hand-drawn sprites on character grids — `SKULL_ROWS` (24×28 big flaming skull: flame tongues and embers, bone cranium, glowing `Y` sockets, fanged jaw) and `SKULL_MINI_ROWS` (12×15 mini for favicons). Renderers turn grids into crisp-edge SVG (`skull_svg`, `mini_svg`, `icon_svg`, `favicon_svg`, `favicon_uri`, `lockup_svg`), merging horizontal runs into `<rect>`s; `ascii_mark()` gives a plain-ASCII preview; `css_vars()` and `as_dict()` expose the palette/facts.
- **Branding assets** (`branding/`): rewritten `branding/build_brand.py` rasterises the same grids with Pillow (build-time only, integer scales, `Image.NEAREST`-style stamping — no supersampling) to `raptor-icon.ico` (16/24/32/48/64/128/256, used by `packaging/raptor.spec`), `raptor-icon.png` (512), `raptor-mark.png` (256), `raptor-mark-transparent.png` (512), `raptor-lockup.png`, `raptor-banner.png`, `raptor-social.png` and matching SVGs (`favicon.svg`, `raptor-mark.svg`, `raptor-mark-transparent.svg`, `raptor-mini.svg`, `raptor-logo.svg`). `branding/README.md` documents the grids, palette and regeneration.
- **Dashboard**: `/favicon.ico` and `/favicon.svg` now serve the mini pixel-skull tile (was 204), `/logo.svg` serves the big tile, `GET /api/brand` returns `brand.as_dict()`, `/api/health` and `/api/status` report `app: "raptor"` plus the brand summary; `/console` uses the skull favicon in its header, the RAPTOR wordmark and tagline, and the new palette.
- **Windows executable icon**: `packaging/raptor.spec` passes `branding/raptor-icon.ico` to PyInstaller when present.
- **Tests**: brand grids/SVG/favicon/lockup/ASCII/palette checks and a dashboard+report brand test (`/api/health`, `/api/brand`, `/favicon.svg`, `/logo.svg`, `/console`, `/api/status`, report HTML `brand` block and SVG favicon data URI).

### Changed

- **Identity**: `raptor/__init__.py` `APP_NAME = "raptor"` (version 2.4.0); `raptor home` banner is `RAPTOR  v2.4.0` with the tagline; `raptor --version` prints `raptor 2.4.0 (RAPTOR local AI cockpit)`; `raptor version` prints `raptor 2.4.0 (raptor)`; parser description and `raptor doctor` header updated.
- **Reports** (`raptor/report.py`): the self-contained HTML is now `RAPTOR — MACHINE REPORT` with the inline pixel-skull tile, `Local inference, evolved.` tagline, new palette, SVG favicon, JSON `brand` block and `app: "raptor"`; default filename is `raptor-report-<stamp>.html` / `.json`.
- **Text headers**: `raptor learn`, `raptor learn export` and `raptor train …` render `RAPTOR · LEARN` / `RAPTOR · TRAIN …` instead of `KINETREX · …`; `raptor doctor` detects both new `raptor` and legacy `raptor` dashboards; `raptor pull` user agent is `raptor`.
- **Docs & packaging**: `README.md` fork note, `RAPTOR_README.md` (title, hero banner, intro, comparison table, sample `raptor home` output, report filenames, brand section), `docs/BUILD.md` (brand-asset section), `branding/README.md`, man page (`raptor 2.4.0 (RAPTOR)`), packaging descriptions/vendor/versions (`PKGBUILD`, `.SRCINFO`, `raptor.spec`, systemd unit description, `mkpkg.py`), completions comments, `pyproject.toml` (version/description/authors), `build.ps1`/`build.sh`/`install.ps1`/`install.sh`/`raptor_entry.py` comments. Version bumped to **2.4.0** across code, packaging, docs and tests. The Apache-2.0 attribution to KineT-rex/Blaze-Workshop is unchanged (`LICENSE`, `packaging/LICENSE-BINARY.txt`, `packaging/THIRD_PARTY_NOTICES.md`, `tools/kinetrex/`).

## 2.3.0 — 2026-12-25

Optional fine-tuning layer on top of 2.2.0: export the scored learning journal as SFT/DPO JSONL, train a PEFT LoRA/QLoRA adapter on a local Hugging Face model in a separate optional trainer venv, score base vs adapter on held-out prompts, convert the adapter to GGUF, and attach it to `raptor serve` / `raptor run` through `llama-server --lora` only when the eval gate passes. Base weights and upstream `tools/kinetrex/` stay unmodified, and the base `raptor` runtime remains pure stdlib.

### Added

- **`raptor/peft_script.py`** — embedded standalone trainer script (stdlib + optional PyTorch/transformers/PEFT/bitsandbytes; no `raptor` import at run time):
  - `peft_trainer.py doctor` checks the training environment and prints JSON (torch/CUDA/GPU, transformers, peft, bitsandbytes, versions).
  - `train --model --data [--val-data] --out [...]`: loads `AutoModelForCausalLM` (4-bit nf4 QLoRA with bitsandbytes on CUDA, 16-bit/32-bit fallback), attaches a PEFT LoRA adapter to all linear layers (fallback target picker), tokenizes SFT examples with prompt tokens masked out of the loss, runs a manual PyTorch training loop with cosine schedule and gradient accumulation, saves `adapter_config.json` + `adapter_model.safetensors` via `save_pretrained`, writes `result.json` (ok, device, gpu, `load_in_4bit`, examples, steps, trainable/total params, losses per epoch, peak VRAM, seconds), optionally saves merged HF weights (`--merge --merge-out`), and generates base-vs-adapter answers on `--eval-data` into `--eval-out` (`{"examples": [{prompt, system, base, adapter}]}`, base via `disable_adapter()`). `normalize_examples` accepts SFT `messages`, DPO-style `prompt`/`chosen`, or `prompt`/`response` rows.
- **`raptor/finetune.py`** — stdlib-only fine-tuning orchestration and adapter management:
  - `export_dataset` (SFT `{"messages": [user, assistant]}` and DPO `{"prompt": [user], "chosen": final, "rejected": draft}` rows, skip counters for empty / below min score / refusal / no draft pair / draft not worse / draft refusal, deterministic SHA-1-hash train/val split, `eval_prompts.jsonl` up to 200, `meta.json`).
  - Adapter registry (`list_adapters`, `get_adapter` by id/unique prefix, `active_map`, `active_for_model` exact family match then loose containment, `use_adapter` with eval gate, `off_adapter`, `remove_adapter`, `eval_adapter` rescore, `score_eval`).
  - Training runtime: `setup` (venv or `train.python`; pip upgrade, optional `--torch-index` torch wheel, `torch transformers>=4.40 peft>=0.10 accelerate>=0.30 bitsandbytes>=0.43 safetensors sentencepiece protobuf gguf huggingface_hub`; logs to `train/runs/setup-*.log`), `ensure_trainer_script`, `find_llama_src` / `fetch_llama_src` / `convert_to_gguf` (uses `train/llama.cpp`, `KTX_LLAMA_SRC` or downloads the llama.cpp master source archive once), `run_train` (dataset resolution: `--data` → newest export with `sft_train.jsonl` → auto-export from journal; local HF dir or hub id; stages `export`/`dataset`/`model`/`setup`; adapter id `ad-<stamp>-<family>`; trainer command with `--val-data`, `--eval-data`, `--eval-out`, `--eval-limit`, `--temperature 0.7`, `--top-p 0.9`, `--eval-max-new 256`, optional `--no-4bit`, `--merge`; failure and success `meta.json`; gate via `score_eval`; GGUF conversion non-fatal; activation only when the gate passes), `status_dict`, `explain`, plain-text renderers.
  - Eval gate: base and adapter generations scored with `learn.score_answer`; activate only if `adapter_mean >= base_mean + train.min_gain` (default +1.0). `use_adapter` refuses on missing eval (`gate: "no_eval"`) or failed gate (`gate: "failed"`) unless `--force`; `eval_adapter` rescores saved generations with the current heuristic and updates `eval_scores.json` / `meta.json`.
- **`raptor learn export`** — CLI action with `--out DIR`, `--format sft|dpo|both` (default both), `--min-score N` (default `train.min_score`), `--val-fraction F`; JSON or text output; default output dir `train/datasets/<stamp>/`.
- **`raptor train`** — new command: actions `status`, `list` (`ls`), `run`, `use <id>`, `off [<id>]`, `remove <id> --yes` (`rm`), `eval [<id>]`, `setup`, `explain` (all JSON-capable). Flags: `--model`, `--data`, `--epochs`, `--lora-r`, `--lora-alpha`, `--lr`, `--max-seq`, `--batch`, `--grad-accum`, `--seed`, `--min-gain`, `--eval-prompts`, `--min-score`, `--val-fraction`, `--backend peft`, `--no-4bit`, `--merge`, `--no-gguf`, `--force`, `--yes`, `--dry-run`, `--torch-index`, `--json`. `raptor train run` refuses to install or train in-process: without a trainer Python it returns stage `setup` with the hint `raptor train setup`.
- **`llama-server --lora` plumbing** — `server._FLAGS_WITH_VALUE` knows `--lora`; `build_command(..., lora=...)` appends `--lora <path>` for each adapter; `start(..., lora=...)` stores `lora` in the server state. `raptor serve` gains `--lora FILE` (must exist) and `--no-lora`; without an explicit file it auto-attaches the active adapter for the selected model when its `adapter.gguf` exists. `raptor run` resolves the same active adapter when it starts a server (`--no-lora` opts out) and prints the attached adapter name in the startup line. A server that is already running is not restarted or modified.
- **Config `train` block** (validated with fallback warnings): `venv`, `python`, `base_model`, `backend` (`peft`), `epochs` 3, `lora_r` 16, `lora_alpha` 32, `lr` 0.0002, `max_seq` 1024, `batch` 1, `grad_accum` 8, `min_score` 50, `val_fraction` 0.1, `min_gain` 1.0, `eval_prompts` 12, `load_in_4bit` true, `seed` 42, `merge` false.
- **Report + dashboard**: `report.build_report` adds a `training` summary (`adapters`, `active`, `latest` with eval delta/gate/GGUF, `venv_ready`, `python`, `revert: "raptor train off"`) and the HTML report a "Fine-tuning adapters" section; `GET /api/train` on `raptor dashboard` returns `finetune.status_dict(cfg)` (docstring + console API line updated).
- **Tests**: `raptor/tests/test_finetune.py` (10 tests) — export SFT/DPO/min score/refusal/skips/deterministic split/CLI/empty journal, config validation, setup dry-run + stubbed steps + external python + failure, stubbed trainer run end-to-end (adapter files, trainer args, eval gate accept → activation, GGUF conversion, adapter registry, active family matching, `off`/`remove`), gate reject → `use` refusal and `--force`, `eval` rescore, missing-eval pending gate, failed trainer, dry-run plan, missing runtime/model/dataset guards, auto-export, `raptor train` CLI flow, `server.build_command` lora flags, `serve`/`run` attach and `--no-lora`, report + dashboard `/api/train`. The trainer subprocess is always stubbed. Full suite: **67 passed** (~18 s).

### Changed

- Version bumped to **2.3.0** (`raptor/__init__.py`, `pyproject.toml`, `RAPTOR_README.md`, `README.md`, `docs/BUILD.md`, `raptor/tests/test_extras.py`, man page, PKGBUILD/.SRCINFO, RPM spec, `mkpkg.py` example).
- `README.md` fork note and `RAPTOR_README.md` (feature table, quick start, command reference, new "Fine-tuning layer" section, `--lora` server docs, report/dashboard/config/environment/limitations updates).
- Man page (`packaging/man/raptor.1`) documents `raptor train`, `raptor learn export`, `--lora`/`--no-lora`, `KTX_LLAMA_SRC` and train files; bash/zsh/fish completions add `train`, `export` and the new flags.
- `raptor --help` / `raptor run --help` help strings are plain ASCII, so printing help to a non-UTF-8 Windows stream (for example a pipe captured as cp1252) no longer fails with `UnicodeEncodeError` on the `→` in `--enhance`.\n- CI build smoke adds `raptor train status --json`, `raptor train explain --json`, `raptor train setup --dry-run --json`, `raptor train list --json` in the isolated `RAPTOR_HOME`.

### Notes

- Real GPU training was not executed while building this release: the test suite and local smoke tests stub the trainer/convert subprocesses. First real use needs `raptor train setup` (optionally `--torch-index` for a CUDA PyTorch wheel; put `train.venv` on a roomy drive) and a Hugging Face safetensors base model. CPU fp32 training works for a tiny smoke only.
- DPO JSONL is exported for external DPO trainers; the bundled trainer consumes SFT only. Only backend `peft` is implemented. No remote configured / nothing pushed.

## 2.2.0 — 2026-12-25

Self-learning harness (`raptor learn`) on top of 2.1.0: every `raptor run` task is scored, optionally rewritten into a stronger final answer, reflected on for one reusable lesson, stored in a versioned prompt playbook and fed back into later prompts — with before/after output and one-command revert. No model weights are trained and upstream `tools/kinetrex/` stays unmodified.

### Added

- **`raptor/learn.py`** — stdlib-only harness:
  - `score_answer(text, prompt, finish_reason)` heuristic quality 0–100 with transparent signals (coverage/presence 30, structure 15, lexical diversity 15, prompt-keyword relevance 20, directness/non-refusal 20; penalties for truncation, repeated sentences, word loops, prompt echoing, abrupt end). CJK-aware tokens.
  - Versioned playbook (`learn/playbook.json` + `learn/history/NNNN.json` for every version): skills with `id`, `name`, `instruction`, `tags`, `confidence`, `source`, `hits`, `uses`.
  - `add_skill` / `teach` (reinforce a similar skill at Jaccard ≥ 0.7 or same name, else add; prune weakest above `max_skills`, never the lesson just learned), `forget`, `undo`, `revert <version>`, `reset`, `train` (offline merge of near-duplicates / prune / refresh stats, `--dry-run`), `diff_skills` before/after, `history_list`.
  - Reflection: `ask_reflection` posts a strict-JSON critique prompt through `run.post_chat`; `parse_reflection` handles fenced or prose-wrapped JSON and `keep:false`; `heuristic_lesson` derives a deterministic lesson from poor quality signals when the model returns no JSON or the call fails.
  - Injection/enhancement: `select_skills` / `system_for` / `refine_system` append a `## Learned playbook (vN)` block (and polish directive for the rewrite) inside `learn.max_prompt_chars` / `learn.max_skills`; `finish_task` records the task, updates hits/uses and the rolling smart rate (window `learn.rate_window`, baseline = first five tasks), and commits a new version only when a skill is added.
- **`raptor run`** now learns by default: plain draft ("before") → refined final ("after", playbook-injected, lower temperature, higher score wins; `kept_draft` if the rewrite is worse) → reflection lesson → playbook update → journal. Prints a dim footer (`raptor learn · quality 58.0 → 74.0 (+16.0) · smart rate 61.2 → 63.5 (+2.3) · playbook v2 → v3 (+1 skill: …) · undo: raptor learn undo`); `--json` gains a `learning` object (`before`, `after`, `quality`, `lesson`, `change`, `task`, `revert`). New flags: `--no-learn`, `--enhance` / `--no-enhance`, `--no-reflect`, `--explain`. Reflection runs before a `--auto-stop` server is stopped; a reflection failure never fails the run.
- **`raptor learn`** CLI (`status`, `explain`, `history`/`log`, `show [V]`, `diff [FROM [TO]]` / `--from`/`--to`, `skills`, `teach TEXT [--name] [--tag] [--confidence]`, `forget SKILL`, `undo`, `revert V`, `reset --yes`, `train [--dry-run]`, `enable`, `disable`; all with `--json`).
- **Config `learn` block** (validated with warnings): `enabled`, `inject`, `enhance`, `reflect` (all true), `max_skills` 24 (1–200), `max_prompt_chars` 1400 (200–8000), `rate_window` 20 (3–200).
- **Report + dashboard**: `report.build_report` adds a `learning` summary and the HTML report a "Self-learning playbook" line; `GET /api/learn` on `raptor dashboard` returns `learn.status_dict`.
- **Tests**: `raptor/tests/test_learn.py` (16 tests) — scorer, smart-rate window, reflection parsing + heuristic, playbook lifecycle (teach/reinforce/forget/undo/revert/reset/history), budget/pruning, train merge + dry-run, `finish_task`, config validation, `raptor run` end-to-end against a local chat stub (draft → refine → reflect, injection on the next task, footer, undo), draft kept when the rewrite is worse, `--no-learn` / `--no-enhance` / `--no-reflect` / disabled config, reflection failure fallback, `raptor learn` CLI actions, report + `/api/learn`. Full suite: **57 passed** (~17 s).

### Changed

- Version bumped to **2.2.0** (`raptor/__init__.py`, `pyproject.toml`, `RAPTOR_README.md`, `README.md`, `docs/BUILD.md`, man page, PKGBUILD/.SRCINFO, RPM spec, mkpkg example).
- Man page (`packaging/man/raptor.1`) and bash/zsh/fish completions document `raptor learn` and the new `run` flags.
- `README.md` fork note and `RAPTOR_README.md` (new "Self-learning harness" section, command table row, config keys, `/api/learn`, limitations, honest note that no weights are trained).

## 2.1.0 — 2026-12-25

Parity with upstream KineT-rex's user-facing workflows (serve/chat flags, model pull + presets, `--jinja`, auto `mmproj`, API-key auth) plus measured tooling and Linux packaging. Upstream `tools/kinetrex/` is still unmodified.

### Added

- **Measured benchmarks feed the planner** (`raptor/benchstore.py`, `raptor bench`, `raptor qualify`): runs the local engine's real `llama-bench` (`-ngl <planned> -fa on -p N -n N -r R -o json`; JSON/CSV/markdown parsing) and stores results in `~/.raptor/benchmarks.json` keyed by model id, KV type and context. `plan_model` replaces its analytical speed range with the nearest matching measurement (`speed_source="measured"`, label `"<tg> tok/s measured · prompt <pp> t/s"`, `plan["measured"]`). `--no-save` keeps `bench` ephemeral; `--dry-run` prints the bench command.
- **Measured disk speed** (`raptor/diskbench.py`, `raptor doctor --disk [--disk-mb N]`): writes and deletes a temporary file in the model folder, measures sequential/random read throughput (unbuffered on Windows, `posix_fadvise` on Linux), stores `diskprobe.json`, reports a warning below 120 MB/s, and feeds the planner's disk tier. `/api/doctor?disk=1` exposes it; the doctor text check is covered by tests.
- **Model catalog and downloads** (`raptor/pull.py`, `raptor pull`): nine curated presets (`qwen2.5-0.5b`, `qwen3-0.6b`, `qwen3-4b`, `qwen3-8b`, `qwen2.5-vl-3b`, `nomic-embed`, `qwen3-coder-30b`, `gpt-oss-20b`, `devstral-small`) or any Hugging Face `owner/repo`; resolves the repo tree, matches GGUF presets/`--file`/`--include`, downloads with `.part` resume (`Range`), verifies LFS SHA-256 (deleting bad files, keeping partials), skips already-identical files, writes `raptor-pull.json`, supports `--dry-run`, `--revision`, `--token`/`HF_TOKEN`, gated-repo messages and `RAPTOR_HF_ENDPOINT`. `raptor models --all` lists presets with installed status.
- **Model store maintenance** (`raptor/store.py`): `raptor verify [--hash]` (GGUF header, safetensors header, shards, zero-byte files, manifest sizes, optional full SHA-256 vs `raptor-pull.json`), `raptor dedupe [--apply] [--deep]` (size + sampled fingerprint or full SHA-256, same-volume hardlink replacement, dry run by default), `raptor gc [--apply] [--days N]` (stale `.part`, `.ktxlink.tmp`, old logs, temp files), `raptor space` (per-root footprint, drive free, duplicate reclaim potential).
- **One-shot prompts** (`raptor/run.py`, `raptor run`): builds a chat-completion payload (system prompt, images as data URIs, `enable_thinking=false` unless `--think`), strips `think` blocks from `content` unless `--think`, starts the planned server if needed (stopping a different model on the same port), supports `--attach-server`, `--no-start`, `--auto-stop`, `--json`, timeouts and stdin prompts.
- **Self-contained report** (`raptor/report.py`, `raptor report`): HTML (inline CSS, no scripts or external assets, escaped text) or JSON with hardware, settings, per-model plans, benchmarks, disk probe, server state and doctor findings. `--json`/`.json` output, `--out PATH`, `--open`, `--no-doctor`, `--full`.
- **Serve enhancements** (`raptor/server.py`, `raptor serve`): `--auth [KEY]` with saved `serve.key` (auto-created, `--new-key` rotation), `--api-key`, `--parallel N` (KV estimate scales with slots), `--mmproj FILE`, `--vision/--no-vision`, auto-pairing `mmproj*.gguf` via `raptor/roles.py`, `--embeddings` (auto for embedding models), `--jinja/--no-jinja`, `--no-free-ram`. `serve`/`chat`/`run` run a silent safe RAM clean before starting and record `ram_clean` in state. Health failures are classified (`diagnose_failure`) and retried by dropping an unsupported flag, scaling GPU layers ×0.7, then context ×0.75; attempts are stored under `recovery`.
- **Full chat wiring** (`raptor chat`): passes the complete upstream `Chat` keyword set — model list (`model_list` with tier/size/speed), `model_loader`, KV loader with per-KV max-context that fits (`_ctx_fits`), vision loader + projector pairing, RAM config, thinking/search/autosave/deep/mouse/layout settings, `--plain`, `--inline`, `--no-anim`, `--no-mouse`, `--session`, `--show-thinking`/`--hide-thinking`, `--offline`/`--no-search`, `--no-save`, `--deep`, `--attach [PORT]`, `--no-vision`, `--no-free-ram`. `Ctrl+C` exits cleanly; `--auto-stop` stops only a server the chat started.
- **Config keys**: `parallel` (1–64, default 1), `jinja` (true), `vision` (true), `free_ram_on_launch` (true), `image` (`{max_side: 768, reader: auto}`), with validation and fallbacks. Dashboard `/api/models` and `/api/server/start` now use `plan_model` (measured data) and the configured parallel setting.
- **Linux packaging**: `packaging/linux/mkpkg.py` (pure-Python `.deb` via `ar` + control/data tar.gz + md5sums; Arch `.pkg.tar.zst` via `zstd`, falling back to `.xz`; portable `ktx-<ver>-linux-x64.tar.gz`), `build-packages.sh` (deb/Arch/tarball + RPM via `rpmbuild` when present), `PKGBUILD` + `.SRCINFO`, `raptor.spec`, systemd **user** unit `raptor.service` (dashboard on 127.0.0.1:8095), man page `raptor.1`, and bash/zsh/fish completions. CI's Linux build job runs the packagers and uploads `ktx-linux-packages`; the release job attaches them.
- **Tests**: `raptor/tests/test_extras.py` (15 tests) covering benchmark parsing/persistence/planner override, disk probe measurement + planner disk lookup, mmproj pairing, server flags/diagnosis/key management/free-RAM clean/status redaction, pull via a local Hugging Face HTTP stub (tree, plan, resume via Range, SHA-256 mismatch, tokens, presets, explicit files), verify/dedupe/gc/space, run payload/strip_think/post_chat + CLI against a stub, report build/escaping, doctor `--disk`, new CLI parser options, and the deb/Arch/tarball builders (ar layout, control fields, file modes, `.PKGINFO`, tarball contents).

### Changed

- Version bumped to **2.1.0** (`raptor/__init__.py`, `pyproject.toml`, docs, man page, packaging).
- `raptor doctor` accepts `--disk`/`--disk-mb`; `raptor models` accepts `--all`; `raptor serve` and `raptor chat` gained the flags listed above. Dry-run `serve` prints the resolved API key and its saved path.
- `raptor serve` always emits `--parallel`, adds `--jinja` by default, adds `--embeddings` for embedding models and `-ngl 0` for CPU/unsupported plans, and uses `--load-mode mmap` for mmap plans.
- Planner: `plan_for_model` accepts `parallel`, `disk_bw_gbs` and `measured`; new `plan_model` wraps it with `benchmarks.json`/`diskprobe.json` lookups; `plan["parallel"]`, `plan["measured"]`, `plan["speed_source"]` added. `--ctx` fitting multiplies KV by parallel slots.
- `raptor chat` treats a non-TTY or `--plain`/`--inline` invocation as non-fullscreen, keeps the saved layout, and reports chat errors without a traceback.
- README, `RAPTOR_README.md`, `docs/BUILD.md`, man page and completions document the new commands and packaging.

### Fixed

- `raptor verify` reads the safetensors header inside the open file handle (previously raised "read of closed file" for real model files).
- `raptor dedupe --apply` reports already-linked duplicates as `linked` without rewriting them.
- Server state no longer exposes the API key through `status()`; only `api_key_set` is reported.

### Verification notes

- 40/40 unit tests pass on Windows with Python 3.11.0 (25 existing + 15 new).
- Real-model checks on the reference machine: `raptor verify` → 43/43 ok; `raptor verify --hash` not run on the full 219.8 GB library; `raptor space`, `raptor gc` (no candidates), `raptor report` (HTML ~ escaped, JSON build), `raptor doctor --quick --json` (0 fail / 0 warn), `raptor serve --dry-run --auth --parallel 2` (saved key, `--jinja`, `--parallel`), `raptor qualify --dry-run` (llama-bench command), `raptor pull --list`.
- Hardware probe, Hugging Face API and llama-bench output parsing are exercised with local stubs/synthetic data; no real download or GPU benchmark was run for this release on the development machine.
- Linux packaging: deb and Arch builders validated in unit tests (ar/tar structure, modes, metadata) and shell syntax via `bash -n`; `rpmbuild`/`dpkg-deb`/`makepkg` were not available locally, so installability is validated by the CI job that builds with `zstd`/`rpm` installed.
- Frozen Windows `dist\raptor.exe` (14.0 MiB, rebuilt with PyInstaller) smoke-tested under an isolated `RAPTOR_HOME`: `version`/`--version` report 2.1.0, `home`, `models --json` (43 rows, `parallel: 1`), `models --all --json` (37 chat-capable rows + 9 presets), `fit "Devstral" --json`, `doctor --quick --json` (13 ok / 0 warn / 0 fail / 6 info), `doctor --disk --disk-mb 16 --quick --json` (wrote `diskprobe.json`, measured the USB-SSD at 42 MB/s sequential/2 MiB random, `windows-unbuffered`, reported the expected low-speed warning and the mmap plan for the 35B MoE model dropped to ~0.03–0.04 tok/s), `ram status`, `serve "Devstral" --dry-run --auth --parallel 2` (saved key + `--jinja --parallel 2 --api-key`), `serve --dry-run` after `config --set parallel=4 --set jinja=false` (`--parallel 4`, no `--jinja`), invalid `parallel=999` falling back to 1 with a warning, `pull --list`, `verify --json` (43 ok, 0 bad), `dedupe --json` (0 groups, dry run), `gc --json` (0 candidates), `space --json --no-dupes`, `report --json/--no-doctor` and HTML (20 KB, no `<script>`, no external URLs), `run --help`, `qualify --dry-run`. No leftover probe files, no listeners on 8080/8095 afterwards.
- `tools/kinetrex/` and the installed KineT-rex program folder were not modified.

## 2.0.0 — 2026-12-25

First release of the `raptor` layer on top of the upstream open-core repository (upstream HEAD `c57ada1`, KineT-rex v1.0.2 public layer). Upstream `tools/kinetrex/` is unmodified.

### Added

- **Model scanner and classifier** (`raptor/gguf.py`): reads GGUF metadata headers directly, groups multi-shard files, summarises safetensors model folders, ignores zero-byte files and `blobs`/`refs` cache trees, classifies LLMs, MoE models, vision models, security/research models, speech, image and video runners, embeddings, companions (mmproj/VAE/text encoders), drafters, LoRAs, adapters and duplicates. Cached results under the raptor home; honours `model_roots` from config plus env/workspace discovery. On the reference machine it finds 43 models totalling 219.8 GB.
- **Fit planner** (`raptor/planner.py`): per-model placement (`gpu`, `hybrid`, `mmap`, `cpu`, `runner`, `companion`, `unsupported`), VRAM/RAM/disk split, context grid that fits in VRAM, KV-cache sizing, GPU layer count, MoE `--n-cpu-moe`, `--load-mode mmap`, and transparent speed ranges that account for disk tier (NVMe / SATA SSD / USB-SSD / HDD), dense spills and MoE active-expert fractions. Correctly rejects NVFP4 on non-Blackwell GPUs.
- **Cross-platform RAM tooling** (`raptor/ramtool.py`, `raptor ram ...`): `status`, `top`, `plan`, `clean` (`--safe`, `--full`, `--deep`, `--dry-run`), `log`; JSON output; JSONL history. Windows wraps the upstream `kt_ram` cleaner; Linux reads `/proc/meminfo`, flushes dirty pages with `sync`, and supports root `drop_caches` in `--deep`; macOS is advisory.
- **Doctor** (`raptor/doctor.py`, `raptor doctor`): ~20 grouped checks covering runtime/packages, privileges, config, CPU/AVX2, RAM thresholds and reserve, page file/swap, GPU and driver, VRAM/RAM balance, disk kind/free space, engine discovery and device listing, model counts and corrupt/zero files, orphan projectors, ports (aware of the running dashboard and managed server), power plan/battery, environment and model recommendations. `--quick`, `--json`, `--strict`, `--verbose`; exit codes 0 (clean), 1 (failures), 2 (warnings under `--strict`).
- **Engine discovery** (`raptor/engines.py`): finds `llama-server` in an explicit dir, the nearest `engines/` folder (walking up from cwd, repo and models folder, so it works from the frozen exe), repo `engines`/`bin`, `PATH`, and installed KineT-rex as a last resort; reports version, binaries and `--list-devices`.
- **Server lifecycle** (`raptor/server.py`, `raptor serve|stop|ps`): builds the launch command from the planner, starts `llama-server` in the background, waits for `/health`, tracks PID/state in `~/.raptor/server.json`, writes logs to `~/.raptor/logs/`, refuses `unsupported` plans unless `--force`, and stops the whole process tree gracefully.
- **Terminal chat** (`raptor chat`): reuses the upstream KineT-rex TUI modules against the managed server, starting it on demand; `--auto-stop` stops it on exit; a bare `raptor <model>` is shorthand for chat.
- **Web dashboard and local API** (`raptor/dashboard.py`, `raptor dashboard`): stdlib HTTP server on `127.0.0.1:8095` serving `MODEL-ATLAS.html` at `/`, a built-in `/console` control panel, and JSON endpoints `/api/health`, `/api/status`, `/api/models`, `/api/doctor`, `/api/ram`, `/api/server`, plus POST `/api/ram/clean` (safe mode only), `/api/server/start`, `/api/server/stop`, `/api/chat`. Cross-origin POSTs are rejected; GET carries CORS headers for the atlas.
- **Live model atlas bridge**: `MODEL-ATLAS.html` now has an optional "RAPTOR live" pill/panel (GPU, RAM bar, server state, RAM preview/clean, doctor, console link) that appears only when the dashboard is reachable. It stays dormant offline, backs off on CSP-blocked previews, and can be pointed elsewhere with `?api=` or `window.KTX_API`.
- **Benchmarking** (`raptor bench`): runs `llama-bench` from the discovered engine with the planned layer offload to replace estimates with measured numbers.
- **Config and CLI** (`raptor/config.py`, `raptor/cli.py`): `~/.raptor/config.json` with validation and dot-notation editing, environment overrides, coloured tables/bars, JSON output on listing commands, `--version`.
- **Packaging**: `pyproject.toml` (wheel includes upstream `tools/kinetrex` modules), PyInstaller spec producing a single-file `raptor.exe` (~14 MB) or `raptor` binary, `build.ps1`, `build.sh`, `install.ps1`, `install.sh`, GitHub Actions workflow with Windows + Linux test/build jobs and tag-driven release assets.
- **Tests**: `raptor/tests/test_ktx.py` (25 tests) covering synthetic GGUF parsing and shard grouping, classification, planner placements (GPU, dense hybrid, MoE mmap with disk tiers, NVFP4, companions, speech/image, CPU-only, context grid), doctor behaviours (failure paths, RAM thresholds, USB-disk warning, own-port and running-dashboard detection), RAM tool summarisation and dry-run, config validation/env overrides, server command building and health probing, engine discovery from the workspace, config `model_roots`, dashboard model API shape, and CLI parsing.
- **Docs**: `RAPTOR_README.md` (features, commands, planner method, RAM modes, doctor, API, atlas bridge, config/env, engine discovery, limitations) and `docs/BUILD.md`.

### Changed from upstream (in this fork)

- New package `raptor/` (version 2.0.0, `APP_NAME = "raptor"`); **no upstream files in `tools/kinetrex/` were modified**.
- Windows RAM cleaning now delegates to the upstream `kt_ram` implementation instead of duplicating it; a summary bug where upstream reports without an `ok` key were treated as failures was fixed in the wrapper.
- Windows disk-kind probing understands USB bridges (`USB-SSD` / `USB-NVMe` / `USB-HDD`) and `Get-PhysicalDisk` media types, so external SSDs no longer look like HDDs or unknown disks; the planner and doctor use the refined kinds.
- Engine discovery from a frozen executable now walks up from the current directory and the models folder to find a sibling `engines/` tree.
- `model_roots` in config is honoured by model scanning.

### Verification notes

- 25/25 unit tests pass on Windows with Python 3.11.0.
- `doctor` (full) reports 0 failed; the only warnings on the reference machine are expected, action-oriented ones: the model disk is a USB-attached SSD used for a model larger than VRAM+RAM, and the dashboard port is busy while `raptor dashboard` is running. When doctor runs inside the dashboard (or when the dashboard answers `/api/health`) its own port is reported as OK.
- Dashboard smoke-tested end to end: atlas served with live bridge, status/models/ram/doctor endpoints, safe RAM clean dry-run, CORS guard, start server via API, chat completion (measured ~39 tok/s on the 0.5B test model), stop.
- Live atlas bridge verified in a browser: pill shows RAM/server state, preview RAM clean and quick doctor run from the panel, no console errors on the HTTP page; opened from a sandboxed `file://` preview without network it shows the original atlas with no retry spam.
- Frozen `dist\raptor.exe` (13.9 MB) smoke-tested: `version`, `home`, `models --json`, `ram status`, `engines`, `serve --dry-run`, `doctor --quick --json` (exit 0).
- `raptor chat` verified in plain mode against the managed server (`/exit`, `--auto-stop`).
- Wheel build verified to contain `raptor/` and the upstream `tools/kinetrex/` modules.
