# Building RAPTOR (`raptor`)

`raptor` is pure Python 3.10+ with no required third-party runtime packages. Optional extras (`psutil`, `pillow`) improve hardware probing and enable some upstream chat TUI features; the single-file builds bundle them.

## Brand assets and the app icon

RAPTOR's mascot is an original 8-bit pixel flaming skull drawn on character grids in `raptor/brand.py` (`SKULL_ROWS` 24×28, `SKULL_MINI_ROWS` 12×15, palette `PIXEL`). The runtime renders it as inline SVG (crisp edges, run-merged rects) with the standard library only, so the dashboard, report favicon and `/favicon.svg` need no asset files.

The Windows executable icon and the static art in `branding/` are generated from the same grids with Pillow (build-time only):

```bash
.venv/Scripts/python.exe -X utf8 branding/build_brand.py
# or: python3 branding/build_brand.py
```

Outputs: `branding/raptor-icon.ico` (multi-size: 16, 24, 32, 48, 64, 128, 256 — passed to PyInstaller by `packaging/raptor.spec`), `raptor-icon.png`, `raptor-mark.png`, `raptor-mark-transparent.png`, `raptor-lockup.png`, `raptor-banner.png`, `raptor-social.png` and the matching SVGs (`favicon.svg`, `raptor-mark.svg`, `raptor-mark-transparent.svg`, `raptor-mini.svg`, `raptor-logo.svg`). Re-run it after changing `raptor/brand.py`; see [branding/README.md](../branding/README.md).

## Prerequisites

- Python 3.10, 3.11 or 3.12 (3.11 is what CI uses)
- On Linux: `python3-venv` (Debian/Ubuntu: `sudo apt install python3-venv python3-pip`)
- Network access for the first dependency install (`pytest`, `psutil`, `pillow`, `pyinstaller`)

You do **not** need Rust, Go, a C compiler, or the CUDA/Vulkan SDK to build `raptor`. The inference engine (`llama-server`) is a separate runtime that `raptor` discovers at run time.

## Windows

```powershell
cd raptor
.\build.ps1                 # creates .venv, installs deps, runs tests, builds dist\raptor.exe
.\build.ps1 -Clean          # recreate .venv first
.\build.ps1 -SkipTests      # skip pytest
.\build.ps1 -Python "C:\Path\To\python.exe"
```

The script:

1. Creates `.venv` using `py -3` (or `-Python`).
2. Installs `pytest psutil pillow pyinstaller` into it.
3. Runs `pytest raptor/tests -q`.
4. Runs `PyInstaller --noconfirm --clean packaging/raptor.spec`.
5. Prints the size of `dist\raptor.exe` (about 14 MB; one-file, console subsystem, no UPX).

## Linux and macOS

```bash
cd raptor
chmod +x build.sh
./build.sh                  # creates .venv, installs deps, runs tests, builds dist/ktx
./build.sh --clean          # remove .venv, build, dist first
./build.sh --skip-tests
PYTHON=python3.11 ./build.sh
```

Output: `dist/ktx` (single ELF/Mach-O file). Smoke test: `./dist/raptor version`.

PyInstaller cannot cross-compile: Windows binaries must be built on Windows, Linux binaries on Linux. The CI workflow does both.

## Linux packages (deb, Arch, rpm, tarball)

The packagers live in `packaging/linux/`. They package the PyInstaller binary (`dist/ktx`) together with the man page, shell completions, the systemd **user** unit and license files. Nothing needs root.

```bash
# from the repo root, after build.sh produced dist/ktx
bash packaging/linux/build-packages.sh
ls -lh dist/packages
```

Environment overrides for `build-packages.sh`: `KTX_VERSION` (default read from `pyproject.toml`), `RAPTOR_BIN` (default `dist/ktx`), `KTX_OUT` (default `dist/packages`), `RAPTOR_RPM=0` to skip RPM, `PYTHON=python3.11` to pick the interpreter.

| Output | Built by | Notes |
|---|---|---|
| `ktx_<ver>-1_amd64.deb` | `packaging/linux/mkpkg.py` (pure Python) | Hand-written `ar` archive with `debian-binary`, `control.tar.gz` (`control`, `md5sums`) and `data.tar.gz`; installs `/usr/bin/ktx`, `/usr/share/man/man1/raptor.1.gz`, bash/zsh/fish completions, `/usr/lib/systemd/user/raptor.service`, `/usr/share/doc/raptor/*`. No `dpkg-deb` required to build. `Depends: libc6 (>= 2.31)` |
| `ktx-<ver>-1-x86_64.pkg.tar.zst` | `mkpkg.py` + `zstd` | Arch package: `.PKGINFO` + payload, compressed with `zstd -19` when available, otherwise `lzma` (`.pkg.tar.xz`, also installable by pacman). `--compress auto\|zstd\|xz` controls this |
| `ktx-<ver>-1.x86_64.rpm` | `build-packages.sh` + `rpmbuild` | Spec `packaging/linux/raptor.spec`; skipped with a message when `rpmbuild` is not installed |
| `ktx-<ver>-linux-x64.tar.gz` | `mkpkg.py` | Portable folder with `raptor`, `README.txt`, `man/raptor.1`, `completions/`, `raptor.service`, licenses |

`mkpkg.py` can also be called directly:

```bash
python3 packaging/linux/mkpkg.py all --version 2.4.0 --binary dist/raptor --out dist/packages
python3 packaging/linux/mkpkg.py deb --version 2.4.0 --binary dist/raptor   # or arch | tarball
```

Reproducibility: pass `--epoch N` (or `SOURCE_DATE_EPOCH=N`) to pin tar mtimes and the gzip header timestamp.

Installed files (all formats): `/usr/bin/ktx`, man page `raptor.1`, `raptor` completions for bash (`/usr/share/bash-completion/completions/ktx`), zsh (`_ktx`) and fish (`raptor.fish`), user unit `raptor.service` running `/usr/bin/raptor dashboard --host 127.0.0.1 --port 8095`, and `LICENSE`, `LICENSE-BINARY.txt`, `THIRD_PARTY_NOTICES.md` under the distro's license/doc directory. Enable the service per user:

```bash
systemctl --user daemon-reload
systemctl --user enable --now raptor.service
journalctl --user -u raptor -f
```

The unit deliberately hardens only with `NoNewPrivileges=true`: the dashboard and any later `serve` need to read model folders in `$HOME` and write state under `~/.raptor`, and a systemd `ProtectHome`/`ReadWritePaths` policy would block that on arbitrary installs.

Arch users can also build from source with the binary-release `PKGBUILD` (and `.SRCINFO`) in `packaging/linux/`: it downloads `ktx-<ver>-linux-x64.tar.gz` from the release page (replace `OWNER` in `_repo`), or reuses a copy placed next to the `PKGBUILD` with `makepkg -si --skipinteg` because the checksum is marked `SKIP`.

RPM can be built directly:

```bash
rpmbuild -bb --define "ktx_version 2.4.0" --define "ktx_binary /abs/path/dist/ktx" \
  --define "ktx_root /abs/path/raptor" packaging/linux/raptor.spec
```

On the Windows development machine only the pure-Python builders were exercised (unit tests read back the `.deb` ar members, control fields, tar modes, `.PKGINFO` and tarball entries); `bash -n` validates the shell scripts. Real `dpkg-deb -I/-c`, `rpmbuild` and pacman installs happen in CI / on a Linux host with those tools installed.

## What ends up in the binary

`packaging/raptor.spec` bundles:

- `raptor_entry.py` and every `ktx.*` module (collected via `collect_submodules`)
- the upstream Apache-2.0 modules `tools/kinetrex/kt_*.py` as both hidden imports (for `import kt_ram`, `import kt_ui`, ...) and data files under `tools/kinetrex/` inside the bundle, so `raptor chat` and Windows `raptor ram` can load them at run time
- `LICENSE`, `packaging/LICENSE-BINARY.txt`, `packaging/THIRD_PARTY_NOTICES.md` under `licenses/`
- `ktx.finetune` + `ktx.peft_script` are bundled as ordinary pure-Python modules (the standalone trainer script is stored as a string in `peft_script.SCRIPT` and written under `~/.raptor/train/peft_trainer.py` on first training); PyTorch, transformers, PEFT and bitsandbytes are never bundled and live only in the optional trainer venv
- `psutil` and `pillow` are pulled in from the build environment because `raptor` imports them optionally

Excluded to keep the binary small: `tkinter`, Qt/PySide, `matplotlib`, `numpy`, `pytest`.

At run time the frozen app resolves `tools/kinetrex` relative to `sys._MEIPASS`, which is where the spec's `datas` place it.

## CI (GitHub Actions)

`.github/workflows/build.yml` runs on pushes, pull requests, tags (`v*`) and manual dispatch:

1. **test** — matrix `windows-latest`, `ubuntu-latest`: installs test deps, runs `python -X utf8 -m pytest raptor/tests -q`.
2. **build** - matrix Windows / Ubuntu: runs PyInstaller, smoke-tests the binary (`version`, `--version`, `doctor --quick --json`, then parses the JSON; `learn status --json`, `learn teach`, `learn diff`, `learn undo`, `train status --json`, `train explain --json`, `train setup --dry-run --json`, `train list --json` in an isolated `RAPTOR_HOME`), uploads artifacts `ktx-windows-x64` (`raptor.exe`) and `ktx-linux-x64` (`raptor`). On Linux it then installs `zstd` and `rpm` (for `rpmbuild`), runs `bash -n packaging/linux/build-packages.sh`, and builds `dist/packages/*` via `RAPTOR_BIN=dist/raptor KTX_OUT=dist/packages bash packaging/linux/build-packages.sh`; when `dpkg-deb` is available the deb is inspected (`dpkg-deb -I`, `dpkg-deb -c`). The packages are uploaded as artifact `ktx-linux-packages`.
3. **release** — on `v*` tags only: downloads all artifacts, copies them into `release/` (`ktx-windows-x64.exe`, `ktx-linux-x64`, and every file from `ktx-linux-packages` — `.deb`, `.pkg.tar.zst`, `.rpm`, portable `.tar.gz`), and attaches them to the GitHub release.

Note for the smoke test step: the workflow uses `shell: bash` on both runners so redirection produces plain UTF-8 JSON.

## Wheel / pip install

```bash
python -m pip install .
# or, for development:
python -m pip install -e ".[full]"
```

`pyproject.toml` declares the packages `raptor`, `tools`, and `tools.kinetrex`, so the upstream modules are installed next to `raptor` and are found by relative path. Build a wheel with:

```bash
python -m pip wheel . --no-deps -w dist
```

## Install scripts

After building:

```powershell
.\install.ps1                  # copies dist\raptor.exe to %LOCALAPPDATA%\Programs\raptor\raptor.exe
.\install.ps1 -AddToPath       # also appends that folder to your user PATH
```

```bash
./install.sh                   # copies dist/raptor to ~/.local/bin/ktx
```

Both scripts build the binary first if `dist/` is missing. `-AddToPath` / PATH edits are opt-in; open a new terminal afterwards.

## Tests

```bash
# from the repo root, using the build venv
.venv/Scripts/python.exe -X utf8 -m pytest raptor/tests -q     # Windows
.venv/bin/python -X utf8 -m pytest raptor/tests -q             # Linux/macOS
```

The `raptor` suite needs no GPU, no network and no real model files: GGUF parsing uses synthetic files in `tmp_path`, the planner is tested on synthetic profiles (including NVFP4-on-Ampere rejection and disk-tier speed ordering), and HTTP probes use local stub servers. `raptor/tests/test_extras.py` adds coverage for the 2.1 features: `benchstore.parse_bench_output` (JSON / markdown / CSV) and planner measured overrides, `diskbench.measure` on a temp folder, `roles.find_mmproj_for_plan`, server `build_command` flags / `diagnose_failure` / saved API keys / free-RAM clean, `pull` against a local Hugging Face API stub (tree listing, Range resume, SHA-256 mismatch, tokens, presets, explicit `--file`), `store` verify / dedupe / gc / space, `run` payload + `post_chat` and the `raptor run` CLI against a stub, `report` escaping, `doctor._check_disk_speed`, the new CLI arguments, and the deb / Arch / tarball builders. `raptor/tests/test_learn.py` adds coverage for the 2.2 self-learning harness: heuristic quality scoring and smart-rate windows, reflection JSON parsing + heuristic fallback, playbook versioning (teach / reinforce / forget / undo / revert / reset / train dry-run), skill budget + pruning, `finish_task` stats/journal/footer, config validation, the `raptor learn` CLI actions, the full `raptor run` pipeline against a local chat stub (plain draft → refined final with playbook injection → JSON reflection, draft kept when the rewrite scores lower, `--no-learn` / `--no-enhance` / `--no-reflect`, reflection failure fallback), and the report + dashboard `/api/learn` exposure.

`test_doctor_*` isolates config with `RAPTOR_HOME` and monkeypatches the probe, scanner and engine list. `test_extras.py`, `test_learn.py` and `test_finetune.py` use a `RAPTOR_HOME`/`RAPTOR_MODELS_DIR` fixture for the same reason, and `RAPTOR_HF_ENDPOINT` to point `pull` at the stub.

`raptor/tests/test_finetune.py` adds coverage for the 2.3 fine-tuning layer without a GPU, network or torch: SFT/DPO dataset export (min score, refusals, skip counters, duplicate collapse, deterministic hash split, SFT-only/both, `--out`, CLI and empty journal), `train` config validation, `raptor train setup` plan and stubbed pip steps (venv, external `train.python`, failure propagation, logs), training orchestration with a stubbed trainer/convert subprocess (trainer arguments, adapter files, metrics, eval gate accept → activation, adapter registry/list/get/prefix/active family matching, `off`/`remove`), gate rejection → `use` refusal and `--force`, `raptor train eval` rescore, missing-eval pending gate, failed trainer meta, dry-run plan with `--no-4bit`/`--merge`, guards for missing model/dataset/training runtime, auto-export from the journal and `--no-gguf`, the `raptor train` CLI flow (all actions, `remove --yes`), `server.build_command` `--lora` flags, `raptor serve`/`raptor run` auto-attach and `--no-lora`, report `training` + HTML section, and dashboard `/api/train`. The trainer subprocess is always stubbed (`finetune._exec`); real PyTorch training is not exercised by the suite.

On the reference machine (Python 3.11.0, Windows) the full suite is 67 tests and takes ~18 s.

The upstream `tools/kinetrex/tests` are standalone scripts with their own requirements (`tests/requirements.txt`); they are not collected by the `raptor` suite.

## Manual smoke checklist

```bash
raptor version
raptor home
raptor models --json | head
raptor models --all                               # presets + installed flags
raptor pull --list
raptor pull qwen3-4b --dry-run                    # resolve files without downloading
raptor fit "Devstral" --json
raptor doctor --json
raptor doctor --disk --disk-mb 32 --quick --json  # measures the model disk, saves diskprobe.json
raptor qualify --dry-run                          # prints the llama-bench command
raptor qualify "<small model>"                    # saves the measurement in benchmarks.json
raptor ram clean --dry-run --json
raptor verify --json
raptor dedupe --json                              # dry run; add --apply to hardlink
raptor gc --json                                  # dry run; add --apply to delete
raptor space --json --no-dupes
raptor report --json --no-doctor --out /tmp/ktx-report.json
raptor serve "<small model>" --dry-run --auth --parallel 2
raptor serve "<small model>"          # wait for "ready", then in another shell:
raptor ps
raptor run "Say hello in five words" --max-tokens 32    # learns after the task; dim before/after footer on stderr
raptor learn status
raptor learn diff                                 # before → after of the last learned change
raptor learn history
raptor learn teach "Give a short concrete example for abstract ideas." --tag examples
raptor learn undo                                 # revert the last change anytime
raptor learn train --dry-run                      # merge/prune preview (offline)
raptor learn export --out /tmp/ktx-ds             # SFT/DPO JSONL + eval_prompts.jsonl from the journal
raptor train status                               # adapters, active mappings, trainer runtime
raptor train setup --dry-run                      # show optional trainer venv / pip commands (installs nothing)
raptor train run --model "<local HF safetensors dir or hub id>" --dry-run   # LoRA plan + trainer command
raptor train list                                 # adapters with eval delta, gate, GGUF, ACTIVE
raptor train explain
raptor run "Say hello in five words" --no-learn   # plain call, nothing scored or recorded
curl http://127.0.0.1:8080/health
raptor stop
raptor dashboard                      # open http://127.0.0.1:8095/ (also GET /api/learn, /api/train)
```

Real fine-tuning is opt-in and not run by the smoke checklist: `raptor train setup` (optionally `--torch-index` for CUDA wheels), then `raptor train run --model <HF dir or hub id>` on a machine with a suitable GPU; inspect `train/adapters/<id>/eval_generations.json` and `eval_scores.json` before trusting an activation.

On Linux, also check the packages built by `packaging/linux/build-packages.sh`:

```bash
sudo apt install ./dist/packages/ktx_2.4.0-1_amd64.deb    # Debian/Ubuntu
sudo pacman -U dist/packages/ktx-2.4.0-1-x86_64.pkg.tar.zst   # Arch
sudo dnf install ./dist/packages/ktx-2.4.0-1.x86_64.rpm        # Fedora/RHEL
raptor version && man raptor
systemctl --user enable --now raptor.service && systemctl --user status raptor.service
```

For the frozen binary, replace `raptor` with `dist\raptor.exe` (Windows) or `dist/ktx` (Linux). The dashboard's live atlas bridge is verified by opening `http://127.0.0.1:8095/` and expanding the "RAPTOR live" pill.
