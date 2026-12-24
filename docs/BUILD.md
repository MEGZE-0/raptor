# Building KineT-rex Super (`ktx`)

`ktx` is pure Python 3.10+ with no required third-party runtime packages. Optional extras (`psutil`, `pillow`) improve hardware probing and enable some upstream chat TUI features; the single-file builds bundle them.

## Prerequisites

- Python 3.10, 3.11 or 3.12 (3.11 is what CI uses)
- On Linux: `python3-venv` (Debian/Ubuntu: `sudo apt install python3-venv python3-pip`)
- Network access for the first dependency install (`pytest`, `psutil`, `pillow`, `pyinstaller`)

You do **not** need Rust, Go, a C compiler, or the CUDA/Vulkan SDK to build `ktx`. The inference engine (`llama-server`) is a separate runtime that `ktx` discovers at run time.

## Windows

```powershell
cd kinetrex-super
.\build.ps1                 # creates .venv, installs deps, runs tests, builds dist\ktx.exe
.\build.ps1 -Clean          # recreate .venv first
.\build.ps1 -SkipTests      # skip pytest
.\build.ps1 -Python "C:\Path\To\python.exe"
```

The script:

1. Creates `.venv` using `py -3` (or `-Python`).
2. Installs `pytest psutil pillow pyinstaller` into it.
3. Runs `pytest ktx/tests -q`.
4. Runs `PyInstaller --noconfirm --clean packaging/ktx.spec`.
5. Prints the size of `dist\ktx.exe` (about 14 MB; one-file, console subsystem, no UPX).

## Linux and macOS

```bash
cd kinetrex-super
chmod +x build.sh
./build.sh                  # creates .venv, installs deps, runs tests, builds dist/ktx
./build.sh --clean          # remove .venv, build, dist first
./build.sh --skip-tests
PYTHON=python3.11 ./build.sh
```

Output: `dist/ktx` (single ELF/Mach-O file). Smoke test: `./dist/ktx version`.

PyInstaller cannot cross-compile: Windows binaries must be built on Windows, Linux binaries on Linux. The CI workflow does both.

## What ends up in the binary

`packaging/ktx.spec` bundles:

- `ktx_entry.py` and every `ktx.*` module (collected via `collect_submodules`)
- the upstream Apache-2.0 modules `tools/kinetrex/kt_*.py` as both hidden imports (for `import kt_ram`, `import kt_ui`, ...) and data files under `tools/kinetrex/` inside the bundle, so `ktx chat` and Windows `ktx ram` can load them at run time
- `LICENSE`, `packaging/LICENSE-BINARY.txt`, `packaging/THIRD_PARTY_NOTICES.md` under `licenses/`
- `psutil` and `pillow` are pulled in from the build environment because `ktx` imports them optionally

Excluded to keep the binary small: `tkinter`, Qt/PySide, `matplotlib`, `numpy`, `pytest`.

At run time the frozen app resolves `tools/kinetrex` relative to `sys._MEIPASS`, which is where the spec's `datas` place it.

## CI (GitHub Actions)

`.github/workflows/build.yml` runs on pushes, pull requests, tags (`v*`) and manual dispatch:

1. **test** — matrix `windows-latest`, `ubuntu-latest`: installs test deps, runs `python -X utf8 -m pytest ktx/tests -q`.
2. **build** — matrix Windows / Ubuntu: runs PyInstaller, smoke-tests the binary (`version`, `--version`, `doctor --quick --json`, then parses the JSON), uploads artifacts `ktx-windows-x64` (`ktx.exe`) and `ktx-linux-x64` (`ktx`).
3. **release** — on `v*` tags only: downloads both artifacts, renames them `ktx-windows-x64.exe` and `ktx-linux-x64`, and attaches them to the GitHub release.

Note for the smoke test step: the workflow uses `shell: bash` on both runners so redirection produces plain UTF-8 JSON.

## Wheel / pip install

```bash
python -m pip install .
# or, for development:
python -m pip install -e ".[full]"
```

`pyproject.toml` declares the packages `ktx`, `tools`, and `tools.kinetrex`, so the upstream modules are installed next to `ktx` and are found by relative path. Build a wheel with:

```bash
python -m pip wheel . --no-deps -w dist
```

## Install scripts

After building:

```powershell
.\install.ps1                  # copies dist\ktx.exe to %LOCALAPPDATA%\Programs\ktx\ktx.exe
.\install.ps1 -AddToPath       # also appends that folder to your user PATH
```

```bash
./install.sh                   # copies dist/ktx to ~/.local/bin/ktx
```

Both scripts build the binary first if `dist/` is missing. `-AddToPath` / PATH edits are opt-in; open a new terminal afterwards.

## Tests

```bash
# from the repo root, using the build venv
.venv/Scripts/python.exe -X utf8 -m pytest ktx/tests -q     # Windows
.venv/bin/python -X utf8 -m pytest ktx/tests -q             # Linux/macOS
```

The `ktx` suite needs no GPU, no network and no real model files: GGUF parsing uses synthetic files in `tmp_path`, the planner is tested on synthetic profiles (including NVFP4-on-Ampere rejection and disk-tier speed ordering), and the HTTP health probe uses a local stub server. `test_doctor_*` isolates config with `KTX_HOME` and monkeypatches the probe, scanner and engine list.

The upstream `tools/kinetrex/tests` are standalone scripts with their own requirements (`tests/requirements.txt`); they are not collected by the `ktx` suite.

## Manual smoke checklist

```bash
ktx version
ktx home
ktx models --json | head
ktx fit "Devstral" --json
ktx doctor --json
ktx ram clean --dry-run --json
ktx serve "<small model>" --dry-run
ktx serve "<small model>"          # wait for "ready", then in another shell:
ktx ps
curl http://127.0.0.1:8080/health
ktx stop
ktx dashboard                      # open http://127.0.0.1:8095/
```

For the frozen binary, replace `ktx` with `dist\ktx.exe` (Windows) or `dist/ktx` (Linux). The dashboard's live atlas bridge is verified by opening `http://127.0.0.1:8095/` and expanding the "KTX live" pill.
