# RAPTOR — Local inference, evolved.

![RAPTOR — Local inference, evolved.](branding/raptor-banner.png)

[![Release](https://img.shields.io/github/v/release/MEGZE-0/raptor?color=ffa13a&label=Release)](https://github.com/MEGZE-0/raptor/releases/latest)
[![License](https://img.shields.io/badge/License-Apache--2.0-6fe3a1)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-6fb4ff)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-ff6e1f)](https://github.com/MEGZE-0/raptor/releases)

**RAPTOR** is a cross-platform (Windows + Linux) **local AI cockpit** for `llama.cpp` models — built for both complete beginners and power users. It combines an animated 8-bit Ghost Rider pixel-skull terminal UI, a **0–100 device compatibility scoring system** ("higher score = better for your PC"), full-drive model auto-discovery, a zero-typing **Hugging Face Model Finder** (with Standard vs. Uncensored/Abliterated filtering), RAM & disk tools, diagnostics, a self-learning prompt harness, optional LoRA fine-tuning, and a local web dashboard.

---

## Quick Download & Install

### Windows (No Python Required)
1. Download **`RAPTOR-Setup.exe`** from the [Latest Release](https://github.com/MEGZE-0/raptor/releases/latest).
2. Double-click `RAPTOR-Setup.exe` — it installs `raptor.exe` to `%LOCALAPPDATA%\Programs\raptor`, adds `raptor` to your `PATH`, creates Desktop & Start Menu shortcuts, and scans your PC for existing models.
3. Open the **RAPTOR** shortcut (or run `raptor` in any terminal).

### Linux
```bash
git clone https://github.com/MEGZE-0/raptor.git
cd raptor
chmod +x build.sh install.sh
./install.sh
```
Or install `.deb`, Arch (`.pkg.tar.zst`), `.rpm`, or portable `.tar.gz` packages built via `packaging/linux/build-packages.sh`.

### From Source (Python 3.10+)
```bash
git clone https://github.com/MEGZE-0/raptor.git
cd raptor
pip install -e ".[full]"
raptor
```

---

## Key Features

- **Beginner-First Numbered Cockpit (`raptor` / `raptor shell`)**: Launch with `[1] Chat with AI`, `[2] Find & Download New Models`, `[3] Browse My Models`, `[4] Open Web Dashboard`, `[5] Check PC Health`, `[6] Free Up Memory (RAM)`, `[7] Scan Full PC / Drives`.
- **0–100 Model Scoring & RGB Progress Bars**: Every local and Hugging Face model is scored `0–100` for *your* exact GPU/RAM/disk (`BEST PICK`, `GREAT`, `GOOD`, `SLOW`, `WON'T FIT`) with plain-English speed and purpose labels.
- **Full-Drive Model Auto-Discovery (`raptor scan`)**: Scans all drives on your PC/laptop for `.gguf`, `.safetensors`, and `.onnx` models, shows their exact locations, and saves discovered folders automatically.
- **Zero-Typing Hugging Face Finder (`raptor search`)**: Filter by category (**General Chat**, **Coding & Agentic**, **Deep Thinking**, **Vision**, **Embeddings**) and **Standard (Censored)** vs. **Uncensored (Abliterated)**, then download with resumable `.part` files and SHA-256 verification (`raptor pull`).
- **Web Dashboard (`raptor dashboard`)**: Local control panel at `http://127.0.0.1:8095/console` with 1-click Hugging Face category/censored pills, **Scan Full PC**, RAM cleanup, doctor checks, and 1-click model launch.
- **Engine Management & Automatic Fallback**: Discovers `llama-server` / `llama-bench` (CUDA, Vulkan, Metal, HIP, SYCL, CPU) and automatically falls back across discovered engines if a custom model architecture/quant fails to load.
- **Self-Learning Harness & Optional LoRA Fine-Tuning**: `raptor run` / `raptor learn` tracks scored answers in a versioned prompt playbook; `raptor train` exports SFT/DPO datasets and trains QLoRA/LoRA adapters in an isolated trainer venv with an eval gate.

---

## Documentation & Links

- **Full CLI & Feature Guide**: [RAPTOR_README.md](./RAPTOR_README.md)
- **Wiki & Tutorials**: [GitHub Wiki](https://github.com/MEGZE-0/raptor/wiki)
- **Build & Packaging Guide**: [docs/BUILD.md](./docs/BUILD.md)
- **Changelog**: [CHANGELOG.md](./CHANGELOG.md)
- **Contributing**: [CONTRIBUTING.md](./CONTRIBUTING.md)
- **Security Policy**: [SECURITY.md](./SECURITY.md)

---

## Attribution & License

- Licensed under the **Apache License 2.0** — see [LICENSE](./LICENSE).
- Built around the unmodified Apache-2.0 open-core terminal modules in `tools/kinetrex/` from [Blaze-Workshop/KineT-rex](https://github.com/Blaze-Workshop/KineT-rex). See [packaging/THIRD_PARTY_NOTICES.md](./packaging/THIRD_PARTY_NOTICES.md) and [packaging/LICENSE-BINARY.txt](./packaging/LICENSE-BINARY.txt).
