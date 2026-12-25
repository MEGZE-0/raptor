# RAPTOR Documentation & Wiki

Welcome to the **RAPTOR** (`v2.4.0`) documentation.

---

## 1. Installation Guide

### Windows (Standalone Installer — No Python Required)
1. Download **`RAPTOR-Setup.exe`** from [Releases](https://github.com/MEGZE-0/raptor/releases/latest).
2. Double-click `RAPTOR-Setup.exe`. It installs `raptor.exe` to `%LOCALAPPDATA%\Programs\raptor\raptor.exe`, adds it to your user `PATH`, creates Desktop & Start Menu shortcuts (`RAPTOR`), and runs `raptor setup --yes` to discover your models and engines.
3. Open **RAPTOR** from your Desktop shortcut or type `raptor` in any terminal.

### Linux
```bash
git clone https://github.com/MEGZE-0/raptor.git
cd raptor
chmod +x build.sh install.sh
./install.sh
```
Or build `.deb`, Arch (`.pkg.tar.zst`), `.rpm`, and `.tar.gz` packages with `bash packaging/linux/build-packages.sh`.

---

## 2. How 0–100 Model Scoring Works

Every local and Hugging Face model is scored from **0 to 100** for *your* specific hardware (GPU VRAM, system RAM, and free disk space):

| Score | Rating | Meaning |
|---|---|---|
| **85–100** | `BEST PICK` | Fits cleanly on your GPU (capable 7B+ or fast model), smooth and responsive. |
| **70–84** | `GREAT` | Runs well on your GPU or fast hybrid GPU + RAM. |
| **50–69** | `GOOD` | Runs across GPU + RAM; good for larger models. |
| **25–49** | `SLOW` | Streams from disk (`mmap`) or heavy CPU; noticeable wait. |
| **0–24** | `WON'T FIT` | Exceeds available memory or free disk space. |

**Rule of thumb:** Pick the **highest number**!

---

## 3. Finding & Downloading Models from Hugging Face

- **Interactive (`raptor` / `raptor shell`)**: Choose **`[2] Find & Download New Models`**, pick a category (`Chat`, `Coding & Agentic`, `Deep Thinking`, `Vision`, `Embeddings`), pick **`Standard (Censored)`** or **`Uncensored (Abliterated)`**, and type a number to download.
- **CLI**:
  ```bash
  raptor search --category coding --uncensored --compatible
  raptor pull unsloth/Qwen3-4B-GGUF
  ```

---

## 4. Full-Drive Model Auto-Discovery

If you already have `.gguf`, `.safetensors`, or `.onnx` models anywhere on your PC or laptop:
```bash
raptor scan
```
Or choose **`[7] Scan Full PC / Drives for Models`** in the interactive cockpit (or click **Scan Full PC for Models** in the Web Dashboard). Discovered folders are saved to `~\.raptor\config.json`.

---

## 5. Web Dashboard & Local API

Start the dashboard with `raptor dashboard` and open **http://127.0.0.1:8095/console**:
- `GET /api/health` — app name, version, brand
- `GET /api/status` — hardware, RAM, server status
- `GET /api/models` — local models sorted by `Score /100`
- `GET /api/hf/search?q=...&category=...&censored=...&compatible=1` — Hugging Face search with device compatibility
- `POST /api/scan` — full-drive model discovery
- `POST /api/pull` — download a preset or `owner/repo`
- `POST /api/server/start` / `POST /api/server/stop` — manage `llama-server`
