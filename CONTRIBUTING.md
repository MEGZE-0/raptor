# Contributing to RAPTOR

Thank you for your interest in contributing to **RAPTOR**!

## Development Setup

```bash
git clone https://github.com/MEGZE-0/raptor.git
cd raptor
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -e ".[test]"
```

## Running Tests

```bash
pytest raptor/tests -q
```

## Guidelines

1. **Zero required runtime dependencies**: The `raptor/` runtime must stay pure Python standard library (`psutil` and `pillow` are optional extras).
2. **Preserve `--json` purity**: Any CLI command supporting `--json` must emit valid JSON on stdout with zero ANSI escape sequences or spinners.
3. **Windows `cp1252` & non-TTY safety**: Terminal UI helpers in `raptor/tui.py` must gracefully fall back when stdout is piped or non-UTF-8.
4. **Upstream attribution**: Keep `tools/kinetrex/` and Apache-2.0 notices (`LICENSE`, `packaging/THIRD_PARTY_NOTICES.md`) intact.

## Building Releases Locally

- **Windows**: `.\build.ps1` produces `dist\raptor.exe` and `dist\RAPTOR-Setup.exe`.
- **Linux**: `./build.sh` produces `dist/raptor`, and `bash packaging/linux/build-packages.sh` builds `.deb`, Arch, `.rpm`, and `.tar.gz` packages.
