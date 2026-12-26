#!/usr/bin/env bash
# Build RAPTOR (raptor) for Linux (and macOS) -> dist/raptor
# Usage: ./build.sh [--clean] [--skip-tests]
set -euo pipefail
cd "$(dirname "$0")"

CLEAN=0; SKIP_TESTS=0
for a in "$@"; do
  case "$a" in
    --clean) CLEAN=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"
if [ "$CLEAN" = 1 ]; then rm -rf .venv build dist; fi
if [ ! -x .venv/bin/python ]; then
  echo "==> creating venv"
  "$PY" -m venv .venv
fi
VPY=.venv/bin/python
echo "==> installing dependencies"
"$VPY" -m pip install --quiet --upgrade pip
"$VPY" -m pip install --quiet pytest psutil pillow pyinstaller

if [ "$SKIP_TESTS" = 0 ]; then
  echo "==> running unit tests"
  "$VPY" -m pytest raptor/tests -q
fi

echo "==> building dist/raptor"
"$VPY" -m PyInstaller --noconfirm --clean packaging/raptor.spec
ls -lh dist/raptor
echo "    smoke test:  ./dist/raptor version"
