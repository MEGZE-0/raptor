#!/usr/bin/env bash
# Build KineT-rex Super (ktx) for Linux (and macOS) -> dist/ktx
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
  "$VPY" -m pytest ktx/tests -q
fi

echo "==> building dist/ktx"
"$VPY" -m PyInstaller --noconfirm --clean packaging/ktx.spec
ls -lh dist/ktx
echo "    smoke test:  ./dist/ktx version"
