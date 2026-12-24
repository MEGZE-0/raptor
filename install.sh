#!/usr/bin/env bash
# Install KineT-rex Super (ktx) for the current user on Linux/macOS.
# Builds dist/ktx with build.sh when missing, then copies it to ~/.local/bin/ktx.
# Usage: ./install.sh [--force] [--skip-tests] [--bin DIR]
set -euo pipefail
cd "$(dirname "$0")"

FORCE=0
SKIP_TESTS=0
BIN_DIR="${HOME}/.local/bin"
while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --bin) shift; BIN_DIR="${1:?--bin needs a directory}" ;;
    -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ "$FORCE" = 1 ] || [ ! -x dist/ktx ]; then
  echo "==> building dist/ktx"
  args=()
  [ "$SKIP_TESTS" = 1 ] && args+=(--skip-tests)
  ./build.sh "${args[@]}"
fi
[ -x dist/ktx ] || { echo "build did not produce dist/ktx" >&2; exit 1; }

mkdir -p "$BIN_DIR"
install -m 0755 dist/ktx "$BIN_DIR/ktx"
echo "installed: $BIN_DIR/ktx"
case ":${PATH}:" in
  *":${BIN_DIR}:"*) echo "run: ktx version" ;;
  *) echo "note: $BIN_DIR is not on your PATH yet."
     echo "      add this to your shell profile:  export PATH=\"$BIN_DIR:\$PATH\""
     echo "      or run it now:  $BIN_DIR/ktx home" ;;
esac
