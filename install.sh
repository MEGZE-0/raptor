#!/usr/bin/env bash
# Install RAPTOR (raptor) for the current user on Linux/macOS.
# Builds dist/raptor with build.sh when missing, copies it to ~/.local/bin/raptor,
# installs shell completions, man page, and desktop entry into ~/.local/share,
# and runs `raptor setup --yes` (unless --no-setup is given).
# Usage: ./install.sh [--force] [--skip-tests] [--no-setup] [--bin DIR]
set -euo pipefail
cd "$(dirname "$0")"

FORCE=0
SKIP_TESTS=0
NO_SETUP=0
BIN_DIR="${HOME}/.local/bin"
DATA_DIR="${XDG_DATA_HOME:-${HOME}/.local/share}"

while [ $# -gt 0 ]; do
  case "$1" in
    --force) FORCE=1 ;;
    --skip-tests) SKIP_TESTS=1 ;;
    --no-setup) NO_SETUP=1 ;;
    --bin) shift; BIN_DIR="${1:?--bin needs a directory}" ;;
    -h|--help) sed -n '2,6p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ "$FORCE" = 1 ] || [ ! -x dist/raptor ]; then
  echo "==> building dist/raptor"
  args=()
  [ "$SKIP_TESTS" = 1 ] && args+=(--skip-tests)
  ./build.sh "${args[@]}"
fi
[ -x dist/raptor ] || { echo "build did not produce dist/raptor" >&2; exit 1; }

mkdir -p "$BIN_DIR"
install -m 0755 dist/raptor "$BIN_DIR/raptor"
echo "installed: $BIN_DIR/raptor"

# Install completions, man page, and desktop entry into ~/.local/share when writable
if mkdir -p "$DATA_DIR" 2>/dev/null && [ -w "$DATA_DIR" ]; then
  if [ -f packaging/completions/raptor.bash ]; then
    mkdir -p "$DATA_DIR/bash-completion/completions"
    install -m 0644 packaging/completions/raptor.bash "$DATA_DIR/bash-completion/completions/raptor"
    echo "installed: $DATA_DIR/bash-completion/completions/raptor"
  fi
  if [ -f packaging/completions/raptor.zsh ]; then
    mkdir -p "$DATA_DIR/zsh/site-functions"
    install -m 0644 packaging/completions/raptor.zsh "$DATA_DIR/zsh/site-functions/_raptor"
    echo "installed: $DATA_DIR/zsh/site-functions/_raptor"
  fi
  if [ -f packaging/completions/raptor.fish ]; then
    mkdir -p "$DATA_DIR/fish/vendor_completions.d"
    install -m 0644 packaging/completions/raptor.fish "$DATA_DIR/fish/vendor_completions.d/raptor.fish"
    echo "installed: $DATA_DIR/fish/vendor_completions.d/raptor.fish"
  fi
  if [ -f packaging/man/raptor.1 ]; then
    mkdir -p "$DATA_DIR/man/man1"
    install -m 0644 packaging/man/raptor.1 "$DATA_DIR/man/man1/raptor.1"
    echo "installed: $DATA_DIR/man/man1/raptor.1"
  fi
  if [ -f branding/raptor-icon.png ]; then
    mkdir -p "$DATA_DIR/icons/hicolor/256x256/apps"
    install -m 0644 branding/raptor-icon.png "$DATA_DIR/icons/hicolor/256x256/apps/raptor.png"
  fi
  mkdir -p "$DATA_DIR/applications"
  cat > "$DATA_DIR/applications/raptor.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=RAPTOR
Comment=Local AI Cockpit
Exec=$BIN_DIR/raptor shell
Icon=raptor
Terminal=true
Categories=Development;Utility;
EOF
  echo "installed: $DATA_DIR/applications/raptor.desktop"
fi

if [ "$NO_SETUP" = 0 ]; then
  echo "==> configuring RAPTOR defaults (setup --yes)"
  "$BIN_DIR/raptor" setup --yes || echo "warning: raptor setup exited with status $?" >&2
fi

case ":${PATH}:" in
  *":${BIN_DIR}:"*) echo "run: raptor version" ;;
  *) echo "note: $BIN_DIR is not on your PATH yet."
     echo "      add this to your shell profile:  export PATH=\"$BIN_DIR:\$PATH\""
     echo "      or run it now:  $BIN_DIR/raptor home" ;;
esac
