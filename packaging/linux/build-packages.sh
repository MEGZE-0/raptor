#!/usr/bin/env bash
# Build Linux packages for raptor from the PyInstaller binary.
#
#   packaging/linux/build-packages.sh
#
# Environment overrides:
#   RAPTOR_VERSION   version (default: read from pyproject.toml)
#   RAPTOR_BIN       Linux binary to package (default: dist/raptor)
#   RAPTOR_OUT       output directory (default: dist/packages)
#   RAPTOR_RPM       set to 0 to skip RPM even when rpmbuild exists
#
# Outputs:
#   raptor_<ver>-1_amd64.deb
#   raptor-<ver>-1-x86_64.pkg.tar.zst  (or .pkg.tar.xz when zstd is missing)
#   raptor-<ver>-1.x86_64.rpm          (only when rpmbuild is installed)
#   raptor-<ver>-linux-x64.tar.gz      portable tarball
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/../.." && pwd)"
cd "${ROOT}"

PY="${PYTHON:-python3}"
if ! command -v "${PY}" >/dev/null 2>&1; then
  PY=python
fi

VERSION="${RAPTOR_VERSION:-$(${PY} - <<'EOF'
import re
src = open('pyproject.toml', encoding='utf-8').read()
m = re.search(r'^version\s*=\s*"([^"]+)"', src, re.M)
print(m.group(1) if m else '0.0.0')
EOF
)}"

BIN="${RAPTOR_BIN:-dist/raptor}"
OUT="${RAPTOR_OUT:-dist/packages}"

if [ ! -f "${BIN}" ]; then
  echo "error: Linux binary '${BIN}' not found. Build it first:" >&2
  echo "  python -m PyInstaller --noconfirm --clean packaging/raptor.spec" >&2
  exit 1
fi

mkdir -p "${OUT}"
echo "==> raptor ${VERSION}: deb + Arch package + tarball -> ${OUT}"
"${PY}" packaging/linux/mkpkg.py all --version "${VERSION}" --binary "${BIN}" --out "${OUT}" --root "${ROOT}"

if [ "${RAPTOR_RPM:-1}" != "0" ] && command -v rpmbuild >/dev/null 2>&1; then
  echo "==> rpmbuild"
  TOP="${ROOT}/build/rpm"
  rm -rf "${TOP}"
  mkdir -p "${TOP}"/{BUILD,RPMS,SOURCES,SPECS,SRPMS}
  rpmbuild -bb \
    --define "_topdir ${TOP}" \
    --define "raptor_version ${VERSION}" \
    --define "raptor_binary ${ROOT}/${BIN}" \
    --define "raptor_root ${ROOT}" \
    "${ROOT}/packaging/linux/raptor.spec"
  cp "${TOP}"/RPMS/*/*.rpm "${OUT}/"
else
  echo "==> rpmbuild not found or skipped; RPM not built"
fi

echo "==> packages:"
ls -lh "${OUT}"
