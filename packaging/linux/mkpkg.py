#!/usr/bin/env python3
"""Build Linux packages for raptor with the Python standard library only.

Targets:
  deb      Debian/Ubuntu .deb (ar + control/data tar.gz, no dpkg-deb needed)
  arch     Arch Linux .pkg.tar.zst (or .pkg.tar.xz when zstd is missing on the
           build host; pacman installs both)
  tarball  portable raptor-<version>-linux-x64.tar.gz

The packages install the standalone Linux binary built by PyInstaller
(default: dist/raptor) plus the man page, shell completions, systemd user unit and
license files. This script never needs root: call it from the repo root, e.g.

    python3 packaging/linux/mkpkg.py all --version 2.4.0 --binary dist/raptor

RPM is built by packaging/linux/build-packages.sh with rpmbuild when available.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SUMMARY = "RAPTOR (raptor) - local AI cockpit for llama.cpp"
DESCRIPTION = (
    "RAPTOR is a cross-platform local AI cockpit and tooling layer for llama.cpp: "
    "fit planner with measured benchmarks, RAM tools, doctor, managed llama-server, "
    "terminal chat (KineT-rex TUI), web dashboard with a local JSON API, and a "
    "model catalog with resumable, SHA-256 verified downloads."
)
VENDOR = "RAPTOR (raptor) contributors"

DESKTOP_ENTRY = (
    "[Desktop Entry]\n"
    "Name=RAPTOR\n"
    "Comment=Local AI Cockpit for llama.cpp\n"
    "Exec=raptor app\n"
    "Icon=raptor\n"
    "Terminal=false\n"
    "Type=Application\n"
    "Categories=Development;Utility;\n"
)


def _epoch() -> int:
    raw = os.environ.get("SOURCE_DATE_EPOCH")
    if raw and raw.isdigit():
        return int(raw)
    return int(time.time())


def payload_files(root: Path, binary: Path) -> list[tuple[str, bytes, int]]:
    """(relative install path, bytes, mode) for every packaged file."""
    root = Path(root)
    binary = Path(binary)
    if not binary.is_file():
        raise SystemExit(f"binary not found: {binary} (build it with PyInstaller first)")
    items: list[tuple[str, bytes, int]] = [
        ("usr/bin/raptor", binary.read_bytes(), 0o755),
    ]
    man = root / "packaging" / "man" / "raptor.1"
    if not man.is_file():
        raise SystemExit(f"man page missing: {man}")
    items.append(("usr/share/man/man1/raptor.1.gz", gzip.compress(man.read_bytes(), mtime=0), 0o644))
    comp = root / "packaging" / "completions"
    for src, dest in (
        ("raptor.bash", "usr/share/bash-completion/completions/raptor"),
        ("raptor.zsh", "usr/share/zsh/vendor-completions/_raptor"),
        ("raptor.fish", "usr/share/fish/vendor_completions.d/raptor.fish"),
    ):
        p = comp / src
        if p.is_file():
            items.append((dest, p.read_bytes(), 0o644))
    unit = root / "packaging" / "linux" / "raptor.service"
    if unit.is_file():
        items.append(("usr/lib/systemd/user/raptor.service", unit.read_bytes(), 0o644))
    items.append(("usr/share/applications/raptor.desktop", DESKTOP_ENTRY.encode("utf-8"), 0o644))
    icon = root / "branding" / "raptor-icon.png"
    if icon.is_file():
        items.append(("usr/share/icons/hicolor/256x256/apps/raptor.png", icon.read_bytes(), 0o644))
    for src, dest in (
        ("LICENSE", "usr/share/doc/raptor/LICENSE"),
        ("packaging/LICENSE-BINARY.txt", "usr/share/doc/raptor/LICENSE-BINARY.txt"),
        ("packaging/THIRD_PARTY_NOTICES.md", "usr/share/doc/raptor/THIRD_PARTY_NOTICES.md"),
    ):
        p = root / src
        if p.is_file():
            items.append((dest, p.read_bytes(), 0o644))
    return items


# ---------------------------------------------------------------- tar helpers

def _tar_bytes(entries: list[tuple[str, bytes | None, int]], epoch: int) -> bytes:
    """Build a GNU tar archive in memory. name None-data entries are directories."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tf:
        for name, data, mode in entries:
            ti = tarfile.TarInfo(name)
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = "root"
            ti.mtime = epoch
            if data is None:
                ti.type = tarfile.DIRTYPE
                ti.mode = mode or 0o755
                ti.size = 0
                tf.addfile(ti)
            else:
                ti.type = tarfile.REGTYPE
                ti.mode = mode
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _gzip_bytes(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        gz.write(raw)
    return buf.getvalue()


def _dirs_for(items: list[tuple[str, bytes, int]]) -> list[str]:
    dirs: set[str] = set()
    for rel, _data, _mode in items:
        parts = rel.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add("/".join(parts[:i]))
    return sorted(dirs)


# ---------------------------------------------------------------- deb

def _ar_member(name: str, data: bytes, mtime: int) -> bytes:
    header = f"{name:<16}{mtime:<12}{0:<6}{0:<6}{'100644':<8}{len(data):<10}`\n".encode("ascii")
    pad = b"\n" if len(data) % 2 else b""
    return header + data + pad


def build_deb(out_dir: Path, version: str, root: Path, binary: Path, arch: str = "amd64",
              epoch: int | None = None) -> Path:
    epoch = _epoch() if epoch is None else epoch
    items = payload_files(root, binary)
    dirs = _dirs_for(items)
    data_entries: list[tuple[str, bytes | None, int]] = [("./", None, 0o755)]
    data_entries += [("./" + d + "/", None, 0o755) for d in dirs]
    data_entries += [("./" + rel, data, mode) for rel, data, mode in items]
    data_tar_gz = _gzip_bytes(_tar_bytes(data_entries, epoch))

    md5sums = "".join(f"{hashlib.md5(data).hexdigest()}  {rel}\n" for rel, data, _mode in items)
    installed_kib = max(1, sum(len(data) for _rel, data, _mode in items) // 1024)
    control = (
        f"Package: raptor\n"
        f"Version: {version}-1\n"
        f"Section: utils\n"
        f"Priority: optional\n"
        f"Architecture: {arch}\n"
        f"Depends: libc6 (>= 2.31)\n"
        f"Installed-Size: {installed_kib}\n"
        f"Maintainer: {VENDOR} <raptor@localhost>\n"
        f"Description: {SUMMARY}\n"
        f" RAPTOR is a cross-platform local AI cockpit and tooling layer for llama.cpp:\n"
        f" fit planner with measured benchmarks, RAM tools, doctor, managed\n"
        f" llama-server, terminal chat (KineT-rex TUI), web dashboard with a local\n"
        f" JSON API, and a model catalog with resumable, SHA-256 verified downloads.\n"
    ).encode("utf-8")
    ctrl_entries: list[tuple[str, bytes | None, int]] = [
        ("./", None, 0o755),
        ("./control", control, 0o644),
        ("./md5sums", md5sums.encode("utf-8"), 0o644),
    ]
    control_tar_gz = _gzip_bytes(_tar_bytes(ctrl_entries, epoch))

    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"raptor_{version}-1_{arch}.deb"
    blob = (b"!<arch>\n"
            + _ar_member("debian-binary", b"2.0\n", epoch)
            + _ar_member("control.tar.gz", control_tar_gz, epoch)
            + _ar_member("data.tar.gz", data_tar_gz, epoch))
    out.write_bytes(blob)
    return out


# ---------------------------------------------------------------- Arch

def build_arch(out_dir: Path, version: str, root: Path, binary: Path, arch: str = "x86_64",
               compress: str = "auto", epoch: int | None = None) -> Path:
    epoch = _epoch() if epoch is None else epoch
    items = payload_files(root, binary)
    size = sum(len(data) for _rel, data, _mode in items)
    pkginfo = (
        f"pkgname = raptor\n"
        f"pkgbase = raptor\n"
        f"pkgver = {version}-1\n"
        f"pkgdesc = {SUMMARY}\n"
        f"url = https://github.com/\n"
        f"builddate = {epoch}\n"
        f"packager = {VENDOR}\n"
        f"size = {size}\n"
        f"arch = {arch}\n"
        f"license = Apache-2.0\n"
        f"depend = glibc\n"
        f"depend = gcc-libs\n"
    ).encode("utf-8")
    entries: list[tuple[str, bytes | None, int]] = [(".PKGINFO", pkginfo, 0o644)]
    entries += [(rel, data, mode) for rel, data, mode in items]
    raw = _tar_bytes(entries, epoch)

    out_dir.mkdir(parents=True, exist_ok=True)
    zstd = shutil.which("zstd")
    if compress == "zstd" and not zstd:
        raise SystemExit("zstd is required for --compress zstd but was not found on PATH")
    if compress == "xz" or not zstd:
        blob = lzma.compress(raw, preset=6)
        ext = ".xz"
        used = "xz (zstd not found)" if compress == "auto" else "xz"
    else:
        proc = subprocess.run([zstd, "-q", "-c", "-19"], input=raw, capture_output=True)
        if proc.returncode != 0:
            raise SystemExit("zstd failed: " + proc.stderr.decode("utf-8", "replace"))
        blob = proc.stdout
        ext = ".zst"
        used = "zstd"
    out = out_dir / f"raptor-{version}-1-{arch}.pkg.tar{ext}"
    out.write_bytes(blob)
    print(f"  arch package compression: {used}")
    return out


# ---------------------------------------------------------------- portable tarball

_TARBALL_README = """RAPTOR (raptor) {version} - portable Linux x64 build
================================================

This folder contains the standalone single-file binary `raptor` (Python bundled
by PyInstaller; no system Python needed).

Quick start
-----------
  ./raptor version
  ./raptor doctor --disk
  ./raptor models --all
  ./raptor pull qwen3-4b
  ./raptor run "hello" --max-tokens 128
  ./raptor dashboard            # http://127.0.0.1:8095

Install into ~/.local (optional)
--------------------------------
  install -Dm755 raptor ~/.local/bin/raptor
  install -Dm644 completions/raptor.bash ~/.local/share/bash-completion/completions/raptor
  install -Dm644 man/raptor.1 ~/.local/share/man/man1/raptor.1
  install -Dm644 raptor.desktop ~/.local/share/applications/raptor.desktop
  install -Dm644 raptor.png ~/.local/share/icons/hicolor/256x256/apps/raptor.png
  cp raptor.service ~/.config/systemd/user/   # optional dashboard service

You still need a llama.cpp engine (llama-server + llama-bench): point
`engine_dir` in ~/.raptor/config.json or RAPTOR_ENGINE_DIR at it, or keep
the engine folder next to the models.

License: Apache-2.0 (see LICENSE). Upstream KineT-rex TUI modules are Apache-2.0.
"""


def build_tarball(out_dir: Path, version: str, root: Path, binary: Path,
                  epoch: int | None = None) -> Path:
    epoch = _epoch() if epoch is None else epoch
    root = Path(root)
    top = f"raptor-{version}-linux-x64"
    entries: list[tuple[str, bytes | None, int]] = [(top + "/", None, 0o755)]
    entries.append((top + "/raptor", Path(binary).read_bytes(), 0o755))
    entries.append((top + "/README.txt", _TARBALL_README.format(version=version).encode("utf-8"), 0o644))
    entries.append((top + "/raptor.desktop", DESKTOP_ENTRY.encode("utf-8"), 0o644))
    icon = root / "branding" / "raptor-icon.png"
    if icon.is_file():
        entries.append((top + "/raptor.png", icon.read_bytes(), 0o644))
    for sub, src in (
        ("completions/raptor.bash", "packaging/completions/raptor.bash"),
        ("completions/raptor.zsh", "packaging/completions/raptor.zsh"),
        ("completions/raptor.fish", "packaging/completions/raptor.fish"),
        ("man/raptor.1", "packaging/man/raptor.1"),
        ("raptor.service", "packaging/linux/raptor.service"),
        ("LICENSE", "LICENSE"),
        ("LICENSE-BINARY.txt", "packaging/LICENSE-BINARY.txt"),
        ("THIRD_PARTY_NOTICES.md", "packaging/THIRD_PARTY_NOTICES.md"),
    ):
        p = root / src
        if p.is_file():
            entries.append((top + "/" + sub, p.read_bytes(), 0o755 if sub == "raptor" else 0o644))
    # explicit directory entries so extraction does not depend on umask
    for d in (top + "/completions/", top + "/man/"):
        entries.insert(1, (d, None, 0o755))
    raw = _tar_bytes(entries, epoch)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{top}.tar.gz"
    out.write_bytes(_gzip_bytes(raw))
    return out


# ---------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mkpkg", description=__doc__.splitlines()[0])
    ap.add_argument("target", choices=["deb", "arch", "tarball", "all"])
    ap.add_argument("--version", required=True)
    ap.add_argument("--binary", default="dist/raptor")
    ap.add_argument("--root", default=".")
    ap.add_argument("--out", default="dist/packages")
    ap.add_argument("--arch", default="amd64", help="Debian architecture name")
    ap.add_argument("--arch-arch", default="x86_64", help="Arch Linux architecture name")
    ap.add_argument("--compress", choices=["auto", "zstd", "xz"], default="auto",
                    help="Arch package compression (auto = zstd if available, else xz)")
    ap.add_argument("--epoch", type=int, default=None, help="SOURCE_DATE_EPOCH override")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    binary = Path(a.binary)
    if not binary.is_absolute():
        binary = (root / binary).resolve()
    out_dir = Path(a.out)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()
    targets = ["deb", "arch", "tarball"] if a.target == "all" else [a.target]
    built: list[Path] = []
    for t in targets:
        if t == "deb":
            built.append(build_deb(out_dir, a.version, root, binary, a.arch, a.epoch))
        elif t == "arch":
            built.append(build_arch(out_dir, a.version, root, binary, a.arch_arch, a.compress, a.epoch))
        elif t == "tarball":
            built.append(build_tarball(out_dir, a.version, root, binary, a.epoch))
    for p in built:
        print(f"built {p} ({p.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
