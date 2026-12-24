# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for KineT-rex Super (ktx) - Windows and Linux single-file builds.

Build from the repo root:
    python -m PyInstaller --noconfirm --clean packaging/ktx.spec
Outputs: dist/ktx.exe (Windows), dist/ktx (Linux/macOS).
"""
import glob
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.dirname(SPECPATH)
TOOLS = os.path.join(ROOT, "tools", "kinetrex")

hidden = collect_submodules("ktx")
# upstream KineT-rex TUI modules are loaded dynamically by `ktx chat`
for f in glob.glob(os.path.join(TOOLS, "*.py")):
    mod = os.path.splitext(os.path.basename(f))[0]
    if mod not in ("conftest",):
        hidden.append(mod)

# ship the Apache-2.0 TUI modules as data so `ktx chat` works inside the frozen bundle
datas = [(f, os.path.join("tools", "kinetrex")) for f in glob.glob(os.path.join(TOOLS, "*.py"))]
license_file = os.path.join(ROOT, "LICENSE")
if os.path.isfile(license_file):
    datas.append((license_file, "licenses"))
for extra in ("packaging/LICENSE-BINARY.txt", "packaging/THIRD_PARTY_NOTICES.md"):
    p = os.path.join(ROOT, extra)
    if os.path.isfile(p):
        datas.append((p, "licenses"))

a = Analysis(
    [os.path.join(ROOT, "ktx_entry.py")],
    pathex=[ROOT, TOOLS],
    binaries=[],
    datas=datas,
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "matplotlib", "numpy", "pytest"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="ktx",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
