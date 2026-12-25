# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for RAPTOR (raptor) - Windows and Linux single-file builds.

Build from the repo root:
    python -m PyInstaller --noconfirm --clean packaging/raptor.spec
Outputs: dist/raptor.exe (Windows), dist/raptor (Linux/macOS).

The Windows executable icon is branding/raptor-icon.ico, generated from the
pixel-skull grids in raptor/brand.py by branding/build_brand.py (Pillow).
"""
import glob
import os

from PyInstaller.utils.hooks import collect_submodules

ROOT = os.path.dirname(SPECPATH)
TOOLS = os.path.join(ROOT, "tools", "kinetrex")
ICON = os.path.join(ROOT, "branding", "raptor-icon.ico")
ICON = ICON if os.path.isfile(ICON) else None

hidden = collect_submodules("raptor")
# upstream KineT-rex TUI modules are loaded dynamically by `raptor chat`
for f in glob.glob(os.path.join(TOOLS, "*.py")):
    mod = os.path.splitext(os.path.basename(f))[0]
    if mod not in ("conftest",):
        hidden.append(mod)

# ship the Apache-2.0 TUI modules as data so `raptor chat` works inside the frozen bundle
datas = [(f, os.path.join("tools", "kinetrex")) for f in glob.glob(os.path.join(TOOLS, "*.py"))]
license_file = os.path.join(ROOT, "LICENSE")
if os.path.isfile(license_file):
    datas.append((license_file, "licenses"))
for extra in ("packaging/LICENSE-BINARY.txt", "packaging/THIRD_PARTY_NOTICES.md"):
    p = os.path.join(ROOT, extra)
    if os.path.isfile(p):
        datas.append((p, "licenses"))

a = Analysis(
    [os.path.join(ROOT, "raptor_entry.py")],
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
    name="raptor",
    icon=ICON,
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
