# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the standalone RAPTOR Windows Setup installer."""
import os

ROOT = os.path.dirname(SPECPATH)
ICON = os.path.join(ROOT, "branding", "raptor-icon.ico")
ICON = ICON if os.path.isfile(ICON) else None
RAPTOR_EXE = os.path.join(ROOT, "dist", "raptor.exe")

a = Analysis(
    [os.path.join(ROOT, "packaging", "setup_win.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[(RAPTOR_EXE, ".")],
    hiddenimports=[],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6", "PySide2", "PySide6", "matplotlib", "numpy", "pytest", "PIL"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="RAPTOR-Setup",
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
