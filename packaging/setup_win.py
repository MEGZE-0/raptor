"""Standalone Windows installer for RAPTOR (bundled as RAPTOR-Setup.exe).

Can be copied to any Windows PC (desktop, laptop, USB) with no Python or repo
required. Installs raptor.exe to %LOCALAPPDATA%\\Programs\\raptor\\raptor.exe,
adds it to User PATH, creates Desktop & Start Menu shortcuts, and runs
`raptor setup --yes`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def _resource_dir() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base)
    return Path(__file__).resolve().parent.parent / "dist"


def _stop_running(target: Path) -> None:
    if os.name != "nt":
        return
    ps = (
        f"$t = '{str(target).replace(chr(39), chr(39)*2)}'; "
        "Get-Process -Name raptor -ErrorAction SilentlyContinue | "
        "Where-Object { $_.Path -and ($_.Path -ieq $t) } | "
        "ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=10)
    time.sleep(0.3)


def _add_to_user_path(dest: Path) -> bool:
    import winreg
    dest_s = str(dest)
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
        try:
            cur, _ = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            cur = ""
        parts = [p for p in str(cur).split(";") if p.strip()]
        if any(p.rstrip("\\").lower() == dest_s.rstrip("\\").lower() for p in parts):
            return False
        new_path = ";".join(parts + [dest_s])
        winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, new_path)
    try:
        import ctypes
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, None)
    except Exception:
        pass
    return True


def _create_shortcuts(target: Path) -> list[str]:
    ps = (
        f"$t = '{str(target).replace(chr(39), chr(39)*2)}'; "
        "$w = New-Object -ComObject WScript.Shell; "
        "$out = @(); "
        "foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) { "
        "  if ($d) { "
        "    $p = Join-Path $d 'RAPTOR.lnk'; "
        "    $s = $w.CreateShortcut($p); "
        "    $s.TargetPath = $t; "
        "    $s.Arguments = 'app'; "
        "    $s.WindowStyle = 7; "
        "    $s.WorkingDirectory = $env:USERPROFILE; "
        "    $s.Description = 'RAPTOR - Local AI Cockpit'; "
        "    $s.IconLocation = \"$t,0\"; "
        "    $s.Save(); "
        "    $out += $p "
        "  } "
        "}; "
        "$out -join '|'"
    )
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, timeout=15)
    return [p for p in (r.stdout or "").strip().split("|") if p]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="RAPTOR-Setup", description="Install RAPTOR on Windows")
    ap.add_argument("--silent", action="store_true", help="non-interactive install (no prompt)")
    ap.add_argument("--no-launch", action="store_true", help="do not offer to launch RAPTOR after install")
    args = ap.parse_args(argv)

    print()
    print("  ============================================")
    print("    RAPTOR 2.4.0 — Windows Setup Installer")
    print("    Local inference, evolved.")
    print("  ============================================")
    print()

    src_exe = _resource_dir() / "raptor.exe"
    if not src_exe.is_file():
        print(f"ERROR: bundled raptor.exe not found at {src_exe}")
        if not args.silent:
            input("Press Enter to exit...")
        return 1

    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    dest_dir = local_app / "Programs" / "raptor"
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "raptor.exe"

    print(f"[1/4] Installing to {target} ...")
    _stop_running(target)
    shutil.copy2(src_exe, target)
    print("      OK")

    print("[2/4] Configuring User PATH ...")
    added = _add_to_user_path(dest_dir)
    print("      Added to PATH" if added else "      Already on PATH")

    print("[3/4] Creating Desktop & Start Menu shortcuts ...")
    links = _create_shortcuts(target)
    for lnk in links:
        print(f"      {lnk}")

    print("[4/4] Running initial configuration (raptor setup --yes) ...")
    subprocess.run([str(target), "setup", "--yes"], check=False)

    print()
    print("  RAPTOR is installed!")
    print("  - Double-click the RAPTOR Desktop shortcut, or open a new terminal and run: raptor")
    print()

    if not args.silent and not args.no_launch:
        try:
            ans = input("  Press Enter to launch RAPTOR now (or type 'q' to exit): ").strip().lower()
            if ans not in ("q", "quit", "exit", "n", "no"):
                subprocess.Popen([str(target), "app"], cwd=str(Path.home()))
        except (EOFError, KeyboardInterrupt):
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
