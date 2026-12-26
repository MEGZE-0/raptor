"""Standalone Windows installer for RAPTOR (bundled as RAPTOR-Setup.exe).

Can be copied to any Windows PC (desktop, laptop, USB) with no Python or repo
required. Installs raptor.exe to %LOCALAPPDATA%\\Programs\\raptor\\raptor.exe,
adds it to User PATH, creates Desktop & Start Menu shortcuts, registers RAPTOR
in Windows Add/Remove Programs, and runs `raptor setup --yes`.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

APP_VERSION = "2.8.0"
UNINSTALL_REG_PATH = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\RAPTOR"
DISPLAY_NAME = "RAPTOR — Local AI Cockpit"
PUBLISHER = "RAPTOR Contributors"


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _resource_dir() -> Path:
    base = getattr(sys, "_MEIPASS", None)
    if base:
        return Path(base)
    return Path(__file__).resolve().parent.parent / "dist"


def _install_dir() -> Path:
    local_app = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return local_app / "Programs" / "raptor"


def _shortcut_paths() -> list[Path]:
    user_profile = Path(os.environ.get("USERPROFILE") or Path.home())
    app_data = Path(os.environ.get("APPDATA") or (user_profile / "AppData" / "Roaming"))
    programs = app_data / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    return [
        user_profile / "Desktop" / "RAPTOR.lnk",
        programs / "RAPTOR.lnk",
        programs / "RAPTOR" / "RAPTOR.lnk",
    ]


def _stop_running(target: Path) -> None:
    if os.name != "nt":
        return
    ps = (
        f"$t = {_ps_quote(target)}; "
        "Get-Process -Name raptor -ErrorAction SilentlyContinue | "
        "Where-Object { $_.Path -and ($_.Path -ieq $t) } | "
        "ForEach-Object { Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue }"
    )
    subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                   capture_output=True, text=True, timeout=10)
    time.sleep(0.3)


def _broadcast_env_change() -> None:
    try:
        import ctypes
        ctypes.windll.user32.SendMessageTimeoutW(0xFFFF, 0x001A, 0, "Environment", 0x0002, 2000, None)
    except Exception:
        pass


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
    _broadcast_env_change()
    return True


def _remove_from_user_path(dest: Path) -> bool:
    import winreg
    dest_s = str(dest).rstrip("\\").lower()
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_READ | winreg.KEY_SET_VALUE) as key:
        try:
            cur, _ = winreg.QueryValueEx(key, "Path")
        except FileNotFoundError:
            return False
        parts = [p for p in str(cur).split(";") if p.strip()]
        kept = [p for p in parts if p.rstrip("\\").lower() != dest_s]
        if len(kept) == len(parts):
            return False
        winreg.SetValueEx(key, "Path", 0, winreg.REG_EXPAND_SZ, ";".join(kept))
    _broadcast_env_change()
    return True


def _create_shortcuts(target: Path, shortcut_paths: list[Path] | None = None) -> list[str]:
    paths = shortcut_paths if shortcut_paths is not None else _shortcut_paths()
    ps_paths = ", ".join(_ps_quote(p) for p in paths)
    ps = (
        f"$t = {_ps_quote(target)}; "
        "$w = New-Object -ComObject WScript.Shell; "
        "$out = @(); "
        f"foreach ($p in @({ps_paths})) {{ "
        "  $parent = Split-Path -Parent $p; "
        "  if ($parent -and -not (Test-Path -LiteralPath $parent)) { "
        "    New-Item -ItemType Directory -Force -Path $parent | Out-Null "
        "  }; "
        "  $s = $w.CreateShortcut($p); "
        "  $s.TargetPath = $t; "
        "  $s.Arguments = 'app'; "
        "  $s.WindowStyle = 7; "
        "  $s.WorkingDirectory = $env:USERPROFILE; "
        "  $s.Description = 'RAPTOR - Local AI Cockpit'; "
        "  $s.IconLocation = \"$t,0\"; "
        "  $s.Save(); "
        "  $out += $p "
        "}; "
        "$out -join '|'"
    )
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                       capture_output=True, text=True, timeout=15)
    return [p for p in (r.stdout or "").strip().split("|") if p]


def _remove_shortcuts(shortcut_paths: list[Path] | None = None) -> list[str]:
    paths = shortcut_paths if shortcut_paths is not None else _shortcut_paths()
    removed: list[str] = []
    for p in paths:
        try:
            if p.is_file() or p.is_symlink():
                p.unlink()
                removed.append(str(p))
            if p.parent.name == "RAPTOR" and p.parent.is_dir() and not any(p.parent.iterdir()):
                p.parent.rmdir()
        except OSError:
            pass
    return removed


def build_uninstall_script(dest_dir: Path, shortcut_paths: list[Path] | None = None) -> str:
    """Return PowerShell script contents that cleanly uninstall RAPTOR."""
    paths = shortcut_paths if shortcut_paths is not None else _shortcut_paths()
    target = dest_dir / "raptor.exe"
    ps_paths = ", ".join(_ps_quote(p) for p in paths)
    start_subdir = paths[-1].parent if paths else (
        Path(os.environ.get("APPDATA") or (Path.home() / "AppData" / "Roaming"))
        / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR"
    )
    return "\n".join([
        "$ErrorActionPreference = 'SilentlyContinue'",
        f"$target = {_ps_quote(target)}",
        f"$installDir = {_ps_quote(dest_dir)}",
        "Get-Process -Name raptor | Where-Object { $_.Path -and ($_.Path -ieq $target) } | ForEach-Object { Stop-Process -Id $_.Id -Force }",
        "Start-Sleep -Milliseconds 300",
        f"foreach ($p in @({ps_paths})) {{ if (Test-Path -LiteralPath $p) {{ Remove-Item -LiteralPath $p -Force }} }}",
        f"$sub = {_ps_quote(start_subdir)}",
        "if ((Test-Path -LiteralPath $sub) -and ((Get-ChildItem -LiteralPath $sub | Measure-Object).Count -eq 0)) { Remove-Item -LiteralPath $sub -Force }",
        f"Remove-Item -Path 'HKCU:\\{UNINSTALL_REG_PATH}' -Recurse -Force",
        "$curPath = (Get-ItemProperty -Path 'HKCU:\\Environment' -Name Path).Path",
        "if ($curPath) {",
        "  $norm = $installDir.TrimEnd('\\').ToLowerInvariant()",
        "  $kept = $curPath -split ';' | Where-Object { $_ -and ($_.TrimEnd('\\').ToLowerInvariant() -ne $norm) }",
        "  Set-ItemProperty -Path 'HKCU:\\Environment' -Name Path -Value ($kept -join ';')",
        "}",
        "if (Test-Path -LiteralPath $installDir) { Remove-Item -LiteralPath $installDir -Recurse -Force }",
        "",
    ])


def _register_uninstall(
    dest_dir: Path,
    target: Path,
    uninstall_script: Path,
    version: str = APP_VERSION,
) -> None:
    import winreg
    uninstall_cmd = f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{uninstall_script}"'
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_PATH, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, "DisplayName", 0, winreg.REG_SZ, DISPLAY_NAME)
        winreg.SetValueEx(key, "DisplayVersion", 0, winreg.REG_SZ, version)
        winreg.SetValueEx(key, "Publisher", 0, winreg.REG_SZ, PUBLISHER)
        winreg.SetValueEx(key, "InstallLocation", 0, winreg.REG_SZ, str(dest_dir))
        winreg.SetValueEx(key, "DisplayIcon", 0, winreg.REG_SZ, f"{target},0")
        winreg.SetValueEx(key, "UninstallString", 0, winreg.REG_SZ, uninstall_cmd)
        winreg.SetValueEx(key, "NoModify", 0, winreg.REG_DWORD, 1)
        winreg.SetValueEx(key, "NoRepair", 0, winreg.REG_DWORD, 1)


def _unregister_uninstall() -> bool:
    import winreg
    try:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, UNINSTALL_REG_PATH)
        return True
    except FileNotFoundError:
        return False


def uninstall(dest_dir: Path | None = None, silent: bool = False) -> int:
    """Cleanly remove RAPTOR shortcuts, Add/Remove Programs entry, PATH, and install dir."""
    install_dir = dest_dir if dest_dir is not None else _install_dir()
    target = install_dir / "raptor.exe"

    if not silent:
        print()
        print(f"  Uninstalling RAPTOR from {install_dir} ...")

    _stop_running(target)
    removed_links = _remove_shortcuts()
    try:
        _unregister_uninstall()
    except Exception:
        pass
    try:
        _remove_from_user_path(install_dir)
    except Exception:
        pass
    if install_dir.exists():
        shutil.rmtree(install_dir, ignore_errors=True)

    if not silent:
        for lnk in removed_links:
            print(f"      Removed {lnk}")
        print("  RAPTOR uninstalled.")
        print()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="RAPTOR-Setup", description="Install or uninstall RAPTOR on Windows")
    ap.add_argument("--silent", action="store_true", help="non-interactive install/uninstall (no prompt)")
    ap.add_argument("--no-launch", action="store_true", help="do not offer to launch RAPTOR after install")
    ap.add_argument("--uninstall", action="store_true", help="remove RAPTOR shortcuts, registry entry, and install directory")
    args = ap.parse_args(argv)

    if args.uninstall:
        return uninstall(silent=args.silent)

    print()
    print("  ============================================")
    print(f"    RAPTOR {APP_VERSION} — Windows Setup Installer")
    print("    Local inference, evolved.")
    print("  ============================================")
    print()

    src_exe = _resource_dir() / "raptor.exe"
    if not src_exe.is_file():
        print(f"ERROR: bundled raptor.exe not found at {src_exe}")
        if not args.silent:
            input("Press Enter to exit...")
        return 1

    dest_dir = _install_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    target = dest_dir / "raptor.exe"
    uninstall_ps1 = dest_dir / "uninstall.ps1"

    print(f"[1/4] Installing to {target} ...")
    _stop_running(target)
    shutil.copy2(src_exe, target)
    uninstall_ps1.write_text(build_uninstall_script(dest_dir), encoding="utf-8")
    _register_uninstall(dest_dir, target, uninstall_ps1)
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
