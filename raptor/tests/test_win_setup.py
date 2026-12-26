"""Unit tests for Windows setup, uninstall, and first-launch shortcut creation."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path, PosixPath

import pytest

from raptor import app

_SETUP_WIN_PATH = Path(__file__).resolve().parents[2] / "packaging" / "setup_win.py"


def _load_setup_win():
    spec = importlib.util.spec_from_file_location("setup_win", _SETUP_WIN_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeRegKey:
    def __init__(self, store: dict, path: str):
        self._store = store
        self._path = path

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _make_fake_winreg():
    store: dict[str, dict[str, tuple[int, object]]] = {}
    mod = types.ModuleType("winreg")
    mod.HKEY_CURRENT_USER = object()
    mod.KEY_READ = 1
    mod.KEY_SET_VALUE = 2
    mod.REG_SZ = 1
    mod.REG_EXPAND_SZ = 2
    mod.REG_DWORD = 4

    def _create_key_ex(_root, subkey, _reserved=0, _access=0):
        store.setdefault(subkey, {})
        return _FakeRegKey(store, subkey)

    def _open_key(_root, subkey, _reserved=0, _access=0):
        if subkey not in store:
            store[subkey] = {}
        return _FakeRegKey(store, subkey)

    def _set_value_ex(key, name, _reserved, reg_type, value):
        store[key._path][name] = (reg_type, value)

    def _query_value_ex(key, name):
        if name not in store[key._path]:
            raise FileNotFoundError(name)
        reg_type, val = store[key._path][name]
        return val, reg_type

    def _delete_key(_root, subkey):
        if subkey not in store:
            raise FileNotFoundError(subkey)
        del store[subkey]

    mod.CreateKeyEx = _create_key_ex
    mod.OpenKey = _open_key
    mod.SetValueEx = _set_value_ex
    mod.QueryValueEx = _query_value_ex
    mod.DeleteKey = _delete_key
    return mod, store


def test_setup_win_help(capsys):
    setup_win = _load_setup_win()
    with pytest.raises(SystemExit) as exc:
        setup_win.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--uninstall" in out
    assert "--silent" in out
    assert "--no-launch" in out


def test_setup_win_shortcut_paths(monkeypatch, tmp_path):
    setup_win = _load_setup_win()
    profile = tmp_path / "User"
    appdata = tmp_path / "AppDataRoaming"
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(appdata))

    paths = setup_win._shortcut_paths()
    assert paths == [
        profile / "Desktop" / "RAPTOR.lnk",
        appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR.lnk",
        appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR" / "RAPTOR.lnk",
    ]


def test_setup_win_uninstall_script_and_registry(monkeypatch, tmp_path):
    setup_win = _load_setup_win()
    profile = tmp_path / "User"
    appdata = tmp_path / "AppDataRoaming"
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(appdata))

    dest_dir = tmp_path / "LocalAppData" / "Programs" / "raptor"
    target = dest_dir / "raptor.exe"
    uninstall_ps1 = dest_dir / "uninstall.ps1"

    script = setup_win.build_uninstall_script(dest_dir)
    assert str(target) in script
    assert str(dest_dir) in script
    assert "RAPTOR.lnk" in script
    assert setup_win.UNINSTALL_REG_PATH in script

    fake_winreg, store = _make_fake_winreg()
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)

    setup_win._register_uninstall(dest_dir, target, uninstall_ps1, version="2.8.0")
    reg_entry = store[setup_win.UNINSTALL_REG_PATH]
    assert reg_entry["DisplayName"][1] == "RAPTOR — Local AI Cockpit"
    assert reg_entry["DisplayVersion"][1] == "2.8.0"
    assert reg_entry["Publisher"][1] == "RAPTOR Contributors"
    assert reg_entry["InstallLocation"][1] == str(dest_dir)
    assert reg_entry["DisplayIcon"][1] == f"{target},0"
    assert str(uninstall_ps1) in str(reg_entry["UninstallString"][1])

    assert setup_win._unregister_uninstall() is True
    assert setup_win.UNINSTALL_REG_PATH not in store
    assert setup_win._unregister_uninstall() is False


def test_setup_win_cli_uninstall(monkeypatch, tmp_path):
    setup_win = _load_setup_win()
    profile = tmp_path / "User"
    appdata = tmp_path / "AppDataRoaming"
    localapp = tmp_path / "LocalAppData"
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(localapp))

    dest_dir = localapp / "Programs" / "raptor"
    dest_dir.mkdir(parents=True, exist_ok=True)
    (dest_dir / "raptor.exe").write_text("exe", encoding="utf-8")
    (dest_dir / "uninstall.ps1").write_text("ps1", encoding="utf-8")

    for lnk in setup_win._shortcut_paths():
        lnk.parent.mkdir(parents=True, exist_ok=True)
        lnk.write_text("lnk", encoding="utf-8")

    fake_winreg, store = _make_fake_winreg()
    monkeypatch.setitem(sys.modules, "winreg", fake_winreg)
    setup_win._register_uninstall(dest_dir, dest_dir / "raptor.exe", dest_dir / "uninstall.ps1")
    setup_win._add_to_user_path(dest_dir)

    rc = setup_win.main(["--uninstall", "--silent"])
    assert rc == 0
    assert not dest_dir.exists()
    for lnk in setup_win._shortcut_paths():
        assert not lnk.exists()
    assert setup_win.UNINSTALL_REG_PATH not in store
    assert str(dest_dir) not in str(store["Environment"]["Path"][1])


def test_ensure_windows_shortcuts_noop_on_linux(monkeypatch):
    monkeypatch.setattr(app.os, "name", "posix")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert app.ensure_windows_shortcuts() is False


def test_ensure_windows_shortcuts_noop_when_not_frozen(monkeypatch):
    monkeypatch.setattr(app.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", False, raising=False)
    assert app.ensure_windows_shortcuts() is False


def test_ensure_windows_shortcuts_skips_when_shortcut_exists(monkeypatch, tmp_path):
    profile = tmp_path / "User"
    appdata = tmp_path / "AppDataRoaming"
    localapp = tmp_path / "LocalAppData"
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(localapp))
    monkeypatch.setattr(app, "Path", PosixPath)
    monkeypatch.setattr(app.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", True, raising=False)

    start_lnk = appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR.lnk"
    start_lnk.parent.mkdir(parents=True, exist_ok=True)
    start_lnk.write_text("existing", encoding="utf-8")

    called: list[object] = []
    monkeypatch.setattr(app.subprocess, "Popen", lambda *a, **kw: called.append(a))

    assert app.ensure_windows_shortcuts() is False
    assert called == []


def test_ensure_windows_shortcuts_copies_exe_and_creates_shortcuts(monkeypatch, tmp_path):
    profile = tmp_path / "User"
    appdata = tmp_path / "AppDataRoaming"
    localapp = tmp_path / "LocalAppData"
    downloads = tmp_path / "Downloads"
    downloads.mkdir(parents=True, exist_ok=True)
    downloaded_exe = downloads / "raptor-windows-x64.exe"
    downloaded_exe.write_bytes(b"MZ-stub")

    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("APPDATA", str(appdata))
    monkeypatch.setenv("LOCALAPPDATA", str(localapp))
    monkeypatch.setattr(app, "Path", PosixPath)
    monkeypatch.setattr(app.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(downloaded_exe))

    popen_calls: list[list[str]] = []
    monkeypatch.setattr(
        app.subprocess,
        "Popen",
        lambda cmd, **_kwargs: popen_calls.append(list(cmd)) or object(),
    )

    assert app.ensure_windows_shortcuts() is True
    installed_exe = localapp / "Programs" / "raptor" / "raptor.exe"
    assert installed_exe.is_file()
    assert installed_exe.read_bytes() == b"MZ-stub"
    assert len(popen_calls) == 1
    cmd = popen_calls[0]
    assert cmd[0] == "powershell.exe"
    ps_script = cmd[-1]
    assert "$s.Arguments = 'app'" in ps_script
    assert "$s.WindowStyle = 7" in ps_script
    assert str(profile / "Desktop" / "RAPTOR.lnk") in ps_script
    assert str(appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR.lnk") in ps_script
    assert str(appdata / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "RAPTOR" / "RAPTOR.lnk") in ps_script


def test_ensure_windows_shortcuts_never_raises(monkeypatch, tmp_path):
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "User"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppDataRoaming"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "LocalAppData"))
    monkeypatch.setattr(app, "Path", PosixPath)
    monkeypatch.setattr(app.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(app.subprocess, "Popen", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("boom")))

    assert app.ensure_windows_shortcuts() is False
