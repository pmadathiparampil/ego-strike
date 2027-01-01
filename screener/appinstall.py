"""v5.0: installing, launching and updating EGO STRIKE as an app. Standard library only (it runs before the app's
packages exist: from the installer, the launcher and the .exe build).

    install folder   %LOCALAPPDATA%\\Programs\\EGO STRIKE   (the program: code, .venv, engine\\EGO STRIKE.exe)
    data folder      C:\\EGO STRIKE data                      (yours: keys, settings, logs; never touched here)
"""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

APP_ID = "EGOSTRIKE.App"            # taskbar identity (same in main.py and on the shortcuts)
REG_KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\EGOSTRIKE"
WIN = sys.platform == "win32"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# never copied, replaced or deleted by an install / update
KEEP = {".venv", "engine", "_backups", "_update_tmp", "_build", "build", "dist", "__pycache__", ".git",
        ".env", ".env.example", "config.json", "watchlist.json", "ui_state.json", "schwab_token.json",
        "signals.csv", "Reports", "Studies", "run_demo.bat", "dark_levels.json", "ml_data", "ml_model.json"}
CORE_IMPORTS = "import PySide6, pyqtgraph, pandas, numpy, alpaca, dotenv, requests"


def install_dir() -> Path:
    if WIN:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Programs" / "EGO STRIKE"
    return Path.home() / ".local" / "share" / "ego-strike"


def app_dir() -> Path:
    """The folder this copy runs from (the .exe lives in <app>/engine)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent.parent
    return Path(__file__).resolve().parents[1]


def read_version(app: Path) -> str:
    try:
        for line in (app / "screener" / "version.py").read_text(encoding="utf-8").splitlines():
            if line.startswith("VERSION"):
                return line.split("=", 1)[1].strip().strip("\"'")
    except Exception:  # noqa: BLE001
        pass
    return "?"


# ------------------------------------------------------------------------------------------------ python env
def venv_python(app: Path, windowless=False) -> Path:
    if WIN:
        return app / ".venv" / "Scripts" / ("pythonw.exe" if windowless else "python.exe")
    return app / ".venv" / "bin" / "python"


def python_exe(windowless: bool = False) -> str:
    """v5.9.12: the Python to start helper programs with (backtest, Excel builders). Inside EGO STRIKE.exe,
    sys.executable is the .exe itself, which ignores '-m module' and opens a second copy of the app ('already
    open'). There, use the install's own Python (.venv) instead. Outside the .exe: the Python already running."""
    if getattr(sys, "frozen", False):
        app = Path(sys.executable).resolve().parent.parent
        for w in ((windowless, not windowless) if WIN else (False,)):
            p = venv_python(app, windowless=w)
            if p.exists():
                return str(p)
        return sys.executable
    exe = sys.executable
    if WIN and not windowless:
        exe = exe.replace("pythonw.exe", "python.exe")
    return exe


def run_helper(cmd, cwd=None, timeout: float = 600, windowless: bool = True):
    """v6.1.4: run a helper program and wait at most `timeout` seconds, for real.
    subprocess.run(timeout=, capture_output=True) could wait forever on Windows: a .venv's python.exe is a small
    launcher that starts the real Python as its child; on timeout only the launcher was killed, the child kept the
    output pipes open, and the app waited on them (a 'Writing Backtest.xlsx…' that never ended). Here: output goes
    to a temp file (no pipes) and on timeout the whole process tree is stopped. Returns a CompletedProcess
    (stdout = stderr = the helper's output text); raises subprocess.TimeoutExpired after stopping it."""
    import tempfile
    fd, logp = tempfile.mkstemp(prefix="ego_helper_", suffix=".log")
    os.close(fd)
    kw = {}
    if WIN:
        kw["creationflags"] = (NO_WINDOW if windowless else 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kw["start_new_session"] = True
    try:
        with open(logp, "w", encoding="utf-8", errors="replace") as log:
            pr = subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
            try:
                rc = pr.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                _kill_tree(pr)
                raise
        try:
            out = Path(logp).read_text(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            out = ""
        return subprocess.CompletedProcess(cmd, rc, out, out)
    finally:
        try:
            Path(logp).unlink()
        except Exception:  # noqa: BLE001
            pass


def _kill_tree(pr) -> None:
    """Stop a helper and everything it started (the real Python behind a venv launcher included)."""
    try:
        if WIN:
            subprocess.run(["taskkill", "/PID", str(pr.pid), "/T", "/F"], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=30, creationflags=NO_WINDOW)
        else:
            import signal
            os.killpg(os.getpgid(pr.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001
        pass
    try:
        pr.kill()
        pr.wait(timeout=10)
    except Exception:  # noqa: BLE001
        pass


def engine_exe(app: Path) -> Path:
    return app / "engine" / ("EGO STRIKE.exe" if WIN else "EGO STRIKE")


def req_hash(app: Path) -> str:
    try:
        return hashlib.sha256((app / "requirements.txt").read_bytes()).hexdigest()[:16]
    except Exception:  # noqa: BLE001
        return "none"


def _stamp(app: Path) -> Path:
    return app / ".venv" / "ego_requirements.txt"


def packages_ok(app: Path) -> bool:
    """True when the package list hasn't changed since the last good install (the usual case: no pip at all)."""
    st = _stamp(app)
    return venv_python(app).exists() and st.exists() and st.read_text(encoding="utf-8").strip() == req_hash(app)


def mark_packages_ok(app: Path) -> None:
    _stamp(app).write_text(req_hash(app), encoding="utf-8")


def core_import_ok(app: Path) -> bool:
    try:
        return run_helper([str(venv_python(app)), "-c", CORE_IMPORTS], timeout=180).returncode == 0
    except Exception:  # noqa: BLE001
        return False


def pip_cmds(app: Path, base_python: str | None = None) -> list[list[str]]:
    """The commands that (re)build the environment; the caller runs them and shows progress."""
    cmds = []
    if not venv_python(app).exists():
        cmds.append([base_python or sys.executable, "-m", "venv", str(app / ".venv")])
        cmds.append([str(venv_python(app)), "-m", "pip", "install", "--upgrade", "pip"])
    cmds.append([str(venv_python(app)), "-m", "pip", "install", "-r", str(app / "requirements.txt")])
    return cmds


# ------------------------------------------------------------------------------------------------ copying
def copy_app(src: Path, dst: Path) -> list[str]:
    """Copy the program from src into dst: every top-level item except KEEP; folders are replaced whole (no stale
    modules left behind). → names copied."""
    src, dst = Path(src).resolve(), Path(dst).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    done = []
    if src == dst:
        return done
    for p in sorted(src.iterdir()):
        if p.name in KEEP or p.name.endswith(".pyc"):
            continue
        t = dst / p.name
        if p.is_dir():
            if t.exists():
                shutil.rmtree(t)
            shutil.copytree(p, t, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(p, t)
        done.append(p.name)
    return done


# ------------------------------------------------------------------------------------------------ Windows bits
def launch_cmd(app: Path) -> list[str]:
    """How to start the app: the .exe engine when it's built, else windowless Python + the launcher."""
    exe = engine_exe(app)
    if exe.exists():
        return [str(exe)]
    py = venv_python(app, windowless=True)
    return [str(py if py.exists() else sys.executable), str(app / "launcher.pyw")]


def start_detached(cmd: list[str], cwd: Path) -> None:
    flags = (0x00000008 | 0x00000200) if WIN else 0     # DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP
    subprocess.Popen(cmd, cwd=str(cwd), creationflags=flags, close_fds=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _ps(script: str, timeout=60) -> tuple[bool, str]:
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
                           capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        return r.returncode == 0, (r.stderr or "").strip()
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def _q(p) -> str:
    return str(p).replace("'", "''")


def make_shortcuts(app: Path) -> tuple[bool, str]:
    """'EGO STRIKE' on the Desktop and in the Start menu, pointing at the .exe (or the launcher)."""
    if not WIN:
        return True, "not Windows"
    cmd = launch_cmd(app)
    target, args = cmd[0], " ".join(f'"{a}"' for a in cmd[1:])
    ps = (
        "$sh = New-Object -ComObject WScript.Shell;"
        "foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {"
        "  $s = $sh.CreateShortcut((Join-Path $d 'EGO STRIKE.lnk'));"
        f"  $s.TargetPath = '{_q(target)}'; $s.Arguments = '{_q(args)}';"
        f"  $s.WorkingDirectory = '{_q(app)}'; $s.IconLocation = '{_q(app / 'app.ico')}';"
        "  $s.Description = 'EGO STRIKE'; $s.Save() }")
    ok, err = _ps(ps)
    if ok:                                  # the taskbar identity on the shortcut too (pin works as one icon)
        try:
            py = venv_python(app)
            if py.exists():
                code = (
                    "import pythoncom, os\n"
                    "from win32com.shell import shell\n"
                    "from win32com.propsys import propsys, pscon\n"
                    "for d in (shell.SHGetFolderPath(0, 0x10, 0, 0), shell.SHGetFolderPath(0, 0x02, 0, 0)):\n"
                    "    p = os.path.join(d, 'EGO STRIKE.lnk')\n"
                    "    if not os.path.exists(p): continue\n"
                    "    lk = pythoncom.CoCreateInstance(shell.CLSID_ShellLink, None, pythoncom.CLSCTX_INPROC_SERVER,"
                    " shell.IID_IShellLink)\n"
                    "    pf = lk.QueryInterface(pythoncom.IID_IPersistFile); pf.Load(p)\n"
                    "    st = lk.QueryInterface(propsys.IID_IPropertyStore)\n"
                    f"    st.SetValue(pscon.PKEY_AppUserModel_ID, propsys.PROPVARIANTType('{APP_ID}')); st.Commit()\n"
                    "    pf.Save(p, 0)\n")
                r = run_helper([str(py), "-c", code], timeout=60)
                (app / "_shortcut_log.txt").write_text(f"exit {r.returncode}\n{r.stdout}\n{r.stderr}",
                                                       encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    return ok, err


def remove_shortcuts() -> None:
    if WIN:
        _ps("foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs'))) {"
            " Remove-Item -LiteralPath (Join-Path $d 'EGO STRIKE.lnk') -ErrorAction SilentlyContinue }")


def register(app: Path, version: str) -> None:
    """Shows EGO STRIKE in Settings → Apps (version, icon, Uninstall). Per-user: no admin needed."""
    if not WIN:
        return
    try:
        import winreg
        size_kb = 0
        try:
            size_kb = int(sum(f.stat().st_size for f in app.rglob("*") if f.is_file()) / 1024)
        except Exception:  # noqa: BLE001
            pass
        unin = ("powershell -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -Command \""
                "Get-Process | Where-Object { $_.Path -like '" + _q(app) + "*' } | Stop-Process -Force "
                "-ErrorAction SilentlyContinue; Start-Sleep 1; "
                "foreach ($d in @([Environment]::GetFolderPath('Desktop'), [Environment]::GetFolderPath('Programs')))"
                " { Remove-Item -LiteralPath (Join-Path $d 'EGO STRIKE.lnk') -ErrorAction SilentlyContinue }; "
                "Remove-Item -LiteralPath 'HKCU:\\" + REG_KEY + "' -Recurse -ErrorAction SilentlyContinue; "
                "Remove-Item -LiteralPath '" + _q(app) + "' -Recurse -Force -ErrorAction SilentlyContinue\"")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, REG_KEY) as k:
            for name, val in (("DisplayName", "EGO STRIKE"), ("DisplayVersion", version),
                              ("Publisher", "EGO STRIKE"), ("InstallLocation", str(app)),
                              ("DisplayIcon", str(app / "app.ico")), ("UninstallString", unin)):
                winreg.SetValueEx(k, name, 0, winreg.REG_SZ, val)
            winreg.SetValueEx(k, "NoModify", 0, winreg.REG_DWORD, 1)
            winreg.SetValueEx(k, "NoRepair", 0, winreg.REG_DWORD, 1)
            if size_kb:
                winreg.SetValueEx(k, "EstimatedSize", 0, winreg.REG_DWORD, size_kb)
    except Exception:  # noqa: BLE001
        pass


def set_window_identity(hwnd: int, app: Path) -> str:
    """v5.1: the taskbar identity on the window itself: same ID as the shortcuts, plus how to relaunch it and its
    icon, so a pinned icon and the open window are one taskbar button (and pinning the open window works)."""
    if not WIN:
        return "not Windows"
    import pythoncom
    import pywintypes
    from win32com.propsys import propsys
    fmt = pywintypes.IID("{9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}")
    cmd = " ".join(f'"{c}"' for c in launch_cmd(app))
    st = propsys.SHGetPropertyStoreForWindow(hwnd, propsys.IID_IPropertyStore)
    for pid, val in ((5, APP_ID), (2, cmd), (4, "EGO STRIKE"), (3, f"{app / 'app.ico'},0")):
        st.SetValue((fmt, pid), propsys.PROPVARIANTType(val, pythoncom.VT_LPWSTR))
    st.Commit()
    return "ok"
