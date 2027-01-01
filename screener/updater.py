"""v5.0: updates from a zip (your Downloads folder, or one you pick). No internet involved.

Install: checks the zip is an EGO STRIKE version newer than this one, backs up the current program to
<install>/_backups/v<old>, puts the new files in place (never your data, the .venv or the .exe engine), restarts.
Roll back: puts the backed-up version back the same way. Your data folder is never touched by either.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
import sys
import time
import zipfile
from pathlib import Path

from . import appinstall as AI
from .version import VERSION, as_tuple
from .paths import atomic_write_text as _aw

log = logging.getLogger(__name__)
NAME_RE = re.compile(r"^EGO STRIKE v(\d+(?:\.\d+)*)x?(?: ?\(\d+\))?\.zip$", re.I)   # v7x: the shared copy too
KEEP_BACKUPS = 3


# ------------------------------------------------------------------------------------------------ finding
def downloads_dir() -> Path:
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class GUID(ctypes.Structure):
                _fields_ = [("a", wintypes.DWORD), ("b", wintypes.WORD), ("c", wintypes.WORD),
                            ("d", ctypes.c_ubyte * 8)]
            g = GUID(0x374DE290, 0x123F, 0x4565, (ctypes.c_ubyte * 8)(0x91, 0x64, 0x39, 0xC4, 0x92, 0x5E, 0x46, 0x7B))
            p = ctypes.c_wchar_p()
            if ctypes.windll.shell32.SHGetKnownFolderPath(ctypes.byref(g), 0, None, ctypes.byref(p)) == 0:
                d = Path(p.value)
                ctypes.windll.ole32.CoTaskMemFree(p)
                if d.is_dir():
                    return d
        except Exception:  # noqa: BLE001
            pass
    return Path.home() / "Downloads"


def inspect_zip(path: Path) -> tuple[str, str]:
    """→ (folder prefix inside the zip, version). Raises ValueError when it isn't an EGO STRIKE zip."""
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        for n in names:
            if n.startswith("/") or ".." in Path(n).parts or ":" in n:
                raise ValueError("unsafe file names in the zip")
        mains = [n for n in names if n.endswith("main.py") and n.count("/") <= 1]
        if not mains:
            raise ValueError("no main.py: not an EGO STRIKE zip")
        prefix = mains[0][: -len("main.py")]
        vfile = prefix + "screener/version.py"
        if vfile not in names:
            raise ValueError("no screener/version.py: older than v5.0 (install it with its own setup instead)")
        txt = z.read(vfile).decode("utf-8", "replace")
        m = re.search(r'^VERSION\s*=\s*["\']([^"\']+)', txt, re.M)
        if not m:
            raise ValueError("no version number in the zip")
        if prefix + "launcher.pyw" not in names:
            raise ValueError("no launcher.pyw in the zip")
        return prefix, m.group(1)


def find_updates(folder: Path | None = None) -> list[tuple[str, Path]]:
    """Newer versions in Downloads, newest first: [(version, path)]."""
    d = folder or downloads_dir()
    out = []
    if not d.is_dir():
        return out
    try:
        for p in d.iterdir():
            m = NAME_RE.match(p.name)
            if not m or not p.is_file() or as_tuple(m.group(1)) <= as_tuple(VERSION):
                continue
            try:
                _pre, v = inspect_zip(p)
            except Exception as e:  # noqa: BLE001
                log.info("update zip %s skipped: %s", p.name, e)
                continue
            if as_tuple(v) > as_tuple(VERSION):
                out.append((v, p))
    except Exception:  # noqa: BLE001
        log.exception("looking for updates")
    out.sort(key=lambda x: (as_tuple(x[0]), x[1].stat().st_mtime), reverse=True)
    return out


# ------------------------------------------------------------------------------------------------ installing
def _backup_dir(app: Path) -> Path:
    return app / "_backups"


def backups(app: Path | None = None) -> list[Path]:
    b = _backup_dir(app or AI.app_dir())
    if not b.is_dir():
        return []
    return sorted([p for p in b.iterdir() if p.is_dir() and p.name.startswith("v") and (p / "main.py").exists()],
                  key=lambda p: p.stat().st_mtime, reverse=True)


def _program_items(app: Path) -> list[Path]:
    return [p for p in app.iterdir() if p.name not in AI.KEEP and not p.name.startswith("_")]


def backup_current(app: Path) -> Path:
    dst = _backup_dir(app) / f"v{AI.read_version(app)}"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in _program_items(app):
        if p.is_dir():
            shutil.copytree(p, dst / p.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        else:
            shutil.copy2(p, dst / p.name)
    for old in backups(app)[KEEP_BACKUPS:]:
        shutil.rmtree(old, ignore_errors=True)
    return dst


def install_zip(zip_path: Path, app: Path | None = None) -> dict:
    """Puts the zip's version in place (backup first). → {"from", "to", "backup", "needs_packages"}."""
    app = app or AI.app_dir()
    prefix, ver = inspect_zip(zip_path)
    old_req = AI.req_hash(app)
    tmp = app / "_update_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    try:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        src = tmp / prefix.rstrip("/") if prefix else tmp
        bk = backup_current(app)
        AI.copy_app(src, app)
        info = {"from": VERSION, "to": ver, "backup": str(bk), "needs_packages": AI.req_hash(app) != old_req,
                "time": time.strftime("%Y-%m-%d %H:%M:%S"), "zip": str(zip_path)}
        _aw((app / "_backups" / "last_update.json"), json.dumps(info, indent=1), encoding="utf-8")
        AI.register(app, ver)
        try:                                       # v5.1: shortcuts refreshed with every update
            AI.make_shortcuts(app)
        except Exception:  # noqa: BLE001
            log.exception("shortcuts")
        log.info("updated %s → %s from %s", VERSION, ver, zip_path)
        return info
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def restore(backup: Path, app: Path | None = None) -> str:
    """Roll back: the backed-up program goes back in place (the current one is backed up first)."""
    app = app or AI.app_dir()
    ver = AI.read_version(backup)
    keep = app / "_backups" / "_restore_src"
    if keep.exists():
        shutil.rmtree(keep)
    shutil.copytree(backup, keep)                  # backup_current may prune the folder we're restoring from
    try:
        backup_current(app)
        for p in _program_items(app):              # items the newer version added go too
            if not (keep / p.name).exists():
                shutil.rmtree(p) if p.is_dir() else p.unlink()
        AI.copy_app(keep, app)
    finally:
        shutil.rmtree(keep, ignore_errors=True)
    AI.register(app, ver)
    log.info("rolled back %s → %s", VERSION, ver)
    return ver


# ------------------------------------------------------------------------------------------------ UI
def _restart(win):
    """Start a fresh copy (it waits for this one to close), then close this one normally (saves everything)."""
    from PySide6.QtWidgets import QApplication
    app = AI.app_dir()
    AI.start_detached(AI.launch_cmd(app) + ["--restarted"], app)
    try:
        win.close()
    finally:
        QApplication.quit()


def _skip_file() -> Path:
    from . import paths
    return Path(paths.DATA) / "update_skip.txt"


def check_downloads_async(win, cfg):
    """At start-up (a few seconds after the window opens): a newer version waiting in Downloads? Ask once."""
    try:
        note = AI.app_dir() / "_launcher_note.txt"
        if note.exists():
            from PySide6.QtWidgets import QMessageBox
            txt = note.read_text(encoding="utf-8")
            note.unlink()
            QMessageBox.information(win, "EGO STRIKE", txt)
    except Exception:  # noqa: BLE001
        pass
    if cfg.get("update_check_downloads", True):
        check_downloads(win, cfg, manual=False)


def check_downloads(win, cfg, manual=False):
    from PySide6.QtWidgets import QMessageBox
    found = find_updates()
    if not found:
        if manual:
            QMessageBox.information(win, "EGO STRIKE", f"No newer version in {downloads_dir()}.\n\nYou have "
                                    f"v{VERSION}. Updates are zips named like 'EGO STRIKE v5.1.zip'.")
        return
    ver, path = found[0]
    if not manual:
        try:
            if _skip_file().read_text(encoding="utf-8").strip() == ver:
                return
        except Exception:  # noqa: BLE001
            pass
    box = QMessageBox(win)
    box.setWindowTitle("EGO STRIKE update")
    box.setIcon(QMessageBox.Question)
    box.setText(f"<b>EGO STRIKE v{ver}</b> is in your Downloads folder.<br>You have v{VERSION}.")
    box.setInformativeText("Install it now? EGO STRIKE restarts (about a minute) and picks up where it left off: "
                           "today's footprint, order flow and Current events are kept, and the trades missed "
                           "during the restart are filled in. Your settings, keys and signal log aren't touched, and "
                           "Settings → Data → Roll back undoes it.")
    yes = box.addButton("Install and restart", QMessageBox.AcceptRole)
    box.addButton("Not now", QMessageBox.RejectRole)
    skip = box.addButton(f"Skip v{ver}", QMessageBox.DestructiveRole) if not manual else None
    box.exec()
    if box.clickedButton() is yes:
        _install_and_restart(win, path)
    elif skip is not None and box.clickedButton() is skip:
        try:
            _skip_file().write_text(ver, encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass


def pick_and_install(win):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    fn, _ = QFileDialog.getOpenFileName(win, "Install an EGO STRIKE update", str(downloads_dir()),
                                        "EGO STRIKE zip (*.zip)")
    if not fn:
        return
    try:
        _pre, ver = inspect_zip(Path(fn))
    except Exception as e:  # noqa: BLE001
        QMessageBox.warning(win, "EGO STRIKE", f"That zip can't be installed:\n{e}")
        return
    if as_tuple(ver) <= as_tuple(VERSION):
        if QMessageBox.question(win, "EGO STRIKE", f"That zip is v{ver}; you have v{VERSION}.\n\nInstall it anyway?"
                                ) != QMessageBox.Yes:
            return
    _install_and_restart(win, Path(fn))


def _install_and_restart(win, path: Path):
    from PySide6.QtWidgets import QApplication, QMessageBox
    if getattr(sys, "frozen", False) is False and not (AI.app_dir() / ".venv").exists():
        QMessageBox.warning(win, "EGO STRIKE", "This copy wasn't installed with 'Setup EGO STRIKE' (no .venv here), "
                            "so it can't update itself. Unzip the new version and run its setup.")
        return
    QApplication.setOverrideCursor(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.WaitCursor)
    try:
        info = install_zip(path)
    except Exception as e:  # noqa: BLE001
        QApplication.restoreOverrideCursor()
        log.exception("update")
        QMessageBox.critical(win, "EGO STRIKE", f"The update didn't install:\n{e}\n\nNothing was changed "
                             "(or the previous version is in _backups).")
        return
    QApplication.restoreOverrideCursor()
    extra = ("\n\nThis version needs a new package: a small window installs it when the app reopens."
             if info.get("needs_packages") else "")
    QMessageBox.information(win, "EGO STRIKE", f"Updated to v{info['to']}. Restarting…{extra}")
    _restart(win)


def refresh_rollback_action(act):
    b = backups()
    act.setEnabled(bool(b))
    act.setText(f"Roll back to {b[0].name}" if b else "Roll back (no earlier version saved yet)")


def rollback(win):
    from PySide6.QtWidgets import QMessageBox
    b = backups()
    if not b:
        return
    if QMessageBox.question(win, "EGO STRIKE", f"Go back to {b[0].name}? (You have v{VERSION}.)\n\nEGO STRIKE "
                            "restarts. Your data isn't touched, and you can reinstall the newer zip any time."
                            ) != QMessageBox.Yes:
        return
    try:
        restore(b[0])
    except Exception as e:  # noqa: BLE001
        log.exception("rollback")
        QMessageBox.critical(win, "EGO STRIKE", f"Roll back failed:\n{e}")
        return
    _restart(win)


def about(win):
    from PySide6.QtWidgets import QMessageBox
    from . import paths
    app = AI.app_dir()
    eng = "yes (EGO STRIKE.exe)" if getattr(sys, "frozen", False) else (
        "built, not in use right now" if AI.engine_exe(app).exists() else "not built (runs on Python)")
    QMessageBox.information(win, "About EGO STRIKE",
                            f"EGO STRIKE v{VERSION}\n\nProgram: {app}\nYour data: {paths.DATA}\n.exe engine: {eng}\n"
                            f"Python {sys.version.split()[0]}\n\nUpdates: put 'EGO STRIKE vX.Y.zip' in Downloads; "
                            "the app offers it when it opens (or Settings ▾ → Check Downloads).")


def build_engine(win):
    """Settings ▾ → Build the .exe: closes the app and runs build_exe.bat in a window of its own."""
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = AI.app_dir()
    bat = app / "build_exe.bat"
    if sys.platform != "win32" or not bat.exists() or not (app / ".venv").exists():
        QMessageBox.information(win, "EGO STRIKE", "The .exe is built from an installed copy on Windows (run "
                                "'Setup EGO STRIKE' first).")
        return
    if QMessageBox.question(win, "Build EGO STRIKE.exe",
                            "EGO STRIKE closes while the .exe is built (3-10 minutes, a black window shows the "
                            "progress; it needs about 1 GB of free memory).\n\nWhen it says Done, open EGO STRIKE "
                            "from the Desktop icon: it then starts as EGO STRIKE.exe.\n\nBuild it now?"
                            ) != QMessageBox.Yes:
        return
    import subprocess
    subprocess.Popen(["cmd", "/c", "start", "Building EGO STRIKE.exe", str(bat)], cwd=str(app),
                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        win.close()
    finally:
        QApplication.quit()


def open_folder():
    """Settings ▾ → Open the program folder (run.bat is there too)."""
    import os
    app = AI.app_dir()
    if sys.platform == "win32":
        os.startfile(str(app))  # noqa: S606
