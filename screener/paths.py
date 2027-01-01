"""Where your own files live (v3.9, moved in v3.9.1).

Everything that is yours (keys in .env, settings, watchlist, layout, signal history, logs, the Schwab login, reports)
lives in ONE folder that every version uses:

    C:\\EGO STRIKE data        (or C:\\Users\\<you>\\EGO STRIKE data if C:\\ can't be written)

so a new version needs no copying. v3.9 used Documents\\EGO STRIKE data, which Windows often keeps inside OneDrive
(hard to find, and your keys were synced to the cloud). v3.9.1 moves it once: copies everything, checks the copies,
then empties the old folder and leaves a note there. On a first start ever, files come from the app's own folder or
the newest other 'EGO STRIKE …' folder next to it. Nothing is ever overwritten.

Set the environment variable EGO_DATA_DIR to use a different folder.
"""
from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]          # the version's folder (main.py, run.bat, …)
DATA = APP                                          # set by setup() at start-up

FILES = (".env", "config.json", "watchlist.json", "ui_state.json", "signals.csv", "uoa_history.csv",
         "vix_hist.json", "actions_log.csv", "positions.json", "gamma_hist.json", "ego_hist.json",
         "schwab_token.json", "fundamentals_cache.json", "vol_ref.json", "backtest_signals.csv",
         "backtest_info.json", "vix_ts_hist.json", "futures_bars.pkl")
FOLDERS = ("Reports", "Studies")
MARKER = ".from_version"


def documents() -> Path:
    """The real Documents folder (also when Windows moved it into OneDrive)."""
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes
            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0 and buf.value:   # CSIDL_PERSONAL
                return Path(buf.value)
        except Exception:  # noqa: BLE001
            pass
    return Path.home() / "Documents"


def _writable(d: Path) -> bool:
    try:
        d.mkdir(parents=True, exist_ok=True)
        t = d / ".write_test"
        t.write_text("ok", encoding="utf-8")
        t.unlink()
        return True
    except Exception:  # noqa: BLE001
        return False


def old_places() -> list[Path]:
    """Earlier homes of the data folder (v3.9: Documents, often inside OneDrive)."""
    if os.environ.get("EGO_OLD_DATA_DIR"):
        return [Path(os.environ["EGO_OLD_DATA_DIR"])]
    if sys.platform != "win32":
        return []
    out = [documents() / "EGO STRIKE data", Path.home() / "Documents" / "EGO STRIKE data"]
    od = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    if od:
        out.append(Path(od) / "Documents" / "EGO STRIKE data")
    seen, res = set(), []
    for p in out:
        k = str(p).lower()
        if k not in seen:
            seen.add(k)
            res.append(p)
    return res


def resolve() -> Path:
    env = os.environ.get("EGO_DATA_DIR", "").strip()
    if env:
        return Path(env)
    if sys.platform == "win32":
        for d in (Path("C:/EGO STRIKE data"), Path.home() / "EGO STRIKE data"):
            if _writable(d):
                return d
        return documents() / "EGO STRIKE data"
    return APP                                      # Linux / Mac test runs: the app folder as before


def _move_from_old(d: Path) -> list:
    """v3.9.1: bring the v3.9 data folder (Documents / OneDrive) over once, then empty it (with a note)."""
    moved = []
    for old in old_places():
        try:
            if not old.is_dir() or old.resolve() == d.resolve():
                continue
            items = [p for p in old.iterdir() if p.name not in ("MOVED.txt",)]
            if not items:
                continue
            for p in items:                      # copy everything that isn't already there
                q = d / p.name
                if q.exists():
                    continue
                if p.is_dir():
                    shutil.copytree(p, q)
                else:
                    shutil.copy2(p, q)
            ok = True                            # check every file arrived complete before deleting anything
            for p in old.rglob("*"):
                if p.is_file():
                    q = d / p.relative_to(old)
                    if not q.exists() or (q.stat().st_size < p.stat().st_size and p.name not in
                                          ("screener.log", "freeze.log", "crash.log")):
                        ok = False
                        break
            if not ok:
                logging.getLogger(__name__).warning("data folder move: copies incomplete, old folder kept: %s", old)
                continue
            for p in items:
                try:
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
                except Exception:  # noqa: BLE001
                    pass
            (old / "MOVED.txt").write_text(f"EGO STRIKE now keeps your files in:\n{d}\n", encoding="utf-8")
            moved.append(str(old))
        except Exception as e:  # noqa: BLE001
            logging.getLogger(__name__).warning("data folder move from %s: %s", old, e)
    return moved


def _has_yours(d: Path) -> bool:
    return (d / "config.json").exists() or (d / "signals.csv").exists() or (d / "watchlist.json").exists()


def _source() -> Path | None:
    """Where to copy from on the first start: this version's folder, else the newest other EGO folder."""
    if _has_yours(APP):
        return APP
    best = None
    try:
        for d in APP.parent.iterdir():
            if d.is_dir() and d.resolve() != APP and ("EGO" in d.name.upper() or "SCREENER" in d.name.upper()):
                have = [d / n for n in FILES if (d / n).exists()]
                if _has_yours(d) and have:
                    t = max(p.stat().st_mtime for p in have)
                    if best is None or t > best[0]:
                        best = (t, d)
    except Exception:  # noqa: BLE001
        pass
    return best[1] if best else None


def setup() -> Path:
    """Create the data folder, bring your files over once, return it. Never raises."""
    global DATA
    d = resolve()
    try:
        d.mkdir(parents=True, exist_ok=True)
        if d.resolve() != APP.resolve():
            moved = _move_from_old(d)
            if moved:
                (d / MARKER).write_text("moved from " + ", ".join(moved), encoding="utf-8")
        if d.resolve() != APP.resolve() and not (d / MARKER).exists():
            src = None if _has_yours(d) else _source()
            copied = []
            if src is not None:
                for n in FILES:
                    if (src / n).exists() and not (d / n).exists():
                        shutil.copy2(src / n, d / n)
                        copied.append(n)
                for n in FOLDERS:
                    if (src / n).is_dir() and not (d / n).exists():
                        shutil.copytree(src / n, d / n)
                        copied.append(n + "/")
            (d / MARKER).write_text(str(src or ""), encoding="utf-8")
            if copied:
                logging.getLogger(__name__).info("first start: copied %s from %s", copied, src)
        DATA = d
    except Exception as e:  # noqa: BLE001  (a locked / read-only Documents folder: fall back to the app folder)
        logging.getLogger(__name__).warning("data folder %s unusable (%s): using the app folder", d, e)
        DATA = APP
    return DATA


def path(name: str) -> Path:
    return DATA / name


def desktop_link_once():
    """Put an 'EGO STRIKE data' shortcut on the Desktop, once (Windows). Runs in the background at start-up."""
    if sys.platform != "win32" or DATA == APP or (DATA / ".desktop_link").exists():
        return
    try:
        import subprocess
        ps = ("$s=New-Object -ComObject WScript.Shell;"
              "$l=$s.CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'EGO STRIKE data.lnk'));"
              f"$l.TargetPath='{DATA}';$l.Description='EGO STRIKE: your settings, history, logs and keys';$l.Save()")
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
                           capture_output=True, text=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode == 0:
            (DATA / ".desktop_link").write_text("ok", encoding="utf-8")
    except Exception:  # noqa: BLE001
        pass


def studies_dir(base: Path | None = None) -> Path:
    """v5.9.7: Study and ML test reports live in their own 'Studies' folder (Reports keeps the 🌅 Pre-market and
    📕 Close reports). Old study / ML files in Reports are moved over the first time (moved, never deleted)."""
    base = Path(base or DATA)
    d = base / "Studies"
    try:
        d.mkdir(parents=True, exist_ok=True)
        old = base / "Reports"
        if old.is_dir():
            for f in list(old.glob("EGO 5.4 study *")) + list(old.glob("ML report *.txt")):
                dest = d / f.name
                if not dest.exists():
                    shutil.move(str(f), str(dest))
    except Exception:  # noqa: BLE001
        logging.getLogger(__name__).exception("studies folder")
    return d


def open_folder(p: Path | None = None):
    """Open the data folder in File Explorer."""
    p = Path(p or DATA)
    try:
        if sys.platform == "win32":
            os.startfile(str(p))  # noqa: S606
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(p)])  # noqa: S603,S607
    except Exception:  # noqa: BLE001
        pass


BACKUP_SKIP = {".env", "schwab_token.json", "screener.log", "freeze.log", "crash.log", "backtest.log",
               "backtest_crash.log", "futures_bars.pkl", "backtest_data", ".from_version"}


def backup_to_onedrive() -> tuple[bool, str]:
    """Copy settings, watchlist and history to OneDrive\\EGO STRIKE backup: never the keys or the Schwab login."""
    od = os.environ.get("OneDrive") or os.environ.get("OneDriveConsumer")
    if not od or not Path(od).is_dir():
        return False, "OneDrive isn't set up on this computer"
    dst = Path(od) / "EGO STRIKE backup"
    try:
        dst.mkdir(parents=True, exist_ok=True)
        n = 0
        for p in DATA.iterdir():
            if p.name in BACKUP_SKIP or p.name.endswith(".tmp"):
                continue
            if p.is_dir():
                shutil.copytree(p, dst / p.name, dirs_exist_ok=True)
            else:
                shutil.copy2(p, dst / p.name)
            n += 1
        for k in (".env", "schwab_token.json"):          # never leave keys there, even from an old copy
            if (dst / k).exists():
                (dst / k).unlink()
        return True, f"backed up {n} items to {dst} (without your keys or Schwab login)"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def atomic_write_text(path, data: str, encoding: str = "utf-8") -> None:
    """v6.0: write to a temp file next to it, then swap it in, so a crash or power cut mid-save can't leave a
    half-written (blank) settings / data file."""
    import os
    p = Path(path)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding=encoding) as f:
        f.write(data)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, p)
