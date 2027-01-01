"""Telegram client: alerts to a phone, commands back, and a live view of the screen.

A sender thread and a long-polling receiver thread, so the app never waits on the network. Handles Telegram's
rate limits (retry_after), queues documents (e.g. an update zip sent from the phone) for the app to confirm,
and streams a live view by editing one photo message about once a second. The bot token is read from the
environment / the local .env only; nothing here places trades."""
from __future__ import annotations

import logging
import os
import queue
import re
import threading
import time
from pathlib import Path

log = logging.getLogger(__name__)
API = "https://api.telegram.org/bot{token}/{method}"


def _env_path(data_dir) -> Path:
    return Path(data_dir) / ".env"


def save_token(data_dir, token: str):
    """Write TELEGRAM_BOT_TOKEN into the .env in your data folder (replacing an old one)."""
    p = _env_path(data_dir)
    lines = []
    if p.exists():
        lines = [x for x in p.read_text(encoding="utf-8-sig").splitlines()
                 if not x.strip().startswith("TELEGRAM_BOT_TOKEN")]
    lines.append(f"TELEGRAM_BOT_TOKEN={token.strip()}")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.environ["TELEGRAM_BOT_TOKEN"] = token.strip()


class Telegram:
    def __init__(self, cfg, data_dir):
        self.cfg, self.dir = cfg, Path(data_dir)
        self.out: queue.Queue = queue.Queue()
        self.cmds: queue.Queue = queue.Queue()
        self.status = "not set up: paste your bot token and press Connect"
        self.quiet_until = 0.0
        self._offset = None
        self._run = True
        threading.Thread(target=self._sender, daemon=True, name="tg-send").start()
        threading.Thread(target=self._poller, daemon=True, name="tg-poll").start()

    # ---------- config
    @property
    def token(self) -> str:
        t = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
        if not t:
            t = self.reload_token()
        return t

    def reload_token(self) -> str:
        """Read TELEGRAM_BOT_TOKEN from the data folder's .env (after it was pasted in Settings)."""
        try:
            for x in _env_path(self.dir).read_text(encoding="utf-8-sig").splitlines():
                if x.strip().startswith("TELEGRAM_BOT_TOKEN"):
                    t = x.split("=", 1)[1].strip().strip('"').strip("'")
                    if t:
                        os.environ["TELEGRAM_BOT_TOKEN"] = t
                        self._offset = None
                        return t
        except Exception:  # noqa: BLE001
            pass
        return ""

    @property
    def chat(self) -> str:
        return str(self.cfg.get("telegram_chat_id") or "").strip()

    def ready(self) -> bool:
        return bool(self.token and self.chat and self.cfg.get("telegram_on", True))

    def _call(self, method, http_timeout=15, **params):
        import requests
        r = requests.post(API.format(token=self.token, method=method), data=params, timeout=http_timeout)
        js = r.json()
        if not js.get("ok"):
            raise RuntimeError(str(js.get("description", r.status_code))[:120])
        return js.get("result")

    def find_chat(self) -> str:
        """The chat of the last message someone sent the bot (you, right after you messaged it)."""
        res = self._call("getUpdates", http_timeout=15)
        for u in reversed(res or []):
            m = u.get("message") or u.get("edited_message") or {}
            c = (m.get("chat") or {})
            if c.get("type") == "private" and c.get("id"):
                return str(c["id"])
        raise RuntimeError("no message found: send your bot any message in Telegram first, then press Connect")

    # ---------- sending
    def send(self, text: str, kind: str = "passive"):
        """kind: passive / best / alerts / light / morning / test: each one switches on/off in Settings → Phone."""
        if not self.ready():
            return
        if kind != "test" and not self.cfg.get(f"telegram_{kind}", kind in ("passive", "morning", "moc", "index")):
            return
        if kind not in ("test", "passive") and time.time() < self.quiet_until:     # v7.0: /quiet 30
            return
        self.out.put(text[:3900])

    def send_photo(self, image, caption: str = ""):
        """v7.1: a screenshot (a QImage, made on the window's thread) to your phone. Encoding and the upload happen
        on the sending thread, so the window never waits for them. Goes to your chat only, like every message."""
        if not self.ready():
            return
        self.out.put(("photo", image, caption[:1000]))

    def _send_photo_now(self, image, caption):
        import requests
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        ba = QByteArray()
        buf = QBuffer(ba)
        buf.open(QIODevice.WriteOnly)
        image.save(buf, "PNG")
        buf.close()
        data = bytes(ba)
        kind = "sendPhoto"
        if len(data) > 9_500_000 or max(image.width(), image.height()) > 4000:
            kind = "sendDocument"                        # Telegram's photo limits: very big ones go as a file
        r = requests.post(API.format(token=self.token, method=kind),
                          data={"chat_id": self.chat, "caption": caption},
                          files={("photo" if kind == "sendPhoto" else "document"): ("ego_strike.png", data, "image/png")},
                          timeout=60)
        js = r.json()
        if not js.get("ok"):
            raise RuntimeError(str(js.get("description", r.status_code))[:120])

    def _sender(self):
        while self._run:
            try:
                text = self.out.get(timeout=1)
            except queue.Empty:
                continue
            if isinstance(text, tuple) and text and text[0] == "photo":
                for i in range(3):
                    try:
                        self._send_photo_now(text[1], text[2])
                        self.status = f"connected · last message {time.strftime('%H:%M:%S')}"
                        break
                    except Exception as e:  # noqa: BLE001
                        self.status = f"photo send failed: {e}"
                        time.sleep(2 * (i + 1))
                continue
            for i in range(3):
                try:
                    self._call("sendMessage", chat_id=self.chat, text=text, disable_web_page_preview="true")
                    self.status = f"connected · last message {time.strftime('%H:%M:%S')}"
                    break
                except Exception as e:  # noqa: BLE001
                    self.status = f"send failed: {e}"
                    time.sleep(2 * (i + 1))

    # ---------- v7.5: files from your phone (updates)
    def download(self, file_id: str, dest: Path, max_mb: int = 20) -> Path:
        """Telegram bots can download files up to 20 MB."""
        import requests
        info = self._call("getFile", file_id=file_id)
        fp = (info or {}).get("file_path")
        if not fp:
            raise RuntimeError("Telegram didn't give a download path")
        r = requests.get(f"https://api.telegram.org/file/bot{self.token}/{fp}", timeout=60, stream=True)
        r.raise_for_status()
        dest.parent.mkdir(parents=True, exist_ok=True)
        n = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                n += len(chunk)
                if n > max_mb * 1024 * 1024:
                    raise RuntimeError("file too big")
                f.write(chunk)
        return dest

    def send_now(self, text: str):
        """Sent right away on this thread (before a restart), not queued."""
        if self.ready():
            try:
                self._call("sendMessage", chat_id=self.chat, text=text[:3900], disable_web_page_preview="true")
            except Exception:  # noqa: BLE001
                log.debug("send_now", exc_info=True)

    # ---------- v7.5: live view (one photo message, replaced with a fresh screenshot about every second)
    def live_start(self):
        self._live = {"msg": None, "frame": None, "busy": False, "on": True, "fails": 0}
        if not getattr(self, "_live_thread", None):
            self._live_thread = threading.Thread(target=self._live_loop, daemon=True, name="tg-live")
            self._live_thread.start()

    def live_frame(self, image, caption=""):
        lv = getattr(self, "_live", None)
        if lv and lv["on"]:
            lv["frame"] = (image, caption)                # only the newest frame is kept

    def live_stop(self):
        lv = getattr(self, "_live", None)
        if lv:
            lv["on"] = False

    def _live_loop(self):
        import json as _json
        import requests
        from PySide6.QtCore import QBuffer, QByteArray, QIODevice
        while self._run:
            lv = getattr(self, "_live", None)
            if not lv or not lv["on"] or lv["frame"] is None:
                time.sleep(0.1)
                continue
            img, cap = lv["frame"]
            lv["frame"] = None
            t0 = time.time()
            try:
                ba = QByteArray()
                buf = QBuffer(ba)
                buf.open(QIODevice.WriteOnly)
                img.save(buf, "JPG", 62)
                buf.close()
                data = bytes(ba)
                if lv["msg"] is None:
                    r = requests.post(API.format(token=self.token, method="sendPhoto"),
                                      data={"chat_id": self.chat, "caption": cap},
                                      files={"photo": ("live.jpg", data, "image/jpeg")}, timeout=20)
                    js = r.json()
                    if js.get("ok"):
                        lv["msg"] = js["result"]["message_id"]
                else:
                    r = requests.post(API.format(token=self.token, method="editMessageMedia"),
                                      data={"chat_id": self.chat, "message_id": lv["msg"],
                                            "media": _json.dumps({"type": "photo", "media": "attach://f",
                                                                  "caption": cap})},
                                      files={"f": ("live.jpg", data, "image/jpeg")}, timeout=20)
                    js = r.json()
                if not js.get("ok"):
                    ra = (js.get("parameters") or {}).get("retry_after")
                    if ra:                                 # Telegram asked us to slow down
                        time.sleep(min(float(ra), 15))
                    elif "not modified" not in str(js.get("description", "")):
                        lv["fails"] += 1
                else:
                    lv["fails"] = 0
            except Exception:  # noqa: BLE001
                lv["fails"] += 1
                log.debug("live view", exc_info=True)
            if lv["fails"] >= 8:
                lv["on"] = False
            time.sleep(max(0.0, 1.0 - (time.time() - t0)))   # about one frame a second at most

    # ---------- commands from your phone
    def _poller(self):
        while self._run:
            if not (self.token and self.chat and self.cfg.get("telegram_commands", True)):
                time.sleep(5)
                continue
            try:
                if self._offset is None:                 # start fresh: skip messages sent before the app started
                    old = self._call("getUpdates", http_timeout=15, offset=-1)
                    self._offset = (old[-1]["update_id"] + 1) if old else 0
                    if self.status.startswith("not set up"):  # first contact
                        self.status = "connected"
                params = {"timeout": 25}
                if self._offset:
                    params["offset"] = self._offset
                res = self._call("getUpdates", http_timeout=35, **params)
                for u in res or []:
                    self._offset = u["update_id"] + 1
                    m = u.get("message") or {}
                    if str((m.get("chat") or {}).get("id")) != self.chat:
                        continue                      # only your own chat is listened to
                    t = str(m.get("text") or "").strip()
                    if t:                             # v7.0: commands and plain English
                        self.cmds.put(t)
                    d = m.get("document") or {}
                    if d and str(d.get("file_name", "")).lower().endswith(".zip"):   # v7.5: an update sent from
                        self.cmds.put({"doc": {"id": d.get("file_id"), "name": d.get("file_name"),   # your phone
                                               "size": int(d.get("file_size") or 0)}})
            except Exception as e:  # noqa: BLE001
                log.debug("telegram poll: %s", e)
                time.sleep(10)
