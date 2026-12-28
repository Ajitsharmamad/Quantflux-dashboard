"""Telegram delivery for QuantFlux alerts.

A tiny, dependency-free (stdlib urllib) notifier. Sends are pushed onto an
internal queue and flushed by a daemon worker thread, so calling `.send()` from
the compute loop never blocks on the network (a slow Telegram round-trip must
not stall a tick). Disabled (a silent no-op) unless both a bot token and a chat
id are configured -- the dashboard runs fine without alerts.

SETUP (one-time):
  1. In Telegram, message @BotFather -> /newbot -> follow prompts -> copy the
     HTTP API token it gives you.
  2. Send any message ("hi") to your new bot so it has a chat to reply to.
  3. Put the token in .env:           TELEGRAM_BOT_TOKEN=123456:ABC-...
  4. Discover your chat id:           .venv/bin/python telegram_alert.py chatid
     copy the printed id into .env:   TELEGRAM_CHAT_ID=987654321
  5. Confirm end-to-end:              .venv/bin/python telegram_alert.py test
"""
from __future__ import annotations

import json
import os
import queue
import threading
import urllib.parse
import urllib.request

API = "https://api.telegram.org/bot{token}/{method}"
_TIMEOUT = 10.0


def _call(token: str, method: str, params: dict) -> dict:
    """Synchronous Bot API call. Returns the parsed JSON (raises on transport
    error). Never used on the hot path -- only the worker thread / CLI calls it."""
    url = API.format(token=token, method=method)
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(url, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=_TIMEOUT) as r:
        return json.loads(r.read().decode())


class TelegramNotifier:
    """Queue-backed Telegram sender. `send()` is non-blocking and safe to call
    from the compute thread; an internal daemon worker does the HTTP."""

    def __init__(self, token: str = "", chat_id: str = ""):
        self.token = (token or "").strip()
        self.chat_id = (chat_id or "").strip()
        self.enabled = bool(self.token and self.chat_id)
        self._q: queue.Queue[str] = queue.Queue(maxsize=200)
        self._worker: threading.Thread | None = None
        if self.enabled:
            self._worker = threading.Thread(
                target=self._run, name="telegram-notifier", daemon=True)
            self._worker.start()

    @classmethod
    def from_env(cls) -> "TelegramNotifier":
        return cls(os.getenv("TELEGRAM_BOT_TOKEN", ""),
                   os.getenv("TELEGRAM_CHAT_ID", ""))

    # ---- hot path --------------------------------------------------------
    def send(self, text: str) -> None:
        """Enqueue a message for delivery. No-op if disabled; drops (with a
        log) rather than blocks if the queue is somehow saturated."""
        if not self.enabled:
            return
        try:
            self._q.put_nowait(text)
        except queue.Full:
            print("[telegram] queue full, dropping alert")

    def _run(self) -> None:
        while True:
            text = self._q.get()
            try:
                self._post(text)
            except Exception as e:                       # never kill the worker
                print(f"[telegram] send failed: {str(e)[:120]}")
            finally:
                self._q.task_done()

    def _post(self, text: str) -> None:
        r = _call(self.token, "sendMessage", {
            "chat_id": self.chat_id, "text": text,
            "parse_mode": "HTML", "disable_web_page_preview": "true"})
        if not r.get("ok"):
            print(f"[telegram] API error: {r.get('description')}")

    # ---- setup helpers (CLI only) ----------------------------------------
    def send_sync(self, text: str) -> dict:
        """Blocking send -- used by the `test` CLI to surface the API result."""
        return _call(self.token, "sendMessage", {
            "chat_id": self.chat_id, "text": text, "parse_mode": "HTML"})

    @staticmethod
    def discover_chat_id(token: str) -> list[tuple[str, str]]:
        """Read recent updates and return [(chat_id, who)] seen. The user must
        have messaged the bot at least once for it to appear here."""
        r = _call(token, "getUpdates", {})
        out, seen = [], set()
        for u in r.get("result", []):
            msg = u.get("message") or u.get("channel_post") or {}
            chat = msg.get("chat") or {}
            cid = chat.get("id")
            if cid is None or cid in seen:
                continue
            seen.add(cid)
            who = chat.get("title") or " ".join(
                x for x in (chat.get("first_name"), chat.get("username")) if x) or chat.get("type", "")
            out.append((str(cid), who))
        return out


def _cli(argv: list[str]) -> int:
    from config import CONFIG  # noqa: F401  (loads .env)
    cmd = argv[0] if argv else "help"

    if cmd == "chatid":
        token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
        if not token:
            print("Set TELEGRAM_BOT_TOKEN in .env first (see header of this file).")
            return 1
        chats = TelegramNotifier.discover_chat_id(token)
        if not chats:
            print("No chats found. Message your bot once (e.g. send it 'hi'), "
                  "then re-run this.")
            return 1
        print("Found chat(s) — copy the id into .env as TELEGRAM_CHAT_ID:")
        for cid, who in chats:
            print(f"  {cid:>15}   {who}")
        return 0

    if cmd == "test":
        n = TelegramNotifier.from_env()
        if not n.enabled:
            print("Disabled — need TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.")
            return 1
        res = n.send_sync("✅ <b>QuantFlux</b> alerts connected. This is a test message.")
        print("sent" if res.get("ok") else f"failed: {res.get('description')}")
        return 0 if res.get("ok") else 1

    print(__doc__)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(_cli(sys.argv[1:]))
