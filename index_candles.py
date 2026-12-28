"""Real 1-minute index OHLC candles from Dhan's intraday charts API.

The spot chart must draw TRUE candlesticks -- real open/high/low/close with wicks --
not candles synthesised from spot-LTP snapshots (a snapshot has no intra-bar range, so
bucketing snapshots yields wickless, gap-prone stubs). Dhan's /v2/charts/intraday returns
the exact 1-min index bars a TradingView-style chart draws.

Cached per (underlying, date): today refreshes on a short TTL (the forming last bar keeps
updating); a past session is immutable. When today's session isn't available yet (weekend /
holiday / pre-open), we walk back to the most recent session that has data so the chart
still shows real candles instead of a blank.  SIMULATE mode returns a random-walk with real
wicks so the local sim renders proper candlesticks with no live feed.
"""
from __future__ import annotations

import json
import math
import ssl
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import certifi
from dotenv import dotenv_values

from config import CONFIG
from instruments import UNDERLYINGS

IST = ZoneInfo("Asia/Kolkata")
URL = "https://api.dhan.co/v2/charts/intraday"
_CTX = ssl.create_default_context(cafile=certifi.where())
_CACHE: dict[tuple[str, str], tuple[float, dict, bytes]] = {}   # (under, date) -> (fetched_at, payload, json bytes)
_LAST_GOOD: dict[tuple[str, str], dict] = {}             # (under, date) -> last payload that HAD bars
_LOCK = threading.Lock()
_INFLIGHT: set[tuple[str, str]] = set()
_KEY_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_POOL = ThreadPoolExecutor(max_workers=3, thread_name_prefix="candles")
_ENV_FILE = Path(__file__).with_name(".env")
_TOKEN: tuple[int, str] = (0, "")         # (.env mtime, token read from it)
TODAY_TTL = 20.0          # seconds -- today's forming-candle refresh cadence
MAX_WALKBACK = 6          # days to look back for the last session with data


def _token() -> str:
    """The token as it is on disk right now. The twice-daily keepalive issues a new token and
    Dhan drops the old one at once, so the value loaded at boot goes bad every evening."""
    global _TOKEN
    try:
        mtime = _ENV_FILE.stat().st_mtime_ns
        if mtime != _TOKEN[0]:
            _TOKEN = (mtime, dotenv_values(_ENV_FILE).get("DHAN_ACCESS_TOKEN") or "")
        return _TOKEN[1] or CONFIG.access_token
    except OSError:
        return CONFIG.access_token


def _dhan_intraday(security_id: str, segment: str, date: str) -> dict | None:
    """One /v2/charts/intraday call -> {t,o,h,l,c} (epoch-second t) or None if empty."""
    payload = {"securityId": security_id, "exchangeSegment": segment, "instrument": "INDEX",
               "interval": "1", "fromDate": date, "toDate": date}
    req = urllib.request.Request(
        URL, data=json.dumps(payload).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 "access-token": _token(), "client-id": CONFIG.client_id})
    with urllib.request.urlopen(req, timeout=15, context=_CTX) as r:
        body = json.loads(r.read().decode())
    ts = body.get("timestamp") or []
    o = body.get("open") or []
    if not ts or not o:
        return None
    n = min(len(ts), len(o), len(body.get("high") or []),
            len(body.get("low") or []), len(body.get("close") or []))
    return {"t": [int(ts[i]) for i in range(n)],
            "o": [body["open"][i] for i in range(n)], "h": [body["high"][i] for i in range(n)],
            "l": [body["low"][i] for i in range(n)], "c": [body["close"][i] for i in range(n)]}


def _synthetic(under: str, date: str) -> dict:
    """SIMULATE candles: a seeded random walk with real wicks (open carries the prior
    close), so the local sim shows proper candlesticks without a live Dhan feed."""
    base = {"NIFTY": 24850.0, "SENSEX": 81500.0, "BANKNIFTY": 55000.0}.get(under, 24850.0)
    tick = base * 0.0006
    start = int(datetime.strptime(date + " 09:15", "%Y-%m-%d %H:%M").replace(tzinfo=IST).timestamp())
    r = sum(ord(ch) for ch in (under + date)) or 1

    def rnd():
        nonlocal r
        r = (1103515245 * r + 12345) & 0x7fffffff
        return r / 0x7fffffff

    t, o, h, l, c = [], [], [], [], []
    px = base
    for i in range(375):                          # 09:15..15:29
        op = px
        cl = op + math.sin(i / 48) * tick * 0.5 + (rnd() - 0.48) * tick * 1.7
        hi = max(op, cl) + rnd() * tick            # push high above the body -> upper wick
        lo = min(op, cl) - rnd() * tick            # pull low below the body  -> lower wick
        px = cl
        t.append(start + i * 60)
        o.append(op); h.append(hi); l.append(lo); c.append(cl)
    sh = base - c[-1]                             # end the walk at the demo spot so chart + chain agree
    r2 = lambda xs: [round(x + sh, 2) for x in xs]
    return {"t": t, "o": r2(o), "h": r2(h), "l": r2(l), "c": r2(c)}


def _fetch(u: str, d: str) -> dict | None:
    if CONFIG.simulate:
        return _synthetic(u, d)
    und = UNDERLYINGS[u]
    return _dhan_intraday(str(und.security_id), und.segment, d)


def _norm(underlying: str | None) -> str:
    u = (underlying or CONFIG.default_underlying or "NIFTY").upper()
    return u if u in UNDERLYINGS else "NIFTY"


def _store(key: tuple[str, str], now: float, payload: dict) -> bytes:
    body = json.dumps(payload, separators=(",", ":")).encode()
    with _LOCK:
        _CACHE[key] = (now, payload, body)
    return body


def _newest_good(u: str) -> dict | None:
    days = [v for (uu, _), v in _LAST_GOOD.items() if uu == u]
    return max(days, key=lambda p: p.get("date", ""), default=None)


def _load(u: str, req_date: str) -> bytes:
    """One real fetch for (u, req_date), walking back to the last session if today has no bars.
    Only ever runs once at a time per key (see _refresh and get_body)."""
    now = time.time()
    today = datetime.now(IST).strftime("%Y-%m-%d")
    is_today = (req_date == today)
    key = (u, req_date)
    data, served_date, src = None, req_date, ("sim" if CONFIG.simulate else "dhan")
    try:
        data = _fetch(u, req_date)
        # today not trading yet (weekend/holiday/pre-open) -> show the last real session
        if (data is None) and is_today and not CONFIG.simulate:
            day = datetime.now(IST)
            for _ in range(MAX_WALKBACK):
                day -= timedelta(days=1)
                ds = day.strftime("%Y-%m-%d")
                data = _fetch(u, ds)
                if data:
                    served_date, src = ds, "dhan:last-session"
                    break
    except Exception as ex:                        # network / auth / rate limit -> client falls back to line
        data, src = None, f"error:{str(ex)[:80]}"

    if data and data.get("t"):
        payload = {"underlying": u, "date": served_date, "source": src, **data}
        _LAST_GOOD[key] = payload
        if served_date != req_date:                # the client asks for this session by date next
            _LAST_GOOD[(u, served_date)] = payload
            _store((u, served_date), now, payload)
    else:
        # Dhan hiccup / rate-limit / not-yet-open: serve the last good bars (stale) instead
        # of blanking the chart to a line; retries on the next TTL and self-heals.
        last = _LAST_GOOD.get(key) or (_newest_good(u) if is_today else None)
        if last is not None:
            payload = dict(last); payload["stale"] = True; payload["source"] = src + "|last-good"
        else:
            payload = {"underlying": u, "date": served_date, "no_data": True, "source": src}
    return _store(key, now, payload)


def _refresh(key: tuple[str, str]) -> None:
    """Single-flight background refresh: however many viewers ask, one Dhan call goes out."""
    with _LOCK:
        if key in _INFLIGHT:
            return
        _INFLIGHT.add(key)
    def _run():
        try:
            _load(*key)
        except Exception as ex:
            print(f"[candles] refresh {key}: {ex}")
        finally:
            with _LOCK:
                _INFLIGHT.discard(key)
    _POOL.submit(_run)


def _usable(key: tuple[str, str]) -> bytes | None:
    """Cached bytes we can answer with right now, starting a refresh if they've aged.
    None means there's nothing worth showing, so the caller has to wait for a real fetch."""
    u, req_date = key
    now_ist = datetime.now(IST)
    today = now_ist.strftime("%Y-%m-%d")
    with _LOCK:
        hit = _CACHE.get(key)
    if not hit:
        return None
    served_past = bool(hit[1].get("date") and hit[1].get("date") != today)
    # Immutable ONLY when the data genuinely can't change: an explicitly-requested past date, or
    # a WEEKEND walk-back (no session today). A WEEKDAY walk-back is temporary -- today's session
    # just hasn't produced bars yet -- so it honours the TTL and picks up today's candles.
    immutable = (req_date != today) or (served_past and now_ist.weekday() >= 5)
    if (immutable and not hit[1].get("no_data") and not hit[1].get("stale")) or (time.time() - hit[0] < TODAY_TTL):
        return hit[2]
    if hit[1].get("no_data"):
        return None
    _refresh(key)
    return hit[2]


def cached_body(underlying: str | None, date: str | None = None) -> bytes | None:
    """Never blocks and never waits on Dhan, so it's safe on the event loop for every viewer."""
    u = _norm(underlying)
    return _usable((u, date or datetime.now(IST).strftime("%Y-%m-%d")))


def get_body(underlying: str | None, date: str | None = None) -> bytes:
    """The cold path: nothing cached yet. Concurrent callers share one fetch."""
    u = _norm(underlying)
    key = (u, date or datetime.now(IST).strftime("%Y-%m-%d"))
    with _LOCK:
        lock = _KEY_LOCKS.setdefault(key, threading.Lock())
    with lock:
        body = _usable(key)                        # someone else may have just fetched it
        return body if body is not None else _load(*key)


def _in_session(now: datetime) -> bool:
    return now.weekday() < 5 and (9 * 60 + 10) <= (now.hour * 60 + now.minute) <= (15 * 60 + 40)


def prewarm(unders=("NIFTY", "SENSEX", "BANKNIFTY")):
    """Warm the cache at boot, then keep today's candles fresh through the session from this one
    thread, so viewers read finished bytes and Dhan sees the same few calls at any user count."""
    def _run():
        for u in unders:
            try:
                get_body(u, None)
            except Exception as ex:
                print(f"[candles] prewarm {u}: {ex}")
        while True:
            time.sleep(TODAY_TTL)
            now = datetime.now(IST)
            if _in_session(now) and not CONFIG.simulate:
                for u in unders:
                    _refresh((u, now.strftime("%Y-%m-%d")))
    threading.Thread(target=_run, name="index-candles", daemon=True).start()
