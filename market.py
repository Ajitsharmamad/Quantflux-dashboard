"""Broad-market constituent snapshots for the Index Overview tab.

A single background loop fetches one batched Dhan `/v2/marketfeed/quote` call
(all index constituents + the index levels, well under the 1000-instrument /
1-req-sec Quote-API cap) and caches a per-index snapshot for `/api/market`:
weight-sized constituents, sector breakdown, breadth, top movers, and the
points-contribution ("what's moving the index"). Read-only, login-free, and
fully isolated from the option engine (its own thread + its own token budget).

Constituent + weight tables are maintained here (Dhan has no constituents API).
Weights are approximate free-float index weights -- used for tile size + the
contribution ranking, not for anything priced. REFRESH ON INDEX REBALANCE, and
verify membership against the NSE/BSE factsheets before relying on it.
"""
from __future__ import annotations

import gzip
import json
import random
import threading
import time
from collections import deque
from itertools import islice
from datetime import datetime, timezone, timedelta
from pathlib import Path

import instruments
from config import CONFIG

IST = timezone(timedelta(hours=5, minutes=30))
_QUOTE_URL = "https://api.dhan.co/v2/marketfeed/quote"
INDEX_SID = {"NIFTY": 13, "BANKNIFTY": 25, "SENSEX": 51}   # IDX_I security ids

# ticker -> sector (union across all indices; drives the heatmap grouping)
SECTOR: dict[str, str] = {
    "HDFCBANK": "Financials", "ICICIBANK": "Financials", "AXISBANK": "Financials",
    "SBIN": "Financials", "KOTAKBANK": "Financials", "BAJFINANCE": "Financials",
    "BAJAJFINSV": "Financials", "SHRIRAMFIN": "Financials", "HDFCLIFE": "Financials",
    "SBILIFE": "Financials", "JIOFIN": "Financials", "INDUSINDBK": "Financials",
    "BANKBARODA": "Financials", "PNB": "Financials", "FEDERALBNK": "Financials",
    "IDFCFIRSTB": "Financials", "AUBANK": "Financials", "CANBK": "Financials",
    "INFY": "IT", "TCS": "IT", "HCLTECH": "IT", "TECHM": "IT", "WIPRO": "IT", "LTIM": "IT",
    "RELIANCE": "Energy", "ONGC": "Energy", "NTPC": "Energy", "POWERGRID": "Energy",
    "COALINDIA": "Energy", "BPCL": "Energy",
    "MARUTI": "Auto", "M&M": "Auto", "TMPV": "Auto", "BAJAJ-AUTO": "Auto",
    "EICHERMOT": "Auto", "HEROMOTOCO": "Auto",
    "ITC": "FMCG", "HINDUNILVR": "FMCG", "NESTLEIND": "FMCG", "TATACONSUM": "FMCG",
    "BRITANNIA": "FMCG",
    "TATASTEEL": "Metals", "JSWSTEEL": "Metals", "HINDALCO": "Metals",
    "SUNPHARMA": "Pharma", "DRREDDY": "Pharma", "CIPLA": "Pharma", "APOLLOHOSP": "Pharma",
    "BHARTIARTL": "Telecom",
    "LT": "Infra", "ULTRACEMCO": "Infra", "GRASIM": "Infra", "ADANIENT": "Infra",
    "ADANIPORTS": "Infra",
    "TITAN": "Consumer", "ASIANPAINT": "Consumer", "TRENT": "Consumer", "BEL": "Others",
}

# index -> {ticker: approx free-float weight %}. Verify/refresh on rebalance.
WEIGHTS: dict[str, dict[str, float]] = {
    "NIFTY": {
        "HDFCBANK": 13.2, "ICICIBANK": 8.7, "RELIANCE": 9.2, "INFY": 5.4, "TCS": 4.0,
        "BHARTIARTL": 4.2, "LT": 3.8, "ITC": 3.8, "AXISBANK": 3.0, "SBIN": 3.0,
        "KOTAKBANK": 2.5, "BAJFINANCE": 2.3, "M&M": 2.2, "HINDUNILVR": 2.2, "MARUTI": 1.9,
        "SUNPHARMA": 1.7, "NTPC": 1.6, "HCLTECH": 1.6, "TMPV": 1.3, "TITAN": 1.3,
        "POWERGRID": 1.2, "ULTRACEMCO": 1.2, "JSWSTEEL": 1.1, "TATASTEEL": 1.0,
        "COALINDIA": 1.0, "HINDALCO": 1.0, "BAJAJFINSV": 1.0, "ADANIPORTS": 0.9,
        "ASIANPAINT": 0.9, "BAJAJ-AUTO": 0.9, "JIOFIN": 0.9, "BEL": 0.9, "TRENT": 0.9,
        "TECHM": 0.9, "ONGC": 0.8, "CIPLA": 0.8, "GRASIM": 0.8, "ADANIENT": 0.8,
        "SHRIRAMFIN": 0.8, "NESTLEIND": 0.8, "HDFCLIFE": 0.7, "SBILIFE": 0.7,
        "DRREDDY": 0.7, "APOLLOHOSP": 0.7, "EICHERMOT": 0.7, "WIPRO": 0.7,
        "TATACONSUM": 0.7, "HEROMOTOCO": 0.5, "BRITANNIA": 0.5, "BPCL": 0.4,
    },
    "BANKNIFTY": {
        "HDFCBANK": 28.0, "ICICIBANK": 24.0, "SBIN": 9.5, "AXISBANK": 9.0, "KOTAKBANK": 8.0,
        "INDUSINDBK": 3.0, "FEDERALBNK": 3.0, "BANKBARODA": 2.6, "PNB": 2.2, "AUBANK": 2.0,
        "IDFCFIRSTB": 1.9, "CANBK": 2.5,
    },
    "SENSEX": {
        "HDFCBANK": 15.0, "ICICIBANK": 10.0, "RELIANCE": 10.5, "INFY": 6.2, "TCS": 4.6,
        "BHARTIARTL": 4.8, "LT": 4.3, "ITC": 4.3, "AXISBANK": 3.4, "SBIN": 3.4,
        "KOTAKBANK": 2.9, "BAJFINANCE": 2.6, "M&M": 2.5, "HINDUNILVR": 2.5, "MARUTI": 2.1,
        "SUNPHARMA": 1.9, "NTPC": 1.8, "HCLTECH": 1.8, "TMPV": 1.5, "TITAN": 1.5,
        "POWERGRID": 1.4, "ULTRACEMCO": 1.4, "TATASTEEL": 1.1, "ASIANPAINT": 1.0,
        "NESTLEIND": 0.9, "TECHM": 1.0, "ADANIPORTS": 1.0, "BAJAJFINSV": 1.1,
        "INDUSINDBK": 0.9, "BEL": 1.0,
    },
}

# All unique NSE-equity tickers we need to fetch (constituents of every index).
_ALL_TICKERS = sorted({t for members in WEIGHTS.values() for t in members})

_SNAP: dict[str, dict] = {}
_LOCK = threading.Lock()
_STOP = threading.Event()
_IDS: dict[str, int] = {}          # ticker -> NSE_EQ security id (resolved from scrip master)

# Dhan rolls `ohlc.close` to TODAY's close and zeroes `net_change` once the session
# ends, so every constituent's day-change collapses to 0% after 15:30 and the movers /
# contribution / breadth panels empty out. The day-change is unrecoverable from the
# quote API at that point (the previous close is simply gone), so we keep the last
# live-quality build per index and serve that as the closing snapshot. Persisted so an
# evening restart or deploy still shows the close instead of a blank tab.
_LAST_GOOD: dict[str, dict] = {}
_STORE = Path("data/market_close.json")
_DAILY_DIR = Path("data/market_daily")     # per-session close snapshots -> past dates render
_PERSIST_EVERY = 60.0
_last_write = 0.0

# Per-index live spot ticks (ts, index level) at the poll rate (~1.2s while open).
# This is the SAME feed that drives Index Overview -- reliable and near-live, unlike
# the option engine's 20s compute frame -- so the spot chart builds its candles from
# here. A session is ~19k ticks at 1.2s; 30k is a generous cap.
_SPOT_TICKS: dict[str, deque] = {}
_SYNTH_LVL: dict[str, float] = {}       # SIMULATE: drifting index level for a moving spot chart

# ── Contribution recorder (research dataset, NOT shown in the app) ─────────────────────────
# Once a minute, bank every NIFTY constituent's price / day-% / points contribution plus the
# index itself, for offline strategy study. Reuses the quotes this poller already fetches --
# zero extra Dhan calls. One gzip CSV per session: data/contrib/NIFTY/YYYY-MM-DD.csv.gz, rows
#   time,sym,close,prev_close,pct,pts      (time = IST HH:MM; value = last quote seen in that minute)
# The NIFTY row's pts is the index's ACTUAL points change; a stock's pts = weight% x pct% x
# index level / 10000 with weights normalised to sum to 100 over the stocks quoted. Same format
# as contrib_backfill.py, which rebuilds past sessions from Dhan 1-min candles.
CONTRIB_INDEX = "NIFTY"
_CONTRIB_DIR = Path("data/contrib")
_CONTRIB_PENDING: dict | None = None    # {"minute": epoch-minute, "snap": live build} awaiting flush


def _contrib_rows(snap: dict) -> list[str]:
    ix = snap.get("index") or {}
    lvl, inc = float(ix.get("level") or 0.0), float(ix.get("net_change") or 0.0)
    stocks = [st for sec in snap.get("sectors") or [] for st in sec.get("stocks") or []]
    wsum = sum(float(st.get("w") or 0.0) for st in stocks) or 1.0
    hm = datetime.fromtimestamp(int(snap.get("ts") or time.time()), IST).strftime("%H:%M")
    rows = [f"{hm},{CONTRIB_INDEX},{lvl:.2f},{lvl - inc:.2f},{_pct(lvl, inc):.4f},{inc:.2f}"]
    for st in sorted(stocks, key=lambda x: x["sym"]):
        ltp, chg, w = float(st.get("ltp") or 0.0), float(st.get("chg") or 0.0), float(st.get("w") or 0.0)
        prev = ltp - chg
        pct = (100.0 * chg / prev) if prev else 0.0
        pts = (w * 100.0 / wsum) * pct * lvl / 10000.0
        rows.append(f"{hm},{st['sym']},{ltp:.2f},{prev:.2f},{pct:.4f},{pts:.3f}")
    return rows


def _contrib_flush() -> None:
    global _CONTRIB_PENDING
    p, _CONTRIB_PENDING = _CONTRIB_PENDING, None
    if not p:
        return
    day = datetime.fromtimestamp(p["minute"], IST).strftime("%Y-%m-%d")
    path = _CONTRIB_DIR / CONTRIB_INDEX / f"{day}.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with gzip.open(path, "at", encoding="utf-8") as fh:          # appended gzip members read as one file
        if new:
            fh.write("time,sym,close,prev_close,pct,pts\n")
        fh.write("\n".join(_contrib_rows(p["snap"])) + "\n")


def _contrib_record(snap: dict | None, live: bool) -> None:
    """Keep the latest live build of each minute; when the minute rolls over (or the session
    ends) write that minute's rows. Never lets a recording problem touch the poller."""
    global _CONTRIB_PENDING
    try:
        if not live or not snap:
            _contrib_flush()                                 # session over -> bank the last minute
            return
        m = int(snap.get("ts") or time.time()) // 60 * 60
        if _CONTRIB_PENDING and _CONTRIB_PENDING["minute"] != m:
            _contrib_flush()
        _CONTRIB_PENDING = {"minute": m, "snap": snap}
    except Exception as e:
        print(f"[contrib] record error: {e}")


def _ohlc60(ts: list, vs: list, width: int = 60):
    """Bin (ts, level) ticks into `width`-second OHLC bars (open/high/low/close)."""
    bars: dict[int, list] = {}
    for t, v in zip(ts, vs):
        if t is None or not v:
            continue
        b = int(t // width) * width
        o = bars.get(b)
        if o is None:
            bars[b] = [v, v, v, v]
        else:
            if v > o[1]: o[1] = v
            if v < o[2]: o[2] = v
            o[3] = v
    keys = sorted(bars)
    return (keys, [bars[k][0] for k in keys], [bars[k][1] for k in keys],
            [bars[k][2] for k in keys], [bars[k][3] for k in keys])


def _is_live(snap: dict) -> bool:
    """True only when the tape is genuinely live -- the large MAJORITY of constituents are
    ticking. A post-close build (Dhan zeroes net_change one name at a time from 15:30) or a
    bad/partial fetch leaves only a handful of names non-zero; the old `>= 3` test wrongly
    banked THOSE as the close, overwriting the good closing snapshot and leaving the heatmap
    full of fake +0.00%s. Judge by the BREADTH of movement, not a token count and not the
    index level (Dhan can zero the index and the stocks on different ticks)."""
    rows = [r for s in (snap.get("sectors") or []) for r in (s.get("stocks") or [])]
    if not rows:
        return False
    moving = sum(1 for r in rows if r.get("pct"))
    return moving >= max(6, 0.5 * len(rows))    # a real session has ~all names moving


def _load_store() -> None:
    try:
        saved = json.loads(_STORE.read_text())
        for u, s in (saved.get("snapshots") or {}).items():
            if isinstance(s, dict) and s.get("sectors"):
                _LAST_GOOD[u] = s
                _SNAP[u] = {**s, "stale": True}
        if _LAST_GOOD:
            print(f"[market] restored closing snapshot for {sorted(_LAST_GOOD)}")
    except FileNotFoundError:
        pass
    except Exception as e:
        print(f"[market] store load error: {e}")


def _save_store() -> None:
    global _last_write
    try:
        _STORE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _STORE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"saved": int(time.time()), "snapshots": _LAST_GOOD}))
        tmp.replace(_STORE)                     # atomic: never leave a half-written store
        _last_write = time.time()
        _save_daily()                           # also bank today's dated snapshot for past-date views
    except Exception as e:
        print(f"[market] store save error: {e}")


def _save_daily() -> None:
    """Snapshot today's per-index picture to a dated file, so the Index Overview can show a
    past session's heatmap instead of today's live tape. Rewritten through the day off the
    live-quality builds, so the final write near close is that day's closing snapshot."""
    if not _LAST_GOOD:
        return
    try:
        _DAILY_DIR.mkdir(parents=True, exist_ok=True)
        day = datetime.now(IST).strftime("%Y-%m-%d")
        path = _DAILY_DIR / f"{day}.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"date": day, "saved": int(time.time()), "snapshots": _LAST_GOOD}))
        tmp.replace(path)
    except Exception as e:
        print(f"[market] daily save error: {e}")


def _load_daily(date: str, underlying: str) -> dict | None:
    try:
        data = json.loads((_DAILY_DIR / f"{date}.json").read_text())
    except (FileNotFoundError, ValueError, OSError):
        return None
    snap = (data.get("snapshots") or {}).get(underlying)
    return snap if isinstance(snap, dict) and snap.get("sectors") else None


def _resolve_ids() -> dict[str, int]:
    """ticker -> NSE_EQ securityId, from Dhan's scrip master (INSTRUMENT=EQUITY, EXCH_ID=NSE)."""
    import csv
    import io
    text = instruments._load_scrip_csv()
    if not text:
        return {}
    want = set(_ALL_TICKERS)
    out: dict[str, int] = {}
    try:
        for row in csv.DictReader(io.StringIO(text)):
            if row.get("INSTRUMENT") != "EQUITY" or row.get("EXCH_ID") != "NSE":
                continue
            tick = (row.get("UNDERLYING_SYMBOL") or "").strip()
            if tick not in want:
                continue
            sid = row.get("SECURITY_ID")
            series = (row.get("SERIES") or "").strip()
            if not sid:
                continue
            # prefer the plain EQ series when a symbol appears more than once
            if tick not in out or series == "EQ":
                try:
                    out[tick] = int(float(sid))
                except (TypeError, ValueError):
                    pass
    except Exception as e:
        print(f"[market] scrip parse error: {e}")
    missing = want - set(out)
    if missing:
        print(f"[market] unresolved tickers ({len(missing)}): {sorted(missing)}")
    return out


def _market_open() -> bool:
    if CONFIG.simulate:                # SIMULATE runs a synthetic 'always-open' tape
        return True
    now = datetime.now(IST)
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return 555 <= hm <= 935            # 09:15 .. 15:35 IST


def _fetch_quote(ids: dict[str, int]) -> dict:
    """One batched POST covering all constituents (NSE_EQ) + the three index levels (IDX_I)."""
    import httpx
    body = {
        "NSE_EQ": [ids[t] for t in _ALL_TICKERS if t in ids],
        "IDX_I": list(INDEX_SID.values()),
    }
    headers = {
        "access-token": CONFIG.access_token, "client-id": CONFIG.client_id,
        "Content-Type": "application/json", "Accept": "application/json",
    }
    r = httpx.post(_QUOTE_URL, json=body, headers=headers, timeout=8.0)
    r.raise_for_status()
    return (r.json() or {}).get("data", {}) or {}


# Each name's PREVIOUS close is fixed for the whole day, so bank it from the first real quote
# (net_change != 0) and rebuild the day-change from it whenever Dhan's post-close roll zeroes
# net_change (it does that name by name from 15:30, and `_is_live` alone let a half-zeroed
# build through as "the close" -> a heatmap full of fake +0.00%s). Reset each IST day.
_PREV_CLOSE: dict[str, float] = {}
_PREV_DAY = ""


def _day_change(key: str, ltp: float, nc: float) -> float:
    global _PREV_DAY
    day = datetime.now(IST).strftime("%Y-%m-%d")
    if day != _PREV_DAY:
        _PREV_CLOSE.clear()
        _PREV_DAY = day
    if nc and ltp:
        _PREV_CLOSE.setdefault(key, ltp - nc)      # first real quote of the day = the true prev close
        return nc
    prev = _PREV_CLOSE.get(key)
    return (ltp - prev) if (prev and ltp) else nc


def _pct(ltp: float, net_change: float) -> float:
    prev = ltp - net_change
    return round(100.0 * net_change / prev, 2) if prev else 0.0


def _build(data: dict, ids: dict[str, int]) -> dict[str, dict]:
    """Turn the raw quote payload into a per-index snapshot the client renders directly."""
    eq = data.get("NSE_EQ", {}) or {}
    idx = data.get("IDX_I", {}) or {}
    now = int(time.time())
    out: dict[str, dict] = {}
    for uname, members in WEIGHTS.items():
        iq = idx.get(str(INDEX_SID[uname]), {}) or {}
        ilvl = float(iq.get("last_price") or 0.0)
        inc = _day_change("IDX:" + uname, ilvl, float(iq.get("net_change") or 0.0))
        rows = []
        for sym, w in members.items():
            sid = ids.get(sym)
            q = eq.get(str(sid)) if sid else None
            if not q:
                continue
            ltp = float(q.get("last_price") or 0.0)
            nc = _day_change(sym, ltp, float(q.get("net_change") or 0.0))
            rows.append({"sym": sym, "ltp": round(ltp, 2), "pct": _pct(ltp, nc),
                         "chg": round(nc, 2), "w": w, "sector": SECTOR.get(sym, "Others"),
                         "vol": int(q.get("volume") or 0)})
        out[uname] = _assemble(uname, ilvl, inc, rows, now)
    return out


def _assemble(uname: str, ilvl: float, inc: float, rows: list[dict], now: int) -> dict:
    adv = sum(1 for r in rows if r["pct"] > 0)
    dec = sum(1 for r in rows if r["pct"] < 0)
    unch = len(rows) - adv - dec
    # sector groups, ordered by total weight; stocks within a sector by weight desc
    secs: dict[str, list] = {}
    for r in rows:
        secs.setdefault(r["sector"], []).append(r)
    sectors = []
    for name, st in secs.items():
        st.sort(key=lambda x: x["w"], reverse=True)
        wsum = sum(x["w"] for x in st) or 1
        avg = round(sum(x["pct"] * x["w"] for x in st) / wsum, 2)
        sectors.append({"name": name, "avg_pct": avg, "wsum": round(wsum, 1), "stocks": st})
    sectors.sort(key=lambda s: s["wsum"], reverse=True)
    # points contribution (approx): weight% * pct% * index_level
    contrib = sorted(({"sym": r["sym"], "pts": round(r["w"] * r["pct"] * ilvl / 10000.0, 1)}
                      for r in rows), key=lambda x: x["pts"])
    top = [c for c in reversed(contrib) if c["pts"] > 0][:6]
    bot = [c for c in contrib if c["pts"] < 0][:6]
    movers = sorted(rows, key=lambda x: x["pct"])
    gainers = [{"sym": r["sym"], "pct": r["pct"]} for r in reversed(movers) if r["pct"] > 0][:5]
    losers = [{"sym": r["sym"], "pct": r["pct"]} for r in movers if r["pct"] < 0][:5]
    return {
        "underlying": uname, "ts": now,
        "index": {"level": round(ilvl, 2), "net_change": round(inc, 2), "pct": _pct(ilvl, inc)},
        "breadth": {"adv": adv, "dec": dec, "unch": unch, "total": len(rows)},
        "sectors": sectors,
        "contribution": {"up": top, "down": bot},
        "movers": {"gainers": gainers, "losers": losers},
    }


def _synth() -> dict[str, dict]:
    """SIMULATE mode: plausible random snapshot so the UI can be built/verified offline."""
    now = int(time.time())
    base = {"NIFTY": 24850.0, "BANKNIFTY": 55000.0, "SENSEX": 81500.0}
    out = {}
    for uname, members in WEIGHTS.items():
        rows = []
        for sym, w in members.items():
            pct = round(random.gauss(0.15, 1.1), 2)
            ltp = round(random.uniform(200, 4000), 2)
            rows.append({"sym": sym, "ltp": ltp, "pct": pct, "chg": round(ltp * pct / 100, 2),
                         "w": w, "sector": SECTOR.get(sym, "Others"),
                         "vol": random.randint(1_00_000, 90_00_000)})
        # Random-walk the index level so the sim's spot chart actually moves (candles
        # with real intra-bar high/low), instead of sitting flat at the base.
        b = base[uname]
        cur = max(b * 0.97, min(b * 1.03, _SYNTH_LVL.get(uname, b) + random.gauss(0, b * 0.00035)))
        _SYNTH_LVL[uname] = cur
        ilvl = round(cur, 2)
        inc = round(cur - b, 2)
        out[uname] = _assemble(uname, ilvl, inc, rows, now)
    return out


def _loop() -> None:
    global _IDS
    backoff = 0                       # exponential 429 backoff (0 = none). Without this the
    while not _STOP.is_set():          # poller hammers marketfeed/quote every 1.2s forever on a
        try:                           # 429 and starves the whole shared Dhan token (and anything else on it).
            # Nothing to learn from the tape once it's closed and the close is already
            # banked -- skip the call rather than burn quote-API budget all night.
            if not _market_open() and _LAST_GOOD:
                _STOP.wait(60.0)
                continue
            if CONFIG.simulate:
                snap = _synth()
            else:
                if not _IDS:
                    _IDS = _resolve_ids()
                snap = _build(_fetch_quote(_IDS), _IDS) if _IDS else {}
            if snap:
                just_closed = False
                with _LOCK:
                    for u, s in snap.items():
                        was_live = _SNAP.get(u, {}).get("stale") is False
                        if _is_live(s):
                            _LAST_GOOD[u] = s
                            _SNAP[u] = {**s, "stale": False}
                            if u == CONTRIB_INDEX and not CONFIG.simulate:
                                _contrib_record(s, True)
                            lvl = (s.get("index") or {}).get("level")
                            if lvl:                       # feed the spot chart's candles
                                _SPOT_TICKS.setdefault(u, deque(maxlen=30000)).append(
                                    (s.get("ts") or int(time.time()), float(lvl)))
                        else:
                            # post-close zeroed build: hold the closing picture instead
                            just_closed |= was_live
                            _SNAP[u] = {**(_LAST_GOOD.get(u) or s), "stale": True}
                            if u == CONTRIB_INDEX and not CONFIG.simulate:
                                _contrib_record(None, False)
                # bank the true close on the live->closed edge; heartbeat covers the rest
                if _LAST_GOOD and (just_closed or time.time() - _last_write > _PERSIST_EVERY):
                    _save_store()
        except Exception as e:
            if "429" in str(e) or "Too Many" in str(e):
                backoff = min(backoff + 1, 6)          # 2,4,8,…64s — let the token recover
                print(f"[market] rate-limited (429) — backing off {2 ** backoff}s")
            else:
                print(f"[market] poll error: {e}")
        else:
            backoff = 0                                # clean fetch -> resume normal cadence
        # Base cadence slowed 1.2s -> 3s (a heatmap doesn't need sub-second updates); this
        # plus the backoff frees quote-API budget for Momentum Radar on the shared token.
        _STOP.wait((2.0 ** backoff) if backoff else (3.0 if _market_open() else 60.0))


def start() -> None:
    _STOP.clear()
    _load_store()          # so a restart after close still serves the closing snapshot
    threading.Thread(target=_loop, daemon=True, name="market-poll").start()


def stop() -> None:
    _STOP.set()


def snapshot(underlying: str | None, date: str | None = None) -> dict:
    u = (underlying or "NIFTY").strip().upper()
    day = (date or "").strip()
    today = datetime.now(IST).strftime("%Y-%m-%d")
    if day and day != today:
        # A past (or future) session -> serve that day's recorded snapshot, never today's
        # live tape. Missing days flag no_data so the client shows "no data" not stale prices.
        snap = _load_daily(day, u)
        if snap:
            return {**snap, "stale": True, "historical": True, "date": day}
        return {"underlying": u, "date": day, "no_data": True, "sectors": []}
    with _LOCK:
        return dict(_SNAP.get(u, {}))


def spot_tail(underlying: str | None) -> dict:
    """spot_feed for the 1.5s poll: the live price and only the forming candle, which is all
    the client reads from it. Constant work and a tiny response however long the day has run."""
    u = (underlying or "NIFTY").strip().upper()
    with _LOCK:
        snap = dict(_SNAP.get(u, {}))
        ticks = list(islice(reversed(_SPOT_TICKS.get(u, ())), 120))     # a few minutes of ticks
    idx = snap.get("index") or {}
    today = datetime.now(IST).strftime("%Y-%m-%d")
    t, v = [], []
    for ts, lv in reversed(ticks):
        if datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d") == today:
            t.append(ts); v.append(lv)
    ot, oo, oh, ol, oc = _ohlc60(t, v)
    return {"underlying": u, "ts": snap.get("ts"),
            "spot": idx.get("level"), "chg": idx.get("net_change"), "pct": idx.get("pct"),
            "stale": snap.get("stale", True), "open": _market_open(),
            "spot_ohlc": {"t": ot[-1:], "o": oo[-1:], "h": oh[-1:], "l": ol[-1:], "c": oc[-1:]}}


def spot_feed(underlying: str | None) -> dict:
    """Near-live spot for the chart: current index level + 1-min OHLC candles built
    from the poll-rate tick buffer (~1.2s), TODAY only. Decoupled from the option
    engine's 20s frame. Returns {} shape the client updates the header + candles from."""
    u = (underlying or "NIFTY").strip().upper()
    with _LOCK:
        snap = dict(_SNAP.get(u, {}))
        ticks = list(_SPOT_TICKS.get(u, ()))
    idx = snap.get("index") or {}
    today = datetime.now(IST).strftime("%Y-%m-%d")
    t, v = [], []
    for ts, lv in ticks:                                   # keep only today's session
        if datetime.fromtimestamp(ts, IST).strftime("%Y-%m-%d") == today:
            t.append(ts); v.append(lv)
    ot, oo, oh, ol, oc = _ohlc60(t, v)
    return {"underlying": u, "ts": snap.get("ts"),
            "spot": idx.get("level"), "chg": idx.get("net_change"), "pct": idx.get("pct"),
            "stale": snap.get("stale", True), "open": _market_open(),
            "spot_ohlc": {"t": ot, "o": oo, "h": oh, "l": ol, "c": oc}}
