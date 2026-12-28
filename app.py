"""FastAPI app: serves the dashboard and pushes metrics over a WebSocket.

Runs one Engine per index (NIFTY + SENSEX) in a SINGLE process and routes every
endpoint + the WS by ?underlying=. One process (not two) so the per-token
option_chain rate limit is shared via the module-level pacer in dhan_feed.
"""
from __future__ import annotations

import asyncio
import gzip
import contextlib
import threading
import json
import time
from collections import OrderedDict
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from util import IST

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

import recorder
import instruments
import index_candles
import market
import canvas_layouts
import paper
from config import CONFIG
from engine import Engine, _drop_partial_chain_frames

STATIC = Path(__file__).parent / "static"

# Resolve the front-month index futures from Dhan's scrip master BEFORE building the
# engines (each Engine captures its Underlying at construction), so the monthly future
# roll is automatic. Skipped in SIMULATE (no real future feed; stays offline-capable).
if not CONFIG.simulate:
    try:
        instruments.refresh_front_futures()
    except Exception as ex:
        print(f"[startup] front-future resolve skipped: {ex}")

# One engine per index, all sharing the module-level option_chain pacer in dhan_feed
# (Dhan's 1-req/3s limit is per token). Telegram alerts are muted for all engines.
UNDERLYINGS = ["NIFTY", "SENSEX", "BANKNIFTY"]
ENGINES: dict[str, Engine] = {
    u: Engine(CONFIG if u == CONFIG.default_underlying else replace(CONFIG, default_underlying=u))
    for u in UNDERLYINGS
}


def eng(underlying: str | None) -> Engine:
    return ENGINES.get((underlying or "NIFTY").strip().upper(), ENGINES["NIFTY"])


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    # The default pool is cpu+4 = 6 threads on this box, shared by every to_thread call: a few
    # slow calls could queue up everyone else's page load behind them.
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=24, thread_name_prefix="qf-io"))
    # NIFTY is first (insertion order) so it starts before SENSEX. Each start is
    # isolated: one index failing to come up must never take down the others.
    for u, e in ENGINES.items():
        # Telegram alerts are muted for now and hidden from the UI -- the methodology stays
        # intact (alerts.py / telegram_alert.py / engine wiring / /api/alerts) for future use.
        # Re-enable later by restoring the dashboard bell toggle and dropping this line.
        e.alerts.runtime_on = False
        try:
            e.start()
        except Exception as ex:
            print(f"[startup] engine {u} failed to start: {ex}")
    try:
        market.start()          # broad-market constituent poller (Index Overview tab)
    except Exception as ex:
        print(f"[startup] market poller failed to start: {ex}")
    try:
        index_candles.prewarm()  # warm the spot-candle cache so the first load isn't a cold Dhan call
    except Exception as ex:
        print(f"[startup] index_candles prewarm failed: {ex}")
    try:
        prewarm_today_history()  # parse today's recordings once so the first refresh is instant too
    except Exception as ex:
        print(f"[startup] history prewarm failed: {ex}")
    yield
    try:
        market.stop()
    except Exception:
        pass
    for u, e in ENGINES.items():
        try:
            e.stop()
        except Exception as ex:
            print(f"[shutdown] engine {u} stop failed: {ex}")


app = FastAPI(title="QuantFlux", lifespan=lifespan)
# HTTP compression is left to a reverse proxy if you put one in front (the live WebSocket
# frames are gzipped here once and shared by every viewer). Compressing again here just burned CPU
# buffering + gzipping every body a second time on the event loop, so it's dropped.
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
async def root():
    return RedirectResponse("/app", status_code=302)


@app.get("/app")
async def dashboard(request: Request):
    # The live dashboard. no-store so a refresh always pulls the latest UI.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})


@app.get("/guide")
async def guide_page():
    # Beginner-friendly metrics glossary.
    return FileResponse(STATIC / "guide.html", headers={"Cache-Control": "no-store"})


@app.get("/sw.js")
async def service_worker():
    # PWA service worker. Served from root so its scope is the whole origin ("/") -- a SW under
    # /static/ could only control /static/. no-cache so a new SW is picked up on the next visit.
    return FileResponse(STATIC / "sw.js", media_type="application/javascript",
                        headers={"Cache-Control": "no-cache", "Service-Worker-Allowed": "/"})


@app.get("/manifest.webmanifest")
async def web_manifest():
    # Root alias for the PWA manifest (some installers prefer a top-level path).
    return FileResponse(STATIC / "manifest.webmanifest", media_type="application/manifest+json",
                        headers={"Cache-Control": "no-cache"})


HEALTH_STALE_SECS = 180.0    # in-hours: a fresh frame must be newer than this

@app.get("/healthz")
async def healthz():
    # Public liveness + FEED-freshness probe (no auth). Process-up alone is not "healthy":
    # during market hours a live build must have a recent frame, else the deploy gate would
    # green-light a build whose feed is dead and an external monitor couldn't tell. Outside
    # market hours (and in SIMULATE) a quiet feed is expected, so process-up is enough --
    # this keeps the weekend keepalive and post-close deploys passing. Never raises: a probe
    # bug must not fail an otherwise-fine deploy, so any error reports ok.
    try:
        if CONFIG.simulate or not market._market_open():
            return JSONResponse({"status": "ok", "market": "closed_or_sim"})
        e = ENGINES.get(CONFIG.default_underlying) or next(iter(ENGINES.values()), None)
        latest = e.latest if (e and isinstance(getattr(e, "latest", None), dict)) else {}
        ts = latest.get("ts")
        age = (time.time() - ts) if ts else None
        if age is not None and age < HEALTH_STALE_SECS:
            return JSONResponse({"status": "ok", "feed_age_s": round(age, 1)})
        return JSONResponse({"status": "stale", "detail": "feed frame is stale",
                             "feed_age_s": (round(age, 1) if age is not None else None)},
                            status_code=503)
    except Exception as ex:
        return JSONResponse({"status": "ok", "note": f"probe error: {str(ex)[:80]}"})


@app.get("/favicon.ico")
async def favicon():
    # Browsers probe /favicon.ico by default. Serve the SVG mark (modern browsers
    # accept it) so the bare request resolves instead of 404-ing; the pages also
    # declare <link rel="icon"> pointing at the same asset.
    return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml",
                        headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/market")
async def api_market(underlying: str = "NIFTY", date: str = ""):
    """Broad-market constituent snapshot (heatmap / breadth / contribution) for the
    Index Overview tab. Cached server-side by the market poller; empty until the first
    poll lands. With ?date=YYYY-MM-DD (a past session) it serves that day's recorded
    snapshot, or {no_data:true} if none was captured. Public dashboard data, no auth."""
    return market.snapshot(underlying, date or None)


_SPOT_CACHE: dict[str, tuple] = {}   # underlying -> (built_at, payload)
_SPOT_BUILDS: dict = {}
_SPOT_TTL = 1.0                      # the tape only advances ~1.2s; serve a shared snapshot

@app.get("/api/spot")
async def api_spot(underlying: str = "NIFTY", tail: int = 0):
    """Near-live index spot + 1-min candles for the hero chart, off the market poller's
    ~1.2s feed (not the 20s option frame). The client polls this fast so the price and
    candles tick live. Public dashboard data, no auth.

    spot_feed rebuilds the 1-min OHLC from the whole tick buffer (~30k pts) -- O(n) work that
    used to run PER poll on the event loop, so every extra viewer's 1.5s poll stalled the one
    loop. Run it in a worker thread and cache for ~1s so concurrent viewers share one build."""
    u = (underlying or "NIFTY").strip().upper()
    key = (u, bool(tail))                 # tail=1: the poll's tiny form (price + forming candle only)
    now = time.time()
    hit = _SPOT_CACHE.get(key)
    if hit is not None and (now - hit[0]) < _SPOT_TTL:
        return hit[1]
    task = _SPOT_BUILDS.get(key)          # viewers arriving mid-build share it instead of starting more
    if task is None:
        task = asyncio.create_task(asyncio.to_thread(market.spot_tail if tail else market.spot_feed, u))
        _SPOT_BUILDS[key] = task
    try:
        payload = await asyncio.shield(task)
    finally:
        if _SPOT_BUILDS.get(key) is task and task.done():
            del _SPOT_BUILDS[key]
    _SPOT_CACHE[key] = (time.time(), payload)
    return payload


@app.get("/api/index_ohlc")
async def api_index_ohlc(underlying: str = "NIFTY", date: str = ""):
    """REAL 1-min index OHLC candles (Dhan intraday) for the spot chart -- true bars with
    wicks, not candles synthesised from spot snapshots. ?date= a past session; default
    today (walking back to the last real session on weekends/holidays). {no_data:true}
    when unavailable -> client falls back to a line. Public dashboard data, no auth."""
    body = index_candles.cached_body(underlying, date or None)   # finished bytes, no thread, no Dhan wait
    if body is None:
        body = await asyncio.to_thread(index_candles.get_body, underlying, date or None)
    return Response(content=body, media_type="application/json")


@app.get("/api/underlyings")
async def underlyings():
    return {"underlyings": UNDERLYINGS, "default": "NIFTY"}


@app.get("/api/expiries")
async def expiries(underlying: str = "NIFTY"):
    return eng(underlying).expiry_options()


# Per-underlying cooldown: set_expiry restarts the Dhan feed, and the expiry selector is
# public (any viewer). Without this, an anonymous client can loop /api/expiry to thrash
# restart_feed into Dhan's per-client connection limit and lock the real feed out. A short
# floor caps restarts to ~1 per window while leaving legitimate (infrequent) switches free.
_LAST_EXPIRY_SET: dict[str, float] = {}
EXPIRY_COOLDOWN = 8.0

@app.post("/api/expiry")
async def set_expiry(body: dict):
    expiry = (body or {}).get("expiry")
    if not expiry:
        return {"status": "error", "detail": "missing 'expiry'"}
    u = ((body or {}).get("underlying") or CONFIG.default_underlying or "NIFTY").upper()
    now = time.time()
    if now - _LAST_EXPIRY_SET.get(u, 0.0) < EXPIRY_COOLDOWN:
        return JSONResponse({"status": "throttled", "detail": "expiry change rate-limited"},
                            status_code=429)
    _LAST_EXPIRY_SET[u] = now
    e = eng((body or {}).get("underlying"))
    try:
        return {"status": "ok", **await asyncio.to_thread(e.set_expiry, expiry)}
    except Exception as ex:
        return {"status": "error", "detail": str(ex)}


@app.get("/api/dates")
async def dates(underlying: str = "NIFTY"):
    e = eng(underlying)
    return {"underlying": e.under.name, "dates": recorder.available_dates(e.under.name)}


@app.post("/api/reseed")
async def reseed(request: Request, underlying: str = "NIFTY"):
    """Refresh the frozen closed-session frame from disk (call after a backfill).
    it mutates shared engine state and is an ops action, not a viewer feature."""
    _history_cache_clear()      # a backfill may have changed a past day's frames -> drop stale cache
    return await asyncio.to_thread(eng(underlying).reseed)


@app.get("/api/alerts")
async def alerts_status():
    return ENGINES["NIFTY"].alerts_status()        # v1: alerts are NIFTY-only


@app.post("/api/alerts")
async def alerts_set(request: Request, body: dict):
    # Toggles the optional Telegram alerts (there is no UI control for it).
    return ENGINES["NIFTY"].set_alerts(bool((body or {}).get("on")))


# ---- Paper trading (per-user manual paper broker; foundation for real execution) ----
# Hard-isolated: this path NEVER places a real order. paper.py holds the book; the engine
# supplies the server-authoritative quote so fills + mark-to-market can't be spoofed by a
# client. Gated by the same auth as the rest of /api; sim traffic keys to one local book.
def _paper_user(request: Request) -> str:
    return "local"          # single-user local app: one paper book + one saved layout


def _paper_quote(underlying: str, strike, right: str):
    q = eng(underlying).option_quote(strike, right)
    return q["ltp"] if q else None


_LOTS = {u: ENGINES[u].under.lot_size for u in UNDERLYINGS}


@app.get("/api/paper/state")
async def paper_state(request: Request):
    st = await asyncio.to_thread(paper.BOOK.state, _paper_user(request), _paper_quote)
    return {**st, "lots": _LOTS}


@app.post("/api/paper/order")
async def paper_order(body: dict, request: Request):
    b = body or {}
    strike = b.get("strike")
    if strike in (None, ""):
        return {"status": "error", "detail": "missing strike"}
    u = (b.get("underlying") or "NIFTY").strip().upper()
    q = eng(u).option_quote(strike, b.get("right"))       # server-authoritative price + lot
    if not q:
        return {"status": "error", "detail": "no live price for that strike yet"}
    return await asyncio.to_thread(
        paper.BOOK.order, _paper_user(request),
        underlying=u, strike=q["strike"], right=q["right"], side=b.get("side"),
        qty_lots=b.get("qty"), ltp=q["ltp"], lot=q["lot"],
        quote_fn=_paper_quote, client_id=b.get("client_id"),
        sl=b.get("sl"), tp=b.get("tp"))


@app.post("/api/paper/close")
async def paper_close(body: dict, request: Request):
    pos_id = (body or {}).get("id")
    if not pos_id:
        return {"status": "error", "detail": "missing 'id'"}
    return await asyncio.to_thread(
        paper.BOOK.close, _paper_user(request), pos_id=pos_id, quote_fn=_paper_quote)


@app.post("/api/paper/wallet")
async def paper_wallet(body: dict, request: Request):
    b = body or {}
    return await asyncio.to_thread(
        paper.BOOK.set_wallet, _paper_user(request), b.get("amount"), bool(b.get("reset")))


# ---- Canvas: each user's saved layout of pinned charts ------------------------------
@app.get("/api/canvas")
async def canvas_get(request: Request):
    return {"layout": await asyncio.to_thread(canvas_layouts.get, _paper_user(request))}


@app.put("/api/canvas")
async def canvas_put(body: dict, request: Request):
    try:
        layout = await asyncio.to_thread(canvas_layouts.put, _paper_user(request), body)
    except ValueError as e:
        return JSONResponse({"status": "error", "detail": str(e)}, status_code=400)
    return {"status": "ok", "layout": layout}


def _slim_frame(f: dict) -> dict:
    """One NON-closing history frame, reduced to what the replay + table views read: SCALARS
    (gex.total_gex, dex.total_dex, iv_skew.atm_iv, ...). The per-strike arrays inside
    gex/dex/iv_skew, the OI profile, whole-day spot candles, parity's trajectory and the
    cumulative structural-events list are only ever read from the LAST frame."""
    f = dict(f)
    g, d, sk = f.get("gex"), f.get("dex"), f.get("iv_skew")
    if isinstance(g, dict):  f["gex"] = {"total_gex": g.get("total_gex")}
    if isinstance(d, dict):  f["dex"] = {"total_dex": d.get("total_dex")}
    if isinstance(sk, dict): f["iv_skew"] = {"atm_iv": sk.get("atm_iv")}
    f.pop("oi_profile", None)     # per-strike OI overlay reads only the closing frame
    # spot_ohlc (whole-day candles) + parity's dev trajectory are whole-day arrays that
    # only the closing/reconstructed frame needs; drop them from earlier frames so OLD
    # recordings (written before recorder._slim stripped them) don't bloat the payload.
    f.pop("spot_ohlc", None)
    if isinstance(f.get("parity"), dict):
        f["parity"] = {k: v for k, v in f["parity"].items() if k not in ("history_t", "history_v")}
    # day_direction.thesis_events is the day's WHOLE structural-events list, repeated in every
    # recorded frame (~15KB and growing -> ~75% of the payload, quadratic over the day). The
    # client reads it from the closing frame only; earlier frames keep their scalar fields.
    dd = f.get("day_direction")
    if isinstance(dd, dict) and "thesis_events" in dd:
        f["day_direction"] = {k: v for k, v in dd.items() if k != "thesis_events"}
    return f


def _slim_history_frames(frames: list[dict]) -> list[dict]:
    """Shrink the /api/history payload: every frame but the closing one goes through
    _slim_frame. The full frames are passed to _reconstruct_closed first, so nothing
    downstream loses data."""
    if len(frames) <= 1:
        return frames
    out = [_slim_frame(f) for f in frames[:-1]]
    out.append(frames[-1])          # keep the closing frame full for the per-strike charts + OI profile
    return out


# TODAY's live-bootstrap history (reconstruct=0), kept warm in memory. Every page refresh used to
# re-read + re-parse the whole growing recording (~13 MB by 10:30, 30+ MB by the close: 3-7s) and
# run it through FastAPI's jsonable_encoder (~0.7s). Now each index keeps its already-slimmed
# frames plus a byte offset into the append-only JSONL; a request parses only the lines added
# since the last one, applies the same partial-chain filter as _drop_partial_chain_frames
# (compare to the last KEPT frame), and the serialised response is reused until a new frame lands.
_TODAY_HIST: dict[str, dict] = {}
_TODAY_HIST_LOCK = threading.Lock()


def _total_oi(f: dict) -> float:
    n = f.get("net_oi") or {}
    return (n.get("total_call_oi") or 0.0) + (n.get("total_put_oi") or 0.0)


def _today_history_body(u: str, date: str) -> bytes:
    path = recorder._day_file(u, date)
    with _TODAY_HIST_LOCK:
        st = _TODAY_HIST.get(u)
        size = path.stat().st_size if path.exists() else 0
        if st is None or st["date"] != date or size < st["offset"]:      # new day / file replaced
            st = {"date": date, "offset": 0, "rest": b"", "slim": [], "last": None, "body": None}
            _TODAY_HIST[u] = st
        if size > st["offset"]:
            with path.open("rb") as fh:
                fh.seek(st["offset"])
                chunk = fh.read(size - st["offset"])
            st["offset"] += len(chunk)
            lines = (st["rest"] + chunk).split(b"\n")
            st["rest"] = lines.pop()                 # a half-written last line waits for next time
            added = False
            for ln in lines:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    f = json.loads(ln)
                except ValueError:
                    continue
                last = st["last"]
                if last is not None:
                    prev = _total_oi(last)
                    if prev > 0 and _total_oi(f) < 0.5 * prev:
                        continue                     # partial chain -- same rule as _drop_partial_chain_frames
                    st["slim"].append(_slim_frame(last))
                st["last"] = f
                added = True
            if added:
                st["body"] = None
        if st["body"] is None:
            frames = st["slim"] + ([st["last"]] if st["last"] is not None else [])
            st["body"] = gzip.compress(json.dumps({"date": date, "underlying": u, "frames": frames,
                                                   "reconstructed": None}, separators=(",", ":")).encode(), 6)
        return st["body"]


def prewarm_today_history(unders=("NIFTY", "SENSEX", "BANKNIFTY")) -> None:
    """Parse today's recordings once in the background at boot, so the first refresh after a
    restart is as quick as every later one."""
    def _run():
        today = datetime.now(IST).strftime("%Y-%m-%d")
        for u in unders:
            try:
                _today_history_body(u, today)
                past = [d for d in recorder.available_dates(u) if d < today]
                if past:                             # evenings and weekends every page load asks for this one
                    _closed_history_gz(u, past[-1], False)
            except Exception as ex:
                print(f"[history] prewarm {u}: {ex}")
    threading.Thread(target=_run, name="history-prewarm", daemon=True).start()


# Reconstructed-day cache. A CLOSED past day is immutable, yet its reconstruct
# (IV-anomaly polyfit-per-strike replay + market_state replay) is the heaviest one-shot
# CPU in the app (~6s for a full day) and re-ran on EVERY date-picker load. Cache the whole
# response per (underlying, date) so repeat loads are instant. Bounded LRU (each entry is the
# already-slimmed ~6MB payload). Only past days are cached (today still grows); reseed +
# offline backfills clear it. Access is on the event loop only (never inside a to_thread), so
# no lock is needed.
_HISTORY_CACHE: "OrderedDict[tuple[str, str, bool], bytes]" = OrderedDict()   # gzipped responses
_HISTORY_CACHE_MAX = 16
_HISTORY_CACHE_LOCK = threading.Lock()
_HISTORY_BUILDS: dict[tuple, asyncio.Task] = {}

def _history_cache_clear() -> None:
    _HISTORY_CACHE.clear()

def _closed_history_gz(u: str, date: str, reconstruct: bool, cache: bool = True) -> bytes:
    """Build one finished, gzipped /api/history response for a closed day (runs in a worker)."""
    frames = _drop_partial_chain_frames(recorder.load_day(u, date))
    # The closed-mode reconstructed snapshot (IV-anomaly recovery + per-strike replay backfill) is
    # only needed by the date-picker path; the page-load bootstrap asks for reconstruct=0.
    reconstructed = None
    try:
        if frames and reconstruct:
            reconstructed = Engine._reconstruct_closed(frames)
    except Exception as ex:
        print(f"[history] reconstruct failed: {ex}")
    resp = {"date": date, "underlying": u,
            "frames": _slim_history_frames(frames), "reconstructed": reconstructed}
    body = gzip.compress(json.dumps(resp, separators=(",", ":")).encode(), 6)
    if cache and frames:                                     # only cache a real, non-empty closed day
        key = (u, date, reconstruct)
        with _HISTORY_CACHE_LOCK:
            _HISTORY_CACHE[key] = body
            _HISTORY_CACHE.move_to_end(key)
            while len(_HISTORY_CACHE) > _HISTORY_CACHE_MAX:
                _HISTORY_CACHE.popitem(last=False)           # evict least-recently-used
    return body


async def _gz_json(request: Request, gz: bytes) -> Response:
    """Send already-gzipped JSON as is, so a proxy doesn't re-compress megabytes per viewer."""
    if "gzip" in request.headers.get("accept-encoding", ""):
        return Response(content=gz, media_type="application/json",
                        headers={"Content-Encoding": "gzip", "Vary": "Accept-Encoding"})
    return Response(content=await asyncio.to_thread(gzip.decompress, gz), media_type="application/json")


@app.get("/api/history")
async def history(date: str, request: Request, underlying: str = "NIFTY", reconstruct: int = 1):
    e = eng(underlying)
    u = e.under.name
    today = datetime.now(IST).strftime("%Y-%m-%d")
    if date == "latest":                                     # page load, before the first live frame says which day
        dates = recorder.available_dates(u)
        date = dates[-1] if dates else today
    if date >= today:                                        # today: the recording is still growing
        if not reconstruct:                                  # live-day bootstrap: warm incremental cache
            return await _gz_json(request, await asyncio.to_thread(_today_history_body, u, date))
        return await _gz_json(request, await asyncio.to_thread(_closed_history_gz, u, date, True, False))
    key = (u, date, bool(reconstruct))
    with _HISTORY_CACHE_LOCK:
        hit = _HISTORY_CACHE.get(key)
        if hit is not None:
            _HISTORY_CACHE.move_to_end(key)                  # LRU touch
    if hit is not None:
        return await _gz_json(request, hit)
    task = _HISTORY_BUILDS.get(key)                          # many viewers, one parse of the day's file
    if task is None:
        task = asyncio.create_task(asyncio.to_thread(_closed_history_gz, u, date, bool(reconstruct)))
        _HISTORY_BUILDS[key] = task
    try:
        body = await asyncio.shield(task)
    finally:
        if _HISTORY_BUILDS.get(key) is task and task.done():
            del _HISTORY_BUILDS[key]
    return await _gz_json(request, body)


# WS frame serialization cache. The 20s frame is byte-identical for every viewer of an
# index, but the old loop re-ran json.dumps once PER connected client PER frame -- O(viewers)
# CPU on the single event loop each tick. Serialize once per new ts and hand every socket the
# same string. (send_json == json.dumps + send as text, so send_text of the same payload is
# wire-identical; the engine already sanitises NaN/Inf so json.dumps can't choke.)
_WS_FRAME_TEXT: dict[str, tuple] = {}   # underlying -> (ts, serialized_json_text)

def _ws_frame_text(u: str, payload: dict) -> str:
    ts = payload.get("ts")
    hit = _WS_FRAME_TEXT.get(u)
    if hit is not None and hit[0] == ts:
        return hit[1]
    text = json.dumps(payload, separators=(",", ":"))
    _WS_FRAME_TEXT[u] = (ts, text)
    return text

# The frame is ~450KB. Letting the socket layer compress it costs ~10ms PER VIEWER on the single
# event loop every tick, so compress once per tick off the loop and send every viewer those bytes.
_WS_FRAME_GZ: dict[str, tuple] = {}     # underlying -> (ts, gzipped frame)
_WS_GZ_BUILDS: dict[tuple, asyncio.Task] = {}


async def _ws_frame_gz(u: str, payload: dict) -> bytes:
    ts = payload.get("ts")
    hit = _WS_FRAME_GZ.get(u)
    if hit is not None and hit[0] == ts:
        return hit[1]
    key = (u, ts)
    task = _WS_GZ_BUILDS.get(key)
    if task is None:
        text = _ws_frame_text(u, payload)
        task = asyncio.create_task(asyncio.to_thread(gzip.compress, text.encode(), 6))
        _WS_GZ_BUILDS[key] = task
    blob = await asyncio.shield(task)
    _WS_FRAME_GZ[u] = (ts, blob)
    _WS_GZ_BUILDS.pop(key, None)
    return blob


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    # The index is fixed for the life of this connection; the client reconnects
    # with a new ?underlying= when the user flips the switcher.
    u = (socket.query_params.get("underlying", "NIFTY") or "NIFTY").strip().upper()
    e = eng(u)
    want_gz = socket.query_params.get("gz") == "1"

    # Drain inbound frames concurrently. The client never sends, so this just blocks
    # until the peer goes away -- but that's the point: it lets us notice a dropped
    # connection even during quiet periods when the send loop isn't writing (which is
    # exactly when the old counter leaked and "live" ran away from reality).
    async def _drain():
        try:
            while True:
                msg = await socket.receive()
                if msg.get("type") == "websocket.disconnect":
                    return
        except Exception:
            return
    reader = asyncio.create_task(_drain())

    last_ts = None
    try:
        while not reader.done():
            payload = e.latest
            ts = payload.get("ts")
            if ts != last_ts:
                last_ts = ts
                if want_gz:
                    await socket.send_bytes(await _ws_frame_gz(u, payload))
                else:                               # a tab still running the page from before this change
                    await socket.send_text(_ws_frame_text(u, payload))
            await asyncio.sleep(0.25)           # per viewer, so 20 wake-ups a second each adds up fast
    except (WebSocketDisconnect, asyncio.CancelledError):
        pass
    except Exception as ex:
        with contextlib.suppress(Exception):
            await socket.send_json({"status": "error", "detail": str(ex)})
    finally:
        reader.cancel()
        with contextlib.suppress(Exception):
            await reader

