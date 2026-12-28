"""Dhan data layer: REST option-chain snapshots + live WebSocket store.

Two interchangeable providers expose the same surface so the engine doesn't care
which is active:
    fetch_expiries() -> list[str]
    fetch_chain(expiry) -> Snapshot          (blocking REST or synthetic)
    start_feed(snapshot)                      (subscribe live; no-op for sim seed)
    live: LiveStore                           (thread-safe latest ticks)

DhanData uses the official dhanhq SDK. SimData fabricates a realistic chain and
random-walks it so the whole stack runs before market open.
"""
from __future__ import annotations

import random
import threading
from collections import deque
import time
from dataclasses import dataclass, field

import numpy as np

from config import Config
from instruments import SEG_BSE_FNO, SEG_FNO, SEG_IDX, Underlying

# option_chain is capped at 1 req / 3s PER TOKEN (global, not per-underlying). With
# multiple engines (NIFTY + SENSEX) sharing one token, pace EVERY chain call through
# one module-level lock so they can't collide and rate-limit each other (the empty
# "missing 'oc'" failure). Shared across all DhanData instances.
_CHAIN_LOCK = threading.Lock()
_CHAIN_INTERVAL = 3.5      # min seconds between any two option_chain calls. Dhan's limit is
                          # 1/3s; 3.5 leaves ~0.5s margin for clock drift + network jitter.
_CHAIN_LAST = [0.0]        # next reserved call slot (monotonic seconds; mutable holder)
from metrics import black_scholes as bs
from metrics.order_flow import _cont_ofi
from util import time_to_expiry_years


@dataclass
class Snapshot:
    """Per-expiry static data + REST greeks, aligned by strike index."""
    underlying: str
    expiry: str
    spot: float
    strikes: np.ndarray
    ce_sid: np.ndarray
    pe_sid: np.ndarray
    ce_iv: np.ndarray
    pe_iv: np.ndarray
    ce_gamma: np.ndarray
    pe_gamma: np.ndarray
    ce_delta: np.ndarray
    pe_delta: np.ndarray
    ce_oi: np.ndarray
    pe_oi: np.ndarray
    ce_prev_oi: np.ndarray
    pe_prev_oi: np.ndarray
    ce_last: np.ndarray
    pe_last: np.ndarray
    ce_prev_close: np.ndarray
    pe_prev_close: np.ndarray
    ts: float = field(default_factory=time.time)


class LiveStore:
    """Thread-safe latest tick per security_id, plus the underlying spot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[int, dict] = {}
        self._spot_sid: int | None = None
        self._spot: float | None = None
        # Spot LTP at FEED rate (every packet), independent of the engine's
        # compute cadence (UPDATE_INTERVAL_SECONDS, 20s in prod). The metrics
        # keep sampling at 20s; this series exists so the spot chart can draw
        # candles with a real intra-bar high/low. ~1 tick/3s over a session is
        # ~7.5k points; 40k is a generous cap that also covers faster feeds.
        self._spot_ticks: deque[tuple[float, float]] = deque(maxlen=40000)
        # Multiplier on each Cont-OFI increment. 1.0 for Dhan (the reference feed).
        # A feed that samples the book more coarsely (Kite full mode ~1 snapshot/s)
        # sees fewer intermediate book changes and so smaller OFI; it sets this to
        # bring its OFI onto Dhan's scale (zerodha_feed.KITE_OFI_SCALE).
        self.ofi_scale: float = 1.0

    def set_spot_sid(self, sid: int) -> None:
        self._spot_sid = sid

    def update(self, sid: int, ltp=None, oi=None, volume=None,
               buy_qty=None, sell_qty=None, atp=None,
               bid_price=None, bid_qty=None, ask_price=None, ask_qty=None) -> None:
        with self._lock:
            rec = self._data.setdefault(sid, {})
            if ltp is not None:
                rec["ltp"] = float(ltp)
            if oi is not None:
                rec["oi"] = float(oi)
            if volume is not None:
                rec["volume"] = float(volume)
            if atp is not None:
                try:
                    rec["atp"] = float(atp)
                except (TypeError, ValueError):
                    pass
            # Static-imbalance inputs (aggregate market-wide pending orders).
            if buy_qty is not None:
                rec["buy_qty"] = float(buy_qty)
            if sell_qty is not None:
                rec["sell_qty"] = float(sell_qty)
            # Per-packet Cont-OFI accumulation. Computing the order-flow imbalance
            # on EVERY depth packet (not by differencing 20s-apart compute-cycle
            # snapshots) is the de-aliasing fix: each cycle's flow becomes the sum
            # of many small true increments instead of one large aliased step.
            # _cont_ofi returns 0.0 unless both prev and cur tops are complete, so
            # LTP-only packets are no-ops. Must run BEFORE the fields are updated
            # (rec still holds the previous top-of-book).
            incr = _cont_ofi(
                {"bid_price": rec.get("bid_price"), "bid_qty": rec.get("bid_qty"),
                 "ask_price": rec.get("ask_price"), "ask_qty": rec.get("ask_qty")},
                {"bid_price": bid_price, "bid_qty": bid_qty,
                 "ask_price": ask_price, "ask_qty": ask_qty})
            if incr:
                rec["cum_ofi"] = rec.get("cum_ofi", 0.0) + incr * self.ofi_scale
            # Top-of-book L1.
            if bid_price is not None:
                rec["bid_price"] = float(bid_price)
            if bid_qty is not None:
                rec["bid_qty"] = float(bid_qty)
            if ask_price is not None:
                rec["ask_price"] = float(ask_price)
            if ask_qty is not None:
                rec["ask_qty"] = float(ask_qty)
            rec["ts"] = time.time()
            if sid == self._spot_sid and ltp is not None:
                self._spot = float(ltp)
                self._spot_ticks.append((rec["ts"], self._spot))

    def get(self, sid: int) -> dict:
        with self._lock:
            return dict(self._data.get(sid, {}))

    def snapshot_all(self) -> dict:
        """One shallow copy of the whole live map under a SINGLE lock. A compute cycle needs
        many sids (the chain overlay + the order-flow window); calling get() per sid took the
        lock ~540x/cycle and contended the ingest thread on every packet. Callers index this
        dict (`snap.get(sid, {})`) instead. Only sids that have ticked are present."""
        with self._lock:
            return {sid: dict(rec) for sid, rec in self._data.items()}

    @property
    def spot(self) -> float | None:
        with self._lock:
            return self._spot

    def spot_ticks(self) -> tuple[list[float], list[float]]:
        """Spot LTP at feed rate as (timestamps, values) -- for candle OHLC."""
        with self._lock:
            if not self._spot_ticks:
                return [], []
            ts, vs = zip(*self._spot_ticks)
            return list(ts), list(vs)

    def reset_spot_ticks(self) -> None:
        with self._lock:
            self._spot_ticks.clear()


# ----------------------------- helpers -------------------------------------


def _dig_for_key(obj, key):
    """Find the first nested value for `key` in a dict tree (SDK wraps responses)."""
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            found = _dig_for_key(v, key)
            if found is not None:
                return found
    return None


def parse_option_chain(raw: dict, underlying: str, expiry: str) -> Snapshot:
    oc = _dig_for_key(raw, "oc")
    if oc is None:
        raise ValueError(f"option chain response missing 'oc': {str(raw)[:300]}")
    spot = _dig_for_key(raw, "last_price") or 0.0

    rows = []
    for strike_str, sides in oc.items():
        try:
            strike = float(strike_str)
        except ValueError:
            continue
        ce = sides.get("ce", {}) or {}
        pe = sides.get("pe", {}) or {}
        rows.append((strike, ce, pe))
    rows.sort(key=lambda r: r[0])

    def g(side, *path, default=0.0):
        cur = side
        for p in path:
            cur = cur.get(p, {}) if isinstance(cur, dict) else {}
        return float(cur) if isinstance(cur, (int, float)) else default

    strikes = np.array([r[0] for r in rows], dtype=float)
    fields = {name: [] for name in (
        "ce_sid", "pe_sid", "ce_iv", "pe_iv", "ce_gamma", "pe_gamma",
        "ce_delta", "pe_delta", "ce_oi", "pe_oi", "ce_prev_oi", "pe_prev_oi",
        "ce_last", "pe_last", "ce_prev_close", "pe_prev_close")}

    for _, ce, pe in rows:
        fields["ce_sid"].append(int(ce.get("security_id", 0) or 0))
        fields["pe_sid"].append(int(pe.get("security_id", 0) or 0))
        # Dhan reports IV in percent points; convert to decimal for Black-Scholes.
        fields["ce_iv"].append(g(ce, "implied_volatility") / 100.0)
        fields["pe_iv"].append(g(pe, "implied_volatility") / 100.0)
        fields["ce_gamma"].append(g(ce, "greeks", "gamma"))
        fields["pe_gamma"].append(g(pe, "greeks", "gamma"))
        fields["ce_delta"].append(g(ce, "greeks", "delta"))
        fields["pe_delta"].append(g(pe, "greeks", "delta"))
        fields["ce_oi"].append(g(ce, "oi"))
        fields["pe_oi"].append(g(pe, "oi"))
        fields["ce_prev_oi"].append(g(ce, "previous_oi"))
        fields["pe_prev_oi"].append(g(pe, "previous_oi"))
        fields["ce_last"].append(g(ce, "last_price"))
        fields["pe_last"].append(g(pe, "last_price"))
        fields["ce_prev_close"].append(g(ce, "previous_close_price"))
        fields["pe_prev_close"].append(g(pe, "previous_close_price"))

    arr = {k: np.array(v, dtype=float) for k, v in fields.items()}
    return Snapshot(underlying=underlying, expiry=expiry, spot=float(spot),
                    strikes=strikes, **arr)


# ----------------------------- live providers ------------------------------


class DhanData:
    def __init__(self, cfg: Config, under: Underlying):
        self.cfg = cfg
        self.under = under
        self.live = LiveStore()
        self.live.set_spot_sid(under.security_id)
        self._feed_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._feed_stop: threading.Event | None = None  # per-subscription stop
        self._feed = None  # active MarketFeed handle (for forced disconnect)
        # option_chain pacing is GLOBAL (module-level _CHAIN_LOCK/_CHAIN_LAST) so the
        # 1-req/3s limit holds across every engine sharing this token (see fetch_chain).

        from dhanhq import DhanContext, dhanhq  # lazy import
        self._ctx = DhanContext(cfg.client_id, cfg.access_token)
        self._rest = dhanhq(self._ctx)
        # Defense-in-depth: cap the SDK's REST timeout (default 60s) so a degraded
        # Dhan endpoint can't block a compute/refresh cycle for a full minute. (Note
        # expiry_list uses a path that ignores this -- the engine bounds that call
        # separately -- but option_chain and the rest honor it.)
        try:
            self._rest.dhan_http.timeout = 15
        except Exception:
            pass

    def fetch_expiries(self) -> list[str]:
        resp = self._rest.expiry_list(
            under_security_id=self.under.security_id,
            under_exchange_segment=self.under.segment,
        )
        data = _dig_for_key(resp, "data")
        if isinstance(data, dict):
            data = _dig_for_key(data, "data") or list(data.values())
        return list(data) if data else []

    def fetch_chain(self, expiry: str) -> Snapshot:
        # Pace option_chain GLOBALLY (Dhan caps it at 1 req / 3s per token, shared across
        # every engine on this token). Reserve the next slot under the lock -- a fast,
        # non-blocking critical section -- then sleep + issue the REST call OUTSIDE the
        # lock, so a slow/hung call on one engine can't freeze the other's refresh.
        # Monotonic clock (immune to wall-clock adjustments) + a little jitter to avoid
        # lockstep with Dhan's rate window. Retry once on a parse failure (a throttled
        # empty body), which reserves a fresh paced slot.
        for attempt in range(2):
            with _CHAIN_LOCK:
                now = time.monotonic()
                slot = max(now, _CHAIN_LAST[0] + _CHAIN_INTERVAL + random.uniform(0, 0.25))
                _CHAIN_LAST[0] = slot
            wait = slot - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            resp = self._rest.option_chain(
                under_security_id=self.under.security_id,
                under_exchange_segment=self.under.segment,
                expiry=expiry,
            )
            try:
                return parse_option_chain(resp, self.under.name, expiry)
            except ValueError:
                if attempt == 0:
                    continue  # likely a throttled/empty body; loop reserves the next slot
                raise

    def start_feed(self, snapshot: Snapshot) -> None:
        # Subscribe only to strikes around ATM (keeps us well within feed limits and
        # focuses on the liquid band). Far strikes still update via the 5s REST pull.
        w = max(self.cfg.strike_window, 1)
        i = int(np.argmin(np.abs(snapshot.strikes - snapshot.spot)))
        lo, hi = max(0, i - w), min(len(snapshot.strikes), i + w + 1)
        # Index spot must be subscribed as Ticker (indices have no OI/depth, so the
        # Full packet is never streamed for them). Options use Full (LTP + OI).
        sids = [(self.under.segment, str(self.under.security_id), "ticker")]
        # Front-month future as Quote -> LTP + volume + ATP, for VWAP/CVD. Segment is
        # per-index (NIFTY -> NSE_FNO; SENSEX -> BSE_FNO) since the future is exchange-specific.
        if self.under.future_security_id:
            sids.append((self.under.fut_segment, str(self.under.future_security_id), "quote"))
        for arr in (snapshot.ce_sid[lo:hi], snapshot.pe_sid[lo:hi]):
            for s in arr.tolist():
                if s:
                    sids.append((self.under.opt_segment, str(int(s)), "full"))
        stop = threading.Event()
        self._feed_stop = stop
        self._feed_thread = threading.Thread(
            target=self._run_feed, args=(sids, stop), daemon=True)
        self._feed_thread.start()

    def stop_feed(self) -> None:
        """Stop the current subscription without killing the provider (session close)."""
        if self._feed_stop is not None:
            self._feed_stop.set()
        try:
            if self._feed is not None:
                # close_connection() is the SYNC wrapper that actually shuts the
                # websocket; disconnect() is a bare coroutine that, called without
                # await, silently no-ops and leaks the Dhan feed slot (which is
                # what made every restart's handshake time out until Dhan expired
                # the stale session).
                self._feed.close_connection()
        except Exception:
            pass
        self._feed = None
        # Wait for the old feed thread to actually exit before any resubscribe, so
        # a restart never runs two live connections at once (which would itself
        # count against Dhan's per-client feed limit). The reconnect loop polls
        # the stop flag every 0.5s, so this returns quickly.
        if self._feed_thread is not None and self._feed_thread.is_alive():
            self._feed_thread.join(timeout=5)

    def restart_feed(self, snapshot: Snapshot) -> None:
        """Tear down the current subscription and resubscribe (e.g. expiry switch)."""
        self.stop_feed()
        self.start_feed(snapshot)

    def _run_feed(self, sids: list[tuple[str, str, str]], stop: threading.Event) -> None:
        from dhanhq import DhanContext, MarketFeed
        # Feed segment codes differ from the REST segment strings: IDX (index spot)
        # and NSE_FNO (options).
        seg_const = {SEG_IDX: MarketFeed.IDX, SEG_FNO: MarketFeed.NSE_FNO,
                     SEG_BSE_FNO: MarketFeed.BSE_FNO}
        pkt_const = {"ticker": MarketFeed.Ticker, "full": MarketFeed.Full,
                     "quote": MarketFeed.Quote}
        instruments = [(seg_const.get(seg, seg), sid, pkt_const[pt])
                       for seg, sid, pt in sids]
        ctx = DhanContext(self.cfg.client_id, self.cfg.access_token)
        backoff = 2.0
        while not self._stop.is_set() and not stop.is_set():
            feed = None
            try:
                feed = MarketFeed(ctx, instruments, version="v2")
                # Register the handle BEFORE run_forever so stop_feed() can tear
                # down an in-flight connection -- run_forever may block or raise
                # during the WS handshake, before we'd otherwise record it.
                self._feed = feed
                feed.run_forever()
                backoff = 2.0  # connected cleanly -> reset backoff
                while not self._stop.is_set() and not stop.is_set():
                    pkt = feed.get_data()
                    if pkt:
                        self._ingest(pkt)
            except Exception as e:  # reconnect on any feed error
                # Always close the failed handle. Leaking half-open sockets on
                # every retry is what trips Dhan's per-client feed connection
                # limit -- once tripped, every new handshake times out and we get
                # locked out (frozen spot) until Dhan expires the stale sessions.
                try:
                    if feed is not None:
                        feed.close_connection()  # sync wrapper; disconnect() is a
                        # coroutine and would never actually close the socket.
                except Exception:
                    pass
                if stop.is_set() or self._stop.is_set():
                    return
                print(f"[feed] error: {e}; reconnecting in {backoff:.0f}s")
                # Exponential backoff (cap 60s): never hammer Dhan hundreds of
                # times a minute. Check the stop flags every 0.5s so teardown is
                # still responsive while we wait.
                slept = 0.0
                while slept < backoff and not self._stop.is_set() and not stop.is_set():
                    time.sleep(0.5)
                    slept += 0.5
                backoff = min(backoff * 2, 60.0)

    @staticmethod
    def _pick(pkt: dict, *keys):
        for k in keys:
            if k in pkt and pkt[k] is not None:
                return pkt[k]
        return None

    def _ingest(self, pkt: dict) -> None:
        sid = self._pick(pkt, "security_id", "SecurityId", "securityId")
        if sid is None:
            return
        ltp = self._pick(pkt, "LTP", "ltp", "last_price")
        oi = self._pick(pkt, "OI", "oi", "open_interest")
        vol = self._pick(pkt, "volume", "Volume", "vol")
        # Static-imbalance inputs -- aggregate pending buys/sells. Present only
        # in Full packets (Ticker/Quote/OI packets won't have these).
        buy_qty = self._pick(pkt, "total_buy_quantity", "buy_quantity", "buyQuantity")
        sell_qty = self._pick(pkt, "total_sell_quantity", "sell_quantity", "sellQuantity")
        # Average traded price (= day VWAP) if the feed provides it (Quote/Full
        # packets for the future). Saves us computing VWAP when it's handed over.
        atp = self._pick(pkt, "average_price", "ATP", "atp", "avg_price", "average_trade_price")
        # Top-of-book L1 from depth[0] for future OFI.
        bid_price = bid_qty = ask_price = ask_qty = None
        depth = pkt.get("depth") if isinstance(pkt, dict) else None
        if isinstance(depth, list) and depth:
            top = depth[0] if isinstance(depth[0], dict) else None
            if top:
                # depth prices come as strings from the SDK; cast through float.
                bp = top.get("bid_price"); ap = top.get("ask_price")
                if bp is not None: bid_price = float(bp)
                if ap is not None: ask_price = float(ap)
                bid_qty = top.get("bid_quantity")
                ask_qty = top.get("ask_quantity")
        self.live.update(int(sid), ltp=ltp, oi=oi, volume=vol,
                         buy_qty=buy_qty, sell_qty=sell_qty, atp=atp,
                         bid_price=bid_price, bid_qty=bid_qty,
                         ask_price=ask_price, ask_qty=ask_qty)

    def stop(self) -> None:
        self._stop.set()


class SimData:
    """Offline simulator: synthetic chain + random-walk for pre-market testing."""

    BASE = {"NIFTY": 24850.0, "BANKNIFTY": 55000.0, "SENSEX": 81500.0}   # keep in step with index_candles + market demo bases
    STEP = {"NIFTY": 50.0, "BANKNIFTY": 100.0, "SENSEX": 100.0}

    def __init__(self, cfg: Config, under: Underlying):
        self.cfg = cfg
        self.under = under
        self.live = LiveStore()
        self.live.set_spot_sid(under.security_id)
        self._stop = threading.Event()
        self._rng = np.random.default_rng(7)
        self._spot0 = self.BASE.get(under.name, 20000.0)
        self._step = self.STEP.get(under.name, 50.0)
        self._snap: Snapshot | None = None
        self._walk_stop: threading.Event | None = None

    def fetch_expiries(self) -> list[str]:
        from datetime import date, timedelta
        today = date.today()
        # Fabricate the next few weekly (Thursday) expiries.
        days_to_thu = (3 - today.weekday()) % 7 or 7
        first = today + timedelta(days=days_to_thu)
        return [(first + timedelta(weeks=w)).isoformat() for w in range(4)]

    def fetch_chain(self, expiry: str) -> Snapshot:
        spot = self.live.spot or self._spot0
        n = 21
        atm = round(spot / self._step) * self._step
        strikes = atm + self._step * np.arange(-(n // 2), n // 2 + 1)
        T = time_to_expiry_years(expiry)
        # Put skew: vol rises for lower strikes.
        moneyness = np.log(strikes / spot)
        base_iv = 0.13 + 0.05 * np.maximum(-moneyness, 0) + 0.02 * np.abs(moneyness)
        ce_iv = base_iv.copy()
        pe_iv = base_iv + 0.01
        ce_gamma = bs.gamma(spot, strikes, T, ce_iv, self.cfg.risk_free_rate)
        pe_gamma = bs.gamma(spot, strikes, T, pe_iv, self.cfg.risk_free_rate)
        ce_delta = np.clip(0.5 - moneyness * 4, 0.01, 0.99)
        pe_delta = -np.clip(0.5 + moneyness * 4, 0.01, 0.99)
        # OI humps: calls pile above spot, puts below.
        ce_oi = 5e5 * np.exp(-0.5 * ((strikes - (spot + 3 * self._step)) / (5 * self._step)) ** 2)
        pe_oi = 5e5 * np.exp(-0.5 * ((strikes - (spot - 3 * self._step)) / (5 * self._step)) ** 2)
        ce_sid = (900000 + np.arange(n)).astype(float)
        pe_sid = (950000 + np.arange(n)).astype(float)

        snap = Snapshot(
            underlying=self.under.name, expiry=expiry, spot=float(spot),
            strikes=strikes, ce_sid=ce_sid, pe_sid=pe_sid,
            ce_iv=ce_iv, pe_iv=pe_iv, ce_gamma=ce_gamma, pe_gamma=pe_gamma,
            ce_delta=ce_delta, pe_delta=pe_delta,
            ce_oi=ce_oi, pe_oi=pe_oi,
            ce_prev_oi=ce_oi * 0.9, pe_prev_oi=pe_oi * 0.9,
            ce_last=bs.bs_price(spot, strikes, T, ce_iv, self.cfg.risk_free_rate, is_call=True),
            pe_last=bs.bs_price(spot, strikes, T, pe_iv, self.cfg.risk_free_rate, is_call=False),
            ce_prev_close=bs.bs_price(spot, strikes, T, ce_iv, self.cfg.risk_free_rate, is_call=True) * 0.98,
            pe_prev_close=bs.bs_price(spot, strikes, T, pe_iv, self.cfg.risk_free_rate, is_call=False) * 0.98,
        )
        self._snap = snap
        return snap

    def start_feed(self, snapshot: Snapshot) -> None:
        if self.live.spot is None:
            self.live.update(self.under.security_id, ltp=self._spot0)
        stop = threading.Event()
        self._walk_stop = stop
        threading.Thread(target=self._walk, args=(snapshot, stop), daemon=True).start()

    def stop_feed(self) -> None:
        if self._walk_stop is not None:
            self._walk_stop.set()

    def restart_feed(self, snapshot: Snapshot) -> None:
        self.stop_feed()
        self.start_feed(snapshot)

    def _walk(self, snap: Snapshot, stop: threading.Event) -> None:
        spot = self.live.spot or self._spot0
        ce_oi = snap.ce_oi.copy()
        pe_oi = snap.pe_oi.copy()
        while not self._stop.is_set() and not stop.is_set():
            spot *= float(np.exp(self._rng.normal(0, 0.0006)))
            self.live.update(self.under.security_id, ltp=spot)
            # drift OI and push per-strike ticks
            ce_oi *= (1 + self._rng.normal(0, 0.002, ce_oi.shape))
            pe_oi *= (1 + self._rng.normal(0, 0.002, pe_oi.shape))
            for i in range(len(snap.strikes)):
                self.live.update(int(snap.ce_sid[i]), oi=ce_oi[i])
                self.live.update(int(snap.pe_sid[i]), oi=pe_oi[i])
            time.sleep(0.2)

    def stop(self) -> None:
        self._stop.set()


def make_provider(cfg: Config, under: Underlying):
    return SimData(cfg, under) if cfg.simulate else DhanData(cfg, under)
