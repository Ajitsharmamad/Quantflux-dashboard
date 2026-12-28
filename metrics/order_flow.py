"""Order-flow metrics built from Full-packet bid/ask depth + aggregate
buy/sell quantities.

Two complementary scalars per compute tick:

  SOI -- Static Order Imbalance. Pending-book stock. Uses aggregate
         buy_qty / sell_qty (the cumulative day's matched aggressor totals
         per strike, as Dhan reports them) to read "the queue".
         Formula: (buy - sell) / (buy + sell)  in [-1, +1].
         EMA-smoothed at TAU_SOI seconds.

  OFI -- Cont-style Order Flow Imbalance. Top-of-book flow. Uses tick-to-tick
         deltas of best bid / best ask price+size per strike to read active
         aggression. Bid lift / ask lift / size growth all contribute.
         Aggregated as a **5-minute rolling sum** of per-cycle raw OFI --
         this gives a slow, readable line that says "net flow over the last
         5 minutes" rather than the noisy per-tick rate. Spikes (single
         large prints) get diluted by the 5-min window; sustained flow
         accumulates. Units: lots (5-min net), not lots/tick.

We compute both because they answer different questions:

  - SOI says "what's currently waiting in the book?" (stock)
  - OFI says "how is fresh interest arriving right now?" (flow)

When SOI and OFI agree, conviction is high. When they diverge -- e.g. SOI
neutral but OFI strongly positive -- it usually means aggressive prints are
showing up before the resting book has visibly tilted (early signal).

Per-strike OFI is aggregated across near-ATM strikes to call_ofi / put_ofi,
then combined into a bullish-positive net_ofi = call_ofi - put_ofi.
"""
from __future__ import annotations

import math
import time
from collections import deque

# SOI: EMA-smoothed at 30s. SOI is a stock metric (changes slowly via OI
# accumulation) so EMA captures it well.
TAU_SOI = 30.0

# OFI: 5-minute rolling sum. Per-tick top-of-book deltas are inherently
# spike-heavy; a 5-min sum treats them like "total net flow over the window"
# which is both smoother and more interpretable. 300s = 5 min.
OFI_WINDOW_S = 300.0


def _ema_alpha(dt: float, tau: float) -> float:
    if tau <= 0 or dt <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _imbalance(buy: float, sell: float) -> float | None:
    """SOI: (buy - sell) / (buy + sell), normalised to [-1, +1].
    Returns None if total volume is too small to be meaningful."""
    total = buy + sell
    if total < 1.0:
        return None
    return (buy - sell) / total


def _cont_ofi(prev: dict, cur: dict) -> float:
    """Cont (2014) top-of-book Order Flow Imbalance for one instrument tick.

    e_n = delta_bid - delta_ask, where:
      delta_bid:
        bid_price up   -> +bid_qty_t       (new, higher bid level)
        bid_price flat -> +(bid_qty_t - bid_qty_{t-1})  (size change at same level)
        bid_price down -> -bid_qty_{t-1}   (old bid level vacated)
      delta_ask:
        ask_price up   -> -ask_qty_{t-1}   (old ask level vacated -> supply pulled)
        ask_price flat -> +(ask_qty_t - ask_qty_{t-1})  (size change at same level)
        ask_price down -> +ask_qty_t       (new, lower ask level -> fresh supply)

    Positive e_n => demand growing or supply receding => bullish for this option.
    Units are lots/contracts. Returns 0.0 if any side is missing.
    """
    bp_t = cur.get("bid_price"); bq_t = cur.get("bid_qty")
    ap_t = cur.get("ask_price"); aq_t = cur.get("ask_qty")
    bp_p = prev.get("bid_price"); bq_p = prev.get("bid_qty")
    ap_p = prev.get("ask_price"); aq_p = prev.get("ask_qty")
    if None in (bp_t, bq_t, ap_t, aq_t, bp_p, bq_p, ap_p, aq_p):
        return 0.0
    # delta_bid
    if bp_t > bp_p:
        d_bid = float(bq_t)
    elif bp_t == bp_p:
        d_bid = float(bq_t) - float(bq_p)
    else:
        d_bid = -float(bq_p)
    # delta_ask (signed so that supply pull is positive => bullish)
    if ap_t > ap_p:
        d_ask = -float(aq_p)
    elif ap_t == ap_p:
        d_ask = float(aq_t) - float(aq_p)
    else:
        d_ask = float(aq_t)
    return d_bid - d_ask


class OrderFlowScorer:
    """Computes both SOI (stock) and OFI (flow) per compute tick.

    Engine instantiates once per session, calls .update() each compute tick
    with per-strike books and side-aggregated buy/sell totals, calls
    .reset() on session change.
    """

    def __init__(self) -> None:
        # SOI EMA state
        self._call_soi_ema: float | None = None
        self._put_soi_ema:  float | None = None
        self._net_soi_ema:  float | None = None
        # OFI 5-minute rolling window: deque of (ts, call_raw, put_raw, net_raw).
        # Each .update() appends; values older than OFI_WINDOW_S are trimmed.
        # The displayed OFI values are the SUM over what's in the window.
        self._ofi_window: deque[tuple[float, float, float, float]] = deque()
        # OFI cumulative (running sum since session open -- shows directional drift)
        self._cum_call_ofi: float = 0.0
        self._cum_put_ofi:  float = 0.0
        self._cum_net_ofi:  float = 0.0
        # Per-strike top-of-book snapshot for next tick's delta
        self._prev_books: dict[int, dict] = {}
        self._last_ts: float | None = None

    def reset(self) -> None:
        self.__init__()

    def seed(self, frames: list[dict]) -> None:
        """Resume OFI after a restart from recorded frames ({"ts", "order_flow"}).

        Without this, a mid-session restart zeroed the session cumulative (the
        Regime direction line dropped to 0) and emptied the 5-minute window, so
        net_ofi -- the Regime direction lean -- read near-zero for ~5 minutes.
        Cumulatives continue from the last recorded frame; the 5-minute window is
        rebuilt from the cumulative's step between consecutive recorded frames
        (recording cadence granularity, ~30s). Per-strike books are NOT seeded:
        the first live cycle after restart contributes 0, exactly as at open."""
        pts = []
        for f in frames:
            of = f.get("order_flow") or {}
            ts = f.get("ts")
            c = (of.get("cum_call_ofi"), of.get("cum_put_ofi"), of.get("cum_net_ofi"))
            if ts is None or None in c:
                continue
            pts.append((float(ts), *(float(x) for x in c)))
        if not pts:
            return
        pts.sort()
        last_ts, self._cum_call_ofi, self._cum_put_ofi, self._cum_net_ofi = pts[-1]
        self._ofi_window.clear()
        cutoff = last_ts - OFI_WINDOW_S
        for (t0, c0, p0, n0), (t1, c1, p1, n1) in zip(pts, pts[1:]):
            if t1 < cutoff:
                continue
            if n1 == 0.0 and c1 == 0.0 and p1 == 0.0 and (c0 or p0):
                continue        # an older restart's reset-to-zero, not real flow
            self._ofi_window.append((t1, c1 - c0, p1 - p0, n1 - n0))
        self._last_ts = last_ts

    def update(self, *, ts: float | None,
               call_buy: float, call_sell: float,
               put_buy: float, put_sell: float,
               ce_books: list[dict] | None = None,
               pe_books: list[dict] | None = None) -> dict:
        """Compute SOI from current-tick aggregates, OFI from per-strike book deltas.

        ce_books / pe_books: list of {sid, bid_price, bid_qty, ask_price, ask_qty}
        for near-ATM call / put strikes. None or [] skips OFI for that side.
        """
        if ts is None:
            ts = time.time()
        dt = (ts - self._last_ts) if self._last_ts is not None else 1.0
        self._last_ts = ts

        # ---- SOI -------------------------------------------------------
        call_raw = _imbalance(call_buy, call_sell)
        put_raw  = _imbalance(put_buy,  put_sell)
        # Bullish-positive directional aggregate.
        bullish = call_buy + put_sell
        bearish = call_sell + put_buy
        net_raw  = _imbalance(bullish, bearish)

        a_soi = _ema_alpha(dt, TAU_SOI)
        def step(prev, raw, a):
            if raw is None:
                return prev
            if prev is None:
                return raw
            return a * raw + (1 - a) * prev
        self._call_soi_ema = step(self._call_soi_ema, call_raw, a_soi)
        self._put_soi_ema  = step(self._put_soi_ema,  put_raw,  a_soi)
        self._net_soi_ema  = step(self._net_soi_ema,  net_raw,  a_soi)

        # ---- OFI -------------------------------------------------------
        call_ofi_raw = 0.0
        put_ofi_raw  = 0.0
        new_prev: dict[int, dict] = {}
        # Per-cycle OFI is now the DELTA of the feed-accumulated per-packet
        # cumulative (b["cum_ofi"]), not one diff of 20s-apart snapshots. The
        # feed sums Cont-OFI on every depth packet, so this delta is the true
        # sum of increments over the interval -- de-aliased. A sid with no prior
        # cycle (just entered the window) contributes 0, avoiding window-slide
        # discontinuities.
        if ce_books:
            for b in ce_books:
                sid = b.get("sid")
                if not sid: continue
                prev = self._prev_books.get(sid)
                if prev is not None:
                    call_ofi_raw += b.get("cum_ofi", 0.0) - prev.get("cum_ofi", 0.0)
                new_prev[sid] = b
        if pe_books:
            for b in pe_books:
                sid = b.get("sid")
                if not sid: continue
                prev = self._prev_books.get(sid)
                if prev is not None:
                    put_ofi_raw += b.get("cum_ofi", 0.0) - prev.get("cum_ofi", 0.0)
                new_prev[sid] = b
        self._prev_books = new_prev

        # Bullish-positive for underlying: call demand minus put demand.
        net_ofi_raw = call_ofi_raw - put_ofi_raw

        # 5-minute rolling sum: append current raw values, trim old entries,
        # sum what remains. This is a low-pass filter with ~5-min cutoff --
        # individual spikes get diluted, sustained flow accumulates.
        self._ofi_window.append((ts, call_ofi_raw, put_ofi_raw, net_ofi_raw))
        cutoff = ts - OFI_WINDOW_S
        while self._ofi_window and self._ofi_window[0][0] < cutoff:
            self._ofi_window.popleft()
        call_ofi_5m = sum(s[1] for s in self._ofi_window)
        put_ofi_5m  = sum(s[2] for s in self._ofi_window)
        net_ofi_5m  = sum(s[3] for s in self._ofi_window)

        self._cum_call_ofi += call_ofi_raw
        self._cum_put_ofi  += put_ofi_raw
        self._cum_net_ofi  += net_ofi_raw

        return {
            # SOI block
            "call_soi": self._call_soi_ema,
            "put_soi":  self._put_soi_ema,
            "net_soi":  self._net_soi_ema,
            "raw_call_soi": call_raw,
            "raw_put_soi":  put_raw,
            "raw_net_soi":  net_raw,
            "call_buy":  call_buy,
            "call_sell": call_sell,
            "put_buy":   put_buy,
            "put_sell":  put_sell,
            # OFI block -- displayed values are 5-minute rolling sums (lots).
            # raw_* fields are the current cycle's per-tick deltas (lots/tick),
            # used for debugging / future ramp-up seeding across restarts.
            "call_ofi": call_ofi_5m,
            "put_ofi":  put_ofi_5m,
            "net_ofi":  net_ofi_5m,
            "raw_call_ofi": call_ofi_raw,
            "raw_put_ofi":  put_ofi_raw,
            "raw_net_ofi":  net_ofi_raw,
            "cum_call_ofi": self._cum_call_ofi,
            "cum_put_ofi":  self._cum_put_ofi,
            "cum_net_ofi":  self._cum_net_ofi,
            # Window depth lets the UI show "filling up" indication if needed.
            "ofi_window_size": len(self._ofi_window),
        }
