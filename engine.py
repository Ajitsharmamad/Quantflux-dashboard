"""Computation engine: overlay live ticks on the REST snapshot, compute metrics.

Gamma is recomputed via Black-Scholes at the *live* spot using the snapshot IV,
so GEX and the flip point track price in real time between 3-second REST pulls.
"""
from __future__ import annotations

import struct_events
import bisect
import json
import math
import os
import threading
import time
import traceback
from collections import deque

import numpy as np

import recorder
from alerts import AlertEngine
from config import Config
from dhan_feed import Snapshot, make_provider
from telegram_alert import TelegramNotifier
from instruments import get_underlying
from metrics import dex as dex_m
from metrics import gex as gex_m
from metrics import iv_skew as skew_m
from metrics.iv_skew import IVAnomalyDetector
from metrics import net_oi as noi_m
from metrics import oi_pressure as oip_m
from metrics.black_scholes import gamma as bs_gamma
from metrics.day_direction import DayDirectionScorer
from metrics.market_state import MarketStateScorer
from metrics.ewma_flow import EWMAFlow
from metrics.order_flow import OrderFlowScorer
from metrics.pulse import PulseScorer
from util import IST, is_market_open, time_to_expiry_years


# ---- IV percentile / vol gauge (Test tab) -------------------------------------
# Baseline = trailing ~252-day distribution of front-month ATM IV (PERCENT), built
# offline by build_iv_baseline.py from the 5-yr store -> data/iv_baseline_<U>.json.
_IV_BASELINE_CACHE: dict = {}


def _load_iv_baseline(name: str):
    """Load (and cache) the ATM-IV baseline for an underlying, or None if absent."""
    if name in _IV_BASELINE_CACHE:
        return _IV_BASELINE_CACHE[name]
    path = os.path.join(os.path.dirname(__file__), "data", f"iv_baseline_{name}.json")
    base = None
    try:
        with open(path) as f:
            d = json.load(f)
        if d.get("dist") and d.get("hi", 0) > d.get("lo", 0):
            base = d
    except FileNotFoundError:
        pass
    except Exception as ex:
        print(f"[iv_gauge] failed to load baseline for {name}: {ex}")
    _IV_BASELINE_CACHE[name] = base
    return base


def _iv_gauge(baseline, atm_iv_frac):
    """Current ATM IV (fraction) -> gauge vs the 52-wk baseline. rank = position in
    the lo..hi range; pct = % of baseline days below current (the IV percentile)."""
    pct_iv = None if atm_iv_frac is None else atm_iv_frac * 100.0
    g = {"atm_iv_pct": pct_iv, "rank": None, "pct": None,
         "lo": None, "hi": None, "n": 0, "label": None}
    if pct_iv is None or not baseline:
        return g
    lo, hi, dist = baseline["lo"], baseline["hi"], baseline["dist"]
    g.update(lo=lo, hi=hi, n=len(dist), asof=baseline.get("asof"))
    g["rank"] = max(0.0, min(100.0, (pct_iv - lo) / (hi - lo) * 100.0))
    g["pct"] = bisect.bisect_right(dist, pct_iv) / len(dist) * 100.0
    g["label"] = "CHEAP" if g["pct"] < 25 else ("RICH" if g["pct"] > 75 else "NORMAL")
    return g


def _finite(x):
    """Recursively replace NaN/Inf with None so the payload is valid JSON."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_finite(v) for v in x]
    return x


def _drop_partial_chain_frames(frames: list[dict]) -> list[dict]:
    """Drop single-frame outliers where total OI collapses (Dhan REST occasionally
    returns a partial chain — total_call_oi + total_put_oi drops sharply, all
    derived metrics spike). Compares each frame's total OI to the previous *kept*
    frame; a >50% drop drops the frame. Multi-frame valid moves don't trigger
    because each subsequent frame compares to the last kept one."""
    if len(frames) < 2:
        return list(frames)
    def total_oi(f):
        n = f.get("net_oi") or {}
        return (n.get("total_call_oi") or 0.0) + (n.get("total_put_oi") or 0.0)
    out = [frames[0]]
    for f in frames[1:]:
        prev = total_oi(out[-1])
        cur = total_oi(f)
        if prev > 0 and cur < 0.5 * prev:
            continue   # partial chain — drop
        out.append(f)
    return out


def _replay_iv_anomalies(frames: list[dict]) -> list[dict]:
    """Walk closed-day frames chronologically, feeding the recorded per-strike
    IVs through a fresh IVAnomalyDetector. Returns the events that would have
    fired had the detector been running live.

    Notes on cadence: live, the detector sees ~1Hz ticks. Recordings cadence is
    slower (see Config.record_interval_seconds), so the persistence-counter
    debounce expresses itself in longer wall-clock terms when replayed. That's
    fine for a backfill -- it errs on the side of suppressing borderline blips
    -- but it means replay events can be a strict subset of what live emitted.
    """
    det = IVAnomalyDetector()
    out: list[dict] = []
    for f in frames:
        sk = f.get("iv_skew") or {}
        strikes = sk.get("strikes")
        ce_iv = sk.get("call_iv")
        pe_iv = sk.get("put_iv")
        spot  = f.get("spot")
        ts    = f.get("ts")
        if not (strikes and ce_iv and pe_iv and spot and ts):
            continue
        try:
            s_arr = np.asarray(strikes, dtype=float)
            ce_arr = np.asarray(ce_iv, dtype=float)
            pe_arr = np.asarray(pe_iv, dtype=float)
            atm_idx = int(np.argmin(np.abs(s_arr - float(spot))))
            evs = det.detect(ts=float(ts), strikes=s_arr,
                             ce_iv=ce_arr, pe_iv=pe_arr,
                             spot=float(spot), atm_idx=atm_idx)
            out.extend(evs)
        except Exception:
            # Bad frame data shouldn't kill the replay.
            continue
    return out


def _ema_step(prev: float | None, raw: float | None,
              dt: float, tau: float = 30.0) -> float | None:
    """Time-based exponential moving average step.

    Returns the smoothed value given the previous EMA state, the new raw
    observation, the elapsed seconds since the previous update, and the
    smoothing time constant (seconds). Using time-based alpha (vs a fixed
    per-sample weight) keeps the smoothing consistent across irregular
    compute cadence -- if a tick is late, dt grows and we weight the new
    sample more heavily, which is the right behavior.

    Returns prev unchanged if raw is None (so a missing sample doesn't
    corrupt the EMA). Returns raw as bootstrap if prev is None.
    """
    if raw is None:
        return prev
    if prev is None:
        return raw
    if dt <= 0 or tau <= 0:
        return raw
    a = 1.0 - math.exp(-dt / tau)
    return a * raw + (1 - a) * prev


def _ohlc(ts, vs, width=60):
    """Bin a tick series into OHLC bars of `width` seconds.

    The spot series is sampled at update_interval_seconds (1s by default), but the
    wire copy is downsampled to ~720 points -- far too coarse to build candles from
    on the client (a bin would hold one sample and every candle would be flat).
    Binning here keeps the real intra-bar high/low from the full-resolution data
    while staying tiny on the wire: one session of 1-minute bars is ~375 bars.
    """
    bars: dict[int, list] = {}
    for t, v in zip(ts, vs):
        if t is None or v is None:
            continue
        b = int(t // width) * width
        o = bars.get(b)
        if o is None:
            bars[b] = [v, v, v, v]          # open, high, low, close
        else:
            if v > o[1]: o[1] = v
            if v < o[2]: o[2] = v
            o[3] = v
    keys = sorted(bars)
    return (keys,
            [bars[k][0] for k in keys], [bars[k][1] for k in keys],
            [bars[k][2] for k in keys], [bars[k][3] for k in keys])


def _ds(*arrays, n=720):
    """Uniformly downsample parallel lists to <= n points (always keeps the last)."""
    L = len(arrays[0])
    if L <= n:
        return [list(a) for a in arrays]
    idx = [i * L // n for i in range(n)]
    if idx[-1] != L - 1:
        idx.append(L - 1)
    return [[a[j] for j in idx] for a in arrays]


class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.under = get_underlying(cfg.default_underlying)
        self.provider = make_provider(cfg, self.under)
        self._iv_baseline = _load_iv_baseline(self.under.name)   # 52wk ATM-IV dist (or None)
        self.ewma = EWMAFlow(halflife_seconds=cfg.ewmaf_halflife_seconds, history=30000)
        self.day_direction = DayDirectionScorer()
        self.market_state = MarketStateScorer()
        self.order_flow = OrderFlowScorer()
        self.iv_anomaly = IVAnomalyDetector()
        # Shadow-mode scalp logger: writes Pulse firings to disk for later backtest.
        # Not wired into the UI payload.
        pulse_log = recorder.ROOT / self.under.name / "pulse_log.jsonl"
        self.pulse = PulseScorer(pulse_log)
        # Telegram alerts on objective conditions (level crosses, OI walls,
        # structural events). No-op unless TELEGRAM_* keys are set in .env.
        self.alerts = AlertEngine.from_config(TelegramNotifier.from_env(), cfg)
        self.alerts.runtime_on = self._load_alerts_flag()   # restore 🔔 toggle
        if self.alerts.enabled:
            print(f"[alerts] Telegram alerts active (on={self.alerts.runtime_on})")
        self.snapshot: Snapshot | None = None
        self.expiry: str | None = None
        self.expiries: list[str] = []
        self.latest: dict = {"status": "warming_up"}
        # Rolling histories (one point per compute cycle). Sized for a full session even
        # at 1s cadence; the payload sends a downsampled view to keep frames small.
        HIST = 30000
        self._spot_t: deque[float] = deque(maxlen=HIST)
        self._spot_v: deque[float] = deque(maxlen=HIST)
        self._press_t: deque[float] = deque(maxlen=HIST)
        self._press_v: deque[float] = deque(maxlen=HIST)
        self._oi_t: deque[float] = deque(maxlen=HIST)
        self._call_oi_v: deque[float] = deque(maxlen=HIST)
        self._put_oi_v: deque[float] = deque(maxlen=HIST)
        self._gex_t: deque[float] = deque(maxlen=HIST)
        self._gex_v: deque[float] = deque(maxlen=HIST)
        self._of_t: deque[float] = deque(maxlen=HIST)
        self._of_net: deque[float] = deque(maxlen=HIST)
        self._of_call: deque[float] = deque(maxlen=HIST)
        self._of_put: deque[float] = deque(maxlen=HIST)
        self._ofi_t: deque[float] = deque(maxlen=HIST)
        self._ofi_net: deque[float] = deque(maxlen=HIST)
        self._ofi_call: deque[float] = deque(maxlen=HIST)
        self._ofi_put: deque[float] = deque(maxlen=HIST)
        self._flip_t: deque[float] = deque(maxlen=HIST)
        self._flip_v: deque[float] = deque(maxlen=HIST)
        self._dex_t: deque[float] = deque(maxlen=HIST)
        self._dex_v: deque[float] = deque(maxlen=HIST)
        # Put-call parity: options-implied forward vs fair (carry) forward. The
        # deviation history feeds the sub-pane; EMA smooths single-tick last-price
        # noise (we median across near-ATM strikes, then EMA the result).
        self._par_t: deque[float] = deque(maxlen=HIST)
        self._par_v: deque[float] = deque(maxlen=HIST)
        self._par_ema: float | None = None
        self._par_ema_ts: float | None = None
        # Pivot-style levels: lock the day's max-pain / OI walls at the open and
        # hold them static all session (None until the first frame locks them).
        self._levels_locked: dict | None = None
        # VWAP on the front-month future (real volume; the index doesn't trade).
        # Session accumulators + per-cycle history; reset each session.
        self._vwap_t: deque[float] = deque(maxlen=HIST)
        self._vwap_price: deque[float] = deque(maxlen=HIST)
        self._vwap_v: deque[float] = deque(maxlen=HIST)
        self._vwap_sig: deque[float] = deque(maxlen=HIST)
        self._vwap_sum_v = 0.0
        self._vwap_sum_pv = 0.0
        self._vwap_sum_ppv = 0.0
        self._vwap_last_vol: float | None = None
        # CVD (cumulative net volume) on the future: tick-rule signed volume.
        self._cvd: float = 0.0
        self._cvd_last_price: float | None = None
        self._cvd_last_sign: int = 1
        self._cvd_t: deque[float] = deque(maxlen=HIST)
        self._cvd_v: deque[float] = deque(maxlen=HIST)
        # EMA state for GEX/DEX. We smooth at the engine and ship the
        # smoothed value -- both the headline scalar and the history deque
        # then hold the same readable signal. tau=30s by convention.
        self._gex_ema: float | None = None
        self._dex_ema: float | None = None
        self._gex_ema_ts: float | None = None
        self._dex_ema_ts: float | None = None
        self._lock = threading.Lock()
        self._compute_thread: threading.Thread | None = None
        self._refresh_thread: threading.Thread | None = None
        self._watchdog_thread: threading.Thread | None = None
        self._supervisor_thread: threading.Thread | None = None
        self._session_active = False
        self._session_stop: threading.Event | None = None
        self._last_record: float = 0.0
        # Cumulative thesis-event count seen on the previous _tick payload.
        # An increase from one tick to the next means a new event fired and
        # triggers an immediate record (bypassing the throttle interval) so
        # crash-restart never loses the event.
        self._last_event_count: int = 0
        # Separate baseline for alert forwarding: events already on disk at
        # session start (seeded/recovered) must not be re-pushed to Telegram.
        self._alert_event_count: int = 0
        self._stop = threading.Event()

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> None:
        # Seed something visible immediately from disk, then push the slow REST work
        # to background threads so the HTTP server is never blocked by a stuck Dhan
        # call (the failure mode we hit when the network was flaky).
        self._seed_from_recording()
        threading.Thread(target=self._init_expiries_async, daemon=True).start()
        self._supervisor_thread = threading.Thread(target=self._supervisor, daemon=True)
        self._supervisor_thread.start()

    def _init_expiries_async(self) -> None:
        """Background expiry-list fetch with backoff. Keeps the lifespan startup
        non-blocking; the supervisor's _open_session also retries during market hours."""
        delay = 2.0
        while not self._stop.is_set() and not self.expiries:
            try:
                exps = self.provider.fetch_expiries()
                if exps:
                    self.expiries = exps
                    if not self.expiry:
                        self.expiry = exps[0]
                    return
            except Exception as e:
                print(f"[init] expiry fetch: {e}")
            if self._stop.wait(delay):
                return
            delay = min(delay * 1.6, 30.0)

    def _should_run(self) -> bool:
        # Simulate mode always runs (for testing any time); live follows market hours.
        return self.cfg.simulate or is_market_open()

    @staticmethod
    def _call_bounded(fn, timeout: float):
        """Run a blocking call with a hard deadline. Returns (ok, result); on
        timeout returns (False, None) and leaves the worker (daemon) thread to
        finish on its own, so a wedged Dhan REST call can never block the caller.
        Re-raises any exception the call itself produced."""
        box: dict = {}

        def run():
            try:
                box["r"] = fn()
            except Exception as e:  # propagated to caller below
                box["e"] = e

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            return False, None
        if "e" in box:
            raise box["e"]
        return True, box.get("r")

    def _supervisor(self) -> None:
        while True:
            try:
                if self._should_run() and not self._session_active:
                    self._open_session()
                elif not self._should_run() and self._session_active:
                    self._close_session()
            except Exception as e:
                print(f"[supervisor] {e}")
            if self._stop.wait(15):
                return

    def _open_session(self) -> None:
        # Always refresh the expiry list on session open. If we ran across an
        # expiry rollover (e.g., process alive overnight on a Tuesday), the
        # last-known expiry may have expired -- using it would produce a stale
        # / empty chain. Fall back to the first listed weekly if needed.
        # Bound the expiry refresh HARD. Dhan's expiry_list endpoint can degrade to
        # ~100s while option_chain stays fast; blocking session-open on it freezes
        # the entire dashboard (stuck on the CLOSED seed). Give it a short deadline
        # and fall back to the expiry we already know (seeded from the recording).
        try:
            ok, fresh = self._call_bounded(self.provider.fetch_expiries, 8.0)
            if ok and fresh:
                self.expiries = fresh
                if self.expiry not in fresh:
                    print(f"[session] expiry {self.expiry} no longer listed; switching to {fresh[0]}")
                    self.expiry = fresh[0]
            elif not ok:
                print(f"[session] expiry_list slow (>8s); opening on cached expiry {self.expiry}")
        except Exception as e:
            print(f"[session] expiry refresh failed, keeping {self.expiry}: {e}")
        if self.expiry is None:
            self.expiry = (self.expiries or [None])[0]
            if self.expiry is None:
                raise RuntimeError("no expiry available to open session")
        snap = self.provider.fetch_chain(self.expiry)
        with self._lock:
            self.snapshot = snap
        # Fresh per-session histories (yesterday is in the recordings for replay).
        for d in (self._spot_t, self._spot_v, self._press_t, self._press_v,
                  self._oi_t, self._call_oi_v, self._put_oi_v,
                  self._gex_t, self._gex_v,
                  self._of_t, self._of_net, self._of_call, self._of_put,
                  self._ofi_t, self._ofi_net, self._ofi_call, self._ofi_put,
                  self._flip_t, self._flip_v,
                  self._dex_t, self._dex_v):
            d.clear()
        self.ewma = EWMAFlow(halflife_seconds=self.cfg.ewmaf_halflife_seconds, history=30000)
        self.day_direction.reset()
        self.market_state.reset()
        try: self.provider.live.reset_spot_ticks()   # fresh session -> fresh candle ticks
        except Exception: pass
        self._reset_vwap()
        self.order_flow.reset()
        self.iv_anomaly.reset()
        self._gex_ema = self._dex_ema = None; self._levels_locked = None
        self._gex_ema_ts = self._dex_ema_ts = None
        self._par_ema = self._par_ema_ts = None
        self.pulse.reset()
        self._last_record = 0.0
        # _last_event_count must NOT reset here -- _seed_live_from_today() runs
        # next and recovers events from prior recorded frames into the live
        # thesis_events list. We initialize it AFTER that seed completes so
        # we don't mistake the seeded events for "newly fired this cycle".
        # Crash-resilience: if today's session was already running and we're
        # restarting (or just opened), backfill the in-memory series from today's
        # recording so the live charts resume the morning's line.
        self._seed_live_from_today()
        # Sync the event-count baseline to whatever survived the seed/recovery,
        # so the first live tick after restart only force-records if a NEW
        # event fires (not because the recovered events look "new" to a zero
        # baseline -- that would force-record on every restart unnecessarily).
        self._last_event_count = len(self.day_direction._thesis_events or [])
        self._alert_event_count = self._last_event_count
        stop = threading.Event()
        self._session_stop = stop
        self.provider.start_feed(snap)
        self._session_active = True
        try:
            self._tick()  # one frame immediately
        except Exception as e:
            print(f"[open-tick] {e}")   # the recurring compute loop still starts below
        # Fast compute/push off the live store + slow rate-limited REST refresh +
        # a watchdog that force-reconnects a silent feed (heals half-open sockets
        # after network blips without operator intervention).
        self._compute_thread = threading.Thread(target=self._compute_loop, args=(stop,), daemon=True)
        self._refresh_thread = threading.Thread(target=self._refresh_loop, args=(stop,), daemon=True)
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, args=(stop,), daemon=True)
        self._compute_thread.start()
        self._refresh_thread.start()
        self._watchdog_thread.start()
        print("[session] opened")

    def _close_session(self) -> None:
        self._session_active = False
        if self._session_stop is not None:
            self._session_stop.set()
        # Flip the dashboard to CLOSED *before* tearing down the feed. stop_feed()
        # can block on a stuck socket / thread-join at the exchange close; setting
        # the closed flag AFTER it (the old order) left the UI frozen on a stale LIVE
        # frame past 15:30 when it hung. Freeze the last live frame as the closed
        # view; fall back to disk only if we never produced a live frame.
        if isinstance(self.latest, dict) and self.latest.get("status") == "ok":
            self.latest = {**self.latest, "closed": True, "ts": time.time()}
        else:
            self._seed_from_recording()
        # Hard deadline so a wedged feed teardown can't hang the supervisor (which
        # would then never re-open the next session).
        try:
            ok, _ = self._call_bounded(self.provider.stop_feed, 5.0)
            if not ok:
                print("[session] stop_feed slow (>5s); proceeding (UI already CLOSED)")
        except Exception as e:
            print(f"[session] stop_feed error: {e}")
        print("[session] closed")

    def _seed_live_from_today(self) -> None:
        """Backfill the live in-memory buffers from today's recording so a mid-session
        restart resumes the morning's line instead of starting blank."""
        try:
            import recorder
            from datetime import datetime
            today = datetime.now(IST).strftime("%Y-%m-%d")
            all_frames = recorder.load_day(self.under.name, today)
        except Exception as e:
            print(f"[seed-live] {e}"); return
        if not all_frames:
            return
        all_frames = _drop_partial_chain_frames(all_frames)
        # Pivot-style: recover today's locked levels (the morning anchor) from the
        # earliest frame that has them, so a mid-session restart keeps the open lock
        # instead of re-locking at the restart moment.
        if self._levels_locked is None:
            for _f in all_frames:
                if _f.get("levels"):
                    self._levels_locked = _f["levels"]; break
        # Spot is the underlying index price -- in every recorded frame regardless
        # of which option expiry was active. Seed from the FULL file so an expiry
        # switch never introduces a fake gap in the spot chart. Skip timestamps
        # already in the deque so repeat seeds don't duplicate.
        existing_spot_ts = set(self._spot_t)
        for f in all_frames:
            ts = f.get("ts")
            if ts is None or ts in existing_spot_ts:
                continue
            self._spot_t.append(ts); self._spot_v.append(f.get("spot"))
            existing_spot_ts.add(ts)
        # CVD (cumulative net volume) is futures-based -- expiry-independent like spot,
        # and recorded in every frame. Seed the history line AND the running total so a
        # mid-session restart resumes the morning CVD instead of re-anchoring at 0; the
        # next live tick just re-establishes the volume baseline and keeps accumulating.
        # (VWAP's cumulative Sum(p*v)/Sum(v) accumulators aren't recorded, so the running
        # VWAP re-baselines on the next tick -- but its DISPLAY history line is replayed
        # below so the pane resumes the morning instead of blanking, same pattern as CVD.)
        existing_cvd_ts = set(self._cvd_t)
        last_cvd = None
        for f in all_frames:
            ts = f.get("ts")
            c = f.get("cvd")
            if ts is None or ts in existing_cvd_ts or not isinstance(c, dict):
                continue
            v = c.get("value")
            if v is None:
                continue
            self._cvd_t.append(ts); self._cvd_v.append(v)
            existing_cvd_ts.add(ts)
            last_cvd = v
        if last_cvd is not None:
            self._cvd = last_cvd          # continue accumulating from the morning total
        # VWAP display line (front-month future price, session VWAP, ±sigma bands) is
        # futures-based/expiry-independent and recorded per-frame -> replay the history so
        # a mid-session restart resumes the morning line (this also restores the Fut-price
        # line, which IS vwap.price). Running VWAP re-baselines on the next live tick.
        existing_vwap_ts = set(self._vwap_t)
        for f in all_frames:
            ts = f.get("ts")
            v = f.get("vwap")
            if ts is None or ts in existing_vwap_ts or not isinstance(v, dict):
                continue
            self._vwap_t.append(ts)
            self._vwap_price.append(v.get("price"))
            self._vwap_v.append(v.get("vwap"))
            self._vwap_sig.append(v.get("sigma"))
            existing_vwap_ts.add(ts)
        # Expiry-specific buffers (OI, GEX, EWMAF, pressure): only frames recorded
        # while on this expiry. Frames from a different expiry would have different
        # totals and would not mean the same thing in these series.
        frames = [f for f in all_frames if f.get("expiry") == self.expiry]
        if not frames:
            return
        for f in frames:
            ts = f.get("ts")
            if ts is None:
                continue
            op = f.get("oi_pressure") or {}
            self._press_t.append(ts); self._press_v.append(op.get("pressure"))
            n = f.get("net_oi") or {}
            self._oi_t.append(ts)
            self._call_oi_v.append(n.get("total_call_oi"))
            self._put_oi_v.append(n.get("total_put_oi"))
            ew = f.get("ewmaf") or {}
            self.ewma.hist_t.append(ts); self.ewma.hist_v.append(ew.get("ewmaf"))
            g = f.get("gex") or {}
            tg = g.get("total_gex")
            if tg is not None:
                self._gex_t.append(ts); self._gex_v.append(tg)
            # DEX (dealer delta exposure) is chain/expiry-specific like GEX; seed its
            # history so a mid-session restart resumes the morning DEX line (and re-arms
            # the DEX-EMA seed below, which was dead while _dex_v stayed empty).
            d = f.get("dex") or {}
            td = d.get("total_dex")
            if td is not None:
                self._dex_t.append(ts); self._dex_v.append(td)
            # Order flow (SOI level + OFI 5-min sum, net/call/put): chain/expiry-
            # specific, so seed from the expiry-matched frames. Without this, a
            # mid-session restart blanks the morning on the SOI/OFI panes (the
            # OrderFlowScorer's internal SOI-EMA / OFI-window still re-warm live).
            of = f.get("order_flow") or {}
            if of:
                self._of_t.append(ts)
                self._of_net.append(of.get("net_soi")); self._of_call.append(of.get("call_soi"))
                self._of_put.append(of.get("put_soi"))
                self._ofi_t.append(ts)
                self._ofi_net.append(of.get("net_ofi")); self._ofi_call.append(of.get("call_ofi"))
                self._ofi_put.append(of.get("put_ofi"))
            # Replay through day_direction so open snapshot, EMAs, morning_history,
            # and verdict-lock state are all reconstructed correctly.
            self.day_direction.update(
                ts=ts, spot=f.get("spot"), flip=f.get("gex_flip"),
                total_gex=tg, net_oi=n.get("net_oi"),
            )
            # Replay market_state too so the two-axis trajectory + 09:45 lock
            # are reconstructed on a mid-session restart / startup-while-closed.
            self.market_state.update(
                ts=ts, spot=f.get("spot"),
                atm_iv=(f.get("iv_skew") or {}).get("atm_iv"),
                total_gex=tg, flip=f.get("gex_flip"),
                net_ofi=(f.get("order_flow") or {}).get("net_ofi"),
                cum_net_ofi=(f.get("order_flow") or {}).get("cum_net_ofi"),
            )
        # Resync EWMAFlow's previous state so the next .update() produces a sensible flow.
        last = frames[-1]
        self.ewma.prev_net_oi = (last.get("net_oi") or {}).get("net_oi")
        self.ewma.prev_ts = last.get("ts")
        last_ew = (last.get("ewmaf") or {}).get("ewmaf")
        if last_ew is not None:
            self.ewma.ewmaf = last_ew
        # Resume order flow (session cumulative + 5-min window) so a restart doesn't
        # zero the Regime direction line or blank its lean for 5 minutes.
        self.order_flow.seed(frames)
        # Continue recording cadence from where the last frame left off.
        self._last_record = float(last.get("ts") or 0.0)
        # Recover externally-injected thesis events (iv_anomaly_*) that fired
        # earlier in the session and were lost when day_direction got reset.
        # The seed loop above re-emits bias/conv/flip/flow via day_direction's
        # own logic, but iv_anomaly events are external (merged in by
        # engine.compute, not by day_direction.update) so the seed loop can't
        # recreate them. Walk ALL recorded frames (not just the last -- each
        # restart may have truncated the list, so earlier frames hold events
        # the latest frame is missing) and dedup by (ts, kind, strike).
        iv_seen: dict[tuple, dict] = {}
        for f in all_frames:
            evs = ((f.get("day_direction") or {}).get("thesis_events") or [])
            for e in evs:
                if str(e.get("kind", "")).startswith("iv_anomaly"):
                    key = (e.get("ts"), e.get("kind"), e.get("strike"))
                    iv_seen.setdefault(key, e)
        if iv_seen:
            cur = list(self.day_direction._thesis_events)
            cur_iv_keys = {(e.get("ts"), e.get("kind"), e.get("strike"))
                           for e in cur if str(e.get("kind","")).startswith("iv_anomaly")}
            added = 0
            for key, e in iv_seen.items():
                if key not in cur_iv_keys:
                    cur.append(e); added += 1
            cur.sort(key=lambda e: e.get("ts", 0))
            self.day_direction._thesis_events = cur
            # Prime the detector's dedup map so the first live tick after
            # restart doesn't immediately re-fire an event we just recovered
            # (audit A4). Without this, an anomaly that was still live at
            # restart time would emit a duplicate inside the 2-cycle
            # persistence window.
            for e in iv_seen.values():
                strike = e.get("strike"); side = e.get("side")
                direction = e.get("direction")
                if strike is None or side is None or direction is None: continue
                self.iv_anomaly._last_emit[(float(strike), side, direction)] = float(e.get("ts", 0))
            print(f"[seed-live] restored {added} iv_anomaly events from recording")

        # Seed GEX/DEX EMA state from the last recorded smoothed value so the
        # first live tick doesn't bootstrap-bump the chart with a discontinuity
        # (audit A7). The recorded values are already smoothed (engine writes
        # the EMA into history_v), so they're the right seed.
        if self._gex_v:
            self._gex_ema = self._gex_v[-1]
            self._gex_ema_ts = self._gex_t[-1] if self._gex_t else None
        if self._dex_v:
            self._dex_ema = self._dex_v[-1]
            self._dex_ema_ts = self._dex_t[-1] if self._dex_t else None
        print(f"[seed-live] backfilled {len(frames)} frames from today's recording")

    def _seed_from_recording(self) -> None:
        """Load the most recent recorded day so a closed dashboard isn't blank."""
        try:
            import recorder
            dates = recorder.available_dates(self.under.name)
            if dates:
                frames = recorder.load_day(self.under.name, dates[-1])
                if frames:
                    # Seed a usable expiry from the recording so _open_session can
                    # go straight to the (fast) option_chain even when Dhan's
                    # expiry_list endpoint is degraded. Don't override a user pick.
                    if not self.expiry:
                        last_exp = frames[-1].get("expiry")
                        if last_exp:
                            self.expiry = last_exp
                    self.latest = self._reconstruct_closed(frames)
                    return
        except Exception as e:
            print(f"[seed] {e}")
        self.latest = {"status": "closed", "closed": True, "ts": time.time(),
                       "underlying": self.under.name, "expiry": self.expiry,
                       "message": "Market closed"}

    def reseed(self) -> dict:
        """Re-read the most recent recording into the frozen closed-session frame.
        Used after a backfill so a running (closed-market) dashboard reflects the
        updated recording without a process restart. No-op during a live session --
        there the live frames are authoritative and must not be clobbered."""
        if self._session_active:
            return {"status": "skipped", "reason": "live session active"}
        self._seed_from_recording()
        d = self.latest if isinstance(self.latest, dict) else {}
        return {"status": "ok", "frame_ts": d.get("ts")}

    @staticmethod
    def _reconstruct_closed(frames: list[dict]) -> dict:
        """Rebuild the time-series histories from a recorded day's frames (which are
        stored slim) and return the final frame, flagged closed."""
        frames = _drop_partial_chain_frames(frames)
        cur = dict(frames[-1])
        t = [f.get("ts") for f in frames]
        _sv = [f.get("spot") for f in frames]
        cur["spot_history"] = {"t": t, "v": _sv}
        # Candles for a replayed day come from the recorded frame cadence.
        _ot, _oo, _oh, _ol, _oc = _ohlc(t, _sv, 60)
        cur["spot_ohlc"] = {"t": _ot, "o": _oo, "h": _oh, "l": _ol, "c": _oc}
        # Use `(f.get(K) or {})` everywhere so a `None` value (rather than a
        # missing key) doesn't blow up the .get chain -- consistent with the
        # gex/dex/order_flow lines below (audit B3).
        cur["oi_pressure"] = {**(cur.get("oi_pressure") or {}), "history_t": t,
                              "history_v": [(f.get("oi_pressure") or {}).get("pressure") for f in frames]}
        cur["net_oi"] = {**(cur.get("net_oi") or {}), "history_t": t,
                         "history_call": [(f.get("net_oi") or {}).get("total_call_oi") for f in frames],
                         "history_put": [(f.get("net_oi") or {}).get("total_put_oi") for f in frames]}
        try:
            cur["net_oi"]["events"] = struct_events.compute(t, cur["net_oi"]["history_call"], cur["net_oi"]["history_put"])
        except Exception as ex:
            print(f"[struct_events] {ex}")
        cur["ewmaf"] = {**(cur.get("ewmaf") or {}), "history_t": t,
                        "history_ewmaf": [(f.get("ewmaf") or {}).get("ewmaf") for f in frames]}
        cur["gex"] = {**cur.get("gex", {}), "history_t": t,
                      "history_v": [(f.get("gex") or {}).get("total_gex") for f in frames]}
        cur["flip_history"] = {"t": t, "v": [f.get("gex_flip") for f in frames]}
        cur["dex"] = {**(cur.get("dex") or {}), "history_t": t,
                      "history_v": [(f.get("dex") or {}).get("total_dex") for f in frames]}
        # order_flow: same defensive init as dex. Without this, recordings that
        # predate SOI/OFI (where the field is absent from every frame) end up
        # with no order_flow key on the wire at all, breaking drawOrderFlow.
        # For pre-feature days the history values are all None -> empty chart,
        # which is the correct visual answer for "this data didn't exist yet".
        cur["order_flow"] = {**(cur.get("order_flow") or {}),
            "history_t": t,
            "history_net":  [(f.get("order_flow") or {}).get("net_soi") for f in frames],
            "history_call": [(f.get("order_flow") or {}).get("call_soi") for f in frames],
            "history_put":  [(f.get("order_flow") or {}).get("put_soi") for f in frames],
            "ofi_history_t": t,
            "ofi_history_net":  [(f.get("order_flow") or {}).get("net_ofi") for f in frames],
            "ofi_history_call": [(f.get("order_flow") or {}).get("call_ofi") for f in frames],
            "ofi_history_put":  [(f.get("order_flow") or {}).get("put_ofi") for f in frames],
        }
        # The snapshot gex_profile is obsolete -- the pane that used it has been
        # replaced with the flip time series. Strip it from any prior recordings
        # so closed-mode replay doesn't ship a few KB per frame of unused data.
        cur.pop("gex_profile", None)
        # Strip per-strike arrays from any prior-format recordings; only the
        # scalars (atm_iv, skew_slope, risk_reversal_25d) survive on the wire.
        cur["iv_skew"] = {k: v for k, v in (cur.get("iv_skew") or {}).items()
                          if k not in ("strikes", "call_iv", "put_iv", "otm_smile")}
        # Rebuild the day_direction morning trajectory from per-frame scores so the
        # bias line renders in closed view (recorder strips morning_history per
        # frame). Use `current_score` (live-evolving) -- `score` is the locked
        # verdict and stays flat after 10:15, which would render as a flat line.
        def _hist_point(f):
            dd = f.get("day_direction") or {}
            cs = dd.get("current_score")
            s = cs if cs is not None else dd.get("score")
            if s is None: return None
            return {"ts": f.get("ts"), "score": s,
                    "conviction": dd.get("conviction"),
                    "subs": dd.get("current_subs") or dd.get("subs") or {}}
        cur["day_direction"] = {**cur.get("day_direction", {}),
            "morning_history": [p for p in (_hist_point(f) for f in frames) if p is not None]}
        # IV anomaly recovery + backfill, in two passes:
        #
        # 1) RECOVER any iv_anomaly events that existed in earlier frames but
        #    are missing from the LAST frame. This happens when the engine was
        #    restarted mid-session: day_direction.reset() wiped the in-memory
        #    thesis_events list, so subsequent recorded frames don't contain
        #    events from before the restart. Walking all frames with dedup by
        #    (ts, kind, strike) reconstructs the full event history.
        #
        # 2) BACKFILL: if the recording still has NO iv_anomaly events at all
        #    (e.g. the recording predates the detector, or it ran without
        #    triggering), replay the detector against recorded per-strike IVs.
        #    Skipped if any iv_anomaly events were recovered above so we don't
        #    double-fire.
        dd_cur = cur.get("day_direction") or {}
        existing_events = list(dd_cur.get("thesis_events") or [])
        existing_iv_keys = {(e.get("ts"), e.get("kind"), e.get("strike"))
                            for e in existing_events
                            if str(e.get("kind","")).startswith("iv_anomaly")}
        recovered = []
        for f in frames:
            for e in ((f.get("day_direction") or {}).get("thesis_events") or []):
                if not str(e.get("kind","")).startswith("iv_anomaly"):
                    continue
                key = (e.get("ts"), e.get("kind"), e.get("strike"))
                if key in existing_iv_keys:
                    continue
                existing_iv_keys.add(key)
                recovered.append(e)
        if recovered:
            merged = sorted(existing_events + recovered, key=lambda e: e.get("ts", 0))
            cur["day_direction"] = {**dd_cur, "thesis_events": merged}
            existing_events = merged
        # If still nothing, try the per-strike replay backfill.
        if not any(str(e.get("kind","")).startswith("iv_anomaly") for e in existing_events):
            backfill = _replay_iv_anomalies(frames)
            if backfill:
                merged = sorted(existing_events + backfill, key=lambda e: e.get("ts", 0))
                cur["day_direction"] = {**dd_cur, "thesis_events": merged}
                existing_events = merged
        # MarketState: recordings predate this module, so replay the two-axis
        # scorer through the day's frames to reconstruct the Volatility /
        # Direction read + trajectories + 09:45 lock for the closed-mode view.
        try:
            _ms = MarketStateScorer()
            _ms_out = None
            for f in frames:
                if f.get("spot") is None:
                    continue
                _n = f.get("net_oi") or {}
                _of = f.get("order_flow") or {}
                _ms_out = _ms.update(
                    ts=f.get("ts"), spot=f.get("spot"),
                    atm_iv=(f.get("iv_skew") or {}).get("atm_iv"),
                    total_gex=(f.get("gex") or {}).get("total_gex"),
                    flip=f.get("gex_flip"), net_ofi=_of.get("net_ofi"),
                    cum_net_ofi=_of.get("cum_net_ofi"))
            if _ms_out is not None:
                cur["market_state"] = _ms_out
        except Exception as e:
            print(f"[reconstruct] market_state replay failed: {e}")
        # Volume analysis (VWAP / CVD): rebuild histories from the per-frame
        # scalars. Only present for days the future feed was recording (from the
        # day it was added onward); older days have no vwap/cvd -> panes empty.
        vframes = [f for f in frames if isinstance(f.get("vwap"), dict)]
        if vframes:
            vt = [f.get("ts") for f in vframes]
            last_v = cur.get("vwap") if isinstance(cur.get("vwap"), dict) else {}
            cur["vwap"] = {**last_v, "history_t": vt,
                           "history_price": [(f.get("vwap") or {}).get("price") for f in vframes],
                           "history_vwap":  [(f.get("vwap") or {}).get("vwap") for f in vframes],
                           "history_sigma": [(f.get("vwap") or {}).get("sigma") for f in vframes]}
        cframes = [f for f in frames if isinstance(f.get("cvd"), dict)]
        if cframes:
            ct = [f.get("ts") for f in cframes]
            last_c = cur.get("cvd") if isinstance(cur.get("cvd"), dict) else {}
            cur["cvd"] = {**last_c, "history_t": ct,
                          "history_v": [(f.get("cvd") or {}).get("value") for f in cframes]}
        # Put-call parity: rebuild the deviation trajectory from each frame's `dev` scalar
        # (recorder strips parity history_t/v per frame -- quadratic bloat). Same pattern as
        # vwap/cvd above. Days predating the parity block have no pframes -> client falls back
        # to its straddle-derived parityBackfill, so the pane still renders.
        pframes = [f for f in frames if isinstance(f.get("parity"), dict)]
        if pframes:
            last_p = cur.get("parity") if isinstance(cur.get("parity"), dict) else {}
            cur["parity"] = {**last_p, "history_t": [f.get("ts") for f in pframes],
                             "history_v": [(f.get("parity") or {}).get("dev") for f in pframes]}
        cur["closed"] = True
        return cur

    def _compute_loop(self, stop: threading.Event) -> None:
        period = max(self.cfg.update_interval_seconds, 0.05)
        while not stop.wait(period):
            # Safety net: a single-frame compute error must NOT kill this loop, which
            # would freeze the index's dashboard. Log it and continue to the next frame.
            try:
                self._tick()
            except Exception as e:
                print(f"[compute] {e}")
                traceback.print_exc()

    def _refresh_loop(self, stop: threading.Event) -> None:
        period = max(self.cfg.greeks_refresh_seconds, 3.0)
        while not stop.wait(period):
            try:
                expiry = self.expiry                      # capture the expiry we fetch for, so a
                snap = self.provider.fetch_chain(expiry)  # concurrent set_expiry can't make us
                with self._lock:                          # write a stale-expiry chain over the new
                    if expiry != self.expiry:             # one. set_expiry sets self.expiry under
                        continue                          # this same lock -> the check is race-safe.
                    cur = self.snapshot
                    if cur is not None:
                        cur_total = float(cur.ce_oi.sum() + cur.pe_oi.sum())
                        new_total = float(snap.ce_oi.sum() + snap.pe_oi.sum())
                        if cur_total > 0 and new_total < 0.5 * cur_total:
                            print(f"[refresh] rejected partial chain: total OI {new_total:.0f} vs {cur_total:.0f}")
                            continue
                    self.snapshot = snap
            except Exception as e:
                print(f"[refresh] {e}")

    def _watchdog_loop(self, stop: threading.Event) -> None:
        """Force-reconnect the WS feed if the index has been silent too long.

        During market hours the index ticks several times per second; >60s with no
        tick after a network blip is the half-open-socket failure mode we hit on
        2026-05-25 (HTTP fine, compute fine, but spot frozen). This heals it without
        a process restart."""
        threshold = 90.0
        cooldown = 90.0  # don't force more than one restart per cooldown window
        last_restart = 0.0
        while not stop.wait(15.0):
            try:
                last = self.provider.live.get(self.under.security_id).get("ts", 0)
                now = time.time()
                # The feed's own reconnect loop (with exponential backoff) handles
                # ordinary drops. The watchdog only steps in for the half-open
                # case (socket alive, no ticks) and -- crucially -- no more than
                # once per cooldown, so it can't pile restarts on top of the
                # backoff loop and storm Dhan's feed connection limit.
                if (last and (now - last) > threshold
                        and (now - last_restart) > cooldown):
                    with self._lock:
                        snap = self.snapshot
                    if snap is not None:
                        print(f"[watchdog] index silent for >{threshold:.0f}s, restarting feed")
                        self.provider.restart_feed(snap)
                        last_restart = now
            except Exception as e:
                print(f"[watchdog] {e}")

    def _tick(self) -> None:
        payload = self.compute()
        self.latest = payload
        if (not self.cfg.simulate and self._session_active
                and payload.get("status") == "ok"):
            try:
                self.pulse.update(
                    ts=payload["ts"], spot=payload["spot"],
                    net_oi=(payload.get("net_oi") or {}).get("net_oi"),
                    total_gex=(payload.get("gex") or {}).get("total_gex"),
                    total_call_oi=(payload.get("net_oi") or {}).get("total_call_oi"),
                    ewmaf=(payload.get("ewmaf") or {}).get("ewmaf"))
            except Exception as e:
                print(f"[pulse] {e}")
        # Telegram alerts: forward newly-fired structural events + evaluate the
        # level/wall/PCR cross rules. thesis_events is append-only, so the
        # tail past _alert_event_count is exactly what fired since last tick.
        if (self.alerts.enabled and not self.cfg.simulate and self._session_active
                and payload.get("status") == "ok"):
            evs = (payload.get("day_direction") or {}).get("thesis_events") or []
            new_evs = evs[self._alert_event_count:]
            self._alert_event_count = len(evs)
            try:
                self.alerts.evaluate(payload, new_evs)
            except Exception as e:
                print(f"[alerts] {e}")
        if (self.cfg.record_enabled and not self.cfg.simulate and self._session_active
                and payload.get("status") == "ok"):
            now = payload["ts"]
            # Force an immediate record whenever a NEW thesis event was emitted
            # this cycle, regardless of the throttle interval. Events are rare,
            # high-signal, and recoverable only if at least one frame containing
            # them lands on disk -- if the engine restarts (or crashes) in the
            # 30s gap between throttled records, an event fired in that window
            # is permanently lost. Counting the cumulative list and comparing
            # to last cycle is cheap and unambiguous.
            cur_events = (payload.get("day_direction") or {}).get("thesis_events") or []
            new_event_fired = len(cur_events) > self._last_event_count
            self._last_event_count = len(cur_events)
            throttle_elapsed = now - self._last_record >= self.cfg.record_interval_seconds
            if new_event_fired or throttle_elapsed:
                self._last_record = now
                try:
                    recorder.record(payload)
                except Exception as e:
                    print(f"[record] {e}")

    # ---- alerts toggle ---------------------------------------------------
    def _alerts_flag_path(self):
        return recorder.ROOT / "alerts_enabled"

    def _load_alerts_flag(self) -> bool:
        """Persisted 🔔 state; default ON if the flag file is absent/unreadable."""
        try:
            return self._alerts_flag_path().read_text().strip() != "0"
        except Exception:
            return True

    def set_alerts(self, on: bool) -> dict:
        self.alerts.runtime_on = bool(on)
        try:
            p = self._alerts_flag_path()
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("1" if on else "0")
        except Exception as e:
            print(f"[alerts] flag write failed: {e}")
        return self.alerts_status()

    def alerts_status(self) -> dict:
        """`configured` = Telegram creds present; `on` = runtime toggle."""
        return {"configured": self.alerts.enabled, "on": self.alerts.runtime_on}

    def expiry_options(self) -> dict:
        return {"current": self.expiry,
                "available": self.expiries[: max(self.cfg.expiry_count, 1)]}

    def set_expiry(self, expiry: str) -> dict:
        if self.expiries and expiry not in self.expiries:
            raise ValueError(f"unknown expiry {expiry!r}")
        # Re-selecting the already-active expiry is a no-op. Without this, the
        # 'Current -> Next -> Current' click sequence blanked today's histories.
        if self.expiry == expiry and self._session_active:
            return self.expiry_options()
        snap = self.provider.fetch_chain(expiry)  # blocking REST, outside lock
        with self._lock:
            self.snapshot = snap
            self.expiry = expiry

        if self._session_active:
            # Live: OI series are expiry-specific -> reset, then re-seed from
            # today's recording so coming back to a previously-active expiry
            # restores its history instead of starting blank. The whole
            # clear+reset+seed block must be atomic under self._lock so the
            # compute thread can't observe half-cleared deques and write a
            # corrupted frame (audit A1).
            with self._lock:
                for d in (self._spot_t, self._spot_v,
                          self._press_t, self._press_v,
                          self._oi_t, self._call_oi_v, self._put_oi_v,
                          self._gex_t, self._gex_v,
                          self._of_t, self._of_net, self._of_call, self._of_put,
                          self._ofi_t, self._ofi_net, self._ofi_call, self._ofi_put,
                          self._flip_t, self._flip_v,
                          self._dex_t, self._dex_v):
                    d.clear()
                self.ewma = EWMAFlow(halflife_seconds=self.cfg.ewmaf_halflife_seconds, history=30000)
                self.day_direction.reset()
                self.market_state.reset()
                self._reset_vwap()
                self.order_flow.reset()
                self.iv_anomaly.reset()
                self._gex_ema = self._dex_ema = None; self._levels_locked = None
                self._gex_ema_ts = self._dex_ema_ts = None
                self.pulse.reset()
                self._seed_live_from_today()
            self.provider.restart_feed(snap)
            self._tick()
            return self.expiry_options()

        # Closed: the recorded full-day series only exist for the expiry that was live.
        # If this is that expiry, restore the recorded day; otherwise show its closing
        # per-strike snapshot (no intraday series — those only build during live trading).
        self._seed_from_recording()
        if isinstance(self.latest, dict) and self.latest.get("expiry") == expiry:
            return self.expiry_options()
        with self._lock:
            for d in (self._spot_t, self._spot_v, self._press_t, self._press_v,
                      self._oi_t, self._call_oi_v, self._put_oi_v,
                      self._gex_t, self._gex_v,
                      self._of_t, self._of_net, self._of_call, self._of_put,
                      self._ofi_t, self._ofi_net, self._ofi_call, self._ofi_put,
                      self._flip_t, self._flip_v,
                      self._dex_t, self._dex_v):
                d.clear()
            self.ewma = EWMAFlow(halflife_seconds=self.cfg.ewmaf_halflife_seconds, history=30000)
            self.day_direction.reset()
            self.market_state.reset()
            self._reset_vwap()
            self.order_flow.reset()
            self.iv_anomaly.reset()
            self._gex_ema = self._dex_ema = None; self._levels_locked = None
            self._gex_ema_ts = self._dex_ema_ts = None
            self.pulse.reset()
        self._tick()
        if isinstance(self.latest, dict) and self.latest.get("status") == "ok":
            self.latest = {**self.latest, "closed": True, "ts": time.time()}
        return self.expiry_options()

    def stop(self) -> None:
        self._stop.set()
        if self._session_stop is not None:
            self._session_stop.set()
        self.provider.stop()

    # ---- compute ---------------------------------------------------------

    def _live_overlay(self, snap: Snapshot, live_all: dict | None = None):
        live = self.provider.live
        la = live_all if live_all is not None else live.snapshot_all()
        n = len(snap.strikes)
        ce_oi = snap.ce_oi.copy()
        pe_oi = snap.pe_oi.copy()
        ce_last = snap.ce_last.copy()
        pe_last = snap.pe_last.copy()
        for i in range(n):
            c = la.get(int(snap.ce_sid[i]), {})
            p = la.get(int(snap.pe_sid[i]), {})
            if "oi" in c:
                ce_oi[i] = c["oi"]
            if "oi" in p:
                pe_oi[i] = p["oi"]
            if "ltp" in c:
                ce_last[i] = c["ltp"]
            if "ltp" in p:
                pe_last[i] = p["ltp"]
        spot = live.spot or snap.spot
        return spot, ce_oi, pe_oi, ce_last, pe_last

    def option_quote(self, strike: float, right: str) -> dict | None:
        """Live price for a single option at the nearest listed strike -- the
        server-authoritative quote the paper book fills + marks to market against
        (it never trusts a client-supplied price). Prefers the live WS tick, falls
        back to the REST snapshot last; returns None while warming up (no snapshot
        or no price yet)."""
        with self._lock:
            snap = self.snapshot
        if snap is None or len(snap.strikes) == 0:
            return None
        r = (right or "").upper()
        if r not in ("CE", "PE"):
            return None
        i = int(np.argmin(np.abs(snap.strikes - float(strike))))
        sid = int(snap.ce_sid[i] if r == "CE" else snap.pe_sid[i])
        ltp = self.provider.live.get(sid).get("ltp")
        if ltp is None:
            base = snap.ce_last[i] if r == "CE" else snap.pe_last[i]
            ltp = None if base is None or (isinstance(base, (float, np.floating)) and np.isnan(base)) else float(base)
        if ltp is None or ltp <= 0:
            return None
        spot = self.provider.live.spot or snap.spot
        return {"underlying": self.under.name, "strike": int(round(float(snap.strikes[i]))),
                "right": r, "ltp": float(ltp), "lot": int(self.under.lot_size), "spot": float(spot)}

    def _reset_vwap(self) -> None:
        for d in (self._vwap_t, self._vwap_price, self._vwap_v, self._vwap_sig,
                  self._cvd_t, self._cvd_v):
            d.clear()
        self._vwap_sum_v = self._vwap_sum_pv = self._vwap_sum_ppv = 0.0
        self._vwap_last_vol = None
        self._cvd = 0.0
        self._cvd_last_price = None
        self._cvd_last_sign = 1

    def _update_vwap(self, now: float) -> dict | None:
        """Front-month future volume analysis: session VWAP + sigma bands, AND
        CVD (cumulative net volume, tick-rule signed). Returns {"vwap":..,"cvd":..}
        or None when no future / no price yet (panes show 'waiting for data').
        Prefers the feed's ATP for VWAP; sigma from accumulated volume-weighted
        spread. CVD signs each volume increment by the price tick (carry the last
        sign on an unchanged tick)."""
        fsid = self.under.future_security_id
        if not fsid:
            return None
        rec = self.provider.live.get(fsid)
        price = rec.get("ltp")
        if price is None or price <= 0:
            return None        # thin futures (e.g. SENSEX) emit 0/empty LTP ticks at
            # warm-up / feed gaps -- treat as no-data so they don't drag the VWAP axis
            # to 0 (squashing the real line flat) or corrupt the tick-rule CVD sign.
        vol = rec.get("volume")
        atp = rec.get("atp")
        if vol is not None:
            if self._vwap_last_vol is not None and vol >= self._vwap_last_vol:
                dv = vol - self._vwap_last_vol
                if dv > 0:
                    self._vwap_sum_v += dv
                    self._vwap_sum_pv += price * dv
                    self._vwap_sum_ppv += price * price * dv
                    # CVD: tick-rule sign on the same volume increment.
                    if self._cvd_last_price is not None:
                        if price > self._cvd_last_price:
                            self._cvd_last_sign = 1
                        elif price < self._cvd_last_price:
                            self._cvd_last_sign = -1
                        self._cvd += self._cvd_last_sign * dv
            self._vwap_last_vol = vol
        self._cvd_last_price = price
        if self._vwap_sum_v > 0:
            mean = self._vwap_sum_pv / self._vwap_sum_v
            var = max(0.0, self._vwap_sum_ppv / self._vwap_sum_v - mean * mean)
            sigma = var ** 0.5
        else:
            mean, sigma = price, 0.0
        vwap = float(atp) if atp else mean
        self._vwap_t.append(now)
        self._vwap_price.append(price)
        self._vwap_v.append(vwap)
        self._vwap_sig.append(sigma)
        self._cvd_t.append(now)
        self._cvd_v.append(self._cvd)
        dist = price - vwap
        z = (dist / sigma) if sigma > 0 else 0.0
        if sigma <= 0:        zone = "—"
        elif z >= 2:          zone = "above +2σ"
        elif z >= 1:          zone = "above +1σ"
        elif z > 0:           zone = "upper half"
        elif z > -1:          zone = "lower half"
        elif z > -2:          zone = "below -1σ"
        else:                 zone = "below -2σ"
        t, pr, vw, sg = _ds(list(self._vwap_t), list(self._vwap_price),
                            list(self._vwap_v), list(self._vwap_sig))
        ct, cv = _ds(list(self._cvd_t), list(self._cvd_v))
        vwap_block = {"price": price, "vwap": vwap, "sigma": sigma, "dist": dist, "zone": zone,
                      "history_t": t, "history_price": pr, "history_vwap": vw, "history_sigma": sg}
        cvd_block = {"value": self._cvd, "history_t": ct, "history_v": cv}
        return {"vwap": vwap_block, "cvd": cvd_block}

    def compute(self) -> dict:
        with self._lock:
            snap = self.snapshot
        if snap is None:
            return {"status": "warming_up"}

        # Single timestamp for the whole compute cycle. All sub-detectors
        # (IV anomaly, day_direction, EMA state, history appends) use this
        # so that events embedded in the payload have ts == payload ts --
        # required for recovery dedup to match across restarts (audit A5).
        now = time.time()

        cfg = self.cfg
        r, q = cfg.risk_free_rate, cfg.dividend_yield
        T = time_to_expiry_years(snap.expiry)
        mult = self.under.lot_size

        # One live-map snapshot for the whole cycle -- shared by the chain overlay and the
        # order-flow window below (was ~540 individually-locked get()s per cycle).
        live_all = self.provider.live.snapshot_all()
        spot, ce_oi, pe_oi, ce_last, pe_last = self._live_overlay(snap, live_all)

        # Reprice gamma at the live spot with snapshot IV (keeps GEX live).
        ce_gamma = bs_gamma(spot, snap.strikes, T, snap.ce_iv, r, q)
        pe_gamma = bs_gamma(spot, snap.strikes, T, snap.pe_iv, r, q)

        # Totals & flip use the full chain; per-strike charts use a band around ATM
        # (the live chain has ~270 strikes, mostly deep-OTM noise).
        w = max(cfg.strike_window, 1)
        atm_i = int(np.argmin(np.abs(snap.strikes - spot)))
        lo, hi = max(0, atm_i - w), min(len(snap.strikes), atm_i + w + 1)
        sl = slice(lo, hi)

        # ATM straddle (Test tab): per-strike CE+PE premium across a tight ATM window,
        # from the live-overlaid last prices. Recorded per frame; the client builds the
        # intraday series (straddle = ce+pe) for the strike chosen in the dropdown.
        def _px(x):
            return None if x is None or (isinstance(x, (float, np.floating)) and np.isnan(x)) else float(x)
        _sw = 7
        _slo, _shi = max(0, atm_i - _sw), min(len(snap.strikes), atm_i + _sw + 1)
        _wk = [int(round(float(k))) for k in snap.strikes[_slo:_shi]]
        straddle = {
            "strikes": _wk,
            "atm": int(round(float(snap.strikes[atm_i]))),
            "ce": {str(k): _px(c) for k, c in zip(_wk, ce_last[_slo:_shi])},
            "pe": {str(k): _px(p) for k, p in zip(_wk, pe_last[_slo:_shi])},
        }

        gex = gex_m.gex_by_strike(snap.strikes, ce_oi, pe_oi, ce_gamma, pe_gamma, spot, mult)
        for key in ("strikes", "call_gex", "put_gex", "net_gex"):
            gex[key] = gex[key][lo:hi]   # window the per-strike series for display

        # OI Profile overlay (spot-chart study): windowed per-strike call/put OI so the
        # UI can draw an OI-by-strike profile pinned to the price axis. Same ATM±window
        # as the other per-strike charts; deep-OTM noise stays off the wire.
        oi_profile = {
            "strikes": [int(round(float(k))) for k in snap.strikes[lo:hi]],
            "call_oi": [float(o) if o is not None and not np.isnan(o) else 0.0 for o in ce_oi[lo:hi]],
            "put_oi":  [float(o) if o is not None and not np.isnan(o) else 0.0 for o in pe_oi[lo:hi]],
        }
        flip, gex_profile = gex_m.gamma_flip_point(
            snap.strikes, ce_oi, pe_oi, snap.ce_iv, snap.pe_iv, spot, T, r, q, mult, n=200)
        # DEX: dealer delta exposure, bullish-positive (positive = dealers
        # short delta net = forced buying on rallies). Uses snapshot deltas
        # at full chain (deltas drift slowly with spot; refreshed every 3s
        # by _refresh_loop is fine).
        dex = dex_m.dex_by_strike(snap.strikes, ce_oi, pe_oi,
                                  snap.ce_delta, snap.pe_delta, spot, mult)
        for key in ("strikes", "call_dex", "put_dex", "net_dex"):
            dex[key] = dex[key][lo:hi]   # window the per-strike series for any future UI

        skew = skew_m.iv_skew(snap.strikes[sl], snap.ce_iv[sl], snap.pe_iv[sl], spot,
                              snap.ce_delta[sl], snap.pe_delta[sl])
        # Single-strike IV anomalies (block trade / aggressive hedger / stale quote).
        # Detector handles its own ATM-window, persistence, and dedup internally;
        # we just forward the events into the same thesis-event channel the UI
        # ticker reads from. Pass the full chain so the smile fit has room.
        anomaly_events = self.iv_anomaly.detect(
            ts=now, strikes=snap.strikes,
            ce_iv=snap.ce_iv, pe_iv=snap.pe_iv,
            spot=spot, atm_idx=atm_i)
        pressure = oip_m.oi_pressure(
            snap.strikes, ce_oi, pe_oi, snap.ce_prev_oi, snap.pe_prev_oi,
            ce_last, pe_last, snap.ce_prev_close, snap.pe_prev_close, spot)
        noi = noi_m.net_oi(snap.strikes, ce_oi, pe_oi)
        ewmaf = self.ewma.update(noi["net_oi"])

        # Drop per-strike arrays the UI no longer plots (pressure, net-OI).
        # iv_skew is left intact -- the per-strike arrays must ride the wire
        # so recordings preserve them, which is what lets _replay_iv_anomalies
        # backfill IV anomaly events when reconstructing closed-day views.
        # Stripping them (an earlier optimization) silently broke replay.
        for k in ("strikes", "ce_doi", "pe_doi", "ce_state", "pe_state"):
            pressure.pop(k, None)
        for k in ("strikes", "call_oi", "put_oi", "net_oi_per_strike"):
            noi.pop(k, None)
        skew_wire = skew
        iv_gauge = _iv_gauge(self._iv_baseline, skew_wire.get("atm_iv"))

        # `now` was set at the top of compute() so all timestamps in this frame
        # (history appends, IV anomaly events, day_direction transitions, the
        # outer payload "ts") are identical -- required for cross-restart dedup.
        self._spot_t.append(now)
        self._spot_v.append(spot)
        self._press_t.append(now)
        self._press_v.append(pressure["pressure"])
        self._oi_t.append(now)
        self._call_oi_v.append(noi["total_call_oi"])
        self._put_oi_v.append(noi["total_put_oi"])
        # GEX / DEX EMA at tau=30s. Per-cycle raw values are choppy because OI
        # snapshot updates step-change every REST refresh; the EMA smooths
        # those into a readable signal. Shipped value (both headline scalar
        # and history) is the smoothed signal so the chart and the number
        # always agree.
        dt_gex = (now - self._gex_ema_ts) if self._gex_ema_ts is not None else 1.0
        self._gex_ema = _ema_step(self._gex_ema, gex["total_gex"], dt_gex, tau=30.0)
        self._gex_ema_ts = now
        if self._gex_ema is not None:
            gex["total_gex"] = self._gex_ema
        self._gex_t.append(now)
        self._gex_v.append(self._gex_ema if self._gex_ema is not None else gex["total_gex"])
        # Flip-vs-spot time series. Flip is the level at which dealer net
        # gamma crosses zero -- the regime boundary. Watching it drift and
        # watching spot's position relative to it is the actionable question
        # the snapshot GEX-profile chart used to answer (poorly).
        self._flip_t.append(now)
        self._flip_v.append(flip)
        # DEX EMA, same recipe as GEX.
        dt_dex = (now - self._dex_ema_ts) if self._dex_ema_ts is not None else 1.0
        self._dex_ema = _ema_step(self._dex_ema, dex["total_dex"], dt_dex, tau=30.0)
        self._dex_ema_ts = now
        if self._dex_ema is not None:
            dex["total_dex"] = self._dex_ema
        self._dex_t.append(now)
        self._dex_v.append(self._dex_ema if self._dex_ema is not None else dex["total_dex"])

        # Order flow: SOI from aggregate buy/sell totals (the cumulative queue),
        # OFI from per-strike top-of-book deltas (active aggression). Both come
        # off WS Full packets. SOI sums one number per strike per side; OFI needs
        # the prior tick's bid/ask price+qty per strike so the scorer can diff.
        ce_buy = ce_sell = pe_buy = pe_sell = 0.0
        ce_books: list[dict] = []
        pe_books: list[dict] = []
        for i in range(lo, hi):
            ce_sid = int(snap.ce_sid[i]) if snap.ce_sid[i] else 0
            pe_sid = int(snap.pe_sid[i]) if snap.pe_sid[i] else 0
            if ce_sid:
                rec = live_all.get(ce_sid, {})
                ce_buy  += rec.get("buy_qty",  0.0) or 0.0
                ce_sell += rec.get("sell_qty", 0.0) or 0.0
                ce_books.append({
                    "sid": ce_sid,
                    "bid_price": rec.get("bid_price"),
                    "bid_qty":   rec.get("bid_qty"),
                    "ask_price": rec.get("ask_price"),
                    "ask_qty":   rec.get("ask_qty"),
                    "cum_ofi":   rec.get("cum_ofi", 0.0),
                })
            if pe_sid:
                rec = live_all.get(pe_sid, {})
                pe_buy  += rec.get("buy_qty",  0.0) or 0.0
                pe_sell += rec.get("sell_qty", 0.0) or 0.0
                pe_books.append({
                    "sid": pe_sid,
                    "bid_price": rec.get("bid_price"),
                    "bid_qty":   rec.get("bid_qty"),
                    "ask_price": rec.get("ask_price"),
                    "ask_qty":   rec.get("ask_qty"),
                    "cum_ofi":   rec.get("cum_ofi", 0.0),
                })
        order_flow = self.order_flow.update(
            ts=now, call_buy=ce_buy, call_sell=ce_sell,
            put_buy=pe_buy, put_sell=pe_sell,
            ce_books=ce_books, pe_books=pe_books)
        self._of_t.append(now)
        self._of_net.append(order_flow["net_soi"])
        self._of_call.append(order_flow["call_soi"])
        self._of_put.append(order_flow["put_soi"])
        self._ofi_t.append(now)
        self._ofi_net.append(order_flow["net_ofi"])
        self._ofi_call.append(order_flow["call_ofi"])
        self._ofi_put.append(order_flow["put_ofi"])

        # Downsample histories for the wire (keeps frames small at fast push rates).
        pt, pv = _ds(list(self._press_t), list(self._press_v))
        pressure["history_t"], pressure["history_v"] = pt, pv
        ot, oc, op = _ds(list(self._oi_t), list(self._call_oi_v), list(self._put_oi_v))
        noi["history_t"], noi["history_call"], noi["history_put"] = ot, oc, op
        # Structural events from the FULL history (not the downsampled wire copy), so past events stay put.
        try:
            noi["events"] = struct_events.compute(self._oi_t, self._call_oi_v, self._put_oi_v)
        except Exception as ex:
            print(f"[struct_events] {ex}")
        st, sv = _ds(list(self._spot_t), list(self._spot_v))
        # Candles are binned from the FEED-rate spot ticks when available. The compute
        # loop only samples spot every UPDATE_INTERVAL_SECONDS (20s in prod), which is
        # 3 points per minute -- not enough for a candle's high/low. The live store
        # records every spot packet, so bin that instead; fall back to the compute
        # samples when there is no live feed (sim / replay).
        try:
            _tt, _tv = self.provider.live.spot_ticks()
        except Exception:
            _tt, _tv = [], []
        if len(_tt) < 2:
            _tt, _tv = list(self._spot_t), list(self._spot_v)
        _ot, _oo, _oh, _ol, _oc = _ohlc(_tt, _tv, 60)
        et, ev = _ds(ewmaf["history_t"], ewmaf["history_ewmaf"])
        ewmaf["history_t"], ewmaf["history_ewmaf"] = et, ev
        ewmaf.pop("history_net_oi", None)  # unused by the UI
        gxt, gxv = _ds(list(self._gex_t), list(self._gex_v))
        gex["history_t"], gex["history_v"] = gxt, gxv
        oft, ofn, ofc, ofp = _ds(list(self._of_t), list(self._of_net),
                                 list(self._of_call), list(self._of_put))
        order_flow["history_t"] = oft
        order_flow["history_net"]  = ofn
        order_flow["history_call"] = ofc
        order_flow["history_put"]  = ofp
        oit, oin, oic, oip = _ds(list(self._ofi_t), list(self._ofi_net),
                                 list(self._ofi_call), list(self._ofi_put))
        order_flow["ofi_history_t"]    = oit
        order_flow["ofi_history_net"]  = oin
        order_flow["ofi_history_call"] = oic
        order_flow["ofi_history_put"]  = oip
        flt, flv = _ds(list(self._flip_t), list(self._flip_v))
        flip_history = {"t": flt, "v": flv}
        dxt, dxv = _ds(list(self._dex_t), list(self._dex_v))
        dex["history_t"], dex["history_v"] = dxt, dxv

        # Day-direction: one structural bias per session, locked at 10:15 IST.
        day_dir = self.day_direction.update(
            ts=now, spot=spot, flip=flip,
            total_gex=gex["total_gex"], net_oi=noi["net_oi"])
        # Two-axis MarketState (Volatility + Direction). Runs in parallel to
        # day_direction until the new pane is verified, then day_direction goes.
        market_state = self.market_state.update(
            ts=now, spot=spot, atm_iv=skew_wire.get("atm_iv"),
            total_gex=gex["total_gex"], flip=flip,
            net_ofi=order_flow.get("net_ofi"),
            cum_net_ofi=order_flow.get("cum_net_ofi"))
        # Volume analysis on the front-month future (VWAP + CVD). None until the
        # future feed delivers a price -> panes show 'waiting for data'.
        volume = self._update_vwap(now)
        # Merge IV anomaly events into the same thesis-event channel so the
        # operator sees them in the same ticker (one stream, one place to look).
        if anomaly_events:
            evs = day_dir.get("thesis_events")
            if isinstance(evs, list):
                evs.extend(anomaly_events)

        # Pivot-style levels: compute max pain + OI walls ONCE at the day's open and
        # hold them static all session (like CPR/pivots). Recovered across restarts in
        # _seed_live_from_today so a mid-session restart keeps the morning's anchor.
        # Max pain = settlement strike minimizing total option-holder payout; resistance
        # = heaviest call-OI strikes (ceiling), support = heaviest put-OI (floor).
        if self._levels_locked is None and len(snap.strikes):
            K = snap.strikes
            call_pain = (ce_oi[None, :] * np.maximum(K[:, None] - K[None, :], 0.0)).sum(axis=1)
            put_pain = (pe_oi[None, :] * np.maximum(K[None, :] - K[:, None], 0.0)).sum(axis=1)
            def _walls(oi, n=3):
                return [[float(K[i]), float(oi[i])]
                        for i in np.argsort(oi)[::-1][:n] if oi[i] > 0]
            self._levels_locked = {"max_pain": float(K[int(np.argmin(call_pain + put_pain))]),
                                   "resistance": _walls(ce_oi), "support": _walls(pe_oi)}
        levels = self._levels_locked or {"max_pain": None, "resistance": [], "support": []}

        # ── Expected move (Core): the 1-sigma range the options market is pricing.
        # Daily EM ~ the trader "IV/16" rule (one trading day of ATM IV); to-expiry
        # EM uses sqrt(T). The client anchors the band at the session-open spot it
        # already plots. atm_iv is a fraction (0.12 == 12%).
        atm_iv = skew_wire.get("atm_iv")
        if atm_iv and atm_iv > 0 and spot:
            em_day = float(spot * atm_iv / np.sqrt(252.0))
            em_exp = float(spot * atm_iv * np.sqrt(max(T, 0.0)))
            _ce_atm, _pe_atm = _px(ce_last[atm_i]), _px(pe_last[atm_i])
            _strad = (_ce_atm + _pe_atm) if (_ce_atm is not None and _pe_atm is not None) else None
            expected_move = {
                "atm_iv_pct": float(atm_iv * 100.0),
                "em_day": em_day, "em_day2": 2.0 * em_day,
                "em_expiry": em_exp,
                "straddle": _strad,
                "spot": float(spot),
            }
        else:
            expected_move = None

        # ── Put-call parity (Advanced): the forward the option chain implies
        # (median of K + (C-P)*e^{rT} across near-ATM strikes) vs the fair carry
        # forward spot*e^{(r-q)T}. dev>0 = calls bid beyond carry (bullish
        # urgency); dev<0 = puts bid; |dev| spikes = dislocation. Last prices are
        # noisy on one leg, so we median across strikes then 30s-EMA the result.
        parity = None
        _disc = float(np.exp(r * max(T, 0.0)))
        _fair = float(spot * np.exp((r - q) * max(T, 0.0))) if spot else None
        _plo, _phi = max(0, atm_i - 3), min(len(snap.strikes), atm_i + 4)
        _fwds = []
        for _i in range(_plo, _phi):
            _c, _p = _px(ce_last[_i]), _px(pe_last[_i])
            if _c is not None and _p is not None and _c > 0 and _p > 0:
                _fwds.append(float(snap.strikes[_i]) + (_c - _p) * _disc)
        if _fwds and _fair is not None:
            implied_fwd = float(np.median(_fwds))
            dev_raw = implied_fwd - _fair
            dt_par = (now - self._par_ema_ts) if self._par_ema_ts is not None else 1.0
            self._par_ema = _ema_step(self._par_ema, dev_raw, dt_par, tau=30.0)
            self._par_ema_ts = now
            dev = float(self._par_ema if self._par_ema is not None else dev_raw)
            self._par_t.append(now); self._par_v.append(dev)
            _frec = self.provider.live.get(self.under.future_security_id)
            _fl = _frec.get("ltp") if _frec else None
            _fut = float(_fl) if _fl else None
            pjt, pjv = _ds(list(self._par_t), list(self._par_v))
            parity = {
                "implied_fwd": implied_fwd, "fair": _fair, "future": _fut,
                "dev": dev, "spread": float(max(_fwds) - min(_fwds)) if len(_fwds) > 1 else 0.0,
                "history_t": pjt, "history_v": pjv,
            }

        # ── Gamma regime (Core badge + client-side ticker events). Summarizes the
        # dealer gamma structure already computed this cycle for the GEX-pane badge:
        # regime (total_gex>0 = dealers long gamma / dampening; <0 = short / amplifying),
        # the flip level, spot's side of it, and the nearest heavy-gamma wall. Flip-cross
        # EVENTS are derived client-side from flip_history + spot_history (same pattern as
        # the other structural-log events) -- no server emit here, so they don't touch the
        # alert-forward / force-record paths that key off newly-emitted thesis events.
        gamma_regime = None
        _tg = gex.get("total_gex")
        if _tg is not None and spot:
            _gk = gex.get("strikes") or []
            _gn = gex.get("net_gex") or []
            _wall = _wall_dist = None
            if _gk and _gn:
                _wi = int(np.argmax(np.abs(np.nan_to_num(np.asarray(_gn, dtype=float)))))
                _wall = float(_gk[_wi]); _wall_dist = abs(spot - _wall)
            gamma_regime = {
                "regime": "long" if _tg > 0 else "short",
                "total_gex": float(_tg),
                "flip": (float(flip) if flip is not None else None),
                "spot_vs_flip": (None if flip is None else ("above" if spot >= flip else "below")),
                "nearest_wall": _wall,
                "wall_dist": (float(_wall_dist) if _wall_dist is not None else None),
            }

        comp = {"dir": None, "label": None}   # proprietary direction signal not included in the open-source build

        payload = {
            "status": "ok",
            "ts": now,
            "underlying": snap.underlying,
            "expiry": snap.expiry,
            "spot": spot,
            "spot_history": {"t": st, "v": sv},
            "spot_ohlc": {"t": _ot, "o": _oo, "h": _oh, "l": _ol, "c": _oc},
            "snapshot_age_s": now - snap.ts,
            "gex": gex,
            "gex_flip": flip,
            "flip_history": flip_history,
            "dex": dex,
            "levels": levels,
            "iv_skew": skew_wire,
            "iv_gauge": iv_gauge,
            "oi_pressure": pressure,
            "net_oi": noi,
            "ewmaf": ewmaf,
            "order_flow": order_flow,
            "day_direction": day_dir,
            "market_state": market_state,
            "composite": comp,
            "vwap": (volume or {}).get("vwap"),
            "cvd": (volume or {}).get("cvd"),
            "straddle": straddle,
            "expected_move": expected_move,
            "parity": parity,
            "gamma_regime": gamma_regime,
            "oi_profile": oi_profile,
        }
        return _finite(payload)
