"""MarketState -- the two-axis daily read that replaces the single Day Bias line.

Two independent, separately-validated questions, each shown over time:

  VOLATILITY  (will NIFTY trend or pin today?)
      Driven by realized-vs-implied move: realized 30-min vol divided by the
      ATM-IV-implied 30-min move. Both inputs are validated forward-vol
      predictors (realized-vol clustering IC +0.35; ATM IV +0.16, right sign).
      The ratio auto-adjusts for NIFTY's variance-risk-premium (IV structurally
      richer than realized), so bands come from the ratio's own distribution
      (terciles over 8 recorded days): <0.48 Sideways, 0.48-0.67 Choppy, >0.67
      Volatile. |GEX| / gamma-flip are shown as DESCRIPTIVE context only -- the
      confound check showed their *sign* does not predict vol in-sample, so they
      are not weighted into the score (revisit as data accumulates).

  DIRECTION  (bullish / neutral / bearish?)
      Order flow (OFI, responsive) blended with a single contrarian positioning
      factor. The backtest showed OI positioning (Net OI / PCR / Pressure -- one
      collinear factor, r~0.95) has significant NEGATIVE forward IC (t=-4.2), so
      it enters with a flipped sign. EWMAF and gamma are excluded (~zero IC).
      Light smoothing so it tracks intraday shifts (the old Day Bias double-EMA'd
      itself into a sloth bear -- this does not).

Both axes lock a verdict at 09:45 IST and hold it as a reference line while the
live read keeps moving, so divergence from the morning call is visible. Weights
are conservative (equal-weight within an axis), not fit to 8 days; confidence is
shown explicitly and is honestly Low when signals are thin or disagree.
"""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

VERDICT_TIME = dtime(9, 45)     # earlier lock than the old 10:15 -- more effective
CLOSE_TIME   = dtime(15, 15)

# --- Volatility axis ---------------------------------------------------------
# Trading-time fractions: NSE ~6.25h/day, 252 days/yr.
IMP_30M = math.sqrt(0.5 / (6.25 * 252))    # 30-min implied-move multiplier  (~0.0178)
IMP_DAY = math.sqrt(1.0 / 252)             # full-day implied-move multiplier (~0.0630)
RV_WINDOW_S    = 1800.0                     # 30-min trailing realized-vol window
RV_MIN_SAMPLES = 30
VOL_BAND_LOW   = 0.48                       # ratio < => Sideways   (data tercile)
VOL_BAND_HIGH  = 0.67                       # ratio > => Volatile   (data tercile)
TAU_VOL        = 120.0                      # vol score EMA (slower -- it's a regime)

# --- Direction axis ----------------------------------------------------------
TAU_DIR     = 75.0                          # direction EMA (light -- must stay responsive)
DIR_NEUTRAL = 0.15                          # |dir| < => Neutral
DIR_STRONG  = 0.45                          # |dir| >= => Strong
W_FLOW      = 0.50
W_POSN      = 0.50                           # contrarian (sign flipped at use)

CONV_LO = 0.40
CONV_HI = 0.70
STEP_S  = 60.0                               # trajectory step cadence


def _safe(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def _ema_alpha(dt, tau):
    if tau <= 0 or dt <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _ist_time(ts):
    return datetime.fromtimestamp(ts, IST).time()


def _clamp(v, a, b):
    return max(a, min(b, v))


class _Welford:
    """Causal running mean/std -- each read uses only data seen so far."""
    __slots__ = ("n", "mean", "M2")

    def __init__(self):
        self.n = 0; self.mean = 0.0; self.M2 = 0.0

    def push(self, x):
        if x is None or not math.isfinite(x):
            return
        self.n += 1
        d = x - self.mean
        self.mean += d / self.n
        self.M2 += d * (x - self.mean)

    @property
    def std(self):
        return math.sqrt(self.M2 / (self.n - 1)) if self.n > 1 else 0.0


def vol_label(ratio):
    if ratio is None:
        return "—"
    if ratio < VOL_BAND_LOW:
        return "Sideways"
    if ratio > VOL_BAND_HIGH:
        return "Volatile"
    return "Choppy"


def direction_label(score):
    if score is None or abs(score) < DIR_NEUTRAL:
        return "Neutral"
    side = "Bullish" if score > 0 else "Bearish"
    return f"{'Strong' if abs(score) >= DIR_STRONG else 'Weak'} {side}"


def conviction_label(c):
    if c is None or c < CONV_LO:
        return "Low"
    return "Medium" if c < CONV_HI else "High"


class MarketStateScorer:
    def __init__(self) -> None:
        self._spot_hist: deque[tuple[float, float]] = deque()   # (ts, spot) trailing window
        self._last_ts: float | None = None
        # causal normalizers for the direction axis
        self._z_ofi = _Welford()
        self._z_netoi = _Welford()
        # smoothed scores
        self._vol_ema: float | None = None
        self._dir_ema: float | None = None
        # trajectories (for the two time-series panes)
        self._t: deque[float] = deque(maxlen=900)
        self._vol_v: deque[float] = deque(maxlen=900)
        self._dir_v: deque[float] = deque(maxlen=900)
        self._last_step: float | None = None
        # 09:45 locked verdicts
        self._locked = False
        self._lock_ts: float | None = None
        self._vol_lock: dict | None = None
        self._dir_lock: dict | None = None

    def reset(self) -> None:
        self.__init__()

    # ---- volatility ---------------------------------------------------------
    def _realized_30m(self, ts, spot):
        self._spot_hist.append((ts, spot))
        cut = ts - RV_WINDOW_S
        while self._spot_hist and self._spot_hist[0][0] < cut:
            self._spot_hist.popleft()
        if len(self._spot_hist) < RV_MIN_SAMPLES:
            return None
        acc = 0.0
        prev = None
        for _, s in self._spot_hist:
            if prev is not None and prev > 0 and s > 0:
                acc += math.log(s / prev) ** 2
            prev = s
        return math.sqrt(acc) * spot      # realized 30-min move in points

    def _volatility(self, ts, spot, atm_iv, total_gex, flip):
        iv = _safe(atm_iv)
        realized = self._realized_30m(ts, spot)
        implied = spot * iv * IMP_30M if (iv and iv > 0) else None
        ratio = (realized / implied) if (realized is not None and implied) else None

        exp_move_pts = spot * iv * IMP_DAY if (iv and iv > 0) else None
        exp_move_pct = (exp_move_pts / spot * 100.0) if exp_move_pts else None

        g = _safe(total_gex)
        gamma_regime = ("short" if g < 0 else "long") if g is not None else None
        f = _safe(flip)
        spot_vs_flip = ("below" if spot < f else "above") if f is not None else None

        # data-sufficiency + decisiveness -> confidence
        suff = _clamp(len(self._spot_hist) / RV_MIN_SAMPLES, 0.0, 1.0)
        if ratio is None:
            return dict(score=None, label="—", expected_move_pts=exp_move_pts,
                        expected_move_pct=exp_move_pct, gamma_regime=gamma_regime,
                        spot_vs_flip=spot_vs_flip, confidence=0.0,
                        confidence_label="Low", ratio=None)
        mid = (VOL_BAND_LOW + VOL_BAND_HIGH) / 2.0
        decisive = _clamp(abs(ratio - mid) / 0.25, 0.0, 1.0)
        conf = _clamp(suff * (0.45 + 0.55 * decisive), 0.0, 1.0)
        return dict(score=ratio, label=vol_label(ratio),
                    expected_move_pts=exp_move_pts, expected_move_pct=exp_move_pct,
                    gamma_regime=gamma_regime, spot_vs_flip=spot_vs_flip,
                    confidence=conf, confidence_label=conviction_label(conf),
                    ratio=ratio)

    # ---- direction (flow: cumulative line + velocity lean) ------------------
    def _direction(self, net_ofi, cum_net_ofi):
        """The pane shows CUMULATIVE net order flow (CVD-style, smooth); the
        soft directional lean is the normalized VELOCITY (the recent flow rate
        = 5-min windowed net OFI). Flow is the only correct-signed independent
        directional signal we found; positioning was dropped (collinear + weak).
        """
        self._z_ofi.push(_safe(net_ofi))
        vel = _safe(net_ofi) or 0.0                  # velocity proxy: 5-min net flow
        cum = _safe(cum_net_ofi) or 0.0              # cumulative net flow (the CVD line)

        lean = 0.0
        if self._z_ofi.std > 0:
            lean = math.tanh(vel / (1.5 * self._z_ofi.std))
        lean = _clamp(lean, -1, 1)

        # confidence: velocity magnitude, penalised while the flow history is thin.
        thin = 0.6 if self._z_ofi.n < 5 else 1.0
        conf = _clamp(abs(lean) * 1.6, 0.0, 1.0) * thin
        return lean, conf, vel, cum

    # ---- main tick ----------------------------------------------------------
    def update(self, *, ts, spot, atm_iv, total_gex, flip,
               net_ofi, cum_net_ofi):
        s = _safe(spot)
        if s is None:
            return {"state": "warming_up"}
        dt = (ts - self._last_ts) if self._last_ts is not None else 1.0
        self._last_ts = ts

        vol = self._volatility(ts, s, atm_iv, total_gex, flip)
        dir_raw, dir_conf, vel, cum = self._direction(net_ofi, cum_net_ofi)

        # smooth: vol slower, the directional LEAN light/responsive. The
        # cumulative flow line is inherently smooth (an integral) -- no EMA.
        if vol["ratio"] is not None:
            self._vol_ema = vol["ratio"] if self._vol_ema is None \
                else _ema_alpha(dt, TAU_VOL) * vol["ratio"] + (1 - _ema_alpha(dt, TAU_VOL)) * self._vol_ema
        self._dir_ema = dir_raw if self._dir_ema is None \
            else _ema_alpha(dt, TAU_DIR) * dir_raw + (1 - _ema_alpha(dt, TAU_DIR)) * self._dir_ema

        vscore = self._vol_ema
        dscore = self._dir_ema     # the soft directional lean

        # trajectory steps (~1/min). The direction pane plots CUMULATIVE flow.
        if self._last_step is None or ts - self._last_step >= STEP_S:
            self._last_step = ts
            self._t.append(ts)
            self._vol_v.append(vscore)
            self._dir_v.append(cum)

        # lock verdicts at 09:45 IST
        if not self._locked and _ist_time(ts) >= VERDICT_TIME:
            self._locked = True
            self._lock_ts = ts
            self._vol_lock = {"score": vscore, "label": vol_label(vscore),
                              "confidence_label": vol["confidence_label"]}
            self._dir_lock = {"score": dscore, "label": direction_label(dscore),
                              "cum": cum, "confidence_label": conviction_label(dir_conf)}

        state = "warming_up" if not self._locked else \
                ("closing" if _ist_time(ts) >= CLOSE_TIME else "verdict")

        vol_block = {
            **vol, "score": vscore, "label": vol_label(vscore),
            "locked": self._vol_lock,
            "history_t": list(self._t), "history_v": list(self._vol_v),
        }
        dir_block = {
            "score": dscore, "label": direction_label(dscore),
            "confidence": dir_conf, "confidence_label": conviction_label(dir_conf),
            "velocity": vel, "cumulative": cum, "locked": self._dir_lock,
            "history_t": list(self._t), "history_v": list(self._dir_v),
        }
        return {
            "state": state,
            "lock_ts": self._lock_ts,
            "volatility": vol_block,
            "direction": dir_block,
            "unified": self._unify(vol_block, dir_block),
        }

    @staticmethod
    def _unify(vol, dir_):
        vlab, dlab = vol["label"], dir_["label"]
        vword = {"Sideways": "Range-bound", "Choppy": "Choppy",
                 "Volatile": "Volatile", "—": "Forming"}.get(vlab, vlab)
        if dlab == "Neutral":
            dword = "no clear directional lean"
        else:
            dword = dlab.replace("Weak ", "mild ").replace("Strong ", "").lower() + " lean"
        overall = min(vol.get("confidence", 0.0), dir_.get("confidence", 0.0))
        return {
            "verdict": f"{vword} day, {dword}",
            "cell": {"vol": vlab, "dir": dlab},
            "confidence": overall,
            "confidence_label": conviction_label(overall),
        }
