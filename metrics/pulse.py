"""Shadow-mode Pulse logger: 30pt-move detector that writes firings to disk.

Built from the empirical findings on 3 days of recordings (separately
documented). The 4 sub-scores are the metrics that best separated UP from
DOWN moves in that analysis:

  net_oi_slope_3min        -- 3-min slope of (put_oi - call_oi)
  ewmaf_level              -- absolute EWMAF (level, not change)
  gex_accel (60s vs 120s)  -- last-60s slope of total GEX minus prior-120s
  call_oi_accel            -- last-60s slope of total call OI minus prior-120s

A 'firing' is recorded when >= MIN_AGREE of the 4 sub-scores agree on
direction (each above SUB_THRESHOLD in magnitude). Firings are appended to
recordings/{UNDERLYING}/pulse_log.jsonl for later backtest. Cooldown prevents
spam.

NOT shown in the UI -- this is data collection only until backtested.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path

# Empirically-derived scales (from the 30pt-move analysis). Tanh saturates
# at +/-1 when the metric reaches roughly the "strong move" magnitude observed.
DOI_SCALE        = 50_000.0   # net_oi change rate, per minute
EWMAF_SCALE      = 4_000.0    # ewmaf level
GEX_ACCEL_SCALE  = 4.0e10     # gex (last-60s slope minus prior-120s)
CALL_ACCEL_SCALE = 20_000.0   # call_oi acceleration

# Firing rules.
SUB_THRESHOLD = 0.20
MIN_AGREE     = 3
COOLDOWN_S    = 60.0

WINDOW_S = 180.0     # rolling buffer span -- 3 min of frames


def _safe(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def _tanh(x):
    try:
        return math.tanh(float(x))
    except (TypeError, ValueError):
        return 0.0


def _slope_per_min(buf):
    """Least-squares slope of (ts, value) pairs, returned in per-minute units."""
    n = len(buf)
    if n < 2:
        return 0.0
    tm = sum(t for t, _ in buf) / n
    vm = sum(v for _, v in buf) / n
    num = den = 0.0
    for t, v in buf:
        dt = t - tm
        num += dt * (v - vm)
        den += dt * dt
    if den <= 0:
        return 0.0
    return (num / den) * 60.0


def _window(buf, now, t_lo, t_hi):
    """Return the slice of buf where t in [now - t_hi, now - t_lo)."""
    return [(t, v) for t, v in buf if t_lo <= now - t < t_hi]


class PulseScorer:
    def __init__(self, log_path: Path):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._noi: deque[tuple[float, float]] = deque()
        self._gex: deque[tuple[float, float]] = deque()
        self._call: deque[tuple[float, float]] = deque()
        self._last_fire = {"bullish": 0.0, "bearish": 0.0}

    def reset(self) -> None:
        self._noi.clear()
        self._gex.clear()
        self._call.clear()
        self._last_fire = {"bullish": 0.0, "bearish": 0.0}

    @staticmethod
    def _evict(buf: deque, now: float) -> None:
        cutoff = now - WINDOW_S
        while buf and buf[0][0] < cutoff:
            buf.popleft()

    def update(self, *, ts, spot, net_oi, total_gex, total_call_oi, ewmaf) -> dict | None:
        """Update buffers, compute sub-scores, log a firing if rules are met."""
        # 1. Append to per-metric buffers.
        for buf, val in ((self._noi, net_oi),
                         (self._gex, total_gex),
                         (self._call, total_call_oi)):
            v = _safe(val)
            if v is not None:
                buf.append((ts, v))
                self._evict(buf, ts)

        # Need enough data for slope + acceleration.
        if len(self._noi) < 4 or len(self._gex) < 4:
            return None

        # 2. Sub-scores.
        # net_oi 3-min slope (primary leading signal from the analysis)
        s_noi = _tanh(_slope_per_min(self._noi) / DOI_SCALE)

        # EWMAF *level* (the analysis showed level matters, not the slope)
        e = _safe(ewmaf)
        s_ewmaf = _tanh(e / EWMAF_SCALE) if e is not None else 0.0

        # GEX acceleration: last-60s minus prior 60-180s, sign inverted
        # (dropping-faster GEX = bullish per the analysis).
        gex_recent = _window(self._gex, ts, 0.0, 60.0)
        gex_prior  = _window(self._gex, ts, 60.0, 180.0)
        gex_accel  = _slope_per_min(gex_recent) - _slope_per_min(gex_prior)
        s_gex = _tanh(-gex_accel / GEX_ACCEL_SCALE)

        # call_oi acceleration: same pattern, also sign-inverted.
        call_recent = _window(self._call, ts, 0.0, 60.0)
        call_prior  = _window(self._call, ts, 60.0, 180.0)
        call_accel  = _slope_per_min(call_recent) - _slope_per_min(call_prior)
        s_call = _tanh(-call_accel / CALL_ACCEL_SCALE)

        subs = {
            "net_oi_slope": s_noi,
            "ewmaf":        s_ewmaf,
            "gex_accel":    s_gex,
            "call_accel":   s_call,
        }

        # 3. Agreement count.
        significant = [v for v in subs.values() if abs(v) >= SUB_THRESHOLD]
        bull = sum(1 for v in significant if v > 0)
        bear = sum(1 for v in significant if v < 0)
        pulse = sum(subs.values()) / len(subs)

        # 4. Firing rules + cooldown.
        fired = None
        if bull >= MIN_AGREE and bull > bear and ts - self._last_fire["bullish"] >= COOLDOWN_S:
            fired = "bullish"
            self._last_fire["bullish"] = ts
        elif bear >= MIN_AGREE and bear > bull and ts - self._last_fire["bearish"] >= COOLDOWN_S:
            fired = "bearish"
            self._last_fire["bearish"] = ts

        if fired:
            count = max(bull, bear)
            strength = "strong" if count == 4 else ("medium" if abs(pulse) >= 0.40 else "weak")
            self._log({
                "ts": ts, "spot": spot, "direction": fired,
                "strength": strength, "count": count, "pulse": pulse, "sub": subs,
            })

        return {"pulse": pulse, "sub": subs, "bull": bull, "bear": bear, "fired": fired}

    def _log(self, event: dict) -> None:
        try:
            with self.log_path.open("a") as f:
                f.write(json.dumps(event, separators=(",", ":")) + "\n")
        except Exception as e:
            print(f"[pulse] log error: {e}")
