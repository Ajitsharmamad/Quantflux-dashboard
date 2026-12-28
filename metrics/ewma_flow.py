"""EWMAF - Exponentially Weighted Moving Average of OI Flow.

Flow is the change in net OI between updates, where
    net_oi = total_put_oi - total_call_oi      (bullish-positive convention).

We smooth the *flow rate* (ΔnetOI per second) with a time-decayed EWMA so that
irregular tick spacing is handled correctly:
    alpha = 1 - exp(-dt / tau),   tau = halflife / ln(2)
    ewmaf = alpha * flow_rate + (1 - alpha) * ewmaf_prev

Rising EWMAF = net put OI building faster than call OI (bullish flow); falling =
the reverse. State is held across updates; a rolling history feeds the chart.
"""
from __future__ import annotations

import math
import time
from collections import deque


class EWMAFlow:
    def __init__(self, halflife_seconds: float = 60.0, history: int = 600):
        self.tau = max(halflife_seconds, 1e-6) / math.log(2.0)
        self.ewmaf: float | None = None
        self.prev_net_oi: float | None = None
        self.prev_ts: float | None = None
        self.hist_t: deque[float] = deque(maxlen=history)
        self.hist_v: deque[float] = deque(maxlen=history)

    def update(self, net_oi: float, ts: float | None = None) -> dict:
        ts = time.time() if ts is None else ts
        if self.prev_net_oi is None:
            self.prev_net_oi = net_oi
            self.prev_ts = ts
            self.ewmaf = 0.0
        else:
            dt = max(ts - self.prev_ts, 1e-6)
            flow_rate = (net_oi - self.prev_net_oi) / dt
            alpha = 1.0 - math.exp(-dt / self.tau)
            self.ewmaf = alpha * flow_rate + (1.0 - alpha) * self.ewmaf
            self.prev_net_oi = net_oi
            self.prev_ts = ts

        self.hist_t.append(ts)
        self.hist_v.append(self.ewmaf)
        return {
            "ewmaf": self.ewmaf,
            "net_oi": net_oi,
            "history_t": list(self.hist_t),
            "history_ewmaf": list(self.hist_v),
        }
