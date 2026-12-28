"""OI pressure: per-strike buildup classification + an aggregate directional score.

Per strike & side we classify the day's OI change against the option price change:
  price up + OI up   -> Long Buildup     (fresh longs, conviction up)
  price down + OI up -> Short Buildup     (fresh shorts, conviction down)
  price up + OI down -> Short Covering
  price down + OI down -> Long Unwinding

Aggregate pressure in [-1, 1] weights call OI (resistance) against put OI
(support) with a Gaussian centered on spot — strikes near the money matter most.
  pressure > 0  -> put-heavy near spot -> support / upward pressure
  pressure < 0  -> call-heavy near spot -> resistance / downward pressure
"""
from __future__ import annotations

import numpy as np


def _classify(d_oi, d_price):
    if d_oi > 0 and d_price > 0:
        return "long_buildup"
    if d_oi > 0 and d_price < 0:
        return "short_buildup"
    if d_oi < 0 and d_price > 0:
        return "short_covering"
    if d_oi < 0 and d_price < 0:
        return "long_unwinding"
    return "neutral"


def oi_pressure(strikes, ce_oi, pe_oi, ce_prev_oi, pe_prev_oi,
                ce_last, pe_last, ce_prev_close, pe_prev_close,
                spot, atm_band_frac=0.03):
    strikes = np.asarray(strikes, dtype=float)
    ce_oi = np.asarray(ce_oi, dtype=float)
    pe_oi = np.asarray(pe_oi, dtype=float)

    d_ce_oi = ce_oi - np.asarray(ce_prev_oi, dtype=float)
    d_pe_oi = pe_oi - np.asarray(pe_prev_oi, dtype=float)
    d_ce_px = np.asarray(ce_last, dtype=float) - np.asarray(ce_prev_close, dtype=float)
    d_pe_px = np.asarray(pe_last, dtype=float) - np.asarray(pe_prev_close, dtype=float)

    ce_state = [_classify(o, p) for o, p in zip(d_ce_oi, d_ce_px)]
    pe_state = [_classify(o, p) for o, p in zip(d_pe_oi, d_pe_px)]

    # Gaussian weights centered on spot; sigma scaled to the chain width.
    sigma = max(spot * atm_band_frac, 1e-9)
    w = np.exp(-0.5 * ((strikes - spot) / sigma) ** 2)

    wput = float(np.sum(pe_oi * w))
    wcall = float(np.sum(ce_oi * w))
    denom = wput + wcall
    pressure = (wput - wcall) / denom if denom > 0 else 0.0

    return {
        "strikes": strikes.tolist(),
        "ce_doi": d_ce_oi.tolist(),
        "pe_doi": d_pe_oi.tolist(),
        "ce_state": ce_state,
        "pe_state": pe_state,
        "weighted_call_oi": wcall,
        "weighted_put_oi": wput,
        "pressure": float(pressure),
    }
