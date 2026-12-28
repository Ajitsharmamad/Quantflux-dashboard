"""Net OI and Put/Call Ratio, total and per-strike."""
from __future__ import annotations

import numpy as np


def net_oi(strikes, ce_oi, pe_oi):
    strikes = np.asarray(strikes, dtype=float)
    ce_oi = np.asarray(ce_oi, dtype=float)
    pe_oi = np.asarray(pe_oi, dtype=float)

    total_call = float(np.sum(ce_oi))
    total_put = float(np.sum(pe_oi))
    per_strike = (pe_oi - ce_oi)  # put-minus-call, bullish-positive

    max_call_idx = int(np.argmax(ce_oi)) if ce_oi.size else 0
    max_put_idx = int(np.argmax(pe_oi)) if pe_oi.size else 0

    return {
        "strikes": strikes.tolist(),
        "call_oi": ce_oi.tolist(),
        "put_oi": pe_oi.tolist(),
        "net_oi_per_strike": per_strike.tolist(),
        "total_call_oi": total_call,
        "total_put_oi": total_put,
        "net_oi": total_put - total_call,
        "pcr": (total_put / total_call) if total_call > 0 else float("nan"),
        "max_call_oi_strike": float(strikes[max_call_idx]) if strikes.size else None,
        "max_put_oi_strike": float(strikes[max_put_idx]) if strikes.size else None,
    }
