"""IV skew across strikes.

Produces the raw smile (call/put IV per strike), an ATM reference, and two
summary numbers institutions watch:
  - skew_slope: OLS slope of IV vs log-moneyness (per +1.0 log-moneyness).
                Negative slope = classic equity-index put skew.
  - risk_reversal_25d: IV(25-delta call) - IV(25-delta put), interpolated.
                       SIGN CONVENTION: positive = bullish positioning
                       (call IV richer than put IV; market paying up for
                       upside). Indian indices structurally show negative
                       RR25; spikes toward zero or positive are a flag.

Also exports IVAnomalyDetector: spots single-strike IVs that deviate from
the local smile fit (a block trade, a large hedger, or just a stale quote).
Fires as a thesis event so the operator gets a toast when one happens,
without needing to watch a chart.
"""
from __future__ import annotations

import numpy as np


def _interp_at_delta(deltas, ivs, target_abs_delta):
    """Interpolate IV at a target |delta| along a monotonic-ish delta axis."""
    mask = np.isfinite(deltas) & np.isfinite(ivs)
    d = np.abs(deltas[mask])
    v = ivs[mask]
    if d.size < 2:
        return float("nan")
    order = np.argsort(d)
    d, v = d[order], v[order]
    if target_abs_delta < d[0] or target_abs_delta > d[-1]:
        return float("nan")
    return float(np.interp(target_abs_delta, d, v))


def iv_skew(strikes, ce_iv, pe_iv, spot, ce_delta=None, pe_delta=None):
    strikes = np.asarray(strikes, dtype=float)
    ce_iv = np.asarray(ce_iv, dtype=float)
    pe_iv = np.asarray(pe_iv, dtype=float)

    atm_idx = int(np.argmin(np.abs(strikes - spot)))
    atm_iv = float(np.nanmean([ce_iv[atm_idx], pe_iv[atm_idx]]))

    # Build a single "OTM smile": puts below spot, calls above spot.
    otm_iv = np.where(strikes <= spot, pe_iv, ce_iv)
    log_m = np.log(strikes / spot)

    m = np.isfinite(log_m) & np.isfinite(otm_iv)
    skew_slope = float("nan")
    if m.sum() >= 2:
        skew_slope = float(np.polyfit(log_m[m], otm_iv[m], 1)[0])

    rr25 = float("nan")
    if ce_delta is not None and pe_delta is not None:
        ce_delta = np.asarray(ce_delta, dtype=float)
        pe_delta = np.asarray(pe_delta, dtype=float)
        iv_put_25 = _interp_at_delta(pe_delta, pe_iv, 0.25)
        iv_call_25 = _interp_at_delta(ce_delta, ce_iv, 0.25)
        # Bullish-positive: call IV richer than put IV => upside vol bid.
        rr25 = iv_call_25 - iv_put_25

    return {
        "strikes": strikes.tolist(),
        "call_iv": ce_iv.tolist(),
        "put_iv": pe_iv.tolist(),
        "otm_smile": otm_iv.tolist(),
        "atm_strike": float(strikes[atm_idx]),
        "atm_iv": atm_iv,
        "skew_slope": skew_slope,
        "risk_reversal_25d": rr25,
    }


# ---- IV anomaly detector --------------------------------------------------

# Detection knobs. Tuned for "noticeable but not noisy" on intraday cadence.
_ANOM_WINDOW       = 10     # ATM ± strikes considered (gives ~10-11 OTM strikes/side
                            # for LOO room; smaller windows over-absorb anomalies)
_ANOM_Z_THRESHOLD  = 3.0    # |z| > this counts as anomalous
_ANOM_PERSIST      = 2      # consecutive cycles flagged before firing
_ANOM_DEDUP_S      = 300    # don't re-emit same (strike, side, direction) within 5 min
_ANOM_MIN_POINTS   = 4      # min strikes for the LOO fit (3-param quad + 1 DoF)
# Floor on residual sigma. If the quadratic fit is essentially perfect
# (sigma below this), z-scores would blow up on float noise; treat as
# "no anomaly possible". 0.1 vol pts is well below the level a real
# anomaly would produce -- 3sigma at this floor is still tiny (0.3 vol pts),
# so a meaningful single-strike shift will easily exceed the threshold
# once sigma rises into realistic territory.
_ANOM_MIN_SIGMA    = 0.001
# Floor on IV: anything below this is treated as a degenerate quote (deep
# ITM with vanished extrinsic, illiquid wing, or just zero). 1 vol pt floor
# is well below any plausible real IV (NIFTY ATM is typically 10-25%, even
# crash days don't push wings below ~5%).
_ANOM_MIN_IV       = 0.01


def _quadratic_residual_z(log_m: np.ndarray, iv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out quadratic-fit residuals + z-scores per strike.

    For each strike k, fit IV ≈ a + b·log_m + c·log_m² on the OTHER strikes,
    predict at strike k, compute residual = iv[k] - fitted_k. This keeps the
    candidate anomaly from biasing its own fit -- the fundamental flaw of
    plain residual-from-global-fit detection on small samples (the polynomial
    bends toward any outlier and partially absorbs it, suppressing z-scores).

    sigma is the std of LOO residuals across valid points, floored so a
    near-perfect smile doesn't yield giant z-scores on numeric dust.
    Invalid strikes (NaN, sub-floor IV) get z=0 and are excluded from the fit.
    """
    mask = np.isfinite(log_m) & np.isfinite(iv) & (iv > _ANOM_MIN_IV)
    if mask.sum() < _ANOM_MIN_POINTS + 1:   # need >= MIN_POINTS for the FIT plus 1 to test
        return np.zeros_like(iv), np.zeros_like(iv)
    n = len(iv)
    resid = np.zeros(n)
    valid_idx = np.where(mask)[0]
    for k in valid_idx:
        # Fit on all valid points except k.
        sub = mask.copy()
        sub[k] = False
        if sub.sum() < _ANOM_MIN_POINTS:
            continue
        try:
            coefs = np.polyfit(log_m[sub], iv[sub], 2)
        except (np.linalg.LinAlgError, ValueError):
            continue
        fitted_k = np.polyval(coefs, log_m[k])
        resid[k] = iv[k] - fitted_k
    # MAD-based sigma: median absolute deviation, scaled to be Gaussian-
    # equivalent to std. Robust against one or two outliers in the residual
    # population -- which is exactly the scenario we're trying to detect.
    # std() would have its sigma inflated by the very anomaly we want to flag,
    # crushing its own z-score; MAD is unaffected by a single large residual.
    valid_resid = resid[mask]
    med = float(np.median(valid_resid))
    mad = float(np.median(np.abs(valid_resid - med)))
    sigma = 1.4826 * mad
    if sigma < _ANOM_MIN_SIGMA:
        return resid, np.zeros_like(iv)
    z = (resid - med) / sigma
    z[~mask] = 0.0
    return resid, z


class IVAnomalyDetector:
    """Flags single strikes whose IV deviates >3σ from the quadratic smile fit.

    Runs per compute cycle. Two filters dampen noise: (1) require the same
    (strike, side, direction) to be flagged in N consecutive cycles before
    firing, (2) dedup the same fired event for 5 minutes. Returns a list of
    event dicts shaped like DayDirectionScorer thesis events so engine can
    merge them into the same UI ticker.
    """

    def __init__(self) -> None:
        # (strike, side, direction) -> consecutive flagged-cycle count.
        self._streak: dict[tuple[float, str, str], int] = {}
        # Same key -> ts of last emission, for dedup.
        self._last_emit: dict[tuple[float, str, str], float] = {}

    def reset(self) -> None:
        self.__init__()

    def detect(self, *, ts: float, strikes: np.ndarray, ce_iv: np.ndarray,
               pe_iv: np.ndarray, spot: float, atm_idx: int) -> list[dict]:
        strikes = np.asarray(strikes, dtype=float)
        ce_iv = np.asarray(ce_iv, dtype=float)
        pe_iv = np.asarray(pe_iv, dtype=float)
        n = len(strikes)
        lo = max(0, atm_idx - _ANOM_WINDOW)
        hi = min(n, atm_idx + _ANOM_WINDOW + 1)
        if hi - lo < _ANOM_MIN_POINTS:
            return []

        window_strikes = strikes[lo:hi]
        log_m = np.log(window_strikes / spot)
        events: list[dict] = []
        currently_flagged: set[tuple[float, str, str]] = set()

        # OTM-only per side: ITM IV is unreliable (extrinsic vanishes, quotes
        # widen). Use OTM calls (strike >= spot) and OTM puts (strike <= spot).
        # This both improves the smile fit (consistent option side) and avoids
        # flagging deep-ITM "anomalies" that are really just bad IV computations.
        for side, iv_arr in (("call", ce_iv[lo:hi]), ("put", pe_iv[lo:hi])):
            otm_mask = (window_strikes >= spot) if side == "call" else (window_strikes <= spot)
            if otm_mask.sum() < _ANOM_MIN_POINTS:
                continue
            _, z_otm = _quadratic_residual_z(log_m[otm_mask], iv_arr[otm_mask])
            # Map z back to the full window indices so the loop below can use
            # the same strike-lookup arithmetic. Non-OTM strikes get z=0.
            z = np.zeros_like(iv_arr)
            z[otm_mask] = z_otm
            for j, zj in enumerate(z):
                if not np.isfinite(zj) or abs(zj) < _ANOM_Z_THRESHOLD:
                    continue
                strike = float(strikes[lo + j])
                direction = "rich" if zj > 0 else "cheap"
                key = (strike, side, direction)
                currently_flagged.add(key)
                streak = self._streak.get(key, 0) + 1
                self._streak[key] = streak
                if streak < _ANOM_PERSIST:
                    continue
                last = self._last_emit.get(key, 0.0)
                if ts - last < _ANOM_DEDUP_S:
                    continue
                self._last_emit[key] = ts
                iv_pct = float(iv_arr[j]) * 100
                tone = ("aggressive premium" if direction == "rich"
                        else "supply hitting" if side == "call"
                        else "supply hitting")
                msg = (f"{side.title()} {int(strike)} IV {abs(zj):.1f}σ "
                       f"{'above' if direction == 'rich' else 'below'} smile "
                       f"({iv_pct:.1f}%) — {tone}")
                events.append({
                    "ts": ts,
                    "kind": f"iv_anomaly_{side}_{direction}",
                    "msg": msg,
                    "strike": strike,
                    "side": side,
                    "direction": direction,
                    "z": float(zj),
                    "iv": float(iv_arr[j]),
                })

        # Reset streaks for any key that wasn't flagged this cycle (so a single
        # gap breaks the persistence run -- only sustained anomalies fire).
        for key in list(self._streak.keys()):
            if key not in currently_flagged:
                del self._streak[key]

        return events
