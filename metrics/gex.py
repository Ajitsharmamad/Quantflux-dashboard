"""Gamma Exposure (GEX) and the gamma flip (zero-gamma) point.

Dealer-positioning convention (the widely used SqueezeMetrics one): dealers are
assumed long call gamma and short put gamma. Per strike, in notional terms for a
1% move of spot:

    GEX_i = (gamma_call_i * OI_call_i - gamma_put_i * OI_put_i) * S^2 * 0.01 * mult

Total GEX > 0  -> dealers long gamma -> they trade against moves (vol-dampening).
Total GEX < 0  -> dealers short gamma -> they trade with moves (vol-amplifying).

The flip point is the spot level where total GEX crosses zero. Because gamma
itself depends on spot, we *reprice* every strike's gamma across a grid of
hypothetical spots and find the zero crossing — not a static interpolation.
"""
from __future__ import annotations

import numpy as np

from . import black_scholes as bs

ONE_PCT = 0.01


def gex_by_strike(strikes, ce_oi, pe_oi, ce_gamma, pe_gamma, spot, multiplier=1.0):
    strikes = np.asarray(strikes, dtype=float)
    ce_oi = np.asarray(ce_oi, dtype=float)
    pe_oi = np.asarray(pe_oi, dtype=float)
    ce_gamma = np.nan_to_num(np.asarray(ce_gamma, dtype=float))
    pe_gamma = np.nan_to_num(np.asarray(pe_gamma, dtype=float))

    scale = (spot ** 2) * ONE_PCT * multiplier
    call_gex = ce_gamma * ce_oi * scale
    put_gex = pe_gamma * pe_oi * scale
    net = call_gex - put_gex  # signed dealer GEX per strike

    return {
        "strikes": strikes.tolist(),
        "call_gex": call_gex.tolist(),
        "put_gex": put_gex.tolist(),
        "net_gex": net.tolist(),
        "total_gex": float(np.sum(net)),
        "total_call_gex": float(np.sum(call_gex)),
        "total_put_gex": float(np.sum(put_gex)),
    }


def _total_gex_at(spot, strikes, ce_oi, pe_oi, ce_iv, pe_iv, T, r, q, multiplier):
    g_ce = bs.gamma(spot, strikes, T, ce_iv, r, q)
    g_pe = bs.gamma(spot, strikes, T, pe_iv, r, q)
    scale = (spot ** 2) * ONE_PCT * multiplier
    return np.sum((g_ce * ce_oi - g_pe * pe_oi)) * scale


def gamma_flip_point(strikes, ce_oi, pe_oi, ce_iv, pe_iv, spot, T, r=0.0, q=0.0,
                     multiplier=1.0, lo_frac=0.90, hi_frac=1.10, n=400):
    """Find the spot level where total signed GEX = 0.

    Returns (flip_spot or None, profile) where profile is the GEX(S) curve for
    plotting. If multiple crossings exist we return the one nearest current spot.
    """
    strikes = np.asarray(strikes, dtype=float)
    ce_oi = np.asarray(ce_oi, dtype=float)
    pe_oi = np.asarray(pe_oi, dtype=float)
    ce_iv = np.nan_to_num(np.asarray(ce_iv, dtype=float), nan=0.0)
    pe_iv = np.nan_to_num(np.asarray(pe_iv, dtype=float), nan=0.0)

    grid = np.linspace(spot * lo_frac, spot * hi_frac, n)
    # Vectorize over the grid: gamma matrix [n_grid, n_strikes].
    S = grid[:, None]
    g_ce = bs.gamma(S, strikes[None, :], T, ce_iv[None, :], r, q)
    g_pe = bs.gamma(S, strikes[None, :], T, pe_iv[None, :], r, q)
    scale = (grid ** 2) * ONE_PCT * multiplier
    totals = (np.nansum(g_ce * ce_oi[None, :] - g_pe * pe_oi[None, :], axis=1)) * scale

    profile = {"spots": grid.tolist(), "gex": totals.tolist()}

    sign = np.sign(totals)
    cross = np.where(np.diff(sign) != 0)[0]
    if cross.size == 0:
        return None, profile

    flips = []
    for i in cross:
        x0, x1 = grid[i], grid[i + 1]
        y0, y1 = totals[i], totals[i + 1]
        if y1 == y0:
            flips.append(x0)
        else:
            flips.append(x0 - y0 * (x1 - x0) / (y1 - y0))  # linear interp to zero
    flips = np.array(flips)
    nearest = flips[np.argmin(np.abs(flips - spot))]
    return float(nearest), profile
