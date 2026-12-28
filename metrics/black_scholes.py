"""Vectorized Black-Scholes Greeks and implied-vol inversion.

All functions accept numpy arrays. Gamma is identical for calls and puts at the
same strike/vol, but we keep per-side IV from Dhan so each side uses its own vol.
"""
from __future__ import annotations

import numpy as np

SQRT_2PI = np.sqrt(2.0 * np.pi)


def _norm_pdf(x: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * x * x) / SQRT_2PI


_ERF = np.frompyfunc(__import__("math").erf, 1, 1)


def _cdf(x: np.ndarray) -> np.ndarray:
    out = 0.5 * (1.0 + _ERF(np.asarray(x, dtype=float) / np.sqrt(2.0)))
    return np.asarray(out, dtype=float)


def d1(S, K, T, sigma, r=0.0, q=0.0):
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = sigma * np.sqrt(T)
        out = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / denom
    return out


def gamma(S, K, T, sigma, r=0.0, q=0.0):
    """dGamma/dS^2 per unit of underlying. Same for call and put."""
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    _d1 = d1(S, K, T, sigma, r, q)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.exp(-q * T) * _norm_pdf(_d1) / (S * sigma * np.sqrt(T))
    return np.where(np.isfinite(g), g, 0.0)


def vega(S, K, T, sigma, r=0.0, q=0.0):
    """dPrice/dVol (per 1.0 change in vol, i.e. per 100 vol points)."""
    S = np.asarray(S, dtype=float)
    T = np.asarray(T, dtype=float)
    _d1 = d1(S, K, T, sigma, r, q)
    v = S * np.exp(-q * T) * _norm_pdf(_d1) * np.sqrt(T)
    return np.where(np.isfinite(v), v, 0.0)


def bs_price(S, K, T, sigma, r=0.0, q=0.0, is_call=True):
    S = np.asarray(S, dtype=float)
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    _d1 = d1(S, K, T, sigma, r, q)
    _d2 = _d1 - sigma * np.sqrt(T)
    disc_r = np.exp(-r * T)
    disc_q = np.exp(-q * T)
    if is_call:
        px = S * disc_q * _cdf(_d1) - K * disc_r * _cdf(_d2)
    else:
        px = K * disc_r * _cdf(-_d2) - S * disc_q * _cdf(-_d1)
    return px


def implied_vol(price, S, K, T, r=0.0, q=0.0, is_call=True,
                lo=1e-3, hi=5.0, tol=1e-4, iters=60):
    """Bisection IV solver. Robust (no Newton blow-ups), vectorized.

    Returns NaN where price is below intrinsic / non-invertible.
    """
    price = np.asarray(price, dtype=float)
    K = np.asarray(K, dtype=float)
    lo_arr = np.full(price.shape, lo, dtype=float)
    hi_arr = np.full(price.shape, hi, dtype=float)
    for _ in range(iters):
        mid = 0.5 * (lo_arr + hi_arr)
        diff = bs_price(S, K, T, mid, r, q, is_call) - price
        hi_arr = np.where(diff > 0, mid, hi_arr)
        lo_arr = np.where(diff <= 0, mid, lo_arr)
    iv = 0.5 * (lo_arr + hi_arr)
    bad = ~np.isfinite(price) | (price <= 0) | (np.abs(iv - hi) < tol) | (np.abs(iv - lo) < tol)
    iv = np.where(bad, np.nan, iv)
    return iv
