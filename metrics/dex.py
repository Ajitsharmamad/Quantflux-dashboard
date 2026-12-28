"""Dealer Delta Exposure (DEX) — the directional sibling of GEX.

GEX tells you how hard dealers will fight directional moves (their gamma
intensity). DEX tells you which direction dealers are ALREADY exposed and
what hedging flow they'll need at the margin.

Derivation (option buyers vs dealers):
  - Option BUYERS hold positive delta from calls (delta > 0) and negative
    delta from puts (delta < 0).
  - DEALERS hold the opposite: -OI × delta per strike.
  - Aggregate dealer delta (shares-equivalent):
       D_dealer = lot × ( Σ OI_put × |δ_put| - Σ OI_call × δ_call )

Sign convention on this metric: BULLISH-POSITIVE (matches the rest of the
dashboard — Day Bias, RR25, OFI, SOI). We flip the dealer-perspective sign:

       DEX_bullish = lot × ( Σ OI_call × δ_call + Σ OI_put × δ_put )      # δ_put < 0

  Positive DEX  -> dealers are NET SHORT delta. On a rally, they need to
                   BUY to hedge -> forced bullish flow at the margin.
  Negative DEX  -> dealers are NET LONG delta. On a decline, they need to
                   SELL to hedge -> forced bearish flow at the margin.

Units: INR per 1% spot move (same scaling pattern as GEX). The UI divides
by 1e12 for Lk Cr display.

Per-strike profile is returned but currently the dashboard only plots the
total time series. The per-strike arrays are kept available for future
panes (e.g. a "where is dealer delta concentrated" overlay on the chain).
"""
from __future__ import annotations

import numpy as np

ONE_PCT = 0.01


def dex_by_strike(strikes, ce_oi, pe_oi, ce_delta, pe_delta, spot, multiplier=1.0):
    """Compute per-strike DEX in INR per 1% spot move, bullish-positive.

    Inputs (all np arrays of equal length):
      strikes   - strike prices
      ce_oi     - call open interest, contracts
      pe_oi     - put open interest, contracts
      ce_delta  - call delta (positive, 0..1)
      pe_delta  - put delta (negative, -1..0)
      spot      - underlying spot, INR
      multiplier - lot size (e.g. 75 for NIFTY)

    Returns dict with per-strike arrays and totals. Bullish-positive
    convention on net_dex / total_dex.
    """
    strikes = np.asarray(strikes, dtype=float)
    ce_oi = np.asarray(ce_oi, dtype=float)
    pe_oi = np.asarray(pe_oi, dtype=float)
    ce_delta = np.nan_to_num(np.asarray(ce_delta, dtype=float))
    pe_delta = np.nan_to_num(np.asarray(pe_delta, dtype=float))

    # INR cash impact per 1% spot move per unit-of-(OI × delta).
    scale = spot * ONE_PCT * multiplier
    call_dex = ce_oi * ce_delta * scale   # positive  (δ_c > 0)
    put_dex = pe_oi * pe_delta * scale    # negative  (δ_p < 0)
    net = call_dex + put_dex              # bullish-positive net

    return {
        "strikes": strikes.tolist(),
        "call_dex": call_dex.tolist(),
        "put_dex": put_dex.tolist(),
        "net_dex": net.tolist(),
        "total_dex": float(np.sum(net)),
        "total_call_dex": float(np.sum(call_dex)),
        "total_put_dex": float(np.sum(put_dex)),
    }
