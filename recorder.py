"""Record-forward history: append metric snapshots to per-day JSONL files.

Layout: recordings/{UNDERLYING}/{YYYY-MM-DD}.jsonl  (one JSON payload per line).
Lets the calendar replay any day we were running. Days before recording began
simply have no file.
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime
from pathlib import Path

from util import IST

ROOT = Path(__file__).parent / "recordings"
_lock = threading.Lock()


def _day_file(underlying: str, date: str) -> Path:
    return ROOT / underlying.upper() / f"{date}.jsonl"


def _slim(payload: dict) -> dict:
    """Strip the cumulative history arrays before persisting. They grow every cycle
    (quadratic on disk); replay rebuilds them from the per-frame scalars instead."""
    p = dict(payload)
    p.pop("spot_history", None)
    # spot_ohlc is the whole day's 1-min candles rebuilt into EVERY frame (~8.5KB and
    # growing) -- pure quadratic bloat. Closed-day replay rebuilds it in _reconstruct_closed
    # from the per-frame spot scalar, and the live chart draws candles from /api/index_ohlc,
    # so nothing needs the persisted per-frame copy.
    p.pop("spot_ohlc", None)
    # market_state carries the two-axis regime read. Its trajectory arrays
    # (history_t/history_v in each block) grow every cycle -> quadratic bloat, so
    # we DON'T persist those. But the per-frame SCALARS (direction score/label,
    # volatility label) are constant-size and now back the Direction column in the
    # time-series table (and quant backfill), so keep a slim copy. Closed-day
    # reconstruct still regenerates the full block (trajectories + lock) for the gauge.
    ms = p.get("market_state")
    if isinstance(ms, dict):
        _d = ms.get("direction") or {}
        _v = ms.get("volatility") or {}
        p["market_state"] = {
            "direction": {"score": _d.get("score"), "label": _d.get("label")},
            "volatility": {"label": _v.get("label")},
        }
    else:
        p.pop("market_state", None)
    for key, drops in (("vwap", ("history_t", "history_price", "history_vwap", "history_sigma")),
                       ("cvd", ("history_t", "history_v")),
                       ("oi_pressure", ("history_t", "history_v")),
                       ("net_oi", ("history_t", "history_call", "history_put", "events")),
                       ("ewmaf", ("history_t", "history_ewmaf", "history_net_oi")),
                       ("gex", ("history_t", "history_v")),
                       ("dex", ("history_t", "history_v")),
                       # flip_history is top-level (not nested under gex) because it
                       # was conceptually independent; strip its t/v arrays here
                       # to keep per-frame size constant. Replay rebuilds from each
                       # frame's gex_flip scalar in _reconstruct_closed.
                       ("flip_history", ("t", "v")),
                       # parity's dev trajectory (history_t/v) is ~22.8KB/frame of whole-day
                       # bloat; keep only the per-frame scalars (dev/implied_fwd/fair/...).
                       # _reconstruct_closed rebuilds the trajectory from each frame's `dev`.
                       ("parity", ("history_t", "history_v")),
                       ("order_flow", ("history_t", "history_net",
                                       "history_call", "history_put",
                                       "ofi_history_t", "ofi_history_net",
                                       "ofi_history_call", "ofi_history_put")),
                       ("day_direction", ("morning_history",))):
        if isinstance(p.get(key), dict):
            p[key] = {k: v for k, v in p[key].items() if k not in drops}
    return p


def record(payload: dict) -> None:
    if payload.get("status") != "ok":
        return
    date = datetime.fromtimestamp(payload["ts"], IST).strftime("%Y-%m-%d")
    path = _day_file(payload["underlying"], date)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(_slim(payload), separators=(",", ":"))
    with _lock:
        with path.open("a") as f:
            f.write(line + "\n")


_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def available_dates(underlying: str) -> list[str]:
    """Return only YYYY-MM-DD-named files. Excludes sidecar logs (pulse_log etc.)
    that share the folder so the engine never tries to seed from non-frame data."""
    folder = ROOT / underlying.upper()
    if not folder.exists():
        return []
    return sorted(p.stem for p in folder.glob("*.jsonl") if _DATE_RE.match(p.stem))


def load_day(underlying: str, date: str) -> list[dict]:
    path = _day_file(underlying, date)
    if not path.exists():
        return []
    frames = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    frames.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return frames
