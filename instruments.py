"""Underlying definitions for Dhan index option chains.

security_id / segment values are Dhan's. lot_size is only used for the *absolute*
scale of GEX (notional). The GEX flip point and curve shape are invariant to any
positive scalar, so an out-of-date lot size never moves the zero-gamma level.
"""
from __future__ import annotations

import csv
import datetime
import io
import os
from dataclasses import dataclass, replace

# Dhan exchange-segment strings (match option_chain `under_exchange_segment`
# and the WebSocket feed segment field).
SEG_IDX = "IDX_I"
SEG_FNO = "NSE_FNO"
SEG_BSE_FNO = "BSE_FNO"   # BSE derivatives (SENSEX / BANKEX options)


@dataclass(frozen=True)
class Underlying:
    name: str
    security_id: int
    segment: str  # segment of the underlying spot (IDX_I for all indices)
    lot_size: int
    # Front-month FUTIDX security_id for real traded volume / VWAP + CVD. The index
    # itself doesn't trade, so volume is computed on the future. ROLLS MONTHLY.
    # 0 = no future configured -> Volume Analysis panes stay idle.
    future_security_id: int = 0
    # Exchange segment the OPTIONS trade on. NSE indices -> NSE_FNO; SENSEX/BANKEX
    # -> BSE_FNO. Used for the option-chain REST + the option feed subscription.
    opt_segment: str = SEG_FNO
    # Exchange segment the FUTURE trades on (NIFTY -> NSE_FNO; SENSEX -> BSE_FNO).
    fut_segment: str = SEG_FNO


# Lot sizes per NSE's rebaseline effective 2026-01-01 (NIFTY 75->65, BANKNIFTY 35->30).
# NSE revises these periodically; re-check on contract-spec changes. Lot size only
# scales absolute GEX — the flip point and curve shape are invariant to it.
#
# future_security_id is the FRONT-MONTH NIFTY future and ROLLS MONTHLY.
#   NIFTY-Jun2026-FUT = 62329 (expires 2026-06-30). Refresh at each monthly roll
#   from Dhan's scrip master (FUTIDX, UNDERLYING_SYMBOL=NIFTY, nearest expiry).
#   TODO: auto-resolve the front month at session open instead of hardcoding.
UNDERLYINGS: dict[str, Underlying] = {
    "NIFTY": Underlying("NIFTY", 13, SEG_IDX, 65, future_security_id=62329),
    # BANKNIFTY: NSE index (id 25), options on NSE_FNO, lot 30, strikes @100, MONTHLY expiry
    # only (NSE scrapped weeklies Nov-2024). future = front-month BANKNIFTY FUTIDX (id 61088,
    # exp 2026-07-28) for VWAP/CVD; auto-rolls monthly via refresh_front_futures.
    "BANKNIFTY": Underlying("BANKNIFTY", 25, SEG_IDX, 30, future_security_id=61088),
    "FINNIFTY": Underlying("FINNIFTY", 27, SEG_IDX, 65),
    # SENSEX: BSE index (id 51, IDX_I), options on BSE_FNO, lot 20, strikes @100.
    # Future = SENSEX-Jun2026-FUT (BSE_FNO, id 1105863, expiry 2026-06-25) for VWAP/CVD.
    # ROLLS MONTHLY -- refresh from the scrip master (FUTIDX, sym SENSEX-<mon><yr>-FUT;
    # NOT the SENSEX50-* contracts, which are a different index).
    "SENSEX": Underlying("SENSEX", 51, SEG_IDX, 20, future_security_id=1105863,
                         opt_segment=SEG_BSE_FNO, fut_segment=SEG_BSE_FNO),
}


def get_underlying(name: str) -> Underlying:
    key = name.strip().upper()
    if key not in UNDERLYINGS:
        raise KeyError(f"Unknown underlying {name!r}. Known: {list(UNDERLYINGS)}")
    return UNDERLYINGS[key]


# --- Front-month future auto-resolution (so the monthly roll is automatic) -----------
# The index itself doesn't trade, so VWAP/CVD ride the front-month FUTIDX, whose
# security_id rolls every month. Rather than hardcode it (and silently break each roll),
# resolve it at startup from Dhan's public scrip master. Layered fallback: today's disk
# cache -> fresh download -> stale cache -> the hardcoded id. Never worse than before.
_SCRIP_URL = "https://images.dhan.co/api-data/api-scrip-master-detailed.csv"
_SCRIP_CACHE = "data/scrip_master.csv"


def _load_scrip_csv(timeout: int = 30) -> str | None:
    try:                                            # reuse today's cache if present
        if os.path.exists(_SCRIP_CACHE):
            mday = datetime.date.fromtimestamp(os.path.getmtime(_SCRIP_CACHE))
            if mday == datetime.date.today():
                with open(_SCRIP_CACHE, encoding="utf-8", errors="replace") as f:
                    return f.read()
    except Exception:
        pass
    try:                                            # fresh download -> cache it. httpx (not
        import httpx                                 # urllib) so it uses certifi's CA bundle
        r = httpx.get(_SCRIP_URL, timeout=timeout, follow_redirects=True)  # -- macOS python
        r.raise_for_status()                         # urllib hits SSL CERT_VERIFY_FAILED.
        text = r.text
        try:
            os.makedirs(os.path.dirname(_SCRIP_CACHE), exist_ok=True)
            with open(_SCRIP_CACHE, "w", encoding="utf-8") as f:
                f.write(text)
        except Exception:
            pass
        return text
    except Exception:                               # offline -> any stale cache we have
        try:
            with open(_SCRIP_CACHE, encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception:
            return None


def refresh_front_futures(log=print) -> None:
    """Point each configured underlying's future_security_id at the nearest non-expired
    FUTIDX from the scrip master. Keeps the hardcoded id if resolution fails."""
    text = _load_scrip_csv()
    if not text:
        log("[instruments] scrip master unavailable; keeping hardcoded future ids")
        return
    today = datetime.date.today().isoformat()
    futs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    try:                                            # collect FUTIDX rows once
        for row in csv.DictReader(io.StringIO(text)):
            if row.get("INSTRUMENT") != "FUTIDX":
                continue
            exp = (row.get("SM_EXPIRY_DATE") or "")[:10]
            sid = row.get("SECURITY_ID")
            if exp and sid:
                futs.setdefault((row.get("UNDERLYING_SYMBOL"), row.get("EXCH_ID")), []).append((exp, sid))
    except Exception as e:
        log(f"[instruments] scrip master parse error: {e}")
        return
    for name, u in list(UNDERLYINGS.items()):
        if not u.future_security_id:
            continue
        exch = "BSE" if u.fut_segment == SEG_BSE_FNO else "NSE"
        # exact UNDERLYING_SYMBOL match excludes look-alikes (SENSEX50, NIFTYNXT50, ...)
        cands = sorted((e, s) for (e, s) in futs.get((u.name, exch), []) if e >= today)
        if not cands:
            log(f"[instruments] {name}: no front future found; keeping {u.future_security_id}")
            continue
        try:
            sid = int(float(cands[0][1]))
        except (TypeError, ValueError):
            continue
        if sid != u.future_security_id:
            UNDERLYINGS[name] = replace(u, future_security_id=sid)
            log(f"[instruments] {name} front future {u.future_security_id} -> {sid} (exp {cands[0][0]})")
        else:
            log(f"[instruments] {name} front future {sid} (exp {cands[0][0]}, unchanged)")
