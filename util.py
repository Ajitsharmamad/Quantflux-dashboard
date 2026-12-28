"""Small shared helpers."""
from __future__ import annotations

from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
YEAR_SECONDS = 365.0 * 24.0 * 3600.0
# Indian index/option settlement is 15:30 IST on expiry day.
EXPIRY_TIME = dtime(15, 30)

# NSE regular session (does not account for trading holidays).
MARKET_OPEN = dtime(9, 15)
MARKET_CLOSE = dtime(15, 30)


def is_market_open(now: datetime | None = None) -> bool:
    """True during the NSE regular session (Mon-Fri, 09:15-15:30 IST).

    Note: weekday-only; trading holidays are not handled. If the feed delivers no
    data the session still no-ops gracefully, so a holiday just means an idle day.
    """
    now = datetime.now(IST) if now is None else now.astimezone(IST)
    if now.weekday() >= 5:  # Sat/Sun
        return False
    return MARKET_OPEN <= now.time() <= MARKET_CLOSE


def time_to_expiry_years(expiry: str, now: datetime | None = None) -> float:
    """Years to 15:30 IST on the expiry date. Floored to a tiny positive number."""
    now = datetime.now(IST) if now is None else now.astimezone(IST)
    y, m, d = (int(x) for x in expiry.split("-"))
    exp_dt = datetime(y, m, d, EXPIRY_TIME.hour, EXPIRY_TIME.minute, tzinfo=IST)
    secs = (exp_dt - now).total_seconds()
    return max(secs, 60.0) / YEAR_SECONDS  # floor at 1 minute to keep gamma finite
