"""Runtime configuration loaded from environment (.env)."""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

# macOS python.org builds often can't find system CAs, which breaks the wss:// feed
# (SSL: CERTIFICATE_VERIFY_FAILED). Point TLS at certifi's bundle before any connect.
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("SSL_CERT_DIR", os.path.dirname(certifi.where()))
except Exception:
    pass


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _b(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Config:
    client_id: str = os.getenv("DHAN_CLIENT_ID", "")
    access_token: str = os.getenv("DHAN_ACCESS_TOKEN", "")
    default_underlying: str = os.getenv("DEFAULT_UNDERLYING", "NIFTY").upper()
    risk_free_rate: float = _f("RISK_FREE_RATE", 0.065)
    dividend_yield: float = _f("DIVIDEND_YIELD", 0.0)
    # REST option-chain refresh (IV/Greeks). MUST stay >= 3 (Dhan limit 1 req/3s).
    greeks_refresh_seconds: float = _f("GREEKS_REFRESH_SECONDS", 5.0)
    # Compute + browser push cadence. Drives latency; can be sub-second since it only
    # reads the live WebSocket store (no REST call). Set small for tick-level feel.
    update_interval_seconds: float = _f("UPDATE_INTERVAL_SECONDS", 1.0)
    ewmaf_halflife_seconds: float = _f("EWMAF_HALFLIFE_SECONDS", 60)
    record_enabled: bool = _b("RECORD_ENABLED", True)
    # How often snapshots are written to disk (independent of push rate, to stay lean).
    record_interval_seconds: float = _f("RECORD_INTERVAL_SECONDS", 30)
    expiry_count: int = int(_f("EXPIRY_COUNT", 2))
    # Strikes each side of ATM for the per-strike charts and the live feed
    # subscription. Aggregates (PCR, totals, flip) still use the full chain.
    strike_window: int = int(_f("STRIKE_WINDOW", 20))
    simulate: bool = _b("SIMULATE", False)
    # ---- Telegram alerts (all optional; alerts are a no-op without both keys) ----
    telegram_bot_token: str = os.getenv("TELEGRAM_BOT_TOKEN", "")
    telegram_chat_id: str = os.getenv("TELEGRAM_CHAT_ID", "")
    alerts_enabled: bool = _b("ALERTS_ENABLED", True)
    # Min seconds between two fires of the SAME alert key (level-oscillation guard).
    alert_cooldown_seconds: float = _f("ALERT_COOLDOWN_SECONDS", 300)
    alert_pcr_high: float = _f("ALERT_PCR_HIGH", 1.3)
    alert_pcr_low: float = _f("ALERT_PCR_LOW", 0.7)
    # Spot must come within this many points of an OI wall to alert.
    alert_wall_proximity: float = _f("ALERT_WALL_PROXIMITY", 15)
    # Optional user spot levels to watch, comma-separated, e.g. "23800,24000".
    alert_levels: str = os.getenv("ALERT_LEVELS", "")


CONFIG = Config()
