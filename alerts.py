"""Objective alert rules for QuantFlux -> Telegram.

Evaluated once per compute cycle from Engine._tick (live sessions only). Three
rules (surge approved 2026-06-16, replacing the whipsaw-prone Net-OI-vs-avg and
velocity-zero-cross crossovers — magnitude beats threshold-crossing):

  1. Net OI flow surge  - 3-min Net OI velocity spikes >= SURGE_Z (3) std-devs above
                          its ~30-min rolling norm. Bullish (puts building fast) /
                          bearish (calls). Magnitude-based, so it can't whipsaw the
                          way a threshold-cross does. 5-min cooldown per direction.
  2. Cum Net OI Flow zero-cross - cumulative integral of EWMAF crosses 0. Above =
                          put-side accumulating (BULLISH), below = BEARISH. The
                          integral is smooth and flips rarely, so it stays clean.
  3. Spot near static levels - within ALERT_WALL_PROXIMITY pts of Max Pain or an OI
                          wall (resistance OR support). 5-min cooldown per level.

FIDELITY: computed from the SAME downsampled history arrays the dashboard charts
draw (payload net_oi.history_* / ewmaf.history_*), so an alert reflects what's on
screen and self-corrects across a restart (recomputed from seeded history).

DISCIPLINE:
  * surge is magnitude-based (z-score) + cooldown -> no whipsaw by construction.
  * cum-flow cross uses sign-flip with a baseline (first obs never fires -> no
    restart spam).
  * 09:30 IST gate - no alerts before 09:30 (no pre-open noise; also covers warm-up).
  * runtime toggle - `runtime_on` (the dashboard 🔔 button) mutes without a restart.
    `enabled` is the hard gate (needs Telegram creds).

All labels are descriptive positioning reads (the dashboard's bullish/bearish
convention), NOT buy/sell calls.
"""
from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
_UNSET = object()
SURGE_VEL_WINDOW_S = 3 * 60     # velocity window for the surge detector (sharp jumps)
SURGE_STAT_WINDOW_S = 30 * 60   # rolling window for the velocity mean/std (the "norm")
SURGE_Z = 3.0                   # std-devs above the norm to call a surge
SURGE_MIN_SAMPLES = 12          # need this many velocity samples before firing


def _num(x):
    """Coerce to a finite float or None (payloads may carry None/NaN)."""
    try:
        f = float(x)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _lots(x):
    """Signed, compact lots formatter mirroring the dashboard readouts."""
    v = _num(x)
    if v is None:
        return "—"
    a, sign = abs(v), ("+" if x >= 0 else "-")
    if a >= 1e7:
        return f"{sign}{a/1e7:.2f}Cr"
    if a >= 1e5:
        return f"{sign}{a/1e5:.1f}L"
    if a >= 1e3:
        return f"{sign}{a/1e3:.0f}k"
    return f"{sign}{a:.0f}"


class AlertEngine:
    def __init__(self, notifier, *, enabled=True, cooldown_s=300.0,
                 wall_proximity=15.0, start_hhmm=(9, 30)):
        self.notifier = notifier
        self.enabled = bool(enabled) and getattr(notifier, "enabled", False)
        self.runtime_on = True              # the 🔔 toggle; engine restores persisted value
        self.cooldown_s = float(cooldown_s)
        self.wall_proximity = float(wall_proximity)
        self.start_hhmm = tuple(start_hhmm)
        self.log = True
        self._sides: dict[str, int] = {}    # last sign per crossover key
        self._within: dict[str, bool] = {}  # proximity-band state per level
        self._cooldown: dict[str, float] = {}

    @classmethod
    def from_config(cls, notifier, cfg):
        return cls(notifier,
                   enabled=getattr(cfg, "alerts_enabled", True),
                   cooldown_s=getattr(cfg, "alert_cooldown_seconds", 300.0),
                   wall_proximity=getattr(cfg, "alert_wall_proximity", 15.0))

    # ---- entry point -----------------------------------------------------
    def evaluate(self, payload: dict, new_events=None) -> None:
        if not self.enabled or not self.runtime_on:
            return
        if payload.get("status") != "ok":
            return
        ts = _num(payload.get("ts")) or 0.0
        if not self._after_start(ts):
            return
        spot = _num(payload.get("spot"))
        if spot is None:
            return
        self._flow_surge(ts, spot, payload.get("net_oi") or {})
        self._cum_flow(ts, spot, payload.get("ewmaf") or {})
        self._proximity(ts, spot, payload.get("levels") or {})

    # ---- rule 1: Net OI flow surge (z-score on short-window velocity) -----
    def _flow_surge(self, ts, spot, noi):
        t = noi.get("history_t") or []
        call = noi.get("history_call") or []
        put = noi.get("history_put") or []
        n = min(len(t), len(call), len(put))
        if n < 2:
            return
        net = []
        for i in range(n):
            c, p = _num(call[i]), _num(put[i])
            net.append((p - c) if (c is not None and p is not None) else None)
        # Net OI velocity (lots/min) over SURGE_VEL_WINDOW_S at each recent point.
        t_last = t[-1]
        vel = []
        for i in range(n):
            if net[i] is None or (t_last - t[i]) > SURGE_STAT_WINDOW_S:
                continue
            j = i
            while j > 0 and t[i] - t[j] < SURGE_VEL_WINDOW_S:
                j -= 1
            if j >= i or (t[i] - t[j]) < SURGE_VEL_WINDOW_S * 0.6 or net[j] is None:
                continue
            vel.append((net[i] - net[j]) / ((t[i] - t[j]) / 60.0))
        if len(vel) < SURGE_MIN_SAMPLES:
            return                              # warm-up
        v_now = vel[-1]
        mu = sum(vel) / len(vel)
        sd = (sum((x - mu) ** 2 for x in vel) / len(vel)) ** 0.5
        if sd <= 0:
            return
        z = (v_now - mu) / sd                   # how anomalous is the current burst
        if abs(z) < SURGE_Z:
            return
        up = v_now > 0
        head = ("🟢 <b>Net OI flow surge — BULLISH</b>\nputs building fast" if up
                else "🔴 <b>Net OI flow surge — BEARISH</b>\ncalls building fast")
        # Direction-specific cooldown key so a genuine opposite-side surge isn't
        # muted by a same-key cooldown.
        self._fire(ts, "surge_up" if up else "surge_down",
                   f"{head} · {_lots(v_now)} lots/min ({z:+.1f}σ) · spot {spot:,.0f}\n"
                   f"<i>{self._fmt(ts)} IST</i>")

    # ---- rule 2: cumulative Net OI flow zero-cross -----------------------
    def _cum_flow(self, ts, spot, ew):
        t = ew.get("history_t") or []
        v = ew.get("history_ewmaf") or []
        n = min(len(t), len(v))
        if n == 0:
            return
        cum = 0.0
        for i in range(n):
            val = _num(v[i])
            if val is not None:
                cum += val * ((t[i] - t[i - 1]) if i > 0 else 0)
        side = self._flip("cum_flow", cum)
        if side is None:
            return
        head = ("🟢 <b>Cum Net OI Flow crossed ABOVE 0 — BULLISH</b>\nput-side flow accumulating"
                if side > 0 else
                "🔴 <b>Cum Net OI Flow crossed BELOW 0 — BEARISH</b>\ncall-side flow accumulating")
        self._send(f"{head} · {_lots(cum)} lots · spot {spot:,.0f}\n"
                   f"<i>{self._fmt(ts)} IST</i>")

    # ---- rule 3: spot near static Max Pain / OI walls --------------------
    def _proximity(self, ts, spot, levels):
        items = []
        mp = _num(levels.get("max_pain"))
        if mp is not None:
            items.append(("maxpain", mp, "📌", "Max Pain", None))
        for strike, oi in (levels.get("resistance") or []):
            items.append((f"res:{strike}", _num(strike), "🧱", "resistance", _num(oi)))
        for strike, oi in (levels.get("support") or []):
            items.append((f"sup:{strike}", _num(strike), "🧱", "support", _num(oi)))
        for key, lvl, emoji, label, oi in items:
            if lvl is None:
                continue
            within = abs(spot - lvl) <= self.wall_proximity
            prev = self._within.get(key)
            self._within[key] = within
            if within and prev is False:        # just entered the band (not first-seen)
                oitxt = f" · {oi/1e5:.1f}L OI" if oi else ""
                self._fire(ts, key,
                           f"{emoji} <b>Spot nearing {label} {lvl:,.0f}</b>\n"
                           f"spot {spot:,.0f} · {abs(spot-lvl):.0f} pts away{oitxt}\n"
                           f"<i>{self._fmt(ts)} IST</i>")

    # ---- helpers ---------------------------------------------------------
    def _flip(self, key, value):
        """Fire once when `value`'s sign flips vs the last non-zero sign. Returns
        +1 (crossed up) / -1 (crossed down) on a fire, else None. First obs only
        baselines. No cooldown -- crossovers are discrete (per user)."""
        v = _num(value)
        if v is None or v == 0:
            return None
        s = 1 if v > 0 else -1
        prev = self._sides.get(key, _UNSET)
        self._sides[key] = s
        if prev is _UNSET or prev == s:
            return None
        if self.log:
            print(f"[alert] {key} flip -> {'+' if s > 0 else '-'} @ {self._fmt(0)}")
        return s

    def _send(self, text):
        self.notifier.send(text)

    def _fire(self, ts, key, text):
        """Cooldown-gated send (proximity only)."""
        if ts - self._cooldown.get(key, -1e18) < self.cooldown_s:
            return
        self._cooldown[key] = ts
        self.notifier.send(text)
        if self.log:
            print(f"[alert] {key} @ {self._fmt(ts)}")

    def _after_start(self, ts):
        try:
            dt = datetime.fromtimestamp(float(ts), IST)
            return (dt.hour, dt.minute) >= self.start_hhmm
        except Exception:
            return True

    @staticmethod
    def _fmt(ts):
        try:
            return datetime.fromtimestamp(float(ts), IST).strftime("%H:%M:%S")
        except Exception:
            return "--:--:--"
