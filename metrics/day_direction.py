"""Day-direction scorer: one structural bias read per day, locked at 10:15 IST.

Replaces SignalScorer's role in the SIGNAL pane. Use case: take a directional
position at 10:15, hold through 15:15. Vocabulary is conviction-based -- no
buy/sell or position-sizing words.

Bias label (from |score|):     <0.15 -> Sideways
                            0.15-0.40 -> Weak Bullish/Bearish
                                >=0.40 -> Strong Bullish/Bearish

Conviction label (from input agreement):     <0.40 -> Low
                                          0.40-0.70 -> Medium
                                              >=0.70 -> High

Sub-blocs (sum to bias):
  Structure (40%):  spot vs flip  +  flip migration since open
  Flow      (35%):  cumulative net-OI build since session open
  Regime    (25%):  total dealer GEX sign+magnitude

Display states:
  warming_up   before 10:15 IST          UI shows the pane faded
  verdict      10:15-15:15 IST           bias is locked, sub-readouts visible
  closing      after 15:15 IST           hold-through-close advisory
"""
from __future__ import annotations

import math
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

VERDICT_TIME = dtime(10, 15)
CLOSE_TIME   = dtime(15, 15)

# EMA time constants (seconds) for live inputs. A day-direction read should be
# slow -- 5 minutes is enough to kill boundary whip while still letting genuine
# structural shifts come through within a 10-20 minute span.
TAU_FLIP  = 300.0
TAU_GEX   = 300.0
TAU_SCORE = 300.0

# Bias-label thresholds (on signed score in [-1, +1]).
SIDEWAYS_HI = 0.15
STRONG_LO   = 0.40

# Conviction-label thresholds (on [0, 1]).
CONVICTION_LO = 0.40
CONVICTION_HI = 0.70

# Bloc weights.
W_STRUCTURE = 0.40
W_FLOW      = 0.35
W_REGIME    = 0.25

# Scales for tanh saturation. Educated defaults; refine after live use.
FLIP_DELTA_SCALE     = 80.0      # ~80pt flip migration since open is "strong"
FIRSTHOUR_FLOW_SCALE = 1.0e6     # ~1M cumulative net-OI build is "strong"
GEX_SCALE            = 1.0e12

# Thesis-monitor thresholds.
FLIP_BREACH_PTS = 50.0
FLOW_RETRACE    = 0.30           # 30% retrace from morning peak
EVENT_DEDUP_S   = 1800           # don't re-emit same event type within 30 min


def _safe(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


def _tanh(x):
    try:
        return math.tanh(float(x))
    except (TypeError, ValueError):
        return 0.0


def _ema_alpha(dt, tau):
    if tau <= 0 or dt <= 0:
        return 1.0
    return 1.0 - math.exp(-dt / tau)


def _ist_time(ts):
    return datetime.fromtimestamp(ts, IST).time()


def bias_label(score):
    if score is None or abs(score) < SIDEWAYS_HI:
        return "Sideways"
    sign = "Bullish" if score > 0 else "Bearish"
    strength = "Strong" if abs(score) >= STRONG_LO else "Weak"
    return f"{strength} {sign}"


def conviction_label(c):
    if c is None or c < CONVICTION_LO:
        return "Low"
    if c < CONVICTION_HI:
        return "Medium"
    return "High"


class DayDirectionScorer:
    def __init__(self) -> None:
        self._open_spot: float | None = None
        self._open_flip: float | None = None
        self._open_gex:  float | None = None
        self._open_net_oi: float | None = None
        # EMAs of live inputs (smooth boundary whip near GEX/flip zero crossings).
        self._flip_ema:  float | None = None
        self._gex_ema:   float | None = None
        self._score_ema: float | None = None
        self._last_ts:   float | None = None
        self._morning: list[dict] = []   # stepped {ts, score, conviction, subs} per minute
        self._last_step_ts: float | None = None
        self._verdict_locked = False
        self._verdict: dict | None = None
        self._peak_flow_abs: float = 0.0
        self._thesis_events: list[dict] = []
        # Track the live bias/conviction labels so we can emit ticker entries
        # whenever they change. These read off the live (current) score, not
        # the locked verdict -- letting the operator see when conditions shift.
        self._last_bias_label: str | None = None
        self._last_conviction_label: str | None = None

    def reset(self) -> None:
        self.__init__()

    def seed_session_open(self, *, spot, flip, total_gex, net_oi) -> None:
        """Set the session-open snapshot from a recorded first-of-day frame, so
        a mid-day restart or expiry switch reads Flow against the true 9:15
        baseline rather than the moment-of-restart values."""
        if _safe(spot) is not None:
            self._open_spot = spot
            self._open_flip = _safe(flip)
            self._open_gex  = _safe(total_gex)
            self._open_net_oi = _safe(net_oi)

    def _compute_subs(self, spot, flip, total_gex, net_oi):
        # Structure: spot relative to flip, plus how flip has migrated since open.
        struct_terms = []
        s, f = _safe(spot), _safe(flip)
        if s and f:
            struct_terms.append(_tanh((s - f) / s * 40.0))
        of = _safe(self._open_flip)
        if of is not None and f is not None:
            struct_terms.append(_tanh((f - of) / FLIP_DELTA_SCALE))
        structure = sum(struct_terms) / len(struct_terms) if struct_terms else 0.0

        # Flow: cumulative net-OI build since session open. Bullish-positive.
        flow = 0.0
        n_open = _safe(self._open_net_oi)
        n_now  = _safe(net_oi)
        if n_open is not None and n_now is not None:
            flow = _tanh((n_now - n_open) / FIRSTHOUR_FLOW_SCALE)

        # Regime: total dealer gamma posture.
        regime = 0.0
        g = _safe(total_gex)
        if g is not None:
            regime = _tanh(g / GEX_SCALE)

        return {"structure": structure, "flow": flow, "regime": regime}

    @staticmethod
    def _combine(subs):
        """Weighted bias + conviction. Conviction blends magnitude with coherence
        (how aligned the three sub-blocs are -- |mean| / mean(|.|))."""
        values = [subs["structure"], subs["flow"], subs["regime"]]
        weights = [W_STRUCTURE, W_FLOW, W_REGIME]
        score = sum(w * v for w, v in zip(weights, values))
        m_abs = sum(abs(v) for v in values) / len(values)
        coherence = abs(score) / max(m_abs, 1e-6)
        coherence = min(coherence, 1.0)
        conviction = min(1.0, abs(score) * 1.8) * coherence
        return score, conviction

    def update(self, *, ts, spot, flip, total_gex, net_oi):
        """Called each compute tick. Returns the day_direction payload dict."""
        t_ist = _ist_time(ts)
        dt = (ts - self._last_ts) if self._last_ts is not None else 1.0
        self._last_ts = ts

        # Capture session-open snapshot on first valid tick.
        if self._open_spot is None and _safe(spot) is not None:
            self._open_spot   = spot
            self._open_flip   = _safe(flip)
            self._open_gex    = _safe(total_gex)
            self._open_net_oi = _safe(net_oi)

        # EMA-smooth the noisy live inputs (flip and total_gex). The boundary
        # whip near GEX/flip zero crossings was the v1 volatility cause.
        f_raw = _safe(flip)
        if f_raw is not None:
            if self._flip_ema is None:
                self._flip_ema = f_raw
            else:
                a = _ema_alpha(dt, TAU_FLIP)
                self._flip_ema = a * f_raw + (1 - a) * self._flip_ema
        g_raw = _safe(total_gex)
        if g_raw is not None:
            if self._gex_ema is None:
                self._gex_ema = g_raw
            else:
                a = _ema_alpha(dt, TAU_GEX)
                self._gex_ema = a * g_raw + (1 - a) * self._gex_ema

        subs = self._compute_subs(spot, self._flip_ema, self._gex_ema, net_oi)
        raw_score, conviction = self._combine(subs)

        # Smooth the final score so the chart shows a slow read, not minute-by-
        # minute wobble. Verdict at 10:15 uses the smoothed score too.
        if self._score_ema is None:
            self._score_ema = raw_score
        else:
            a = _ema_alpha(dt, TAU_SCORE)
            self._score_ema = a * raw_score + (1 - a) * self._score_ema
        score = self._score_ema

        # Step the trajectory every ~minute.
        if self._last_step_ts is None or ts - self._last_step_ts >= 60.0:
            self._last_step_ts = ts
            self._morning.append({"ts": ts, "score": score,
                                  "conviction": conviction, "subs": dict(subs)})

        # Track peak morning flow magnitude (for thesis-monitor reversals).
        if not self._verdict_locked:
            self._peak_flow_abs = max(self._peak_flow_abs, abs(subs["flow"]))

        # Lock verdict on first tick at or after 10:15 IST.
        if not self._verdict_locked and t_ist >= VERDICT_TIME:
            self._verdict_locked = True
            self._verdict = {"ts": ts, "score": score, "conviction": conviction,
                             "subs": dict(subs)}

        if self._verdict_locked:
            # Use the smoothed flip for thesis detection so a single noisy tick
            # can't false-fire the flip-migration alert.
            self._monitor_thesis(ts, subs, self._flip_ema)

        # Bias-shift and conviction-shift events. Emitted whenever the LIVE
        # label (derived from the smoothed current score) changes, so the
        # ticker shows "when did the read move from Weak to Strong" etc.
        # Kind includes the new label so each transition can fire once per
        # EVENT_DEDUP_S window without blocking the reverse transition.
        cur_bias = bias_label(score)
        cur_conv = conviction_label(conviction)
        if self._last_bias_label is None:
            self._last_bias_label = cur_bias
        elif cur_bias != self._last_bias_label:
            self._emit(ts, f"bias_{cur_bias.replace(' ', '_')}",
                       f"bias shifted to {cur_bias} (was {self._last_bias_label})",
                       dedup=False)
            self._last_bias_label = cur_bias
        if self._last_conviction_label is None:
            self._last_conviction_label = cur_conv
        elif cur_conv != self._last_conviction_label:
            self._emit(ts, f"conv_{cur_conv}",
                       f"conviction shifted to {cur_conv} (was {self._last_conviction_label})",
                       dedup=False)
            self._last_conviction_label = cur_conv

        # Decide state and what to display.
        if not self._verdict_locked:
            state = "warming_up"
            disp_score, disp_conv, disp_subs = score, conviction, subs
        else:
            state = "closing" if t_ist >= CLOSE_TIME else "verdict"
            disp_score = self._verdict["score"]
            disp_conv  = self._verdict["conviction"]
            disp_subs  = self._verdict["subs"]

        return {
            "state": state,
            # Locked verdict values (frozen at 10:15).
            "score": disp_score,
            "conviction": disp_conv,
            "bias_label": bias_label(disp_score),
            "conviction_label": conviction_label(disp_conv),
            "subs": disp_subs,
            # Live values (always evolving). The UI uses these for the headline
            # so the badge reflects current conditions, not just the 10:15 snap.
            "current_score": score,
            "current_conviction": conviction,
            "current_bias_label": bias_label(score),
            "current_conviction_label": conviction_label(conviction),
            "current_subs": subs,
            "verdict_ts": self._verdict["ts"] if self._verdict_locked else None,
            "morning_history": self._morning,
            "thesis_events": self._thesis_events,
            "open_spot": self._open_spot,
            "open_flip": self._open_flip,
        }

    def _monitor_thesis(self, ts, subs, flip):
        """Emit a few discrete events when post-verdict structure shifts."""
        v_dir = 1 if self._verdict["score"] > 0 else (-1 if self._verdict["score"] < 0 else 0)

        # Flip migration against the bias direction.
        of = _safe(self._open_flip); f = _safe(flip)
        if of is not None and f is not None:
            migration = f - of
            if v_dir > 0 and migration <= -FLIP_BREACH_PTS:
                self._emit(ts, "flip_down",
                           f"flip moved {migration:+.0f}pt since open; bullish thesis at risk")
            elif v_dir < 0 and migration >= FLIP_BREACH_PTS:
                self._emit(ts, "flip_up",
                           f"flip moved {migration:+.0f}pt since open; bearish thesis at risk")

        # Flow has retraced significantly from morning peak.
        if self._peak_flow_abs >= 0.30 and v_dir != 0:
            current = subs["flow"]
            if v_dir > 0 and current < self._peak_flow_abs * (1 - FLOW_RETRACE):
                self._emit(ts, "flow_weakening",
                           "net-OI build is retracing; morning flow weakening")
            elif v_dir < 0 and current > -self._peak_flow_abs * (1 - FLOW_RETRACE):
                self._emit(ts, "flow_weakening",
                           "net-OI unwind is retracing; morning flow weakening")

    def _emit(self, ts, kind, msg, dedup: bool = True):
        # Flip/flow events use dedup because they fire from continuously-violated
        # thresholds and would otherwise repeat every tick. Bias/conviction
        # shifts are categorical edge events -- each transition is distinct and
        # should fire unconditionally. Callers control the choice.
        if dedup:
            for e in self._thesis_events:
                if e["kind"] == kind and ts - e["ts"] < EVENT_DEDUP_S:
                    return
        self._thesis_events.append({"ts": ts, "kind": kind, "msg": msg})
