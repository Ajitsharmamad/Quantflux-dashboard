"""Per-user paper-trading book -- the OMS core that the real Dhan execution layer
will reuse (Phase 3 only swaps the fill source: live premium -> real order, behind
the EXEC_ARM gate). Deliberately self-contained and broker-agnostic: it never imports
the engine or places a real order. It takes a `quote_fn(underlying, strike, right) ->
ltp|None` so it can mark ANY position to market regardless of which index the viewer
is looking at.

Accounting is P&L-centric (Model B): we never mutate a cash balance on each fill.
  equity   = wallet + realized + unrealized
  used     = sum of per-position margin
  available= equity - used            (the pre-trade buying-power gate)
This avoids double-counting between "cash spent" and "position marked to market".

Storage is file-based per user (no DB, matching the stack): one JSON account +
one JSONL journal of closed trades, under data/paper/. A single process-wide lock
serialises the read-modify-write (paper trading is low-frequency, manual clicks).
"""
from __future__ import annotations

import json
import os
import re
import secrets
import threading
import time

# --- knobs (env-overridable) -------------------------------------------------
def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except (TypeError, ValueError):
        return default

DEFAULT_WALLET = _f("PAPER_WALLET_DEFAULT", 500_000.0)   # editable per user
SLIPPAGE_PCT   = _f("PAPER_SLIPPAGE_PCT", 0.001)         # adverse, both legs (0.1%)
SHORT_MARGIN_PCT = _f("PAPER_SHORT_MARGIN_PCT", 0.12)    # ~notional margin blocked for shorts
TICK  = _f("PAPER_TICK", 0.05)                           # option price tick
MAX_LOTS = int(_f("PAPER_MAX_LOTS", 200))                # fat-finger cap
WALLET_MIN, WALLET_MAX = 10_000.0, 1_00_00_000.0         # editable-wallet bounds
_SEEN_KEEP = 60                                           # client-order-ids kept for idempotency
_JOURNAL_TAIL = 100                                       # closed trades returned to the UI

_DATA_DIR = os.getenv("PAPER_DIR", "data/paper")
_LOCK = threading.Lock()


# --- helpers -----------------------------------------------------------------
def _slug(user: str) -> str:
    """email/anon-id -> safe filename stem."""
    return re.sub(r"[^a-z0-9._@-]", "_", (user or "anon").strip().lower()) or "anon"

def _round_tick(px: float) -> float:
    return round(round(px / TICK) * TICK, 2)

def _fill(ltp: float, is_buy: bool) -> float:
    """Marketable fill with adverse slippage, tick-rounded: a buy pays up, a sell
    receives less. Slippage = max(one tick, SLIPPAGE_PCT of premium)."""
    slip = max(TICK, _round_tick(ltp * SLIPPAGE_PCT))
    px = ltp + slip if is_buy else ltp - slip
    return max(TICK, _round_tick(px))

def _sign(side: str) -> int:
    return 1 if side == "LONG" else -1

def _margin(p: dict) -> float:
    """Buying power a position ties up. Long = premium at risk; short = a slice of
    the strike notional (approximates exchange span+exposure, no full SPAN model)."""
    notional_prem = p["entry"] * p["qty_lots"] * p["lot"]
    if p["side"] == "LONG":
        return notional_prem
    return p["strike"] * p["qty_lots"] * p["lot"] * SHORT_MARGIN_PCT


def _trigger(fill: float, side: str, spec, is_sl: bool):
    """Absolute PREMIUM level for a stop/target from the fill + a {value, mode} spec
    (mode 'points' = rupees off the premium, 'pct' = % of the premium). A LONG stops
    below / targets above; a SHORT (short premium) stops above / targets below. None
    when no valid spec."""
    if not spec:
        return None
    try:
        val = float(spec.get("value"))
    except (TypeError, ValueError, AttributeError):
        return None
    if val <= 0:
        return None
    off = val if spec.get("mode") == "points" else fill * val / 100.0
    lvl = (fill - off if is_sl else fill + off) if side == "LONG" else (fill + off if is_sl else fill - off)
    return max(TICK, _round_tick(lvl))


def _sltp_hit(p: dict, ltp):
    """('SL'|'TP', level) if the live premium has reached the position's stop/target,
    else None. SL is checked first (worst case on a gap through both)."""
    if ltp is None or ltp <= 0:
        return None
    long = p["side"] == "LONG"
    sl, tp = p.get("sl"), p.get("tp")
    if sl is not None and ((long and ltp <= sl) or (not long and ltp >= sl)):
        return ("SL", sl)
    if tp is not None and ((long and ltp >= tp) or (not long and ltp <= tp)):
        return ("TP", tp)
    return None


class PaperBook:
    def __init__(self, data_dir: str = _DATA_DIR):
        self.dir = data_dir
        os.makedirs(self.dir, exist_ok=True)

    # ---- persistence --------------------------------------------------------
    def _apath(self, user: str) -> str:
        return os.path.join(self.dir, _slug(user) + ".json")

    def _jpath(self, user: str) -> str:
        return os.path.join(self.dir, _slug(user) + "_journal.jsonl")

    def _load(self, user: str) -> dict:
        try:
            with open(self._apath(user), encoding="utf-8") as f:
                a = json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            a = {}
        a.setdefault("user", user)
        a.setdefault("wallet", DEFAULT_WALLET)
        a.setdefault("realized", 0.0)
        a.setdefault("n_trades", 0)
        a.setdefault("n_wins", 0)
        a.setdefault("positions", [])
        a.setdefault("seen_orders", [])
        a.setdefault("reset_ts", time.time())
        return a

    def _save(self, user: str, a: dict) -> None:
        tmp = self._apath(user) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(a, f)
        os.replace(tmp, self._apath(user))

    def _journal_append(self, user: str, row: dict) -> None:
        with open(self._jpath(user), "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def _journal_tail(self, user: str, limit: int = _JOURNAL_TAIL) -> list[dict]:
        try:
            with open(self._jpath(user), encoding="utf-8") as f:
                lines = f.readlines()[-limit:]
        except FileNotFoundError:
            return []
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                continue
        out.reverse()   # newest first
        return out

    # ---- read ---------------------------------------------------------------
    def state(self, user: str, quote_fn) -> dict:
        """Snapshot for the UI: wallet/equity, open positions marked to market, and the
        recent journal. Also sweeps SL/TP -- any position whose live premium reached its
        stop or target is auto-closed at that level. `quote_fn(u, strike, right) -> ltp|None`."""
        with _LOCK:
            a = self._load(user)
            marks = []           # (position, live_ltp) for the survivors
            closed_any = False
            for p in a["positions"]:
                ltp = quote_fn(p["underlying"], p["strike"], p["right"])
                hit = _sltp_hit(p, ltp)
                if hit:
                    reason, lvl = hit
                    pnl = (lvl - p["entry"]) * _sign(p["side"]) * p["qty_lots"] * p["lot"]
                    now = time.time()
                    a["realized"] += pnl
                    a["n_trades"] += 1
                    if pnl > 0:
                        a["n_wins"] += 1
                    self._journal_append(user, {**p, "exit": lvl, "exit_ts": now, "pnl": round(pnl, 2),
                                                "hold_s": round(now - p["entry_ts"]), "exit_reason": reason})
                    closed_any = True
                else:
                    marks.append((p, ltp))
            if closed_any:
                a["positions"] = [p for p, _ in marks]
                self._save(user, a)
        unreal = 0.0
        used = 0.0
        positions = []
        for p, ltp in marks:
            live = ltp if ltp is not None else p["entry"]
            pnl = (live - p["entry"]) * _sign(p["side"]) * p["qty_lots"] * p["lot"]
            used += _margin(p)
            unreal += pnl
            positions.append({**p, "ltp": round(live, 2), "pnl": round(pnl, 2),
                              "stale": ltp is None})
        wallet = a["wallet"]
        equity = wallet + a["realized"] + unreal
        n = a["n_trades"]
        return {
            "status": "ok",
            "wallet": round(wallet, 2),
            "equity": round(equity, 2),
            "realized": round(a["realized"], 2),
            "unrealized": round(unreal, 2),
            "available": round(wallet + a["realized"] - used, 2),
            "used_margin": round(used, 2),
            "return_pct": round((equity - wallet) / wallet * 100, 2) if wallet else 0.0,
            "n_trades": n,
            "n_wins": a["n_wins"],
            "win_rate": round(a["n_wins"] / n * 100, 1) if n else None,
            "positions": positions,
            "journal": self._journal_tail(user),
        }

    # ---- write --------------------------------------------------------------
    def order(self, user: str, *, underlying: str, strike: int, right: str, side: str,
              qty_lots: int, ltp: float, lot: int, quote_fn, client_id: str | None = None,
              sl: dict | None = None, tp: dict | None = None, tag: str | None = None) -> dict:
        """Open a position. side is BUY (long) or SELL (short). Fills at the live
        premium + adverse slippage; gated by available buying power. Adding to an
        instrument already open (same strike + right + side) averages into it. sl/tp
        are optional {value, mode} specs that become auto-close premium levels."""
        side = (side or "").upper()
        right = (right or "").upper()
        if side not in ("BUY", "SELL"):
            return {"status": "error", "detail": "side must be BUY or SELL"}
        if right not in ("CE", "PE"):
            return {"status": "error", "detail": "right must be CE or PE"}
        try:
            qty_lots = int(qty_lots)
        except (TypeError, ValueError):
            return {"status": "error", "detail": "qty must be a whole number of lots"}
        if qty_lots < 1 or qty_lots > MAX_LOTS:
            return {"status": "error", "detail": f"qty must be 1..{MAX_LOTS} lots"}
        if not ltp or ltp <= 0:
            return {"status": "error", "detail": "no live price for that strike yet"}

        pos_side = "LONG" if side == "BUY" else "SHORT"
        fill = _fill(float(ltp), is_buy=(side == "BUY"))
        pos = {"id": secrets.token_hex(4), "underlying": underlying.upper(), "strike": int(strike),
               "right": right, "side": pos_side, "qty_lots": qty_lots, "lot": int(lot),
               "entry": fill, "entry_ts": time.time(), "tag": tag,
               "sl": _trigger(fill, pos_side, sl, True), "tp": _trigger(fill, pos_side, tp, False)}

        with _LOCK:
            a = self._load(user)
            if client_id and client_id in a["seen_orders"]:
                return {"status": "duplicate", "detail": "order already placed"}
            # buying-power gate: free cash = wallet + realized - margin already tied up. Unrealized
            # P&L is net worth, NOT buying power -- counting it wrongly rejected new orders whenever
            # an open position was underwater (a within-wallet order got "insufficient buying power").
            used = sum(_margin(q) for q in a["positions"])
            avail = a["wallet"] + a["realized"] - used
            need = _margin(pos)
            if need > avail + 1e-6:
                return {"status": "error", "detail": "insufficient buying power",
                        "need": round(need, 2), "available": round(avail, 2)}
            # Same instrument + side already open? Average into it (weighted-avg entry,
            # summed qty) instead of stacking a duplicate record. New sl/tp recompute off
            # the blended entry; otherwise the existing stop/target is kept.
            # Same instrument+side averages into one — but ONLY within the same source: a manual
            # order never merges into the bot's AUTO position (or vice versa), so they stay separate.
            existing = next((p for p in a["positions"]
                             if p["underlying"] == pos["underlying"] and p["strike"] == pos["strike"]
                             and p["right"] == pos["right"] and p["side"] == pos_side
                             and p.get("tag") == pos.get("tag")), None)
            if existing:
                tot = existing["qty_lots"] + qty_lots
                existing["entry"] = round((existing["entry"] * existing["qty_lots"] + fill * qty_lots) / tot, 2)
                existing["qty_lots"] = tot
                if sl:
                    existing["sl"] = _trigger(existing["entry"], pos_side, sl, True)
                if tp:
                    existing["tp"] = _trigger(existing["entry"], pos_side, tp, False)
                result = existing
            else:
                a["positions"].append(pos)
                result = pos
            if client_id:
                a["seen_orders"] = (a["seen_orders"] + [client_id])[-_SEEN_KEEP:]
            self._save(user, a)
        return {"status": "ok", "position": result, "fill": fill, "averaged": existing is not None}

    def close(self, user: str, *, pos_id: str, quote_fn) -> dict:
        """Close an open position whole, at the live premium + adverse slippage.
        Realised P&L rolls into the account and the trade lands in the journal."""
        with _LOCK:
            a = self._load(user)
            pos = next((p for p in a["positions"] if p["id"] == pos_id), None)
            if pos is None:
                return {"status": "error", "detail": "position not found"}
            ltp = quote_fn(pos["underlying"], pos["strike"], pos["right"])
            if ltp is None or ltp <= 0:
                return {"status": "error", "detail": "no live price to close against yet"}
            # closing a long = sell; closing a short = buy back.
            exit_px = _fill(float(ltp), is_buy=(pos["side"] == "SHORT"))
            pnl = (exit_px - pos["entry"]) * _sign(pos["side"]) * pos["qty_lots"] * pos["lot"]
            now = time.time()
            a["positions"] = [p for p in a["positions"] if p["id"] != pos_id]
            a["realized"] += pnl
            a["n_trades"] += 1
            if pnl > 0:
                a["n_wins"] += 1
            self._save(user, a)
            self._journal_append(user, {**pos, "exit": exit_px, "exit_ts": now,
                                        "pnl": round(pnl, 2), "hold_s": round(now - pos["entry_ts"])})
        return {"status": "ok", "pnl": round(pnl, 2), "exit": exit_px}

    def set_wallet(self, user: str, amount: float, reset: bool = False) -> dict:
        """Set the wallet balance. reset=False (default) EDITS it in place -- keeps open
        positions, realised P&L and the journal (just re-bases available buying power).
        reset=True wipes to a clean slate (no positions, no history) at the new balance."""
        try:
            amount = float(amount)
        except (TypeError, ValueError):
            return {"status": "error", "detail": "amount must be a number"}
        if amount < WALLET_MIN or amount > WALLET_MAX:
            return {"status": "error", "detail": f"wallet must be {int(WALLET_MIN):,}..{int(WALLET_MAX):,}"}
        with _LOCK:
            if reset:
                a = {"user": user, "wallet": round(amount, 2), "realized": 0.0, "n_trades": 0,
                     "n_wins": 0, "positions": [], "seen_orders": [], "reset_ts": time.time()}
                self._save(user, a)
                try:
                    os.remove(self._jpath(user))
                except FileNotFoundError:
                    pass
            else:
                a = self._load(user)
                a["wallet"] = round(amount, 2)
                self._save(user, a)
        return {"status": "ok", "wallet": round(amount, 2), "reset": reset}


BOOK = PaperBook()
