"""Structural events (Net OI crosses, OI lead changes, Net OI flow surges), computed ONCE on the
server from the FULL-resolution session history.

Why server-side: the wire history is downsampled to <= 720 points (engine._ds). Past ~720 updates
(~13:15 at the 20 s prod cadence) the sampled points shift on every push, so events the browser
derived from them kept appearing / vanishing / changing their sigma. Every rule here is causal
(expanding average, trailing window, short look-ahead only to CONFIRM a cross), and the full history
only ever grows, so an event, once confirmed, never changes.

Exact port of drawThesisTicker's crosses() and flowSurge() in static/index.html -- keep in sync.
"""
from __future__ import annotations

import math


def _crosses(t, a, b, persist=5):
    """Sign changes of a-b that hold for the next `persist` valid points (filters dithering)."""
    out, cs = [], None
    n = min(len(t), len(a), len(b))
    for i in range(n):
        if a[i] is None or b[i] is None:
            continue
        s = 1 if a[i] > b[i] else (-1 if a[i] < b[i] else 0)
        if s == 0:
            continue
        if cs is None:
            cs = s
            continue
        if s != cs:
            ok, cnt, j = True, 0, i + 1
            while j < n and cnt < persist:
                if a[j] is not None and b[j] is not None:
                    cnt += 1
                    sj = 1 if a[j] > b[j] else (-1 if a[j] < b[j] else 0)
                    if sj != s:
                        ok = False
                        break
                j += 1
            if ok and cnt >= persist:          # only once confirmed -> never retracted later
                out.append({"ts": t[i], "up": s > 0})
                cs = s
    return out


def _flow_surges(t, net):
    """Net OI 3-min velocity z-scored vs its trailing 30-min norm; |z|>=3, 5-min dedup per side."""
    VW, SW, Z, MIN, GAP = 180, 1800, 3.0, 12, 300
    vt, vv = [], []
    for i in range(len(t)):
        if net[i] is None:
            continue
        j = i
        while j > 0 and t[i] - t[j] < VW:
            j -= 1
        if j >= i or t[i] - t[j] < VW * 0.6 or net[j] is None:
            continue
        vt.append(t[i])
        vv.append((net[i] - net[j]) / ((t[i] - t[j]) / 60.0))
    last_up = last_dn = -1e18
    out = []
    for i in range(len(vv)):
        win = []
        k = i
        while k >= 0 and vt[i] - vt[k] <= SW:
            win.append(vv[k])
            k -= 1
        if len(win) < MIN:
            continue
        mu = sum(win) / len(win)
        sd = math.sqrt(sum((x - mu) ** 2 for x in win) / len(win))
        if sd <= 0:
            continue
        z = (vv[i] - mu) / sd
        if abs(z) < Z:
            continue
        up = vv[i] > 0
        if up:
            if vt[i] - last_up < GAP:
                continue
            last_up = vt[i]
        else:
            if vt[i] - last_dn < GAP:
                continue
            last_dn = vt[i]
        out.append({"ts": vt[i], "up": up, "z": round(z, 2), "v": vv[i]})
    return out


def compute(t, call, put):
    """-> list of {ts, tag, up, [z, v]} for the whole session so far (oldest first)."""
    t, call, put = list(t), list(call), list(put)
    n = min(len(t), len(call), len(put))
    t, call, put = t[:n], call[:n], put[:n]
    net = [(p - c) if (p is not None and c is not None) else None for c, p in zip(call, put)]
    avg, s, k = [], 0.0, 0
    for x in net:
        if x is not None:
            s += x
            k += 1
        avg.append(s / k if k else None)
    ev = [{**c, "tag": "NET OI"} for c in _crosses(t, net, avg)]
    ev += [{**c, "tag": "OI LEAD"} for c in _crosses(t, put, call)]
    ev += [{**s_, "tag": "FLOW SURGE"} for s_ in _flow_surges(t, net)]
    ev.sort(key=lambda e: e["ts"])
    return ev
