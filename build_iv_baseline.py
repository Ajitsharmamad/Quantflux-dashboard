"""Build the 1-year ATM-IV baseline behind the "options cheap or rich?" gauge.

Input: a CSV with one row per trading day and two columns, date and the day's average
front-month ATM implied volatility in PERCENT (e.g. 12.7):

    date,atm_iv
    2025-12-01,12.4
    2025-12-02,12.9
    ...

Output: data/iv_baseline_<INDEX>.json, holding the last ~252 days' sorted values. The engine
compares today's live ATM IV against this distribution.

Run:  python build_iv_baseline.py my_nifty_iv.csv --index NIFTY
"""
import argparse
import csv
import json
import os

LOOKBACK_DAYS = 252        # ~1 trading year


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="CSV with columns: date, atm_iv (percent)")
    ap.add_argument("--index", default="NIFTY", help="NIFTY | SENSEX | BANKNIFTY")
    a = ap.parse_args()

    rows = []
    with open(a.csv, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                rows.append((r["date"].strip(), float(r["atm_iv"])))
            except (KeyError, ValueError):
                continue
    rows = sorted(r for r in rows if r[1] > 0)[-LOOKBACK_DAYS:]
    if len(rows) < 20:
        raise SystemExit(f"need at least 20 days of data, got {len(rows)}")

    vals = sorted(v for _, v in rows)
    out = {
        "unit": "pct", "underlying": a.index.upper(),
        "from": rows[0][0], "asof": rows[-1][0], "n": len(vals),
        "lo": round(vals[0], 4), "hi": round(vals[-1], 4),
        "mean": round(sum(vals) / len(vals), 4),
        "dist": [round(v, 4) for v in vals],
    }
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", f"iv_baseline_{a.index.upper()}.json")
    with open(path, "w") as fh:
        json.dump(out, fh)
    print(f"wrote {path}: {len(vals)} days, {out['from']} to {out['asof']}, range {out['lo']}-{out['hi']}%")


if __name__ == "__main__":
    main()
