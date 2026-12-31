# QuantFlux

A live options-analytics dashboard for Indian index options (NIFTY, SENSEX, BANK NIFTY).
It reads the option chain, open interest and futures order flow from a Dhan account and turns
them into one screen: where positioning sits, which way flow is leaning, and what regime the
market is in.

![QuantFlux dashboard (demo mode)](docs/dashboard.jpg)

## What's on the screen

- **Index Overview**: breadth across the index constituents, as a heatmap.
- **Positioning**: call vs put open interest, OI build-up, OI pressure, the ATM straddle, PCR,
  the strikes where open interest is most concentrated, and max pain.
- **Order Flow**: index-futures VWAP, net buying vs selling, and order-flow imbalance.
- **Regime & Volatility**: estimated gamma and delta exposure by strike, implied volatility
  and whether options are cheap or rich, the expected move, and a pinned / trending / volatile
  regime read.
- **Paper Trading**: a practice broker for index options with a ₹5 lakh paper wallet,
  stop-loss / target, and live mark-to-market. It never places real orders.

### A note on the gamma and OI-level readings

Open interest shows how many contracts are open at a strike, not who is long or short. The gamma
and delta exposure readings follow the common convention of assuming option dealers are short what
the public buys. That assumption is unverified, and in Indian index options, where a lot of retail
flow is on the selling side, it may not hold, so treat the sign as an estimate. In our own tests on
NIFTY, gamma sign and gamma-flip crossings had little or no predictive value for the size of the
next move. High-OI strikes and max pain show where positioning is concentrated; they are **not**
tested support or resistance levels. A test of how often price actually turns at these strikes
versus random strikes would be a welcome contribution.

There's also a **Market Tilt** summary, a **Structural Events** feed (OI crosses, flow
surges), a pinnable chart canvas, chart studies, a per-update data table, and a date picker that
replays any recorded session. A plain-English **metrics guide** is built in at `/guide`.

## Quick start: demo mode (no broker account needed)

Demo mode runs on simulated data, so you can see everything working in a minute.

**With Docker**

```bash
cp .env.example .env          # SIMULATE=true by default
docker compose up -d --build
```

Then open <http://localhost:8000>.

**Without Docker** (Python 3.11+, macOS or Linux)

```bash
./start.command
```

The first run creates a virtual environment, installs the requirements and opens the browser.

## Live data with Dhan

1. You need a [Dhan](https://dhan.co) account with the **Data API** plan active.
2. In web.dhan.co go to **Profile → DhanHQ Trading APIs** and generate an access token.
3. In `.env` set `SIMULATE=false` and fill in `DHAN_CLIENT_ID` and `DHAN_ACCESS_TOKEN`.
4. Restart the app.

**Keeping the token alive.** Dhan tokens last 24 hours. `refresh_token.py` renews the current
token (no PIN or TOTP needed) and writes the new one back to `.env`. It can only renew a token
that is still valid, so run it on a schedule, for example twice a day from cron:

```cron
30 8,20 * * *  cd /path/to/quantflux && .venv/bin/python refresh_token.py
```

With Docker, run it inside the container instead. Adding `--restart` reloads the app onto
the fresh token:

```bash
docker exec quantflux python refresh_token.py --restart
```

If the token ever lapses, paste a fresh one from web.dhan.co into `.env` and restart.

**Rate limits.** Dhan allows one option-chain request every 3 seconds per token, and all three
indices share that budget. Keep `GREEKS_REFRESH_SECONDS` at 3 or more.

## Recorded sessions and IV baselines

- With `RECORD_ENABLED=true`, live sessions are saved under `recordings/` so the date picker can
  replay them later. Nothing is recorded in demo mode.
- The "options cheap or rich?" gauge compares today's ATM implied volatility with the past year.
  It needs a baseline file in `data/iv_baseline_<INDEX>.json`. Build it from a CSV of daily ATM
  IV (columns `date,atm_iv`, in percent) with
  `python build_iv_baseline.py my_iv.csv --index NIFTY`. Without it, that gauge stays blank and
  everything else works.

## How it's built

- **Backend:** Python, FastAPI and one WebSocket. `engine.py` runs one engine per index,
  `dhan_feed.py` talks to Dhan (or the simulator), and `metrics/` holds the calculations
  (gamma exposure, IV skew, net OI, order flow, regime, and others).
- **Frontend:** a single page, `static/index.html`, using TradingView Lightweight Charts and
  Plotly (both bundled under `static/vendor/`).
- **Storage:** plain files under `data/` and `recordings/`, with no database.

It is a **single-user app meant to run on your own computer**. There are no logins, and the
paper wallet and chart layout are shared by whoever opens it. The container only listens on
`127.0.0.1`. If you put it on a server, add your own authentication in front of it.

## Not included

This is the analytics dashboard only. A proprietary direction signal, automated trading and
live order placement were part of the hosted version and are not in this repository.

## Disclaimer

QuantFlux is an analytics and education tool. Nothing it shows is investment advice or a
recommendation to buy or sell anything. Options trading carries substantial risk. You are
responsible for your own trades, for your broker account, and for following your data
provider's terms.

The software is provided **as is**, without warranty or support. Issues and pull requests may
not get a reply.

## License

[MIT](LICENSE). You can use, change, share and sell it freely; just keep the copyright and
licence notice in your copies.
