# QuantFlux app image -- FastAPI + WebSocket, one process running both the NIFTY and
# SENSEX engines. Runtime state (.env, data/, recordings/) is bind-mounted by compose,
# so it is deliberately NOT baked into the image.
FROM python:3.12-slim

# tzdata: market-hours / session detection and recording dates use local time, so the
# container must run in IST just like the dev box does.
ENV TZ=Asia/Kolkata \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends tzdata \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so a code change doesn't invalidate the pip layer.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code (see .dockerignore for what stays out).
COPY . .

EXPOSE 8000

# Optional token-refresh restart: `python refresh_token.py --restart` does `kill 1` after writing a fresh token to the
# bind-mounted .env, and the restart policy relaunches uvicorn so load_dotenv() re-reads
# the new token. compose runs this under an init (tini, PID 1 -- see `init: true`), so the
# SIGTERM is forwarded to uvicorn and reliably terminates it. --timeout-graceful-shutdown
# caps the shutdown wait so persistent WebSocket connections can't hold the process open
# forever (that stall is what silently broke the restart before -- 2026-07-07 outage).
CMD ["python", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--log-level", "info", "--timeout-graceful-shutdown", "10", "--ws-per-message-deflate", "false"]
