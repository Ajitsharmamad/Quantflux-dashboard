#!/bin/bash
# Start QuantFlux without Docker (macOS/Linux). First run creates a virtualenv.
cd "$(dirname "$0")"
[ -f .env ] || cp .env.example .env
if [ ! -d .venv ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt
fi
echo "QuantFlux -> http://localhost:8000   (Ctrl+C to stop)"
( sleep 3; command -v open >/dev/null && open http://localhost:8000 ) &
exec .venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
