"""Daily Dhan access-token refresh for unattended hosting -- TOTP-free.

Dhan access tokens live 24h. This RENEWS the current token via DhanLogin.renew_token(),
which needs nothing but the current token + client id (no PIN, no TOTP, no browser). It
writes the fresh token back to .env so a cron can refresh + restart the app on it.

Because renew only works WHILE the current token is still valid, the whole scheme is
kept TOTP-free by renewing every calendar day (run it from cron twice a day -- see README) so the token never lapses --
each renew resets a fresh 24h window, and running twice a day tolerates one missed run.

Behaviour:
  * renew succeeds            -> write new token, exit 0
  * renew fails, old still valid for the day -> keep old token, exit 0 (app stays live)
  * renew fails, no valid token -> exit 1 (cron skips the restart / alerts; paste a
    fresh DHAN_ACCESS_TOKEN from web.dhan.co to recover)

Updates only the DHAN_ACCESS_TOKEN line in .env (other keys preserved).
"""
import base64
import datetime
import json
import os
import sys

ENV = os.path.join(os.path.dirname(__file__), ".env")

# Keep the app running on the current token only if it has at least this much life left
# -- enough to cover a full trading day so a transient renew failure isn't fatal.
MIN_VALID = datetime.timedelta(hours=8)


def read_env():
    d = {}
    for ln in open(ENV):
        if "=" in ln and not ln.lstrip().startswith("#"):
            k, v = ln.split("=", 1)
            d[k.strip()] = v.strip()
    return d


def write_token(tok):
    lines = open(ENV).read().splitlines()
    out, found = [], False
    for ln in lines:
        if ln.startswith("DHAN_ACCESS_TOKEN="):
            out.append(f"DHAN_ACCESS_TOKEN={tok}")
            found = True
        else:
            out.append(ln)
    if not found:
        out.append(f"DHAN_ACCESS_TOKEN={tok}")
    with open(ENV, "w") as f:
        f.write("\n".join(out) + "\n")


def extract_token(resp):
    """Pull the access token out of Dhan's response (shape varies)."""
    if not isinstance(resp, dict):
        return None
    for k in ("accessToken", "access_token", "token"):
        if resp.get(k):
            return resp[k]
    data = resp.get("data")
    if isinstance(data, dict):
        for k in ("accessToken", "access_token", "token"):
            if data.get(k):
                return data[k]
    return None


def token_exp(tok):
    try:
        seg = tok.split(".")[1]
        p = json.loads(base64.urlsafe_b64decode(seg + "=" * (-len(seg) % 4)))
        return datetime.datetime.fromtimestamp(p["exp"])
    except Exception:
        return None


def main():
    env = read_env()
    cid, cur = env.get("DHAN_CLIENT_ID"), env.get("DHAN_ACCESS_TOKEN")
    if not cid:
        print("ERROR: DHAN_CLIENT_ID missing in .env")
        sys.exit(2)
    from dhanhq import DhanLogin
    login = DhanLogin(cid)

    if cur:                                            # renew (no secrets, no TOTP)
        try:
            tok = extract_token(login.renew_token(cur))
            if tok:
                write_token(tok)
                exp = token_exp(tok)
                print("OK: renewed DHAN_ACCESS_TOKEN" + (f" (expires {exp})" if exp else ""))
                return
            print("renew returned no token")
        except Exception as e:
            print(f"renew failed: {str(e)[:140]}")

    # Renew didn't yield a token -- fall back to the current one only if it can still
    # carry the trading day, so a transient renew glitch doesn't take the feed down.
    exp = token_exp(cur) if cur else None
    if exp and exp - datetime.datetime.now() >= MIN_VALID:
        print(f"OK: renew failed but current token still valid until {exp}; keeping it")
        return

    print("ERROR: no valid token and renew failed -- paste a fresh DHAN_ACCESS_TOKEN "
          "from web.dhan.co into .env")
    # Page the owner: a lapsed token silently kills the live feed until a manual paste, and
    # nothing else alarms on it. Read creds straight from the .env dict (this standalone
    # process has no load_dotenv). Best-effort -- never let a notify error mask the exit code.
    try:
        from telegram_alert import TelegramNotifier
        TelegramNotifier(env.get("TELEGRAM_BOT_TOKEN", ""), env.get("TELEGRAM_CHAT_ID", "")).send_sync(
            "\U0001F534 <b>QuantFlux</b>: Dhan token refresh FAILED and no valid token remains. "
            "The live feed is down until you paste a fresh DHAN_ACCESS_TOKEN from web.dhan.co into .env.")
    except Exception as _e:
        print(f"[alert] telegram notify failed: {str(_e)[:120]}")
    sys.exit(1)


if __name__ == "__main__":
    main()                         # exits non-zero on failure -> the restart below is skipped
    # `--restart` (inside the Docker container) reloads the app onto the fresh token by signalling
    # PID 1 (tini -> uvicorn graceful shutdown -> compose restart policy relaunches -> load_dotenv).
    if "--restart" in sys.argv:
        import signal
        print("restart: SIGTERM -> PID 1 (reload app on the fresh token)", flush=True)
        os.kill(1, signal.SIGTERM)
