"""Each user's saved Canvas layout: which 1-4 charts are pinned to the dashboard's right half.

One small JSON file per user, the same shape of storage as the paper-trading books. The file
holds a validated layout only, so nothing the browser sends is ever stored as free-form data.
"""
from __future__ import annotations

import json
import os
import re
import time

from paper import _slug

_DIR = os.getenv("CANVAS_DIR", "data/canvas")
_KEY = re.compile(r"^(s:)?[a-z0-9_]{1,32}$")
_SLOTS = 4


def _path(user: str) -> str:
    return os.path.join(_DIR, _slug(user) + ".json")


def _validate(body: dict) -> dict:
    n, slots = body.get("n"), body.get("slots")
    if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= _SLOTS:
        raise ValueError("n must be a whole number from 1 to 4")
    if not isinstance(slots, list) or len(slots) != _SLOTS:
        raise ValueError("slots must list exactly 4 charts")
    if not all(isinstance(k, str) and _KEY.match(k) for k in slots):
        raise ValueError("slots holds an invalid chart name")
    return {"n": n, "slots": slots}


def get(user: str) -> dict | None:
    """The user's saved layout, or None if they have never changed the default."""
    try:
        with open(_path(user), encoding="utf-8") as f:
            return _validate(json.load(f))
    except (FileNotFoundError, json.JSONDecodeError, ValueError, AttributeError):
        return None


def put(user: str, body: dict) -> dict:
    """Validate and save atomically, so a crash can't leave a half-written file."""
    layout = _validate(body)
    os.makedirs(_DIR, exist_ok=True)
    tmp = _path(user) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({**layout, "saved_at": int(time.time())}, f)
    os.replace(tmp, _path(user))
    return layout
