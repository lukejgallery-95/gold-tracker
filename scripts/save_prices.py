"""Save gold's finished daily prices, so the site builds its own history for free.

Runs each weekday morning (.github/workflows/save-prices.yml). Asks MetalCharts
for the last 30 days (all the free plan gives), adds any new days to the saved
history and never removes old ones. A missed run is filled in by the next one,
as long as it is within 30 days.

The history is saved encrypted (prices/gold_daily.enc), because this repo is
public and MetalCharts doesn't allow its raw data to be republished. It is
locked with METALCHARTS_KEY. If that key is ever changed, keep the old one as a
secret called METALCHARTS_KEY_OLD for one run and the file is re-locked with
the new key. Run logs are public too, so prices are never printed.

To read the history in another script: import save_prices; save_prices.load()
returns {"2026-12-30": [open, high, low, close], ...}.
"""
import base64
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone

import requests
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STORE = os.path.join(ROOT, "prices", "gold_daily.enc")
URL = "https://api.metalcharts.org/v1/history/XAU"


def keys():
    names = ("METALCHARTS_KEY", "METALCHARTS_KEY_OLD")
    return [k for k in (os.environ.get(n, "").strip() for n in names) if k]


def _box(password, salt):
    raw = Scrypt(salt=salt, length=32, n=2 ** 14, r=8, p=1).derive(password.encode())
    return Fernet(base64.urlsafe_b64encode(raw))


def load():
    """The saved history. Stops with an error if it can't be unlocked, so it is never overwritten by mistake."""
    if not os.path.exists(STORE):
        return {}
    with open(STORE, "rb") as fh:
        blob = fh.read()
    for k in keys():
        try:
            return json.loads(_box(k, blob[:16]).decrypt(blob[16:]))
        except InvalidToken:
            continue
    raise SystemExit("Saved prices can't be unlocked. Was METALCHARTS_KEY changed? Add the old key as METALCHARTS_KEY_OLD.")


def save(bars):
    salt = os.urandom(16)
    data = json.dumps(dict(sorted(bars.items())), separators=(",", ":")).encode()
    os.makedirs(os.path.dirname(STORE), exist_ok=True)
    with open(STORE + ".tmp", "wb") as fh:
        fh.write(salt + _box(keys()[0], salt).encrypt(data))
    os.replace(STORE + ".tmp", STORE)


def fetch(today):
    r = requests.get(URL, timeout=30, headers={"Authorization": f"Bearer {os.environ['METALCHARTS_KEY'].strip()}"},
                     params={"start": (today - timedelta(days=29)).isoformat(), "interval": "1d"})
    if r.status_code != 200:
        raise SystemExit(f"MetalCharts answered {r.status_code}. 401 = key is wrong, 403 = plan limit, 429 = too many requests.")
    return r.json().get("data") or []


def clean(rows, today):
    """Finished days only, with sane prices."""
    out, bad = {}, 0
    for b in rows:
        try:
            t = b["timestamp"]
            day = (datetime.fromtimestamp(t / (1000 if t > 1e11 else 1), timezone.utc).date().isoformat()
                   if isinstance(t, (int, float)) else str(t)[:10])
            date.fromisoformat(day)
            o, h, l, c = (float(b[k]) for k in ("open", "high", "low", "close"))
        except (KeyError, TypeError, ValueError):
            bad += 1
            continue
        if day >= today.isoformat():
            continue                       # today's bar is still forming
        if not (500 < l <= min(o, c) and max(o, c) <= h < 50000):
            bad += 1
            continue
        out[day] = [o, h, l, c]
    return out, bad


def main():
    if not os.environ.get("METALCHARTS_KEY", "").strip():
        print("::warning::No METALCHARTS_KEY secret yet, so nothing was saved.")
        return
    today = datetime.now(timezone.utc).date()
    old = load()
    new, bad = clean(fetch(today), today)
    if bad:
        print(f"::warning::Skipped {bad} bars with missing or odd prices.")
    if not new:
        raise SystemExit("MetalCharts sent no usable daily prices.")
    bars = {**old, **new}
    if bars != old or len(keys()) > 1:
        save(bars)
    days = sorted(bars)
    week = [d for d in days if date.fromisoformat(d).weekday() < 5]
    have, d, gaps = set(week), date.fromisoformat(week[0]), []
    while d.isoformat() < week[-1]:
        if d.weekday() < 5 and d.isoformat() not in have:
            gaps.append(d.isoformat())
        d += timedelta(days=1)
    print(f"Saved history: {len(week)} trading days, {days[0]} to {days[-1]} ({len(set(bars) - set(old))} new, "
          f"{len(days) - len(week)} weekend bars). {max(0, 200 - len(week))} more needed for the 200-day average.")
    if gaps:
        print("Weekdays with no price (often holidays):", ", ".join(gaps[-10:]))
    if (today - date.fromisoformat(days[-1])).days > 5:
        raise SystemExit("The newest price is more than 5 days old. Check the feed.")


if __name__ == "__main__":
    main()
