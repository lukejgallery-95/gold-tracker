"""Puts this week's gold score email into Kit as a DRAFT. It never sends: you check it in Kit and press send.

Needs the KIT_API_KEY secret (GitHub: Settings > Secrets and variables > Actions).
"""
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

import weekly_email as W

API = "https://api.kit.com/v4/broadcasts"
SENDER = "hello@thegoldread.com"


def call(key, url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None, method="POST" if body else "GET",
                                 headers={"X-Kit-Api-Key": key, "Content-Type": "application/json", "Accept": "application/json",
                                          "User-Agent": "the-gold-read"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        sys.exit(f"Kit said no ({e.code}): {e.read().decode(errors='replace')[:500]}")


def main():
    key = os.environ.get("KIT_API_KEY", "").strip()
    if not key:
        sys.exit("KIT_API_KEY is not set: add it in GitHub under Settings > Secrets and variables > Actions")
    now = datetime.now(timezone.utc)
    data = W.load("data.json")
    subject, html, text = W.build(data, W.load("history.json"), W.load("events.json"), now.date())
    name = f"Weekly gold score {data['gold']['date']}"
    # don't make a second copy if this week's is already there
    if any(b.get("description") == name for b in call(key, API + "?per_page=50").get("broadcasts", [])):
        print(f"'{name}' is already in Kit: nothing to do")
        return
    moved = re.search(r"That's the weekly fundamental score.*", text).group(0)
    b = call(key, API, {
        "subject": subject, "preview_text": moved.replace("That's the weekly fundamental score", "This week's gold score")[:140],
        "content": html, "description": name, "email_address": SENDER,
        "public": False, "published_at": now.isoformat(timespec="seconds"),
        "send_at": None,          # None = draft. Nothing goes out until it is sent from Kit.
        "subscriber_filter": [],  # everyone
    })["broadcast"]
    if b.get("send_at"):
        sys.exit(f"Kit has scheduled this instead of saving a draft (send_at {b['send_at']}): check it in Kit now")
    print(f"Draft saved in Kit: {subject}")


if __name__ == "__main__":
    main()
