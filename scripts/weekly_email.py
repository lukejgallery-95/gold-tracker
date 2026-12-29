"""Builds the weekly gold score email from the site's own data (data.json, history.json, events.json).

Writes weekly_email.html, weekly_email.txt and weekly_email_subject.txt into OUT (default: ./out).
It only builds the email; scripts/kit_draft.py puts it in Kit as a draft. It stops with an error rather than build one
from stale, mock or incomplete data, so a bad week can't go out unnoticed.
"""
import json
import os
import sys
from datetime import date, datetime, timedelta, timezone
from html import escape

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.environ.get("OUT", os.path.join(ROOT, "out"))
SITE = "https://thegoldread.com/"
TFS = [("weekly", "Weekly"), ("monthly", "Monthly"), ("daily", "Daily"), ("yearly", "Yearly")]
MAX_AGE_DAYS = 4

# how each input reads in a sentence: (subject, unit, decimals)
WORDS = {
    "real_yield": ("Real yields (10-year)", "pts", 2), "dollar": ("The dollar", "%", 1),
    "fed_path": ("2-year Treasury yields", "pts", 2), "breakevens": ("Inflation expectations", "pts", 2),
    "credit": ("Credit spreads", "pts", 2), "vix": ("The VIX (stock market fear)", "", 1),
    "gold_eur": ("Gold in euros", "%", 1), "etf_flows": ("Money flow into the biggest gold ETF", "m shares", 0),
    "cot": ("Speculators' net long position", "pts", 1), "momentum": ("Gold itself", "%", 1),
    "gpr": ("Geopolitical risk", "", 0), "epu": ("US policy uncertainty", "", 0),
    "term_premium": ("Long-bond term premium", "pts", 2),
}


def load(name):
    with open(os.path.join(ROOT, name)) as fh:
        return json.load(fh)


def label(s):
    # same words and cut-offs as the site's Overview
    return "Supportive" if s >= 6 else "Against" if s <= 4 else "Mixed"


def colour(s):
    return "#1f8a52" if s >= 6 else "#c23b33" if s <= 4 else "#5f6878"


def nice(d):
    return f"{d:%a} {d.day} {d:%b}"


def signed(v, dp=1):
    v = round(v, dp)
    return "no change" if v == 0 else f"{v:+.{dp}f}"


def driver_line(f):
    """One plain sentence on what an input did over the week."""
    if f["id"] == "seasonal":
        return "Time of year: " + f["note"].replace("Next month from this date: avg", "over the next month gold has averaged").replace("up in", "and risen in")
    if f["id"] == "trend6m":
        return f"Gold is {abs(f['value']):.0f}% {'below' if f['value'] < 0 else 'above'} its 6-month average"
    if f["id"] == "valuation":
        return f"Gold looks {'expensive' if f['value'] > 0 else 'cheap'} against yields and the dollar"
    name, unit, dp = WORDS[f["id"]]
    ch = f["changes"]["weekly"]
    if ch is None or round(ch, dp) == 0:
        return f"{name}: little changed"
    amount = f"{abs(ch):.{dp}f}" + ("%" if unit == "%" else f" {unit}" if unit else " points")
    return f"{name}: {'up' if ch > 0 else 'down'} {amount.replace(' pts', ' percentage points')}"


def build(data, history, events, today):
    if data.get("mock"):
        sys.exit("data.json is mock data: not building")
    as_of = date.fromisoformat(data["gold"]["date"])
    if (today - as_of).days > MAX_AGE_DAYS:
        sys.exit(f"data is from {as_of}, more than {MAX_AGE_DAYS} days old: not building")
    fa, ta = data["totals"], data["ta"]["totals"]
    if any(fa.get(k) is None or ta.get(k) is None for k, _ in TFS):
        sys.exit("a score is missing: not building")

    prev = [h for h in history if date.fromisoformat(h["date"]) <= as_of - timedelta(days=7)]
    prev = prev[-1] if prev and (as_of - date.fromisoformat(prev[-1]["date"])).days <= 10 else None

    # what pulls the weekly score most, by weight
    pulls = []
    for f in data["factors"]:
        w, s = f["weights"]["weekly"], f["scores"]["weekly"]
        if w and s is not None and abs(s - 5) >= 0.5:      # skip inputs that are close to neutral
            pulls.append((w * (s - 5), f))
    pulls.sort(key=lambda x: x[0])
    drags = [f for p, f in pulls if p < 0][:3]
    helps = [f for p, f in reversed(pulls) if p > 0][:3]

    price = data["gold"]["price"]
    # history.json keeps each night's price before Yahoo settles it, so use the settled 5-day change instead
    chg = next((f["changes"]["weekly"] for f in data["factors"] if f["id"] == "momentum"), None)
    w = fa["weekly"]
    word = {"Supportive": "supportive", "Mixed": "mixed", "Against": "against gold"}[label(w)]
    subject = f"The Gold Read: {w:.1f}/10, conditions {word} this week"
    moved = ""
    if prev:
        was = prev["totals"]["weekly"]
        d = round(w - was, 1)
        moved = f", {'up' if d > 0 else 'down'} from {was:.1f} a week earlier" if d else ", unchanged on the week"
    price_line = f"Gold futures closed at ${price:,.0f} on {nice(as_of)}" + ("." if chg is None else ", flat on the week." if round(chg, 1) == 0 else f", {'up' if chg > 0 else 'down'} {abs(chg):.1f}% on the week.")
    now = datetime.combine(today, datetime.min.time(), timezone.utc)
    ev = [(datetime.fromisoformat(e["t"].replace("Z", "+00:00")), e) for e in events["events"]]
    ev = [(t, e) for t, e in ev if now < t < now + timedelta(days=21)][:3]

    B = "font-family:Arial,Helvetica,sans-serif;"
    td = B + "padding:9px 0;border-bottom:1px solid #e2e5ea;font-size:15px;"
    cell = lambda s, p: (f'<td align="right" style="{td}"><b style="color:{colour(s)}">{s:.1f}</b> '
                         f'<span style="color:#5f6878;font-size:12px">{"" if p is None else "(" + signed(s - p) + ")"}</span></td>')
    rows = "".join(f'<tr><td style="{td}">{n}</td>{cell(fa[k], prev and prev["totals"][k])}{cell(ta[k], prev and prev["ta_totals"][k])}</tr>' for k, n in TFS)
    h2 = lambda t: f'<p style="{B}font-size:16px;font-weight:bold;margin:26px 0 6px;color:#161a22">{t}</p>'
    ul = lambda fs: "".join(f'<p style="{B}font-size:15px;line-height:22px;margin:0 0 6px;color:#161a22">• {escape(driver_line(f))}</p>' for f in fs)
    p = lambda t, st="": f'<p style="{B}font-size:15px;line-height:23px;margin:0 0 10px;color:#161a22;{st}">{t}</p>'
    small = "font-size:12.5px;line-height:19px;color:#5f6878;"
    th = B + "font-size:12px;color:#5f6878;padding:6px 0;border-bottom:1px solid #e2e5ea;"
    note = "The scores sum up conditions now. They haven't reliably predicted what gold does next on any timeframe."
    html = f"""<div style="max-width:560px;margin:0 auto;padding:20px 16px;background:#ffffff">
{p('<b style="font-size:18px;color:#8a6215">The Gold Read</b>')}
<p style="{B}margin:18px 0 0;font-size:15px;color:#5f6878">This week's gold score</p>
<p style="{B}margin:2px 0 6px;font-size:40px;line-height:46px;font-weight:bold;color:{colour(w)}">{w:.1f}<span style="font-size:18px;color:#5f6878">/10</span> <span style="font-size:20px">{word[0].upper() + word[1:]}</span></p>
{p(f"That's the weekly fundamental score{moved}. {price_line}")}
{h2("All the scores")}
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="border-collapse:collapse;color:#161a22">
<tr><td style="{th}">0 bearish, 10 bullish</td><td align="right" style="{th}">Fundamental</td><td align="right" style="{th}">Technical</td></tr>{rows}</table>
{p(("Change on the week in brackets. " if prev else "") + note, small + "margin-top:8px;")}
{h2("Weighing on gold this week") + ul(drags) if drags else ""}
{h2("Supporting gold this week") + ul(helps) if helps else ""}
{h2("Coming up") + "".join(p(f"<b>{nice(t)}</b>, {t:%H:%M} UTC: {escape(e['title'])}", "margin:0 0 6px;") for t, e in ev) if ev else ""}
<p style="margin:26px 0"><a href="{SITE}" style="{B}background:#d4a94a;color:#1a1407;text-decoration:none;font-weight:bold;font-size:15px;padding:12px 20px;border-radius:8px;display:inline-block">See the full breakdown</a></p>
{p(f'For information only, not financial advice or a recommendation to buy or sell. The scores come from models that can be wrong. <a href="{SITE}about.html" style="color:#8a6215">How it works and disclaimer</a>', small)}
</div>
"""
    text = "\n".join(
        [f"THE GOLD READ: {w:.1f}/10, conditions {word}", "", f"That's the weekly fundamental score{moved}. {price_line}", "",
         "Fundamental / technical:"] + [f"- {n}: {fa[k]:.1f} / {ta[k]:.1f}" for k, n in TFS] + [note] +
        (["", "Weighing on gold this week:"] + ["- " + driver_line(f) for f in drags] if drags else []) +
        (["", "Supporting gold this week:"] + ["- " + driver_line(f) for f in helps] if helps else []) +
        (["", "Coming up:"] + [f"- {nice(t)}, {t:%H:%M} UTC: {e['title']}" for t, e in ev] if ev else []) +
        ["", SITE, "", "For information only, not financial advice or a recommendation to buy or sell."])
    return subject, html, text


def main():
    subject, html, text = build(load("data.json"), load("history.json"), load("events.json"), datetime.now(timezone.utc).date())
    os.makedirs(OUT, exist_ok=True)
    for name, body in (("weekly_email.html", html), ("weekly_email.txt", text), ("weekly_email_subject.txt", subject)):
        with open(os.path.join(OUT, name), "w") as fh:
            fh.write(body)
    print("Subject:", subject, "\n")
    print(text)


if __name__ == "__main__":
    main()
