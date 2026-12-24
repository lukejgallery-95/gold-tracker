"""EMR Desk - daily data update for Emerald Resources (ASX: EMR).

Pulls free data (Yahoo Finance, The Gold Read site) plus the hand-updated
company.json, scores fundamentals and technicals 0-10 (0 = very bearish,
5 = neutral, 10 = very bullish) on weekly, monthly, yearly and 3-5 year
timeframes, then writes data.json and appends to history.json.

Scoring is the same as The Gold Read: the change over each timeframe is
compared with how big that change normally is (z-score vs the last ~3 years),
score = 5 + 2 * z * direction, clipped to 0-10.

US-traded inputs (gold, GDX, AUD/USD) close after the ASX does, so they are
lagged one day: EMR's close on day D is only compared with US data from D-1.
"""
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from urllib.parse import quote

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as M  # noqa: E402  (shared scoring helpers, same file as The Gold Read)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {"User-Agent": "Mozilla/5.0 (emr-desk)"}
YEARS = int(os.environ.get("HISTORY_YEARS", "20"))
START = (datetime.now(timezone.utc) - timedelta(days=365 * YEARS)).strftime("%Y-%m-%d")
TIMEFRAMES = {"weekly": 5, "monthly": 21, "yearly": 252, "long": 1008}   # trading days; long = 3-5 years (~4)
LONG = "long"
# technical settings per timeframe (weekly/monthly/yearly match The Gold Read)
TA_PARAMS = {k: M.TA_PARAMS[k] for k in ("weekly", "monthly", "yearly")}
TA_PARAMS[LONG] = {"ma": (100, 200, 400), "don": 504, "rsi": 120, "macd": (100, 200, 72), "bb": 200}
ER_N = {"weekly": 63, "monthly": 126, "yearly": 252, LONG: 504}
BT_FROM = "2019-01-01"                   # backtest window start (EMR was a developer before 2021)
GOLD_DESK_URLS = [
    "https://raw.githubusercontent.com/lukejgallery-95/gold-tracker/main/data.json",
    "https://lukejgallery-95.github.io/gold-tracker/data.json",
]

# id, name, kind, direction, weight (number or per-timeframe dict), why
FACTORS = [
    ("gold_aud", "Gold price in A$", "pct", 1, {"weekly": 2.0, "monthly": 2.0, "yearly": 2.0, LONG: 1.5},
     "Emerald sells gold in US$ and reports in A$. A higher A$ gold price feeds straight into margins and cash flow."),
    ("gold_desk", "The Gold Read outlook", "external", 1, {"weekly": 1.5, "monthly": 1.5, "yearly": 1.5, LONG: 1.0},
     "The Gold Read's combined bias for gold (fundamentals + technicals) on the same timeframe. The 3-5 year view uses its yearly reading."),
    ("miners", "Gold miners vs gold (GDX ÷ gold)", "pct", 1, {"weekly": 1.0, "monthly": 1.0, "yearly": 1.0, LONG: 0.5},
     "When miners beat the metal, investors are paying up for gold equities. When they lag, money is leaving the sector."),
    ("valuation", "EMR valuation vs A$ gold", "zscore", -1, {"weekly": 1.0, "monthly": 1.0, "yearly": 1.5, LONG: 2.0},
     "EMR's price vs its own 3-year relationship with the A$ gold price. Cheap vs gold = bullish, rich = bearish."),
    ("flows", "EMR money flow (OBV, m shares)", "diff", 1, {"weekly": 1.0, "monthly": 1.0, "yearly": 1.0, LONG: 0.0},
     "On-balance volume: shares traded on up days minus down days. Rising = buyers in control."),
    ("asx", "ASX 200 risk appetite", "pct", 1, {"weekly": 0.5, "monthly": 0.5, "yearly": 0.5, LONG: 0.0},
     "A firm Australian market makes it easier for mid-caps like EMR to attract buyers."),
    ("company", "Company scorecard", "external", 1, {"weekly": 1.0, "monthly": 1.5, "yearly": 2.0, LONG: 3.0},
     "Production, costs, cash build and guidance tracking from the latest quarterly reports (company.json)."),
]
MARKET_FACTORS = ["gold_aud", "miners", "valuation", "flows", "asx"]   # have full price history
RS_WEIGHT = 0.2     # share of the technical total given to relative strength vs GDX


# ---------------------------------------------------------------- fetchers
def fetch_yahoo(symbol, field="close", start=None):
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{quote(symbol)}",
                     params={"period1": int(pd.Timestamp(start or START).timestamp()),
                             "period2": int(datetime.now(timezone.utc).timestamp()), "interval": "1d"},
                     headers=UA, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    vals = res["indicators"]["quote"][0][field]
    idx = pd.to_datetime(res["timestamp"], unit="s", utc=True)
    tz = res.get("meta", {}).get("exchangeTimezoneName")
    if tz:   # ASX bars are stamped at 00:00 Sydney time, which is the previous day in UTC
        idx = idx.tz_convert(tz)
    idx = idx.tz_localize(None).normalize()
    s = pd.Series(vals, index=idx, dtype="float64").dropna()
    s = s[s > 0] if field == "close" else s
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_gold_desk():
    last = None
    for url in GOLD_DESK_URLS:
        try:
            r = requests.get(url, headers=UA, timeout=20)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            print("The Gold Read fetch failed:", url, e)
    raise last


def mock_inputs():
    """Plausible fake data for testing the page without internet access."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=252 * YEARS)
    n = len(idx)
    g_ret = rng.normal(0.00028, 0.0095, n)
    gold = pd.Series(1250 * np.exp(np.cumsum(g_ret)), index=idx)
    aud = pd.Series(np.clip(0.72 + np.cumsum(rng.normal(0, 0.0035, n)) * 0.3, 0.6, 0.8), index=idx)
    gdx = pd.Series(22 * np.exp(np.cumsum(1.6 * g_ret + rng.normal(0, 0.012, n))), index=idx)
    emr = pd.Series(0.45 * np.exp(np.cumsum(1.3 * g_ret + rng.normal(0.0004, 0.022, n))), index=idx)
    emr = emr * 5.9 / emr.iloc[-1]
    gold = gold * 3750 / gold.iloc[-1]
    vol = pd.Series(np.exp(rng.normal(14.2, 0.45, n)), index=idx)
    axjo = pd.Series(5800 * np.exp(np.cumsum(rng.normal(0.00018, 0.008, n))), index=idx)
    desk = None
    path = os.environ.get("GOLDDESK_FILE")
    if path and os.path.exists(path):
        with open(path) as fh:
            desk = json.load(fh)
    return {"emr": emr, "emr_vol": vol, "gold": gold, "audusd": aud, "gdx": gdx, "axjo": axjo, "desk": desk}


def live_inputs():
    out, errors = {}, []
    for key, sym, field in [("emr", "EMR.AX", "close"), ("emr_vol", "EMR.AX", "volume"),
                            ("gold", "GC=F", "close"), ("audusd", "AUDUSD=X", "close"),
                            ("gdx", "GDX", "close"), ("axjo", "^AXJO", "close")]:
        try:
            out[key] = fetch_yahoo(sym, field)
        except Exception as e:
            print(f"[{sym} {field}] failed: {e}", file=sys.stderr)
            errors.append(f"{sym}: {type(e).__name__}")
    try:
        out["desk"] = fetch_gold_desk()
    except Exception as e:
        out["desk"] = None
        errors.append(f"The Gold Read: {type(e).__name__}")
    return out, errors


# ---------------------------------------------------------------- helpers
def align(s, idx, lag_days=0):
    """Reindex a series onto EMR's trading days, shifting US data forward a day."""
    s = s.dropna().copy()
    s.index = s.index + pd.Timedelta(days=lag_days)
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(s.index.union(idx)).ffill(limit=5).reindex(idx)


def label(score):
    if score is None:
        return "No data"
    if score >= 8:
        return "Strongly bullish"
    if score >= 6:
        return "Bullish"
    if score > 4:
        return "Neutral"
    if score > 2:
        return "Bearish"
    return "Strongly bearish"


def r1(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x) else round(float(x), 1)


def clip10(x):
    return float(round(min(10.0, max(0.0, x)), 1))


def valuation_z(emr, gold_aud, window=756, step=5):
    """log(EMR) vs log(A$ gold) over a rolling 3-year window. Returns the z-score
    of today's residual: positive = EMR rich vs gold, negative = cheap."""
    df = pd.concat([np.log(emr), np.log(gold_aud)], axis=1, join="inner").dropna()
    df.columns = ["y", "x"]
    out = pd.Series(np.nan, index=df.index)
    X = np.column_stack([np.ones(len(df)), df.x.values])
    y = df.y.values
    points = list(range(window, len(df), step))
    if len(df) > window and (not points or points[-1] != len(df) - 1):
        points.append(len(df) - 1)
    for i in points:
        coef, *_ = np.linalg.lstsq(X[i - window:i], y[i - window:i], rcond=None)
        res = y[i - window:i + 1] - X[i - window:i + 1] @ coef
        out.iloc[i] = (res[-1] - res[:-1].mean()) / res[:-1].std()
    return out.ffill(limit=step)


def change_score_tf(s, direction, kind, h, tf):
    """The Gold Read scoring; the 3-5 year view compares with all history (3 years of 4-year moves is too few)."""
    if tf != LONG:
        return M.change_score(s, direction, kind, h)
    ch = s.pct_change(h, fill_method=None) * 100 if kind == "pct" else s.diff(h)
    sd = ch.expanding(min_periods=252).std()
    return (5 + 2 * direction * ch / sd).clip(0, 10)


def tf_weight(w, tf):
    return w[tf] if isinstance(w, dict) else w


# ---------------------------------------------------------------- company scorecard
def company_scorecard(co, gold_usd, today):
    qs = co.get("quarters", [])
    if not qs:
        return None
    last = qs[-1]
    g = co.get("guidance", {})
    items = []

    if len(qs) >= 2:
        prev = qs[-5:-1]
        avg = sum(q["produced"] for q in prev) / len(prev)
        pct = (last["produced"] / avg - 1) * 100
        items.append({"id": "prod_trend", "name": "Production trend", "score": clip10(5 + pct / 5),
                      "detail": f"{last['q']}: {last['produced']:,} oz, {pct:+.0f}% vs the average of the previous {len(prev)} quarters",
                      "why": "Rising output means more ounces to sell at today's prices."})
    if g.get("prod_low") and co.get("fy_quarters_reported"):
        n = co["fy_quarters_reported"]
        ytd = sum(q["produced"] for q in qs[-n:])
        mid = (g["prod_low"] + g["prod_high"]) / 2
        pct = (ytd / (mid * n / 4) - 1) * 100
        need = (g["prod_low"] - ytd) / max(1, 4 - n)
        items.append({"id": "guidance", "name": "On track for guidance", "score": clip10(5 + pct / 6),
                      "detail": f"{g.get('fy', 'FY')} so far: {ytd:,} oz from {n} quarter{'s' if n > 1 else ''}, {pct:+.0f}% vs a straight-line pace to the midpoint. "
                                + (f"Needs ~{need:,.0f} oz a quarter to reach the bottom of guidance." if n < 4 else ""),
                      "why": "Missing guidance is one of the biggest share-price risks for a single-mine producer."})
    if g.get("aisc_low"):
        mid = (g["aisc_low"] + g["aisc_high"]) / 2
        pct = (last["aisc"] / mid - 1) * 100
        items.append({"id": "aisc", "name": "Costs vs guidance", "score": clip10(5 - pct / 4),
                      "detail": f"{last['q']} AISC US${last['aisc']:,}/oz vs guidance US${g['aisc_low']:,}-{g['aisc_high']:,} ({pct:+.0f}% vs midpoint)",
                      "why": "All-in sustaining cost per ounce. Running above guidance squeezes margins."})
    if gold_usd:
        m = (gold_usd - last["aisc"]) / gold_usd * 100
        items.append({"id": "margin", "name": "Margin at today's gold price", "score": clip10((m - 30) / 5),
                      "detail": f"Gold US${gold_usd:,.0f} − AISC US${last['aisc']:,} = US${gold_usd - last['aisc']:,.0f}/oz ({m:.0f}% margin)",
                      "why": "How much of each ounce's price is left after sustaining costs. Moves with gold daily."})
    if len(qs) >= 2:
        prev = qs[-2]
        pct = (last["cash_total"] / prev["cash_total"] - 1) * 100
        items.append({"id": "cash", "name": "Cash build", "score": clip10(5 + pct / 3),
                      "detail": f"Cash, bullion & investments A${last['cash_total']:,.1f}M vs A${prev['cash_total']:,.1f}M a quarter earlier ({pct:+.1f}%), while funding two new mines",
                      "why": "Self-funded growth without new shares or debt protects existing holders."})
    pipe = growth_pipeline(co.get("milestones", []), today)
    if pipe:
        items.append({"id": "growth", "name": "Growth pipeline", "score": pipe["score"],
                      "detail": f"{pipe['done']} of {pipe['total']} milestones done"
                                + (f", {pipe['at_risk']} at risk" if pipe["at_risk"] else "")
                                + (f", {pipe['delayed']} delayed" if pipe["delayed"] else "")
                                + (f". Next: {pipe['next']}" if pipe.get("next") else ""),
                      "why": "Progress on the expansion (Dingo Range, Memot, 300koz+ target). Milestones hit lift it; slips and delays cut it."})
    score = round(sum(i["score"] for i in items) / len(items), 1) if items else None

    # how old the latest quarter is (quarter end + ~30 days to publication)
    stale = None
    try:
        q_end = pd.Timestamp(datetime.strptime(last["q"], "%b %Y")) + pd.offsets.MonthEnd(0)
        stale = int((pd.Timestamp(today) - q_end).days)
    except Exception:
        pass
    return {"score": score, "items": items, "latest": last["q"], "days_since_quarter_end": stale,
            "milestones": pipe["list"] if pipe else []}


def growth_pipeline(ms, today):
    """Milestones -> 0-10. Nothing done = 5, everything done = 10, delays pull it below 5.
    A dated target that has passed (plus a month's grace) without being done counts as delayed."""
    if not ms:
        return None
    pts = {"done": 1.0, "on_track": 0.0, "pending": 0.0, "at_risk": -0.5, "delayed": -1.5}
    out, total = [], 0.0
    for m in ms:
        st = m.get("status", "pending")
        if st != "done":
            try:
                due = pd.Timestamp(m["target"] + "-01") + pd.offsets.MonthEnd(0) + pd.Timedelta(days=31)
                if pd.Timestamp(today) > due:
                    st = "delayed"
            except Exception:
                pass
        total += pts.get(st, 0.0)
        out.append(dict(m, status=st))
    n = len(out)
    nxt = next((m for m in out if m["status"] != "done"), None)
    return {"score": clip10(5 + 5 * total / n), "total": n,
            "done": sum(m["status"] == "done" for m in out), "at_risk": sum(m["status"] == "at_risk" for m in out),
            "delayed": sum(m["status"] == "delayed" for m in out),
            "next": f"{nxt['project']}: {nxt['title']}" if nxt else None, "list": out}


def company_valuation(co, price, gold_usd):
    shares = co.get("shares_on_issue")
    if not shares or not price:
        return None
    last = co["quarters"][-1]
    g = co.get("guidance", {})
    mcap = price * shares / 1e6
    ev = mcap - last["cash_total"]
    out = {"mcap_m": round(mcap), "cash_m": last["cash_total"], "ev_m": round(ev)}
    if g.get("prod_low"):
        mid = (g["prod_low"] + g["prod_high"]) / 2
        out["ev_per_oz"] = round(ev * 1e6 / mid)
    if co.get("eps_last_fy_aud"):
        out["pe"] = round(price / co["eps_last_fy_aud"], 1)
    if co.get("nta_per_share_aud"):
        out["p_nta"] = round(price / co["nta_per_share_aud"], 1)
    return out


# ---------------------------------------------------------------- backtest stats
def fwd_stats(score, fwd):
    df = pd.concat([score, fwd], axis=1, join="inner").dropna()
    df = df[df.index >= BT_FROM]
    if len(df) < 30:
        return None
    df.columns = ["s", "r"]

    def grp(mask):
        sub = df[mask]
        if len(sub) < 5:
            return {"n": int(len(sub)), "avg": None, "up": None}
        return {"n": int(len(sub)), "avg": round(float(sub.r.mean()) * 100, 2),
                "up": round(float((sub.r > 0).mean()) * 100)}
    return {"bull": grp(df.s >= 6), "neutral": grp((df.s > 4) & (df.s < 6)), "bear": grp(df.s <= 4),
            "all": grp(df.s.notna()), "from": df.index[0].strftime("%Y-%m-%d"), "to": df.index[-1].strftime("%Y-%m-%d")}


# ---------------------------------------------------------------- main
def main():
    mock = os.environ.get("MOCK") == "1"
    if mock:
        raw, errors = mock_inputs(), []
    else:
        raw, errors = live_inputs()
    if "emr" not in raw or len(raw["emr"]) < 300:
        print("No EMR price data - keeping the previous data.json", file=sys.stderr)
        sys.exit(1)

    try:
        with open(os.path.join(ROOT, "company.json")) as fh:
            co = json.load(fh)
    except Exception as e:
        co = {}
        errors.append(f"company.json: {type(e).__name__}")

    emr = raw["emr"]
    idx = emr.index
    us = 0 if mock else 1          # US data closes after the ASX: use yesterday's
    series = {}
    if "gold" in raw:
        series["gold_usd"] = align(raw["gold"], idx, us)
    if "gold" in raw and "audusd" in raw:
        g_aud = (raw["gold"] / raw["audusd"].reindex(raw["gold"].index).ffill(limit=5)).dropna()
        series["gold_aud"] = align(g_aud, idx, us)
        series["audusd"] = align(raw["audusd"], idx, us)
    if "gdx" in raw and "gold" in raw:
        series["miners"] = align((raw["gdx"] / raw["gold"].reindex(raw["gdx"].index).ffill(limit=5)).dropna() * 100, idx, us)
    if "gdx" in raw and "audusd" in raw:
        gdx_aud = (raw["gdx"] / raw["audusd"].reindex(raw["gdx"].index).ffill(limit=5)).dropna()
        series["rs"] = (emr / align(gdx_aud, idx, us)).dropna()
    if "gold_aud" in series:
        series["valuation"] = valuation_z(emr, series["gold_aud"].dropna())
    if "emr_vol" in raw:
        v = raw["emr_vol"].reindex(idx).fillna(0)
        series["flows"] = (np.sign(emr.diff()).fillna(0) * v).cumsum() / 1e6
    if "axjo" in raw:
        series["asx"] = align(raw["axjo"], idx, 0)

    gold_usd_now = float(series["gold_usd"].dropna().iloc[-1]) if "gold_usd" in series else None
    today = datetime.now(timezone.utc).date()
    card = company_scorecard(co, gold_usd_now, today) if co else None
    desk = raw.get("desk")

    # ---- fundamental factor scores (full histories for market factors)
    hist_scores = {tf: {} for tf in TIMEFRAMES}
    factors_out = []
    for fid, name, kind, direction, weight, why in FACTORS:
        try:
            scores, changes, note, value, date = {}, {}, "", None, None
            if fid == "gold_desk":
                if not desk:
                    raise RuntimeError("no data from The Gold Read")
                src = desk.get("combined") or desk.get("totals") or {}
                for tf in TIMEFRAMES:
                    dtf = "yearly" if tf == LONG else tf
                    v = src.get(dtf)
                    if v is None:
                        v = (desk.get("totals") or {}).get(dtf)
                    scores[tf] = r1(v)
                g = desk.get("gold") or {}
                value, date = g.get("price"), (desk.get("updated") or "")[:10]
                note = f"The Gold Read updated {desk.get('updated', '?')}"
            elif fid == "company":
                if not card or card["score"] is None:
                    raise RuntimeError("no company data")
                scores = {tf: card["score"] for tf in TIMEFRAMES}
                value, date = card["score"], card["latest"]
                note = f"Based on the {card['latest']} quarter"
                if card["days_since_quarter_end"] and card["days_since_quarter_end"] > 125:
                    note += " - a newer quarterly report should be out; update company.json"
            else:
                s = series[fid].dropna()
                for tf, h in TIMEFRAMES.items():
                    if kind == "zscore":
                        sc = (5 + 2 * direction * s).clip(0, 10)
                        ch = None
                    else:
                        sc = change_score_tf(s, direction, kind, h, tf)
                        c = s.pct_change(h, fill_method=None) * 100 if kind == "pct" else s.diff(h)
                        ch = r1(c.iloc[-1]) if len(c.dropna()) else None
                    hist_scores[tf][fid] = sc.reindex(idx)
                    scores[tf] = r1(sc.iloc[-1])
                    changes[tf] = ch
                value, date = round(float(s.iloc[-1]), 3), s.index[-1].strftime("%Y-%m-%d")
                if fid == "valuation":
                    note = f"{value:+.2f} standard deviations vs its 3-year fair value against A$ gold " + \
                           ("(cheap)" if value < -0.5 else "(rich)" if value > 0.5 else "(about fair)")
                if fid == "gold_aud" and "audusd" in series:
                    note = f"US${gold_usd_now:,.0f} ÷ AUD/USD {float(series['audusd'].dropna().iloc[-1]):.4f}"
            factors_out.append({"id": fid, "name": name, "why": why, "kind": kind, "direction": direction,
                                "weights": {tf: tf_weight(weight, tf) for tf in TIMEFRAMES},
                                "scores": scores, "changes": changes, "value": value, "date": date, "note": note})
        except Exception as e:
            print(f"[{fid}] failed: {e}", file=sys.stderr)
            errors.append(f"{name}: {type(e).__name__}")

    for f in factors_out:   # a factor with no weight on a timeframe shows no score there
        for tf in TIMEFRAMES:
            if not f["weights"][tf]:
                f["scores"][tf] = None
                if f["changes"]:
                    f["changes"][tf] = None
    fa_totals, fa_mkt_hist = {}, {}
    for tf in TIMEFRAMES:
        num = sum(f["scores"][tf] * f["weights"][tf] for f in factors_out if f["scores"].get(tf) is not None)
        den = sum(f["weights"][tf] for f in factors_out if f["scores"].get(tf) is not None)
        fa_totals[tf] = round(num / den, 1) if den else None
        w = {f: tf_weight(next(x[4] for x in FACTORS if x[0] == f), tf) for f in hist_scores[tf]}
        w = {f: v for f, v in w.items() if v > 0}
        fa_mkt_hist[tf] = M.weighted_total(hist_scores[tf], w) if w else pd.Series(np.nan, index=idx)

    # ---- technicals on EMR's own chart (The Gold Read regime switch) + relative strength
    ta_out, ta_hist = None, {}
    try:
        inds = {k: {"id": k, "name": n, "why": w, "scores": {}, "values": {}, "active": {}}
                for k, n, w in M.TA_INDICATORS}
        inds["rs"] = {"id": "rs", "name": "Relative strength vs gold miners",
                      "why": "EMR vs GDX (in A$). Rising = EMR is outperforming its sector. Always counted (20%).",
                      "scores": {}, "values": {}, "active": {}}
        ta_tot, regime = {}, {}
        for tf, h in TIMEFRAMES.items():
            sc, rawv = M.ta_scores_p(emr, TA_PARAMS[tf])
            if tf == LONG:
                sw, trending = M.ta_regime_switch(sc, emr, ER_N[tf], med_window=1512, med_min=504)
            else:
                sw, trending = M.ta_regime_switch(sc, emr, ER_N[tf])
            er = M.efficiency_ratio(emr, ER_N[tf])
            total = sw
            if "rs" in series:
                rs_sc = change_score_tf(series["rs"], 1, "pct", h, tf).reindex(idx)
                total = (sw * (1 - RS_WEIGHT) + rs_sc * RS_WEIGHT).where(rs_sc.notna(), sw)
                inds["rs"]["scores"][tf] = r1(rs_sc.iloc[-1])
                ch = series["rs"].pct_change(h, fill_method=None).iloc[-1] * 100
                inds["rs"]["values"][tf] = r1(ch)
                inds["rs"]["active"][tf] = True
            ta_hist[tf] = total
            is_tr = bool(trending.iloc[-1])
            regime[tf] = {"mode": "trending" if is_tr else "ranging", "er": round(float(er.iloc[-1]), 2)}
            ta_tot[tf] = r1(total.iloc[-1])
            active = ["ma_stack", "breakout", "macd", "rsi_mom"] if is_tr else ["rsi_rev", "bb_rev"]
            for k, _n, _w in M.TA_INDICATORS:
                inds[k]["scores"][tf] = r1(sc[k].iloc[-1])
                inds[k]["values"][tf] = None if pd.isna(rawv[k].iloc[-1]) else round(float(rawv[k].iloc[-1]), 2)
                inds[k]["active"][tf] = k in active
        if not inds["rs"]["scores"]:
            del inds["rs"]
        ta_out = {"totals": ta_tot, "labels": {tf: label(v) for tf, v in ta_tot.items()}, "regime": regime,
                  "indicators": list(inds.values()), "params": TA_PARAMS, "rs_weight": RS_WEIGHT}
    except Exception as e:
        print("technicals failed:", e, file=sys.stderr)
        errors.append(f"Technicals: {type(e).__name__}")

    combined = {}
    for tf in TIMEFRAMES:
        a, b = fa_totals.get(tf), ta_out["totals"].get(tf) if ta_out else None
        combined[tf] = round((a + b) / 2, 1) if a is not None and b is not None else (a if b is None else b)

    # ---- price & key levels
    vi = M.vol_info(emr)
    price = float(emr.iloc[-1])
    emr_info = {
        "price": round(price, 3), "date": idx[-1].strftime("%Y-%m-%d"),
        "prev": round(float(emr.iloc[-2]), 3), "chg_pct": round((price / float(emr.iloc[-2]) - 1) * 100, 2),
        "ma50": round(float(emr.iloc[-50:].mean()), 3), "ma200": round(float(emr.iloc[-200:].mean()), 3),
        "hi52": round(float(emr.iloc[-252:].max()), 3), "lo52": round(float(emr.iloc[-252:].min()), 3),
        "atr": round(float(emr.diff().abs().ewm(span=14, adjust=False).mean().iloc[-1]), 3),
        "atr_pct": vi["atr_pct"], "atr_pctile": vi["percentile_1y"],
        "chg_1m": round((price / float(emr.iloc[-22]) - 1) * 100, 1),
        "chg_1y": round((price / float(emr.iloc[-253]) - 1) * 100, 1) if len(emr) > 253 else None,
        "spark": [round(float(x), 3) for x in emr.iloc[-66:]],
    }
    gold_info = None
    if "gold_aud" in series:
        gold_info = {"usd": round(gold_usd_now, 1), "aud": round(float(series["gold_aud"].dropna().iloc[-1]), 1),
                     "audusd": round(float(series["audusd"].dropna().iloc[-1]), 4)}

    # ---- backtest: what happened next after each reading (market data only, no fitting)
    backtest = {}
    for tf, h in TIMEFRAMES.items():
        fwd = emr.shift(-h) / emr - 1
        fa = fa_mkt_hist[tf]
        ta = ta_hist.get(tf)
        comb = ((fa + ta) / 2) if ta is not None else fa
        backtest[tf] = {"h": h, "fa": fwd_stats(fa, fwd), "ta": fwd_stats(ta, fwd) if ta is not None else None,
                        "combined": fwd_stats(comb, fwd)}

    # ---- chart series: last ~2 years
    N = 504
    chart = {"dates": [d.strftime("%Y-%m-%d") for d in idx[-N:]],
             "close": [round(float(x), 3) for x in emr.iloc[-N:]],
             "fa_mkt": {tf: [r1(x) for x in fa_mkt_hist[tf].iloc[-N:]] for tf in TIMEFRAMES},
             "ta": {tf: [r1(x) for x in ta_hist[tf].iloc[-N:]] for tf in ta_hist}}

    now = datetime.now(timezone.utc)
    data = {
        "updated": now.strftime("%Y-%m-%d %H:%M UTC"),
        "mock": mock,
        "emr": emr_info,
        "gold": gold_info,
        "fa": {"totals": fa_totals, "labels": {tf: label(v) for tf, v in fa_totals.items()}, "factors": factors_out,
               "market_now": {tf: r1(fa_mkt_hist[tf].iloc[-1]) for tf in TIMEFRAMES}},
        "ta": ta_out,
        "combined": combined,
        "combined_labels": {tf: label(v) for tf, v in combined.items()},
        "company": {"card": card, "valuation": company_valuation(co, price, gold_usd_now),
                    "guidance": co.get("guidance"), "quarters": co.get("quarters", []),
                    "catalysts": co.get("catalysts", []), "name": co.get("name"),
                    "debt_free": co.get("debt_free"), "hedged": co.get("hedged")} if co else None,
        "gold_desk": {"updated": desk.get("updated"), "labels": desk.get("labels"),
                      "combined": desk.get("combined"), "totals": desk.get("totals")} if desk else None,
        "backtest": backtest,
        "chart": chart,
        "errors": errors,
    }

    # history: one entry per day (latest run wins)
    hist_path = os.path.join(ROOT, "history.json")
    try:
        with open(hist_path) as fh:
            history = json.load(fh)
    except Exception:
        history = []
    day = now.strftime("%Y-%m-%d")
    history = [x for x in history if x.get("date") != day]
    history.append({"date": day, "price": emr_info["price"], "fa": fa_totals,
                    "ta": ta_out["totals"] if ta_out else None, "combined": combined,
                    "factors": {f["id"]: f["scores"] for f in factors_out}})
    history = history[-750:]
    changes = []
    if len(history) >= 2:
        prev = history[-2]
        data["previous"] = {"date": prev["date"], "combined": prev.get("combined", {})}
        for f in factors_out:
            p = prev.get("factors", {}).get(f["id"], {}).get("weekly")
            c = f["scores"].get("weekly")
            if p is not None and c is not None and abs(c - p) >= 0.5:
                changes.append({"name": f["name"], "from": p, "to": c})
        changes.sort(key=lambda x: -abs(x["to"] - x["from"]))
    data["what_changed"] = changes[:4]

    with open(os.path.join(ROOT, "data.json"), "w") as fh:
        json.dump(data, fh, indent=1, allow_nan=False)
    if not mock:
        with open(hist_path, "w") as fh:
            json.dump(history, fh, separators=(",", ":"))
    print(json.dumps({"fa": fa_totals, "ta": ta_out and ta_out["totals"], "combined": combined,
                      "errors": errors}, indent=1))


if __name__ == "__main__":
    main()
