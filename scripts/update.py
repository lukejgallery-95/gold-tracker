"""Gold fundamentals tracker - daily data update.

Pulls free data (FRED, Yahoo Finance, CFTC, SPDR), scores each factor 0-10
(0 = very bearish for gold, 5 = neutral, 10 = very bullish) on daily, weekly
and monthly timeframes, then writes data.json and appends to history.json.

Scoring: the change over each timeframe is compared with how big that change
normally is (z-score vs the last ~3 years). score = 5 + 2 * z * direction,
clipped to 0-10. direction = +1 if a rise is bullish for gold, -1 if bearish.
"""
import io
import json
import math
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {"User-Agent": "Mozilla/5.0 (gold-fundamentals-tracker)"}
YEARS = int(os.environ.get("HISTORY_YEARS", "5"))
START = (datetime.now(timezone.utc) - timedelta(days=365 * YEARS)).strftime("%Y-%m-%d")
LOOKBACK = 756          # ~3 years of daily observations for "normal" move size
TIMEFRAMES = {"daily": 1, "weekly": 5, "monthly": 21}   # trading days

# id, name, source, direction, weight, change type, why
FACTORS = [
    ("real_yield", "10Y real yield (TIPS)", ("fred", "DFII10"), -1, 2.0, "diff",
     "Gold pays no interest. Falling real yields cut the cost of holding it."),
    ("dollar", "US dollar index (DXY)", ("yahoo", "DX-Y.NYB"), -1, 2.0, "pct",
     "Gold is priced in dollars. A weaker dollar usually lifts gold."),
    ("fed_path", "2Y Treasury yield (Fed path)", ("fred", "DGS2"), -1, 1.5, "diff",
     "Falling 2Y yields mean markets expect Fed cuts."),
    ("breakevens", "10Y inflation expectations", ("fred", "T10YIE"), 1, 1.0, "diff",
     "Rising expected inflation boosts demand for a hedge."),
    ("credit", "High-yield credit spreads", ("fred", "BAMLH0A0HYM2"), 1, 0.5, "diff",
     "Widening spreads signal stress and safe-haven demand."),
    ("vix", "VIX (equity fear)", ("fred", "VIXCLS"), 1, 0.5, "diff",
     "Risk-off moods tend to help gold, until forced selling hits."),
    ("gold_eur", "Gold in euros", ("derived", "gold_eur"), 1, 0.75, "pct",
     "Gold rising in euros too means real demand, not just a weak dollar."),
    ("etf_flows", "GLD money flow (OBV, m shares)", ("gld", None), 1, 1.0, "diff",
     "Volume flowing into the largest gold ETF on up days vs down days."),
    ("cot", "COT speculator positioning", ("cot", None), 1, 1.0, "diff",
     "Speculators adding longs is bullish, but extreme crowding is a warning."),
    ("momentum", "Gold price momentum", ("derived", "gold"), 1, 1.0, "pct",
     "Price confirmation: are fundamentals and price agreeing?"),
    # candidates added Dec 2026: kept per timeframe only if the backtest shows
    # they help in BOTH 2011-21 and 2022-26 (see model.json)
    ("gpr", "Geopolitical risk (7-day avg)", ("gpr", None), 1, 1.0, "diff",
     "Conflict and fragmentation risk from news coverage (Caldara-Iacoviello)."),
    ("epu", "US policy uncertainty (7-day avg)", ("fred_smooth", "USEPUINDXD"), 1, 1.0, "diff",
     "Tariff, fiscal and policy chaos (Baker-Bloom-Davis index)."),
    ("term_premium", "10Y term premium", ("fred", "THREEFYTP10"), 1, 1.0, "diff",
     "Extra yield demanded for long bonds: a gauge of debt and debasement worries."),
    ("trend6m", "6-month trend (vs 126-day avg)", ("derived", "trend6m"), 1, 1.0, "level",
     "How far gold sits above or below its 6-month average."),
    ("seasonal", "Seasonality", ("derived", "gold_long"), 1, 1.0, "seasonal",
     "How gold has done from this time of year over the following day/week/month, in all earlier years since 2000."),
    ("valuation", "Valuation vs yields & dollar", ("special", "valuation"), -1, 1.0, "zscore",
     "Gold vs its own 3-year relationship with real yields and the dollar. Cheap = bullish."),
]
CANDIDATES = {"gpr", "epu", "term_premium", "trend6m", "seasonal", "valuation"}


# ---------------------------------------------------------------- fetchers
YAHOO_BACKUP = {"DTWEXBGS": "DX-Y.NYB", "VIXCLS": "^VIX", "DEXUSEU": "EURUSD=X"}


def fetch_fred(series_id):
    last = None
    for attempt in range(2):
        try:
            return _fetch_fred(series_id)
        except Exception as e:
            last = e
            print(f"FRED {series_id} attempt {attempt + 1} failed: {e}")
    if series_id in YAHOO_BACKUP:
        print(f"FRED {series_id} -> using Yahoo {YAHOO_BACKUP[series_id]}")
        return fetch_yahoo(YAHOO_BACKUP[series_id])
    raise last


def _fetch_fred(series_id):
    key = os.environ.get("FRED_API_KEY", "").strip()
    if key:
        r = requests.get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={"series_id": series_id, "api_key": key, "file_type": "json",
                    "observation_start": START},
            headers=UA, timeout=45)
        r.raise_for_status()
        obs = r.json()["observations"]
        s = pd.Series({o["date"]: o["value"] for o in obs})
    else:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         params={"id": series_id, "cosd": START}, headers=UA, timeout=20)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        s = pd.Series(df.iloc[:, 1].values, index=df.iloc[:, 0].values)
    s = pd.to_numeric(s, errors="coerce").dropna()
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def fetch_yahoo(symbol, field="close", start=None):
    r = requests.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
                     params={"period1": int(pd.Timestamp(start or START).timestamp()),
                             "period2": int(datetime.now(timezone.utc).timestamp()), "interval": "1d"}, headers=UA, timeout=30)
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    closes = res["indicators"]["quote"][0][field]
    idx = pd.to_datetime(res["timestamp"], unit="s").normalize()
    s = pd.Series(closes, index=idx, dtype="float64").dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_gold():
    try:
        return fetch_yahoo("GC=F")
    except Exception as e:  # fallback: stooq spot
        print("yahoo gold failed, trying stooq:", e)
        r = requests.get("https://stooq.com/q/d/l/", params={"s": "xauusd", "i": "d"},
                         headers=UA, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        s = pd.Series(df["Close"].values, index=pd.to_datetime(df["Date"]))
        return s.dropna().sort_index()


def fetch_gld():
    """On-balance volume for GLD in millions of shares (flow proxy)."""
    close = fetch_yahoo("GLD")
    vol = fetch_yahoo("GLD", "volume")
    df = pd.concat([close, vol], axis=1, join="inner").dropna()
    sign = np.sign(df.iloc[:, 0].diff()).fillna(0)
    return (sign * df.iloc[:, 1]).cumsum() / 1e6


def fetch_gpr():
    r = requests.get("https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
                     headers=UA, timeout=60)
    r.raise_for_status()
    df = pd.read_excel(io.BytesIO(r.content))
    cols = {c.lower(): c for c in df.columns}
    dcol = next(cols[c] for c in cols if c in ("date", "day"))
    vcol = cols.get("gprd_ma7") or cols.get("gprd")
    d = df[dcol]
    idx = pd.to_datetime(d.astype(str), format="%Y%m%d", errors="coerce") if d.dtype != "datetime64[ns]" else d
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values, index=idx)
    s = s[s.index.notna()].dropna()
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_sentiment():
    """Myfxbook community outlook for XAUUSD (needs a free Myfxbook account,
    stored as GitHub secrets MYFXBOOK_EMAIL / MYFXBOOK_PASSWORD)."""
    email, pw = os.environ.get("MYFXBOOK_EMAIL", ""), os.environ.get("MYFXBOOK_PASSWORD", "")
    if not email or not pw:
        return None
    base = "https://www.myfxbook.com/api"
    r = requests.get(f"{base}/login.json", params={"email": email, "password": pw}, headers=UA, timeout=30)
    j = r.json()
    if j.get("error"):
        raise RuntimeError("Myfxbook login failed: " + str(j.get("message")))
    sess = j["session"]
    try:
        o = requests.get(f"{base}/get-community-outlook.json", params={"session": sess},
                         headers=UA, timeout=30).json()
        sym = next(x for x in o["symbols"] if x["name"].upper() in ("XAUUSD", "GOLD"))
        return {"long_pct": float(sym["longPercentage"]), "short_pct": float(sym["shortPercentage"])}
    finally:
        requests.get(f"{base}/logout.json", params={"session": sess}, headers=UA, timeout=15)


def fetch_cot():
    r = requests.get(
        "https://publicreporting.cftc.gov/resource/6dca-aqww.json",
        params={"cftc_contract_market_code": "088691",
                "$order": "report_date_as_yyyy_mm_dd DESC", "$limit": str(max(300, YEARS * 53))},
        headers=UA, timeout=30)
    r.raise_for_status()
    rows = r.json()
    data = {}
    for row in rows:
        oi = float(row["open_interest_all"])
        net = float(row["noncomm_positions_long_all"]) - float(row["noncomm_positions_short_all"])
        data[row["report_date_as_yyyy_mm_dd"][:10]] = 100 * net / oi
    s = pd.Series(data)
    s.index = pd.to_datetime(s.index)
    return s.sort_index()  # net speculator long as % of open interest


# ---------------------------------------------------------------- scoring
def clip_score(x):
    return float(round(min(10.0, max(0.0, x)), 1))


def score_series(s, direction, kind, horizons):
    """Return {tf: (score, change)} using z-score of the latest change."""
    out = {}
    for tf, h in horizons.items():
        if len(s) <= h + 20:
            continue
        if kind == "level":
            ch = s.copy()
        else:
            ch = s.pct_change(h, fill_method=None) * 100 if kind == "pct" else s.diff(h)
        ch = ch.dropna()
        hist = ch.iloc[-LOOKBACK:]
        sd = hist.std()
        last = float(ch.iloc[-1])
        z = 0.0 if not sd or math.isnan(sd) else last / sd
        out[tf] = (clip_score(5 + 2 * z * direction), round(last, 3))
    return out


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


# ---------------------------------------------------------------- mock data
def mock_series(seed, start=100.0, vol=1.0, freq="B"):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=1200, freq=freq)
    return pd.Series(start + np.cumsum(rng.normal(0, vol, len(idx))), index=idx)


# ---------------------------------------------------------------- main
def make_loader(mock=False, cache=None):
    cache = {} if cache is None else cache

    def get(src):
        kind, arg = src
        keyname = f"{kind}:{arg}"
        if keyname in cache:
            return cache[keyname]
        if mock:
            s = mock_series(abs(hash(keyname)) % 1000,
                            2000 if "gold" in keyname else 50,
                            15 if "gold" in keyname else 0.5,
                            "W-TUE" if kind == "cot" else "B")
            if kind == "cot":
                s = s.clip(-20, 60)
        elif kind == "fred":
            s = fetch_fred(arg)
        elif kind == "yahoo":
            try:
                s = fetch_yahoo(arg)
            except Exception as e:
                print(f"Yahoo {arg} failed ({e}), trying FRED")
                s = fetch_fred({"DX-Y.NYB": "DTWEXBGS", "EURUSD=X": "DEXUSEU"}[arg])
        elif kind == "gld":
            s = fetch_gld()
        elif kind == "gpr":
            s = fetch_gpr()
        elif kind == "fred_smooth":
            s = fetch_fred(arg).rolling(7, min_periods=5).mean().dropna()
        elif kind == "cot":
            s = fetch_cot()
        elif arg == "gold":
            s = fetch_gold()
        elif arg == "gold_long":
            s = fetch_yahoo("GC=F", start="2000-01-01")
        elif kind == "special" and arg == "valuation":
            import model as M
            s = M.valuation_residual(get(("derived", "gold")), get(("fred", "DFII10")),
                                     get(("yahoo", "DX-Y.NYB"))).dropna()
        elif arg == "trend6m":
            g = get(("derived", "gold"))
            s = (g / g.rolling(126, min_periods=100).mean() - 1).dropna() * 100
        elif arg == "gold_eur":
            gold = get(("derived", "gold"))
            eur = get(("yahoo", "EURUSD=X"))  # USD per EUR
            df = pd.concat([gold, eur], axis=1, join="inner").dropna()
            s = df.iloc[:, 0] / df.iloc[:, 1]
        cache[keyname] = s
        return s

    return get


def main():
    mock = os.environ.get("MOCK") == "1"
    errors, cache = [], {}

    get = make_loader(mock, cache)

    factors_out = []
    for fid, name, src, direction, weight, kind, why in FACTORS:
        try:
            s = get(src)
            if fid == "cot":
                # weekly data: daily & weekly both use last report, monthly = 4 reports
                res = score_series(s, direction, kind, {"daily": 1, "weekly": 1, "monthly": 4})
                pct = float((s.iloc[-156:] <= s.iloc[-1]).mean())  # 3y percentile
                adj = -1.5 if pct >= 0.9 else (1.5 if pct <= 0.1 else 0.0)
                res = {tf: (clip_score(sc + adj), c) for tf, (sc, c) in res.items()}
                note = f"Net long {s.iloc[-1]:.1f}% of OI, {pct*100:.0f}th percentile (3y)"
                if adj < 0:
                    note += " - crowded long, score cut"
                elif adj > 0:
                    note += " - washed out, score boosted"
            elif kind in ("seasonal", "zscore"):
                res = {tf: (5.0, None) for tf in TIMEFRAMES}  # real scores come from the model
                note = ""
                if kind == "seasonal":
                    import model as M
                    st = M.seasonal_stats(s, 21)
                    if st:
                        note = (f"Next month from this date: avg {st['avg_pct']:+.2f}%, "
                                f"up in {st['years_up']} of {st['years']} years")
                        s = s.iloc[-1:]  # display value
                else:
                    note = f"{s.iloc[-1]:+.2f} standard deviations vs its 3-year fair value"
            else:
                res = score_series(s, direction, kind, TIMEFRAMES)
                note = ""
            factors_out.append({
                "id": fid, "name": name, "why": why, "weight": weight,
                "direction": direction, "change_type": kind, "note": note,
                "value": round(float(s.iloc[-1]), 3),
                "date": s.index[-1].strftime("%Y-%m-%d"),
                "scores": {tf: v[0] for tf, v in res.items()},
                "changes": {tf: v[1] for tf, v in res.items()},
            })
        except Exception as e:
            print(f"[{fid}] failed: {e}", file=sys.stderr)
            errors.append(f"{name}: {type(e).__name__}")

    # ---- scores and totals from the shared model (same code as the backtest)
    import model as M
    try:
        with open(os.path.join(ROOT, "model.json")) as fh:
            cfg = json.load(fh)
    except Exception:
        cfg = {}
    totals, model_info = {}, {}
    try:
        gold = get(("derived", "gold"))
        specs = [{"id": fid, "src": src, "direction": d, "kind": k, "weight": w}
                 for fid, name, src, d, w, k, why in FACTORS
                 if any(f["id"] == fid for f in factors_out)]
        raws = {sp["id"]: get(sp["src"]) for sp in specs}
        for tf in TIMEFRAMES:
            c = cfg.get(tf, {})
            opts = c.get("opts", {})
            weights = {sp["id"]: c.get("weights", {}).get(sp["id"], sp["weight"]) for sp in specs}
            total, scores, mults = M.build(raws, specs, gold, tf, opts, weights)
            totals[tf] = None if pd.isna(total.iloc[-1]) else round(float(total.iloc[-1]), 1)
            model_info[tf] = {"variant": c.get("variant", "original"), "opts": opts}
            for f in factors_out:
                v = scores[f["id"]].iloc[-1]
                f["scores"][tf] = None if pd.isna(v) else round(float(v), 1)
                m = float(mults[f["id"]].iloc[-1]) if f["id"] in mults else 1.0
                f.setdefault("weights", {})[tf] = round(weights[f["id"]] * m, 2)
                f.setdefault("regime_off", {})[tf] = m < 1
    except Exception as e:
        print("model scoring failed, falling back to simple scores:", e, file=sys.stderr)
        errors.append(f"Model: {type(e).__name__}")
        for tf in TIMEFRAMES:
            num = sum(f["scores"][tf] * f["weight"] for f in factors_out if f["scores"].get(tf) is not None)
            den = sum(f["weight"] for f in factors_out if f["scores"].get(tf) is not None)
            totals[tf] = round(num / den, 1) if den else None
    data_weights_source = model_info

    # ---- technicals (regime switch: trend indicators when trending, reversion when choppy)
    ta_out, combined = None, {}
    try:
        gold = get(("derived", "gold"))
        ER_N = {"daily": 21, "weekly": 63, "monthly": 126}
        inds = {k: {"id": k, "name": n, "why": w, "scores": {}, "values": {}, "active": {}}
                for k, n, w in M.TA_INDICATORS}
        ta_tot, regime = {}, {}
        for tf in TIMEFRAMES:
            sc, raw = M.ta_scores(gold, tf)
            sw, trending = M.ta_regime_switch(sc, gold, ER_N[tf])
            er = M.efficiency_ratio(gold, ER_N[tf])
            is_tr = bool(trending.iloc[-1])
            regime[tf] = {"mode": "trending" if is_tr else "ranging", "er": round(float(er.iloc[-1]), 2)}
            ta_tot[tf] = None if pd.isna(sw.iloc[-1]) else round(float(sw.iloc[-1]), 1)
            active = ["ma_stack", "breakout", "macd", "rsi_mom"] if is_tr else ["rsi_rev", "bb_rev"]
            for k in inds:
                v = sc[k].iloc[-1]
                inds[k]["scores"][tf] = None if pd.isna(v) else round(float(v), 1)
                rv = raw[k].iloc[-1]
                inds[k]["values"][tf] = None if pd.isna(rv) else round(float(rv), 2)
                inds[k]["active"][tf] = k in active
            if totals.get(tf) is not None and ta_tot[tf] is not None:
                combined[tf] = round((totals[tf] + ta_tot[tf]) / 2, 1)
        ta_out = {"totals": ta_tot, "labels": {tf: label(v) for tf, v in ta_tot.items()},
                  "regime": regime, "indicators": list(inds.values()), "vol": M.vol_info(gold),
                  "params": M.TA_PARAMS}
    except Exception as e:
        print("technicals failed:", e, file=sys.stderr)
        errors.append(f"Technicals: {type(e).__name__}")

    gold_info = None
    try:
        g = get(("derived", "gold"))
        gold_info = {
            "price": round(float(g.iloc[-1]), 2), "date": g.index[-1].strftime("%Y-%m-%d"),
            "ma50": round(float(g.iloc[-50:].mean()), 2),
            "ma200": round(float(g.iloc[-200:].mean()), 2),
        }
        try:  # spot price at update time, so the page compares spot with spot
            r = requests.get("https://api.gold-api.com/price/XAU", headers=UA, timeout=15)
            gold_info["spot_close"] = round(float(r.json()["price"]), 2)
        except Exception as e:
            print("spot close failed:", e)
    except Exception as e:
        errors.append(f"Gold price: {type(e).__name__}")

    # ---- retail sentiment: recorded daily so it can be backtested once history builds up
    sentiment = None
    sent_path = os.path.join(ROOT, "sentiment_history.json")
    try:
        with open(sent_path) as fh:
            sent_hist = json.load(fh)
    except Exception:
        sent_hist = []
    if not mock:
        try:
            snap = fetch_sentiment()
            if snap:
                day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
                sent_hist = [x for x in sent_hist if x["date"] != day] + [dict(date=day, **snap)]
                with open(sent_path, "w") as fh:
                    json.dump(sent_hist, fh, separators=(",", ":"))
        except Exception as e:
            print("sentiment failed:", e, file=sys.stderr)
            errors.append(f"Retail sentiment: {type(e).__name__}")
    if sent_hist:
        last = sent_hist[-1]
        sentiment = {"date": last["date"], "long_pct": last["long_pct"], "short_pct": last["short_pct"],
                     "contrarian_score": round(10 - last["long_pct"] / 10, 1), "days_recorded": len(sent_hist),
                     "prev_long_pct": sent_hist[-2]["long_pct"] if len(sent_hist) > 1 else None}

    now = datetime.now(timezone.utc)
    data = {
        "updated": now.strftime("%Y-%m-%d %H:%M UTC"),
        "mock": mock,
        "gold": gold_info,
        "totals": totals,
        "labels": {tf: label(v) for tf, v in totals.items()},
        "factors": factors_out,
        "ta": ta_out,
        "sentiment": sentiment,
        "combined": combined,
        "model": data_weights_source,
        "errors": errors,
    }

    # history: one entry per day (latest run wins)
    hist_path = os.path.join(ROOT, "history.json")
    try:
        with open(hist_path) as fh:
            history = json.load(fh)
    except Exception:
        history = []
    today = now.strftime("%Y-%m-%d")
    history = [h for h in history if h.get("date") != today]
    history.append({
        "date": today, "totals": totals,
        "ta_totals": ta_out["totals"] if ta_out else None, "combined": combined,
        "gold": gold_info["price"] if gold_info else None,
        "factors": {f["id"]: f["scores"] for f in factors_out},
    })
    history = history[-500:]

    # what changed since previous saved day
    changes = []
    if len(history) >= 2:
        prev = history[-2]
        data["previous"] = {"date": prev["date"], "totals": prev.get("totals", {})}
        for f in factors_out:
            p = prev.get("factors", {}).get(f["id"], {}).get("daily")
            c = f["scores"].get("daily")
            if p is not None and c is not None and abs(c - p) >= 0.5:
                changes.append({"name": f["name"], "from": p, "to": c})
        changes.sort(key=lambda x: -abs(x["to"] - x["from"]))
    data["what_changed"] = changes[:4]

    with open(os.path.join(ROOT, "data.json"), "w") as fh:
        json.dump(data, fh, indent=1)
    if not mock:
        with open(hist_path, "w") as fh:
            json.dump(history, fh, separators=(",", ":"))
    print(json.dumps({"totals": totals, "errors": errors}, indent=1))


if __name__ == "__main__":
    main()
