"""Test only: can the swing rule run on free data?

Current rule: close > 200-day average, 50-day > 200-day, RSI(5) < 30.
Free rule:    close > 10-month average, 2-month > 10-month (World Bank monthly
              averages, finished months only), RSI(5) < 30 worked out from the
              last 21 daily bars (all a free 30-day price feed gives).
Both buy at the next open and sell on the first close above the 5-day average
(max 10 days), through the same code as swing.py. The free rule was fixed
before this was run; the other variants only show how sensitive it is.
Writes swing_free_test.json. Nothing on the site reads it.
"""
import io
import json
import os

import numpy as np
import pandas as pd
import requests

import swing as S
import model as M
import update as U

MONTHLY = "https://raw.githubusercontent.com/datasets/gold-prices/main/data/monthly.csv"   # World Bank Pink Sheet
BARS = 21          # trading days in a 30-day window
READY_DAY = 8      # a month's average is only used from the 8th of the next month (published around the 2nd-5th)


def monthly_avgs(idx, n, ready_day=READY_DAY):
    """Average of the last n finished months, as it was known on each day of idx."""
    r = requests.get(MONTHLY, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    s = pd.Series(df.Price.values, index=pd.PeriodIndex(df.Date, freq="M")).astype(float)
    a = s.rolling(n).mean()
    known = [d.to_period("M") - (1 if d.day >= ready_day else 2) for d in idx]
    return pd.Series(a.reindex(known).values, index=idx)


def rsi_short(c, n=5, bars=BARS):
    """RSI using only the last `bars` closes, as the live free version would."""
    return pd.Series([np.nan if i < bars - 1 else float(M.rsi(c.iloc[i - bars + 1:i + 1], n).iloc[-1])
                      for i in range(len(c))], index=c.index)


def report(df, filt, trig):
    t = S.trades(df, (filt & trig).fillna(False), "bounce")
    out = {"all": S.stats(t), "sum_pct": round(float(t.ret.sum() * 100), 1),
           "worst_trade_pct": round(float(t.ret.min() * 100), 2), "days_filter_on_pct": round(float(filt.mean() * 100), 1),
           "periods": {}}
    base_all = S.baseline(df, filt.fillna(False), "bounce")
    ok = True
    for pn, a, b in S.PERIODS:
        tt = t[(t.index >= a) & (t.index < b)]
        base = base_all[(base_all.index >= a) & (base_all.index < b)].dropna()
        st = S.stats(tt)
        edge = None if st is None else round(st["avg_pct"] - float(base.mean() * 100), 3)
        out["periods"][pn] = {"stats": st, "baseline_avg_pct": round(float(base.mean() * 100), 3), "edge_pct": edge}
        ok &= st is not None and st["trades"] >= S.MIN_TRADES and edge > 0
    out["passes_all_periods"] = bool(ok)
    return t, out


def main():
    df = S.load_ohlc()
    df = df[df.index < pd.Timestamp.now().normalize()] if os.environ.get("MOCK") != "1" else df
    c = df.c
    rsi_full, rsi_21 = M.rsi(c, 5) < 30, rsi_short(c) < 30
    d200, d50 = c.rolling(200).mean(), c.rolling(50).mean()
    m = {n: monthly_avgs(df.index, n) for n in (2, 8, 10, 12)}
    old = (c > d200) & (d50 > d200)
    free = (c > m[10]) & (m[2] > m[10])
    start = d200.first_valid_index()          # judge both from the day the current rule can first run
    keep = pd.Series(df.index >= start, index=df.index)
    runs = {
        "current rule": (old, rsi_full),
        "FREE RULE (10m, 2m>10m, 21-bar RSI)": (free, rsi_21),
        "check: free trend, full RSI": (free, rsi_full),
        "check: 10m only": (c > m[10], rsi_21),
        "check: 8m": ((c > m[8]) & (m[2] > m[8]), rsi_21),
        "check: 12m": ((c > m[12]) & (m[2] > m[12]), rsi_21),
        "check: no trend filter": (keep, rsi_21),
    }
    out, tr = {"from": str(start.date()), "to": str(df.index[-1].date()), "days": int(keep.sum()), "rules": {}}, {}
    for k, (f, g) in runs.items():
        tr[k], out["rules"][k] = report(df, f & keep, g)
    a, b = tr["current rule"], tr["FREE RULE (10m, 2m>10m, 21-bar RSI)"]
    same = a.index.intersection(b.index)
    out["overlap"] = {"same_signal_day": len(same), "only_current": S.stats(a.drop(same)), "only_free": S.stats(b.drop(same)),
                      "only_free_trades": [{"signal": str(i.date()), "ret_pct": round(r.ret * 100, 2)} for i, r in b.drop(same).iterrows()],
                      "only_current_trades": [{"signal": str(i.date()), "ret_pct": round(r.ret * 100, 2)} for i, r in a.drop(same).iterrows()]}
    out["agreement"] = {"trend_same_pct": round(float((old == free)[keep].mean() * 100), 1),
                        "rsi_signal_same_pct": round(float((rsi_full == rsi_21)[keep].mean() * 100), 2)}
    out["last_day"] = {"current_on": bool(old.iloc[-1]), "free_on": bool(free.iloc[-1]), "close": round(float(c.iloc[-1]), 1),
                       "avg10m": round(float(m[10].iloc[-1]), 1), "rsi5": round(float(M.rsi(c, 5).iloc[-1]), 1),
                       "rsi5_21bars": round(float(rsi_short(c.iloc[-60:]).iloc[-1]), 1)}
    with open(os.path.join(U.ROOT, "swing_free_test.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    for k, v in out["rules"].items():
        print(k, v["all"], v["sum_pct"], {p: q["edge_pct"] for p, q in v["periods"].items()}, v["passes_all_periods"])


if __name__ == "__main__":
    main()
