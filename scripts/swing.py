"""Swing setup backtest: buy the dip in an uptrend (longs only).

Signal on day t's close, enter at day t+1's open, exit either after N days at
the close, or on the first close above the 5-day average (max 10 days).
Every combination of trend filter x dip trigger is tested separately in
2000-11, 2012-21 and 2022-26; a setup only counts as robust if it beats the
plain "buy any day in the same trend" baseline in all three periods.
Writes swing_backtest.json; the daily update reads it to show today's status.
"""
import json
import os
import sys

os.environ.setdefault("HISTORY_YEARS", "27")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

import model as M
import update as U

COST = 0.0003          # round-trip cost/slippage as a fraction (~$1.10 at $3,700)
PERIODS = [("2000-11", "2000-01-01", "2012-01-01"), ("2012-21", "2012-01-01", "2022-01-01"),
           ("2022-26", "2022-01-01", "2100-01-01")]
HOLDS = [1, 3, 5]
MIN_TRADES = 25
# The rule the site follows. Fixed on purpose, so it can't swap to another rule when the ranking shifts slightly.
# It keeps first place while it still beats the baseline in all three periods; otherwise the ranking decides.
SITE_RULE = ("above 200MA & 50>200", "RSI(5) < 30", "bounce")


def load_ohlc():
    if os.environ.get("MOCK") == "1":
        idx = pd.bdate_range("2000-01-03", "2026-12-04")
        rng = np.random.default_rng(1)
        c = pd.Series(300 * np.exp(np.cumsum(rng.normal(0.0003, 0.011, len(idx)))), index=idx)
        o = c.shift(1) * np.exp(rng.normal(0, 0.003, len(idx)))
        h = np.maximum(o, c) * (1 + abs(rng.normal(0, 0.004, len(idx))))
        l = np.minimum(o, c) * (1 - abs(rng.normal(0, 0.004, len(idx))))
        return pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna()
    cols = {f: U.fetch_yahoo("GC=F", f, start="2000-01-01") for f in ("open", "high", "low", "close")}
    df = pd.concat(cols, axis=1, join="inner").dropna()
    df.columns = ["o", "h", "l", "c"]
    df = df[(df.h >= df.l) & (df.o > 0)]
    return df


def signals(df):
    c, h, l = df.c, df.h, df.l
    sma200, sma50 = c.rolling(200).mean(), c.rolling(50).mean()
    rsi2, rsi5 = M.rsi(c, 2), M.rsi(c, 5)
    ibs = (c - l) / (h - l).replace(0, np.nan)
    filters = {
        "above 200MA": c > sma200,
        "above 200MA & 50>200": (c > sma200) & (sma50 > sma200),
        "200MA rising": sma200 > sma200.shift(20),
    }
    triggers = {
        "RSI(2) < 10": rsi2 < 10,
        "RSI(2) < 5": rsi2 < 5,
        "IBS < 0.2 (close near low)": ibs < 0.2,
        "close at 5-day low": c <= c.rolling(5).min(),
        "3 down closes": (c.diff() < 0) & (c.diff().shift(1) < 0) & (c.diff().shift(2) < 0),
        "RSI(5) < 30": rsi5 < 30,
    }
    info = {"rsi2": rsi2, "rsi5": rsi5, "ibs": ibs, "sma200": sma200, "sma50": sma50}
    return filters, triggers, info


def trades(df, sig, hold, tail=2):
    """Non-overlapping trades. hold = int days, or 'bounce' (exit on close > 5d SMA, max 10).
    tail=1 also picks up a trade bought at the latest day's open. open = not sold yet (marked at the last close)."""
    o, c, l = df.o.values, df.c.values, df.l.values
    sma5 = df.c.rolling(5).mean().values
    s = sig.values
    out, i, n = [], 0, len(df)
    while i < n - tail:
        if not s[i]:
            i += 1
            continue
        e = i + 1
        entry = o[e]
        if hold == "bounce":
            x = e
            while x < min(n - 1, e + 9) and not c[x] > sma5[x]:
                x += 1
            is_open = x < e + 9 and not c[x] > sma5[x]
        else:
            x = min(n - 1, e + hold - 1)
            is_open = x < e + hold - 1
        ret = c[x] / entry - 1 - COST
        mae = l[e:x + 1].min() / entry - 1
        out.append((df.index[i], ret, mae, x - e + 1, df.index[e], entry, df.index[x], c[x], is_open))
        i = x + 1
    return pd.DataFrame(out, columns=["date", "ret", "mae", "days", "buy_date", "buy", "sell_date", "sell", "open"]).set_index("date")


def stats(t):
    if len(t) == 0:
        return None
    w, lo = t.ret[t.ret > 0], t.ret[t.ret <= 0]
    return {"trades": int(len(t)), "win_pct": round(float((t.ret > 0).mean() * 100), 1),
            "avg_pct": round(float(t.ret.mean() * 100), 3),
            "avg_win_pct": round(float(w.mean() * 100), 2) if len(w) else None,
            "avg_loss_pct": round(float(lo.mean() * 100), 2) if len(lo) else None,
            "profit_factor": round(float(w.sum() / -lo.sum()), 2) if len(lo) and lo.sum() < 0 else None,
            "avg_days": round(float(t.days.mean()), 1),
            "avg_mae_pct": round(float(t.mae.mean() * 100), 2),
            "worst_mae_pct": round(float(t.mae.min() * 100), 2)}


def last_trades(df, sig, hold, count=10):
    """The most recent trades of one rule, newest first, for the table on the Backtests tab."""
    day = lambda d: d.strftime("%Y-%m-%d")
    t = trades(df, sig, hold, tail=1).tail(count).iloc[::-1]
    return [{"signal": day(i), "buy_date": day(r.buy_date), "buy": round(float(r.buy), 1),
             "sell_date": None if r.open else day(r.sell_date), "sell": round(float(r.sell), 1),
             "days": int(r.days), "ret_pct": round(float(r.ret * 100), 2), "open": bool(r.open)}
            for i, r in t.iterrows()]


def baseline(df, filt, hold):
    """Return from entering at the next open on ANY day the filter is on, sold the same way as the rule."""
    if hold == "bounce":
        o, c, n = df.o.values, df.c.values, len(df)
        up = c > df.c.rolling(5).mean().values
        r = pd.Series(np.nan, index=df.index)
        for i in np.flatnonzero(filt.values):
            for x in range(i + 1, min(n, i + 11)):
                if up[x] or x == i + 10:           # first close above the 5-day average, or day 10
                    r.iloc[i] = c[x] / o[i + 1] - 1 - COST
                    break
        return r[filt]
    r = df.c.shift(-hold) / df.o.shift(-1) - 1 - COST
    return r[filt]


def main():
    df = load_ohlc()
    print(f"gold OHLC: {len(df)} days {df.index[0].date()} -> {df.index[-1].date()}")
    filters, triggers, info = signals(df)
    results = []
    for fn, f in filters.items():
        for tn, tr in triggers.items():
            sig = (f & tr).fillna(False)
            for hold in HOLDS + ["bounce"]:
                t = trades(df, sig, hold)
                row = {"filter": fn, "trigger": tn, "exit": f"{hold} days" if hold != "bounce" else "bounce (close > 5d avg, max 10d)",
                       "all": stats(t), "periods": {}}
                robust = True
                for pn, a, b in PERIODS:
                    tt = t[(t.index >= a) & (t.index < b)]
                    base = baseline(df, f.fillna(False), hold)
                    base = base[(base.index >= a) & (base.index < b)].dropna()
                    st = stats(tt)
                    edge = None if st is None else round(st["avg_pct"] - float(base.mean() * 100), 3)
                    row["periods"][pn] = {"stats": st, "baseline_avg_pct": round(float(base.mean() * 100), 3),
                                          "edge_pct": edge}
                    if st is None or st["trades"] < MIN_TRADES or edge is None or edge <= 0:
                        robust = False
                row["robust"] = robust
                row["min_edge_pct"] = min((p["edge_pct"] or -9) for p in row["periods"].values())
                results.append(row)

    robust = sorted([r for r in results if r["robust"]], key=lambda r: -r["min_edge_pct"])
    robust.sort(key=lambda r: (r["filter"], r["trigger"], r["exit"].split()[0]) != SITE_RULE)   # stable: only moves SITE_RULE up
    print(f"\n{len(robust)} of {len(results)} setups beat the baseline in all three periods\n")
    for r in robust[:15]:
        a = r["all"]
        print(f"{r['filter']:22} | {r['trigger']:26} | {r['exit']:32} | n {a['trades']:4} win {a['win_pct']}% "
              f"avg {a['avg_pct']}% PF {a['profit_factor']} MAE {a['avg_mae_pct']}% | edge by period "
              + " / ".join(f"{p['edge_pct']}" for p in r["periods"].values()))
    if not robust:
        for r in sorted(results, key=lambda r: -r["min_edge_pct"])[:8]:
            print("near miss:", r["filter"], "|", r["trigger"], "|", r["exit"], {k: v["edge_pct"] for k, v in r["periods"].items()})

    # the best rule's latest trades (same rule the site shows, robust[0])
    recent = []
    if robust:
        b = robust[0]
        hold = "bounce" if b["exit"].startswith("bounce") else int(b["exit"].split()[0])
        recent = last_trades(df, (filters[b["filter"]] & triggers[b["trigger"]]).fillna(False), hold)

    # today's status for the site
    last = df.index[-1]
    today = {"date": last.strftime("%Y-%m-%d"), "close": round(float(df.c.iloc[-1]), 2),
             "rsi2": round(float(info["rsi2"].iloc[-1]), 1), "rsi5": round(float(info["rsi5"].iloc[-1]), 1),
             "ibs": round(float(info["ibs"].iloc[-1]), 2), "sma200": round(float(info["sma200"].iloc[-1]), 2),
             "filters": {k: bool(v.iloc[-1]) for k, v in filters.items()},
             "triggers": {k: bool(v.iloc[-1]) for k, v in triggers.items()}}
    out = {"generated": pd.Timestamp.now("UTC").strftime("%Y-%m-%d"), "cost_pct": COST * 100, "robust_count": len(robust),
           "robust": robust[:10], "all_tested": len(results), "today": today, "last_trades": recent, "results": results}
    with open(os.path.join(U.ROOT, "swing_backtest.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print("\ntoday:", json.dumps(today))


if __name__ == "__main__":
    main()
