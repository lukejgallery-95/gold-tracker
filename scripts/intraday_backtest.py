"""Backtest the intraday technical score on Binance PAXG/USDT candles.

PAXG is a gold-backed token that tracks spot gold. Its candles are free and
go back to 2019. For each interval the score is compared with the move over
the next 1 and 4 candles, split into 2020-21 and 2022-26.
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
import requests

import model as M

HOSTS = ["https://data-api.binance.vision", "https://api.binance.com"]
INTERVALS = {"15m": 15, "1h": 60, "4h": 240, "1d": 1440}
START = pd.Timestamp("2020-01-01")
SPLIT = pd.Timestamp("2022-01-01")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def klines(interval):
    rows, start = [], int(START.timestamp() * 1000)
    while True:
        for h in HOSTS:
            try:
                r = requests.get(f"{h}/api/v3/klines", params={
                    "symbol": "PAXGUSDT", "interval": interval, "startTime": start, "limit": 1000},
                    timeout=30)
                r.raise_for_status()
                batch = r.json()
                break
            except Exception as e:
                print(f"{h} failed: {e}")
        else:
            raise RuntimeError("all Binance hosts failed")
        if not batch:
            break
        rows += batch
        start = batch[-1][0] + 1
        if len(batch) < 1000:
            break
        time.sleep(0.1)
    s = pd.Series([float(x[4]) for x in rows], index=pd.to_datetime([x[0] for x in rows], unit="ms"))
    return s[~s.index.duplicated()].iloc[:-1]  # drop the still-open candle


def ic(a, b):
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 200:
        return None
    rk = df.rank()
    return round(float(rk.iloc[:, 0].corr(rk.iloc[:, 1])), 4)


def zones(score, fwd):
    df = pd.concat([score, fwd], axis=1).dropna()
    df.columns = ["s", "r"]
    calls = df[(df.s >= 6) | (df.s <= 4)]
    hits = ((calls.s >= 6) & (calls.r > 0)) | ((calls.s <= 4) & (calls.r < 0))
    bull, bear = df[df.s >= 6].r, df[df.s <= 4].r
    return {"hit_rate_pct": round(float(hits.mean() * 100), 1) if len(calls) else None,
            "base_up_rate_pct": round(float((df.r > 0).mean() * 100), 1),
            "calls_pct": round(len(calls) / len(df) * 100, 1),
            "avg_bull_bp": round(float(bull.mean() * 1e4), 2) if len(bull) else None,
            "avg_bear_bp": round(float(bear.mean() * 1e4), 2) if len(bear) else None}


def main():
    out = {"symbol": "PAXGUSDT", "intervals": {}}
    for iv in INTERVALS:
        try:
            c = klines(iv)
        except Exception as e:
            out["intervals"][iv] = {"error": str(e)}
            continue
        print(f"{iv}: {len(c)} candles {c.index[0]} -> {c.index[-1]}")
        sw, trending, sc = M.intraday_score(c)
        res = {"candles": len(c), "from": str(c.index[0].date()), "horizons": {}}
        for h in (1, 4):
            fwd = c.shift(-h) / c - 1
            a, b = c.index < SPLIT, c.index >= SPLIT
            r = {"ic_all": ic(sw, fwd), "ic_2020_21": ic(sw[a], fwd[a]), "ic_2022_26": ic(sw[b], fwd[b]),
                 "zones": zones(sw, fwd),
                 "trend_set_ic": ic(M.ta_total(sc, ["ma_stack", "breakout", "macd", "rsi_mom"]), fwd),
                 "reversion_set_ic": ic(M.ta_total(sc, ["rsi_rev", "bb_rev"]), fwd)}
            yrs = {}
            for y in sorted(set(c.index.year)):
                m = c.index.year == y
                yrs[str(y)] = ic(sw[m], fwd[m])
            r["yearly_ic"] = yrs
            res["horizons"][f"next_{h}"] = r
            print(f"  next {h}: IC {r['ic_all']} ({r['ic_2020_21']} / {r['ic_2022_26']}) "
                  f"trend {r['trend_set_ic']} rev {r['reversion_set_ic']} {r['zones']} yrs {yrs}")
        out["intervals"][iv] = res
    with open(os.path.join(ROOT, "intraday_backtest.json"), "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
