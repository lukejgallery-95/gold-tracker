"""Backtest: how well has each factor's score predicted gold's next move?

For every trading day in the history, rebuild each factor's 0-10 score using
only data that would have been published by then, then compare it with gold's
return over the following day (daily), 5 days (weekly) or 21 days (monthly).

Weights are fitted on the first 70% of the history and tested on the last 30%
so the result isn't just curve-fitting. Writes backtest.json and
weights_suggested.json (copy to weights.json to use them on the site).
"""
import json
import os
import sys

os.environ.setdefault("HISTORY_YEARS", "16")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

import update as U

TRAIN_FRAC = 0.7
MIN_HIST = 252                      # need ~1y of changes before scoring
FWD = {"daily": 1, "weekly": 5, "monthly": 21}
# days after the data's own date before it is actually published
PUB_LAG = {"fred": 1, "cot": 3, "yahoo": 0, "derived": 0, "gld": 0}


def score_history(s, direction, kind, h):
    ch = s.pct_change(h, fill_method=None) * 100 if kind == "pct" else s.diff(h)
    sd = ch.rolling(U.LOOKBACK, min_periods=MIN_HIST).std()
    z = ch / sd
    return (5 + 2 * z * direction).clip(0, 10)


def cot_scores(s, h):
    sc = score_history(s, 1, "diff", h)
    pct = s.rolling(156, min_periods=52).apply(lambda x: (x <= x[-1]).mean(), raw=True)
    adj = np.where(pct >= 0.9, -1.5, np.where(pct <= 0.1, 1.5, 0.0))
    return (sc + adj).clip(0, 10)


def ic(a, b):
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 100:
        return None
    rk = df.rank()
    return float(round(rk.iloc[:, 0].corr(rk.iloc[:, 1]), 4))


def zone_stats(score, fwd):
    df = pd.concat([score, fwd], axis=1).dropna()
    df.columns = ["s", "r"]
    out = {}
    for name, mask in [("bullish", df.s >= 6), ("neutral", (df.s > 4) & (df.s < 6)),
                       ("bearish", df.s <= 4)]:
        sub = df[mask]
        if len(sub) < 20:
            out[name] = None
            continue
        out[name] = {
            "days": int(len(sub)),
            "avg_return_pct": round(float(sub.r.mean() * 100), 3),
            "up_rate_pct": round(float((sub.r > 0).mean() * 100), 1),
        }
    # hit rate = bullish calls that went up + bearish calls that went down
    calls = df[(df.s >= 6) | (df.s <= 4)]
    if len(calls) >= 20:
        hits = ((calls.s >= 6) & (calls.r > 0)) | ((calls.s <= 4) & (calls.r < 0))
        out["hit_rate_pct"] = round(float(hits.mean() * 100), 1)
    out["base_up_rate_pct"] = round(float((df.r > 0).mean() * 100), 1)
    return out


def weighted_total(scores, weights):
    fs = [f for f in weights if f in scores]
    num = sum(scores[f].fillna(0) * weights[f] for f in fs)
    den = sum(scores[f].notna() * weights[f] for f in fs)
    return num / den.replace(0, np.nan)


def main():
    get = U.make_loader(os.environ.get("MOCK") == "1")
    gold = get(("derived", "gold"))
    gold = gold[gold.index >= pd.Timestamp(U.START)]
    idx = gold.index
    print(f"gold: {len(gold)} obs {idx[0].date()} -> {idx[-1].date()}")
    fwd = {tf: gold.shift(-h) / gold - 1 for tf, h in FWD.items()}

    scores = {tf: {} for tf in FWD}
    meta, errors = {}, []
    for fid, name, src, direction, weight, kind, why in U.FACTORS:
        try:
            s = get(src).dropna()
            lag = PUB_LAG.get(src[0], 0)
            print(f"{fid}: {len(s)} obs {s.index[0].date()} -> {s.index[-1].date()}, median gap {s.index.to_series().diff().median()}")
            meta[fid] = {"name": name, "default_weight": weight,
                         "start": s.index[0].strftime("%Y-%m-%d")}
            for tf in FWD:
                if fid == "cot":
                    sc = cot_scores(s, {"daily": 1, "weekly": 1, "monthly": 4}[tf])
                else:
                    sc = score_history(s, direction, kind, U.TIMEFRAMES[tf])
                sc.index = sc.index + pd.Timedelta(days=lag)
                sc = sc[~sc.index.duplicated(keep="last")]
                scores[tf][fid] = sc.reindex(sc.index.union(idx)).ffill(limit=7).reindex(idx)
        except Exception as e:
            print(f"[{fid}] failed: {e}", file=sys.stderr)
            errors.append(f"{name}: {type(e).__name__}: {e}")

    split = idx[int(len(idx) * TRAIN_FRAC)]
    result = {"period": [idx[0].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d")],
              "split": split.strftime("%Y-%m-%d"), "factors": {}, "totals": {},
              "errors": errors}
    suggested = {}

    for tf in FWD:
        r = fwd[tf]
        train, test = idx < split, idx >= split
        tf_w = {}
        for fid, sc in scores[tf].items():
            m = result["factors"].setdefault(fid, dict(meta[fid], **{"ic": {}}))
            m["ic"][tf] = {"train": ic(sc[train], r[train]), "test": ic(sc[test], r[test]),
                           "all": ic(sc, r)}
            m.setdefault("zones", {})[tf] = zone_stats(sc[test], r[test])
            tr = m["ic"][tf]["train"]
            tf_w[fid] = max(tr, 0.0) if tr is not None else 0.0
        tot = sum(tf_w.values())
        if tot > 0:
            # scale so weights sum to the same total as the defaults
            scale = sum(meta[f]["default_weight"] for f in tf_w) / tot
            tf_w = {f: round(w * scale, 2) for f, w in tf_w.items()}
        else:
            tf_w = {f: meta[f]["default_weight"] for f in tf_w}
        suggested[tf] = tf_w

        default_w = {f: meta[f]["default_weight"] for f in scores[tf]}
        old_tot = weighted_total(scores[tf], default_w)
        new_tot = weighted_total(scores[tf], tf_w)
        result["totals"][tf] = {
            "default": {"ic_test": ic(old_tot[test], r[test]), "ic_train": ic(old_tot[train], r[train]),
                        "zones_test": zone_stats(old_tot[test], r[test])},
            "tuned": {"ic_test": ic(new_tot[test], r[test]), "ic_train": ic(new_tot[train], r[train]),
                      "zones_test": zone_stats(new_tot[test], r[test])},
        }

    result["suggested_weights"] = suggested
    root = U.ROOT
    with open(os.path.join(root, "backtest.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    with open(os.path.join(root, "weights_suggested.json"), "w") as fh:
        json.dump(suggested, fh, indent=1)
    print(json.dumps({k: result[k] for k in ("period", "split", "totals", "errors")}, indent=1))
    for fid, m in result["factors"].items():
        print(fid, m["start"], {tf: m["ic"][tf] for tf in FWD})
    print("suggested:", json.dumps(suggested))


if __name__ == "__main__":
    main()
