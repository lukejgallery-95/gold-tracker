"""Walk-forward backtest of the gold fundamentals model.

For each test year from 2014 on, weights are fitted only on data before that
year (with a one-month gap), then scored on that year. Joining the test years
gives ~13 years of genuinely out-of-sample results instead of one split.

Each timeframe is tested with every combination of the three upgrades in
model.py (level, regime, trend) and compared with the original model
(default weights, change-only scores). The best combination per timeframe is
adopted only if it beats the original out-of-sample; it is written to
model.json, which the daily update reads.
"""
import itertools
import json
import os
import sys

os.environ.setdefault("HISTORY_YEARS", "16")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

import model as M
import update as U

FIRST_TEST_YEAR = 2014
SHRINK = 0.5
SPLIT = pd.Timestamp("2022-01-01")   # old regime vs new regime      # 50% fitted weights, 50% default weights


def ic(a, b):
    df = pd.concat([a, b], axis=1).dropna()
    if len(df) < 60:
        return None
    rk = df.rank()
    return float(round(rk.iloc[:, 0].corr(rk.iloc[:, 1]), 4))


def zone_stats(score, fwd):
    df = pd.concat([score, fwd], axis=1).dropna()
    df.columns = ["s", "r"]
    out = {"base_up_rate_pct": round(float((df.r > 0).mean() * 100), 1)}
    for name, mask in [("bullish", df.s >= 6), ("neutral", (df.s > 4) & (df.s < 6)),
                       ("bearish", df.s <= 4)]:
        sub = df[mask]
        out[name] = None if len(sub) < 20 else {
            "days": int(len(sub)),
            "avg_return_pct": round(float(sub.r.mean() * 100), 3),
            "up_rate_pct": round(float((sub.r > 0).mean() * 100), 1)}
    calls = df[(df.s >= 6) | (df.s <= 4)]
    if len(calls) >= 20:
        hits = ((calls.s >= 6) & (calls.r > 0)) | ((calls.s <= 4) & (calls.r < 0))
        out["hit_rate_pct"] = round(float(hits.mean() * 100), 1)
        out["calls_pct_of_days"] = round(len(calls) / len(df) * 100, 1)
    return out


def fit_weights(scores, fwd, mask, defaults):
    ics = {f: ic(s[mask], fwd[mask]) for f, s in scores.items()}
    pos = {f: max(v, 0.0) for f, v in ics.items() if v is not None}
    total_def = sum(defaults[f] for f in pos)
    s = sum(pos.values())
    w = {}
    for f in scores:
        if f not in pos or s <= 0:      # can't judge yet: keep default
            w[f] = defaults[f]
        else:
            w[f] = round(SHRINK * defaults[f] + (1 - SHRINK) * pos[f] / s * total_def, 3)
    return w


def main():
    get = U.make_loader(os.environ.get("MOCK") == "1")
    gold = get(("derived", "gold"))
    gold = gold[gold.index >= pd.Timestamp(U.START)]
    idx = gold.index
    print(f"gold: {len(gold)} obs {idx[0].date()} -> {idx[-1].date()}")

    specs, raws, errors = [], {}, []
    for fid, name, src, direction, weight, kind, why in U.FACTORS:
        sp = {"id": fid, "name": name, "src": src, "direction": direction,
              "kind": kind, "weight": weight}
        try:
            raws[fid] = get(src)
            specs.append(sp)
            print(f"{fid}: {len(raws[fid])} obs from {raws[fid].index[0].date()}")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
            print(f"[{fid}] failed: {e}", file=sys.stderr)
    defaults = {sp["id"]: sp["weight"] for sp in specs}
    mults = {sp["id"]: M.regime_mult(raws[sp["id"]], sp, idx, gold) for sp in specs}

    start = pd.Timestamp(f"{FIRST_TEST_YEAR}-01-01")
    years = sorted({d.year for d in idx if d.year >= FIRST_TEST_YEAR})
    combos = [dict(zip(("level", "regime", "trend"), c))
              for c in itertools.product([False, True], repeat=3)]
    result = {"period": [idx[0].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d")],
              "oos_from": start.strftime("%Y-%m-%d"), "timeframes": {}, "errors": errors}
    model_out = {}

    for tf, h in M.TF_H.items():
        fwd = gold.shift(-h) / gold - 1
        GAP_DAYS = int(h * 1.45) + 10   # keep training labels from overlapping the test year
        sc_cache = {lv: {sp["id"]: M.factor_scores(raws[sp["id"]], sp, tf, idx, lv) for sp in specs}
                    for lv in (False, True)}

        # ---- candidate factors: keep only if they help in BOTH regimes
        core_w = {f: w for f, w in defaults.items() if f not in U.CANDIDATES}
        per_a = (idx < SPLIT) & (idx >= pd.Timestamp("2012-01-01"))
        per_b = idx >= SPLIT
        base = M.weighted_total(sc_cache[False], core_w)
        cand_res, tf_defaults = {}, dict(core_w)
        for c in [f for f in defaults if f in U.CANDIDATES]:
            sc = sc_cache[False][c]
            with_c = M.weighted_total(sc_cache[False], dict(core_w, **{c: defaults[c]}))
            r = {"own_ic": {"2012-21": ic(sc[per_a], fwd[per_a]), "2022-26": ic(sc[per_b], fwd[per_b])},
                 "total_ic_without": {"2012-21": ic(base[per_a], fwd[per_a]), "2022-26": ic(base[per_b], fwd[per_b])},
                 "total_ic_with": {"2012-21": ic(with_c[per_a], fwd[per_a]), "2022-26": ic(with_c[per_b], fwd[per_b])}}
            ok = all((r["own_ic"][p] or -1) > 0 and
                     (r["total_ic_with"][p] or -1) > (r["total_ic_without"][p] or -1) for p in r["own_ic"])
            r["kept"] = ok
            cand_res[c] = r
            if ok:
                tf_defaults[c] = defaults[c]
            print(f"  [{tf}] candidate {c}: kept={ok} own {r['own_ic']} total {r['total_ic_without']} -> {r['total_ic_with']}")
        used = set(tf_defaults)
        sc_cache = {lv: {f: v for f, v in d.items() if f in used} for lv, d in sc_cache.items()}
        rejected = {f: 0.0 for f in defaults if f not in used}

        variants = {"original": {"opts": {}, "series": M.weighted_total(sc_cache[False], tf_defaults)}}

        for opts in combos:
            scores = sc_cache[opts["level"]]
            parts = []
            for y in years:
                train = idx < pd.Timestamp(f"{y}-01-01") - pd.Timedelta(days=GAP_DAYS)
                test = (idx >= pd.Timestamp(f"{y}-01-01")) & (idx < pd.Timestamp(f"{y + 1}-01-01"))
                w = fit_weights(scores, fwd, train, tf_defaults)
                tot = M.weighted_total(scores, w, mults if opts["regime"] else None)
                if opts["trend"]:
                    tot = M.trend_filter(tot, gold)
                parts.append(tot[test])
            name = "+".join(k for k, v in opts.items() if v) or "walk-forward weights"
            variants[name] = {"opts": opts, "series": pd.concat(parts)}

        res = {}
        for name, v in variants.items():
            s = v["series"][v["series"].index >= start]
            yearly = {str(y): ic(s[s.index.year == y], fwd[fwd.index.year == y]) for y in years}
            valid = [x for x in yearly.values() if x is not None]
            res[name] = {"opts": v["opts"], "ic": ic(s, fwd), "zones": zone_stats(s, fwd),
                         "years_positive": f"{sum(1 for x in valid if x > 0)}/{len(valid)}",
                         "yearly_ic": yearly}
        best = max((n for n in res if n != "original"), key=lambda n: res[n]["ic"] or -9)
        # must beat the original by a clear margin and win in at least as many years,
        # since picking the best of 8 variants flatters the winner
        yrs = lambda n: int(res[n]["years_positive"].split("/")[0])
        adopt = ((res[best]["ic"] or -9) >= (res["original"]["ic"] or -9) + 0.01
                 and yrs(best) >= yrs("original"))
        if adopt:
            opts = res[best]["opts"]
            final_w = fit_weights(sc_cache[opts["level"]], fwd, idx < idx[-1] - pd.Timedelta(days=GAP_DAYS), tf_defaults)
            model_out[tf] = {"opts": opts, "weights": dict(final_w, **rejected), "variant": best}
        else:
            model_out[tf] = {"opts": {}, "weights": dict(tf_defaults, **rejected), "variant": "original"}
        result["timeframes"][tf] = {"variants": res, "chosen": model_out[tf]["variant"],
                                    "candidates": cand_res}

        # ---- technicals: keep an indicator only if it worked in BOTH regimes
        ta_sc, _ = M.ta_scores(gold, tf)
        ta_ind = {}
        for k, sc in ta_sc.items():
            ta_ind[k] = {"2012-21": ic(sc[per_a], fwd[per_a]), "2022-26": ic(sc[per_b], fwd[per_b]),
                         "oos": ic(sc[idx >= start], fwd[idx >= start])}
            ta_ind[k]["kept"] = all((ta_ind[k][p] or -1) > 0 for p in ("2012-21", "2022-26"))
        kept = [k for k, v in ta_ind.items() if v["kept"]]
        fa = variants[model_out[tf]["variant"]]["series"] if model_out[tf]["variant"] != "original" \
            else variants["original"]["series"]
        fa = fa[fa.index >= start]
        groups = {
            "Fundamental": fa,
            "Technical: trend set (no selection)": M.ta_total(ta_sc, ["ma_stack", "breakout", "macd", "rsi_mom"]),
            "Technical: reversion set (no selection)": M.ta_total(ta_sc, ["rsi_rev", "bb_rev"]),
        }
        sw, _ = M.ta_regime_switch(ta_sc, gold, M.ER_N[tf])
        groups["Technical: regime switch (trend vs range)"] = sw
        groups["Combined (fundamental + regime switch)"] = (fa + sw) / 2
        if kept:
            groups["Technical: kept indicators"] = M.ta_total(ta_sc, kept)
            groups["Combined (fundamental + kept technical)"] = (fa + groups["Technical: kept indicators"]) / 2
        groups["Combined (fundamental + trend set)"] = (fa + groups["Technical: trend set (no selection)"]) / 2
        cmp_ = {}
        for name, ser in groups.items():
            ser = ser[ser.index >= start].dropna()
            yearly = [ic(ser[ser.index.year == y], fwd[fwd.index.year == y]) for y in years]
            valid = [x for x in yearly if x is not None]
            cmp_[name] = {"ic": ic(ser, fwd), "zones": zone_stats(ser, fwd),
                          "years_positive": f"{sum(1 for x in valid if x > 0)}/{len(valid)}",
                          "ic_2012_21": ic(ser[ser.index < SPLIT], fwd[fwd.index < SPLIT]),
                          "ic_2022_26": ic(ser[ser.index >= SPLIT], fwd[fwd.index >= SPLIT])}
        result["timeframes"][tf]["ta"] = {"indicators": ta_ind, "kept": kept, "compare": cmp_}
        model_out[tf]["ta_kept"] = kept
        print(f"  TA indicators [{tf}]:")
        for k, v in ta_ind.items():
            print(f"    {k:10} 2012-21 {v['2012-21']}  2022-26 {v['2022-26']}  oos {v['oos']}  kept={v['kept']}")
        print(f"  Head to head [{tf}] (2014-26):")
        for n, r in cmp_.items():
            z = r["zones"]
            print(f"    {n:42} IC {r['ic']} ({r['ic_2012_21']} / {r['ic_2022_26']})  hit {z.get('hit_rate_pct')} vs {z['base_up_rate_pct']}"
                  f"  yrs+ {r['years_positive']}  bull {z['bullish'] and z['bullish']['avg_return_pct']}  bear {z['bearish'] and z['bearish']['avg_return_pct']}")
        print(f"\n== {tf}: chosen {model_out[tf]['variant']}")
        for n, r in sorted(res.items(), key=lambda kv: -(kv[1]["ic"] or -9)):
            z = r["zones"]
            print(f"  {n:28} IC {r['ic']}  hit {z.get('hit_rate_pct')} vs {z['base_up_rate_pct']}"
                  f"  calls {z.get('calls_pct_of_days')}%  yrs+ {r['years_positive']}"
                  f"  bull {z['bullish'] and z['bullish']['avg_return_pct']}"
                  f"  bear {z['bearish'] and z['bearish']['avg_return_pct']}")

    result["model"] = model_out
    with open(os.path.join(U.ROOT, "backtest.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    with open(os.path.join(U.ROOT, "model.json"), "w") as fh:
        json.dump(model_out, fh, indent=1)
    print(json.dumps(model_out, indent=1))


if __name__ == "__main__":
    main()
