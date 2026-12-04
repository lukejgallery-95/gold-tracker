"""Shared scoring model used by both the daily update and the backtest.

Every function returns full daily histories aligned to gold's trading days,
using only data that would have been published by each date. The live site
takes the last row; the backtest uses the whole history.

Options per timeframe (chosen by the backtest, stored in model.json):
  level  - blend the change score with a level score (value vs its own
           recent average), because slow trends in fundamentals matter more
           than single moves
  regime - down-weight a factor while its recent link to gold has the wrong
           sign (e.g. real yields during 2022-24 central-bank buying)
  trend  - only allow a bullish call when gold is above its 200-day MA and a
           bearish call when below; otherwise pull the score to neutral
"""
import numpy as np
import pandas as pd

LOOKBACK = 756
MIN_HIST = 252
TF_H = {"daily": 1, "weekly": 5, "monthly": 21}
COT_H = {"daily": 1, "weekly": 1, "monthly": 4}
LEVEL_WIN = {"daily": 21, "weekly": 63, "monthly": 126}
REGIME_WIN = 252
REGIME_FLOOR = 0.25
PUB_LAG = {"fred": 1, "fred_smooth": 1, "gpr": 2, "cot": 3, "yahoo": 0, "derived": 0, "gld": 0}


def _align(sc, idx, lag_days):
    sc = sc.copy()
    sc.index = sc.index + pd.Timedelta(days=lag_days)
    sc = sc[~sc.index.duplicated(keep="last")]
    return sc.reindex(sc.index.union(idx)).ffill(limit=7).reindex(idx)


def change_score(s, direction, kind, h):
    ch = s.pct_change(h, fill_method=None) * 100 if kind == "pct" else s.diff(h)
    sd = ch.rolling(LOOKBACK, min_periods=MIN_HIST).std()
    return (5 + 2 * direction * ch / sd).clip(0, 10)


def level_score(s, direction, win):
    m = s.rolling(win, min_periods=win // 2).mean()
    dev = s - m
    sd = dev.rolling(LOOKBACK, min_periods=MIN_HIST).std()
    return (5 + 2 * direction * dev / sd).clip(0, 10)


def cot_score(s, h):
    sc = change_score(s, 1, "diff", h)
    pct = s.rolling(156, min_periods=52).apply(lambda x: (x <= x[-1]).mean(), raw=True)
    adj = pd.Series(np.where(pct >= 0.9, -1.5, np.where(pct <= 0.1, 1.5, 0.0)), index=s.index)
    return (sc + adj).clip(0, 10)


def factor_scores(raw, spec, tf, idx, level=False):
    fid, src, direction, kind = spec["id"], spec["src"], spec["direction"], spec["kind"]
    s = raw.dropna()
    if fid == "cot":
        sc = cot_score(s, COT_H[tf])
        if level:
            lv = level_score(s, 1, {"daily": 4, "weekly": 13, "monthly": 26}[tf])
            sc = (sc + lv) / 2
    elif kind == "level":
        sd = s.rolling(LOOKBACK, min_periods=MIN_HIST).std()
        sc = (5 + 2 * direction * s / sd).clip(0, 10)
    else:
        sc = change_score(s, direction, kind, TF_H[tf])
        if level and fid not in ("momentum", "trend6m"):
            sc = (sc + level_score(s, direction, LEVEL_WIN[tf])) / 2
    return _align(sc, idx, PUB_LAG.get(src[0], 0))


def regime_mult(raw, spec, idx, gold):
    """1.0 while the factor's last-year link to gold has the expected sign, else 0.25."""
    s = raw.dropna()
    ch = s.pct_change(fill_method=None) if spec["kind"] == "pct" else s.diff()
    ch = _align(ch * spec["direction"], idx, PUB_LAG.get(spec["src"][0], 0))
    if spec["id"] == "cot":  # weekly series: compare weekly changes
        ch = _align((s.diff()), idx, PUB_LAG["cot"])
        g = gold.pct_change(5, fill_method=None)
    else:
        g = gold.pct_change(fill_method=None)
    corr = ch.rolling(REGIME_WIN, min_periods=REGIME_WIN // 2).corr(g)
    return pd.Series(np.where(corr < 0, REGIME_FLOOR, 1.0), index=idx).where(corr.notna(), 1.0)


def weighted_total(scores, weights, mults=None):
    num, den = 0, 0
    for f, w in weights.items():
        if f not in scores:
            continue
        ww = w * (mults[f] if mults is not None and f in mults else 1.0)
        num = num + scores[f].fillna(0) * ww
        den = den + scores[f].notna() * ww
    return num / den.replace(0, np.nan)


def trend_filter(total, gold):
    ma200 = gold.rolling(200, min_periods=150).mean()
    above = gold > ma200
    out = total.copy()
    out[(total > 5) & ~above] = 5 + (total[(total > 5) & ~above] - 5) * 0.3
    out[(total < 5) & above] = 5 + (total[(total < 5) & above] - 5) * 0.3
    return out


def build(raws, specs, gold, tf, opts, weights):
    """Return (total, scores, mults) histories for one timeframe."""
    idx = gold.index
    scores, mults = {}, {}
    for sp in specs:
        if sp["id"] not in raws:
            continue
        scores[sp["id"]] = factor_scores(raws[sp["id"]], sp, tf, idx, opts.get("level", False))
        if opts.get("regime"):
            mults[sp["id"]] = regime_mult(raws[sp["id"]], sp, idx, gold)
    total = weighted_total(scores, weights, mults if opts.get("regime") else None)
    if opts.get("trend"):
        total = trend_filter(total, gold)
    return total, scores, mults
