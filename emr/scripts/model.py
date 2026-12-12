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
TF_H = {"daily": 1, "weekly": 5, "monthly": 21, "yearly": 252}
COT_H = {"daily": 1, "weekly": 1, "monthly": 4, "yearly": 52}
ER_N = {"daily": 21, "weekly": 63, "monthly": 126, "yearly": 252}
LEVEL_WIN = {"daily": 21, "weekly": 63, "monthly": 126, "yearly": 252}
REGIME_WIN = 252
REGIME_FLOOR = 0.25
PUB_LAG = {"special": 1, "fred": 1, "fred_smooth": 1, "gpr": 2, "cot": 3, "yahoo": 0, "derived": 0, "gld": 0}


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
            lv = level_score(s, 1, {"daily": 4, "weekly": 13, "monthly": 26, "yearly": 52}[tf])
            sc = (sc + lv) / 2
    elif kind == "seasonal":
        sc = seasonal_score(s, TF_H[tf])
    elif kind == "zscore":   # already a z-score
        sc = (5 + 2 * direction * s).clip(0, 10)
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


# ---------------------------------------------------------------- technicals
# All computed from gold's daily closes. Parameters scale with the timeframe.
TA_PARAMS = {
    "daily":   {"ma": (5, 10, 20),   "don": 10, "rsi": 5,  "macd": (6, 13, 5),   "bb": 10},
    "weekly":  {"ma": (10, 20, 50),  "don": 20, "rsi": 14, "macd": (12, 26, 9),  "bb": 20},
    "monthly": {"ma": (20, 50, 200), "don": 55, "rsi": 30, "macd": (24, 52, 18), "bb": 50},
    "yearly":  {"ma": (50, 100, 200), "don": 252, "rsi": 60, "macd": (50, 100, 36), "bb": 100},
}
TA_INDICATORS = [
    ("ma_stack", "MA stack", "Price vs three moving averages and how they're stacked. Trend-following."),
    ("breakout", "Range position (Donchian)", "Where price sits in its recent high-low range. Near the top = breakout."),
    ("macd", "MACD histogram", "Momentum accelerating or fading."),
    ("rsi_mom", "RSI as momentum", "High RSI read as strength (trend-following)."),
    ("rsi_rev", "RSI as mean reversion", "High RSI read as overbought (fade it)."),
    ("bb_rev", "Bollinger %B reversion", "Stretched above the upper band = due a pullback."),
]


def rsi(p, n):
    d = p.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn)


def ta_scores(gold, tf):
    """Return ({indicator: score series 0-10}, {indicator: raw value series})."""
    return ta_scores_p(gold, TA_PARAMS[tf])


def ta_scores_p(gold, P, z_window=LOOKBACK, z_min=MIN_HIST):
    p = gold
    a, b, c = (p.rolling(n, min_periods=n).mean() for n in P["ma"])
    stack = ((p > a).astype(int) * 2 - 1) + ((p > b).astype(int) * 2 - 1) + ((p > c).astype(int) * 2 - 1) \
        + ((a > b).astype(int) * 2 - 1) + ((b > c).astype(int) * 2 - 1)
    stack = (5 + stack).where(c.notna())
    hi, lo = p.rolling(P["don"]).max(), p.rolling(P["don"]).min()
    don = (10 * (p - lo) / (hi - lo)).clip(0, 10)
    f, s, sig = P["macd"]
    macd = p.ewm(span=f, adjust=False).mean() - p.ewm(span=s, adjust=False).mean()
    hist = macd - macd.ewm(span=sig, adjust=False).mean()
    macd_sc = (5 + 2 * hist / hist.rolling(z_window, min_periods=z_min).std()).clip(0, 10)
    r = rsi(p, P["rsi"])
    m, sd = p.rolling(P["bb"]).mean(), p.rolling(P["bb"]).std()
    pb = (p - (m - 2 * sd)) / (4 * sd)
    scores = {"ma_stack": stack, "breakout": don, "macd": macd_sc,
              "rsi_mom": (r / 10).clip(0, 10), "rsi_rev": (10 - r / 10).clip(0, 10),
              "bb_rev": (10 * (1 - pb)).clip(0, 10)}
    raw = {"ma_stack": stack - 5, "breakout": don * 10, "macd": hist, "rsi_mom": r, "rsi_rev": r,
           "bb_rev": pb * 100}
    return scores, raw


def ta_total(scores, kept):
    use = {k: 1.0 for k in kept if k in scores}
    return weighted_total(scores, use) if use else None


def vol_info(gold):
    """Close-based ATR proxy: average daily move in $ and %, plus its 1y percentile."""
    move = gold.diff().abs().ewm(span=14, adjust=False).mean()
    pct = move / gold * 100
    rank = float((pct.iloc[-252:] <= pct.iloc[-1]).mean())
    return {"atr_usd": round(float(move.iloc[-1]), 1), "atr_pct": round(float(pct.iloc[-1]), 2),
            "percentile_1y": round(rank * 100)}


def efficiency_ratio(gold, n=63):
    """Kaufman efficiency ratio: 1 = straight-line trend, 0 = pure chop."""
    return (gold - gold.shift(n)).abs() / gold.diff().abs().rolling(n).sum()


def ta_regime_switch(scores, gold, n=63, med_window=756, med_min=252):
    """Use trend indicators when gold is trending more than usual, reversion when choppier.
    'Usual' = rolling 3-year median of the efficiency ratio (no fitting)."""
    er = efficiency_ratio(gold, n)
    trending = er > er.rolling(med_window, min_periods=med_min).median()
    trend = ta_total(scores, ["ma_stack", "breakout", "macd", "rsi_mom"])
    rev = ta_total(scores, ["rsi_rev", "bb_rev"])
    return trend.where(trending, rev).where(er.notna()), trending


# ---------------------------------------------------------------- intraday
# Same indicators on PAXG candles. Must match the JavaScript in index.html.
INTRA_PARAMS = {"ma": (10, 20, 50), "don": 20, "rsi": 14, "macd": (12, 26, 9), "bb": 20}
INTRA_ER_N, INTRA_MED, INTRA_Z = 63, 500, 500


def intraday_score(close):
    sc, raw = ta_scores_p(close, INTRA_PARAMS, z_window=INTRA_Z, z_min=200)
    sw, trending = ta_regime_switch(sc, close, INTRA_ER_N, INTRA_MED, 200)
    return sw, trending, sc


# ---------------------------------------------------------------- seasonality & valuation
def seasonal_score(gold, h, min_years=5, window=3):
    """For each date: how gold did over the next h trading days from the same
    time of year (+/- window days) in all EARLIER years. Score = 5 + t-stat."""
    fwd = (np.log(gold.shift(-h) / gold)).dropna()
    df = pd.DataFrame({"r": fwd.values, "y": fwd.index.year, "d": np.minimum(fwd.index.dayofyear, 365)})
    P = df.pivot_table(index="y", columns="d", values="r", aggfunc="mean").reindex(columns=range(1, 366))
    wrap = pd.concat([P.iloc[:, -window:], P, P.iloc[:, :window]], axis=1)
    P = wrap.T.rolling(2 * window + 1, center=True, min_periods=1).mean().T.iloc[:, window:-window]
    P.columns = range(1, 366)
    n = P.notna().cumsum().shift(1)
    s1 = P.fillna(0).cumsum().shift(1)
    s2 = (P.fillna(0) ** 2).cumsum().shift(1)
    mean = s1 / n
    sd = np.sqrt((s2 / n - mean ** 2).clip(lower=0) * n / (n - 1))
    t = (mean / (sd / np.sqrt(n))).where(n >= min_years)
    stack = t.stack()
    idx = gold.index
    keys = list(zip(idx.year, np.minimum(idx.dayofyear, 365)))
    vals = [stack.get(k, np.nan) for k in keys]
    return (5 + pd.Series(vals, index=idx, dtype=float)).clip(0, 10)


def seasonal_stats(gold, h, window=3):
    """Today's seasonal history for display: avg % move, years up, years counted."""
    fwd = (gold.shift(-h) / gold - 1).dropna()
    d = gold.index[-1].dayofyear
    rows = []
    for y in sorted(set(fwd.index.year)):
        if y >= gold.index[-1].year:
            continue
        sel = fwd[(fwd.index.year == y) & (abs(fwd.index.dayofyear - d) <= window)]
        if len(sel):
            rows.append(float(sel.mean()))
    if not rows:
        return None
    return {"avg_pct": round(float(np.mean(rows)) * 100, 2), "years_up": int(sum(r > 0 for r in rows)),
            "years": len(rows)}


def valuation_residual(gold, real_yield, dollar, window=756, step=5):
    """Gold vs its own 3-year relationship with real yields and the dollar.
    Positive = gold expensive vs that model, negative = cheap."""
    df = pd.concat([np.log(gold), real_yield, np.log(dollar)], axis=1, join="inner").dropna()
    df.columns = ["g", "ry", "d"]
    out = pd.Series(np.nan, index=df.index)
    X = np.column_stack([np.ones(len(df)), df.ry.values, df.d.values])
    y = df.g.values
    for i in range(window, len(df), step):
        coef, *_ = np.linalg.lstsq(X[i - window:i], y[i - window:i], rcond=None)
        res = y[i - window:i + 1] - X[i - window:i + 1] @ coef
        out.iloc[i] = (res[-1] - res[:-1].mean()) / res[:-1].std()
    if len(df) > window:  # always score the latest day
        coef, *_ = np.linalg.lstsq(X[-window - 1:-1], y[-window - 1:-1], rcond=None)
        res = y[-window - 1:] - X[-window - 1:] @ coef
        out.iloc[-1] = (res[-1] - res[:-1].mean()) / res[:-1].std()
    return out.ffill(limit=step)
