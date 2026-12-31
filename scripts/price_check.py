"""Test only: do the saved MetalCharts prices agree with gold futures on Yahoo? Prints gaps in %, never prices."""
import pandas as pd
import save_prices as P
import update as U

bars = P.load()
m = pd.DataFrame.from_dict(bars, orient="index", columns=["open", "high", "low", "close"])
m.index = pd.to_datetime(m.index)
wk = m[m.index.weekday < 5]
rng = (wk.high / wk.low - 1) * 100
flat = int((wk.high == wk.low).sum())
y = pd.concat({f: U.fetch_yahoo("GC=F", f) for f in ("high", "low", "close")}, axis=1).dropna()
j = wk.join(y, rsuffix="_y", how="inner")
gap = (j.close / j.close_y - 1) * 100
corr = j.close.pct_change().corr(j.close_y.pct_change())
lead = {k: round(float(j.close.pct_change().corr(j.close_y.pct_change().shift(k))), 2) for k in (-1, 0, 1)}
ry = (j.high_y / j.low_y - 1) * 100
print("::notice::" + f"{len(wk)} trading days ({wk.index[0].date()} to {wk.index[-1].date()}), {len(m) - len(wk)} weekend bars, "
      f"{flat} flat bars, {len(j)} days match. Close gap vs futures: average {gap.mean():+.2f}%, smallest {gap.min():+.2f}%, "
      f"largest {gap.max():+.2f}%. Daily moves correlation {corr:.2f} (shifted a day either way: {lead}). "
      f"Average day's range {rng.mean():.2f}% vs {ry.mean():.2f}% on futures.")
miss = [str(d.date()) for d in y.index if wk.index[0] <= d <= wk.index[-1] and d not in wk.index]
print("::notice::Futures days with no saved price: " + (", ".join(miss) or "none"))
print("::notice::Biggest gaps: " + ", ".join(f"{d.date()} {g:+.2f}%" for d, g in gap[(gap - gap.median()).abs().sort_values(ascending=False).index[:4]].items()))
