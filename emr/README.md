# EMR Desk

Daily bias dashboard for Emerald Resources (ASX: EMR), built the same way as The Gold Read. Scores fundamentals and technicals from 0 (bearish) to 10 (bullish) on daily, weekly, monthly and yearly timeframes, plus an overall score. Updates itself every weekday at 07:40 UTC (after the ASX close) via GitHub Actions and is hosted free on GitHub Pages.

## Where it lives
This folder sits inside the gold-tracker repo, so GitHub Pages serves it at
`https://lukejgallery-95.github.io/gold-tracker/emr/`. The daily update is the
"Update EMR data" workflow (`.github/workflows/emr-update.yml`), which runs every
weekday at 07:40 UTC and only touches files in this folder. No API keys needed.

## Timeframes
Weekly, monthly, yearly and 3-5 year (scored on ~4-year moves, 1008 trading days).

## Fundamental factors
| Factor | Bullish when | Weight (week · month · year · 3-5y) |
|---|---|---|
| Gold price in A$ (gold ÷ AUD/USD) | rising | 2 · 2 · 2 · 1.5 |
| The Gold Read outlook (its combined score; 3-5y uses its yearly) | high | 1.5 · 1.5 · 1.5 · 1 |
| Gold miners vs gold (GDX ÷ gold) | rising | 1 · 1 · 1 · 0.5 |
| EMR valuation vs A$ gold (3-year fit) | cheap | 1 · 1 · 1.5 · 2 |
| EMR money flow (on-balance volume) | rising | 1 · 1 · 1 · 0 |
| ASX 200 | rising | 0.5 · 0.5 · 0.5 · 0 |
| Company scorecard incl. growth pipeline (company.json) | strong | 1 · 1.5 · 2 · 3 |

## Technicals
Same regime-switching set as The Gold Read (`scripts/model.py` is the same file), run on EMR's own chart, plus relative strength vs GDX in A$ (20% of the technical total).

## Updating company.json each quarter
Emerald reports quarterly in late January, April, July and October. After each report, add a line at the end of `quarters`:

```json
{"q": "Dec 2026", "produced": 25000, "aisc": 1000, "cash_total": 560.0, "note": ""}
```

`produced` = ounces produced, `aisc` = US$/oz, `cash_total` = cash + bullion + listed investments in A$ millions. Also bump `fy_quarters_reported` (reset to 1 at the September quarter when a new financial year starts, along with new `guidance`), and edit `catalysts` as things happen. The site warns you when the latest quarter is out of date.

## Backtest
The Backtest tab shows what EMR did after each reading since 2019 (market factors only; nothing is fitted). It is recalculated on every update.

Not financial advice.
