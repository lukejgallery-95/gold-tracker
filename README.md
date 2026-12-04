# Gold Fundamentals Tracker

Scores 10 gold drivers from 0 (bearish) to 10 (bullish) on daily, weekly and monthly timeframes, plus a weighted total. Updates itself every weekday at 22:30 UTC via GitHub Actions and is hosted free on GitHub Pages.

## Setup (about 10 minutes)
1. Create a new **public** repo on GitHub, e.g. `gold-tracker`.
2. Upload every file in this folder, keeping the `.github/workflows` and `scripts` folders.
3. Optional but more reliable: in the repo, open **Settings → Secrets and variables → Actions → New repository secret**. Name it `FRED_API_KEY` and paste your FRED key. Without it, the script uses FRED's public CSV download.
4. **Settings → Pages**: set Source to "Deploy from a branch", choose `main` and `/ (root)`, then Save.
5. **Actions** tab → "Update gold data" → **Run workflow** to load real data now.
6. Your site: `https://<your-username>.github.io/gold-tracker/`

## Factors and weights
| Factor | Bullish when | Weight |
|---|---|---|
| 10Y real yield (DFII10) | falling | 2 |
| US dollar index (DXY) | falling | 2 |
| 2Y Treasury yield (DGS2) | falling | 1.5 |
| 10Y breakevens (T10YIE) | rising | 1 |
| HY credit spreads | widening | 0.5 |
| VIX | rising | 0.5 |
| Gold in euros | rising | 0.75 |
| GLD money flow (on-balance volume) | rising | 1 |
| COT net speculator longs | rising (score cut if crowded >90th pct, boosted if <10th) | 1 |
| Gold price momentum | rising | 1 |

To change weights, edit the `FACTORS` list in `scripts/update.py`.

## Backtest
Run the **Backtest** workflow from the Actions tab. It rebuilds every factor's score back to 2011, fits weights on 2011–early 2022 and tests them on 2022–now. Results go to `backtest.json` (shown on the site). Suggested weights go to `weights_suggested.json`. To use them, copy that file to `weights.json`. As of Dec 2026 they're not in use, because they didn't beat the default weights out-of-sample.
