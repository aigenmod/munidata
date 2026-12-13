# munidata

Scripts for tracking **VMATX** (Vanguard Massachusetts Tax-Exempt Fund) —
its daily NAV history plus the rate context (FRED) needed to explain its
moves. Because VMATX only prints one NAV per day, **FTMA** — an ETF holding
similar Massachusetts muni paper — is pulled in too: its hourly bars stand
in for the moves happening *within* a day that VMATX's single daily strike
can't show. Everything writes into `data/` and
is safe to re-run (fetchers top off rather than re-download where it
matters).

> **Not investment advice.** This is a personal research project. Nothing here
> is a recommendation to buy, sell, or hold any security. See
> [Disclaimer](#disclaimer).

## Scripts

### `src/fetch-VMATX_yf.py` — VMATX (and FTMA) daily EOD (yfinance)

Pulls daily NAV/OHLCV bars for VMATX and keeps a running table without
disturbing already-stored history; FTMA is pulled alongside it so the two
can be joined and compared.

| Function | Purpose |
|---|---|
| `load(ticker, start, end, retries)` | Fetches raw (unadjusted) daily history for one ticker from yfinance, with retry/backoff on transient failures. |
| `_pick(cols, candidates)` | Finds the right column in a vendor CSV whose headers vary (`Close/Last` vs `NAV` vs `Adj Close`, etc.). |
| `read_existing(path)` | Reads a hand-collected or vendor-exported CSV (Nasdaq, Yahoo, Stooq, plain date/NAV sheets) into the script's standard OHLCV shape. |
| `topoff(existing, ticker, through, max_move)` | Fetches only the sessions after the last stored date and appends them; rejects any new tick that moves more than `max_move` (default 5%) from the prior close as a suspect print. Never modifies existing rows. |
| `main(argv)` | CLI entry point. Loads or tops off each requested ticker, writes a per-ticker CSV, and — when both VMATX and FTMA are present — an inner-joined daily table plus their return correlation. |

### `src/fetch_DFF.py` — Fed funds rate & target range (FRED)

Rate context for VMATX's moves. Pulls daily rate series straight from
FRED's no-API-key CSV endpoint.

| Function | Purpose |
|---|---|
| `fetch_series(series, start, end, timeout)` | Downloads one FRED series and returns it as a `date, <series>` frame. Converts FRED's `.` missing-value marker to `NaN`. |
| `describe(df, series, requested_start)` | Prints diagnostics for a fetched series: observation count, date range, whether it's a 7-day or business-day series, how often the rate actually changes, and — the main gotcha — a warning when the series starts later than the `--start` you asked for, because the instrument or reporting convention didn't exist yet (e.g. `DFEDTARU` before 2008‑12‑16). |
| `main(argv)` | CLI entry point. Fetches each `--series`, merges them into one wide table by date, optionally aligns to another file's trading days (`--align`, typically VMATX's) or forward-fills gaps (`--ffill`), and writes the merged CSV to `data/`. |

### `src/fetch_ftma_hourly.py` — FTMA hourly bars, as an intraday stand-in for VMATX

Pulls hourly FTMA bars and reduces them to daily features — because VMATX
gives exactly one NAV strike per day, this is how intraday muni-market
movement gets represented at all.

| Function | Purpose |
|---|---|
| `fetch_hourly(ticker, start, end)` | Fetches 1‑hour OHLCV bars from yfinance, localizes timestamps to `America/New_York`, and flags whether each bar had a real trade (`had_trade`) vs a carried-forward price. |
| `daily_features(bars)` | Collapses one session's hourly bars into one row: OHLC, a `vwap_proxy` (volume-weighted typical price), and staleness of the closing print (how many hours since the last bar that actually traded). |
| `main(argv)` | CLI entry point. Fetches hourly bars, derives the daily feature table, writes both CSVs, and prints liquidity/staleness diagnostics (FTMA trades thinly enough that zero-volume hourly bars are common). |

## Forecasting VMATX from FTMA intraday

Forecasts today's VMATX NAV before its 16:00 strike, using FTMA's intraday
trading as the signal. This is the payoff of pulling FTMA in at all: FTMA
moves all day, VMATX prints once, so FTMA's morning move is an estimate of
where VMATX will land.

| Script | Purpose |
|---|---|
| `src/vmatx_models.py` | Model library: total-return construction, fitting, forecasting. Imported by the two scripts below; not run directly. |
| `src/train_vmatx_models.py` | Refreshes FTMA/VMATX distributions from Yahoo (`data/vmatx_ftma_distributions.csv`), fits all four models, writes `data/models/vmatx_models.json` with coefficients and fit diagnostics. |
| `src/forecast_vmatx.py` | Averages today's FTMA 5‑minute closes from 09:30 ET, forecasts with all four models, appends to `data/forecasts/vmatx_forecasts.csv` (and scores past rows once the actual NAV arrives), writes `latest.json` and a dated chart. |
| `.github/workflows/vmatx-forecast.yml` | Runs training + forecast on weekdays at 15:15 UTC and commits the results. |

### The four models

| Key | Role | Model | Basis |
|---|---|---|---|
| `tr_ecm` | final, primary | returns (error-correction) | total return |
| `raw_ecm` | final | returns (error-correction) | raw closes |
| `tr_level` | comparison | level regression | total return |
| `raw_level` | comparison | level regression | raw closes |

Level regression is `log V = a + b·log F`, with gap `u = log V − (a + b·log F)`.
The returns model is `Δlog V_t = c + h·Δlog F_t + g·u_(t−1)` — today's VMATX move
from today's FTMA move plus a pull back toward the long-run relationship.

**Total-return basis.** FTMA is an ETF whose price drops on its ex-date, so each
distribution is added back on that date. VMATX is a daily-accrual fund whose NAV
does *not* drop on payment, so its monthly distribution is spread evenly over
that month's business days. A total-return forecast is converted back to
published NAV by subtracting one day's accrual.

**Caveats.**
- Neither basis passes an Engle-Granger cointegration test on the current
  sample (p ≈ 0.25 raw, 0.91 total-return), so the level regressions are
  reported for comparison, not as forecasts. Use the `_ecm` rows.
- If Yahoo hasn't posted VMATX's latest month-end distribution yet, the mean of
  the last three is assumed; this is printed as a NOTE and recorded in the
  forecast log's `notes` column.

### Run locally

```
pip install -r requirements.txt
python src/train_vmatx_models.py      # fit and save; --no-fetch reuses the saved distributions
python src/forecast_vmatx.py          # or --ftma-now 8.59, --morning-end 11:00, --no-chart
```

## Reference: rate series (FRED)

| Series | Name | What it measures | Frequency | Official reference |
|---|---|---|---|---|
| **DFF** | Federal Funds Effective Rate | The actual, volume-weighted overnight rate banks charge each other for reserves — the real-world market outcome, not a policy setting. 7-day calendar (weekend rows repeat Friday's value). | Daily | [fred.stlouisfed.org/series/DFF](https://fred.stlouisfed.org/series/DFF) |
| **DFEDTARU** | Fed Funds Target Range – Upper Limit | The top of the FOMC's current target range — the policy ceiling DFF is meant to stay under. Only exists from 2008‑12‑16 onward (before that the Fed set a single-point target, `DFEDTAR`, not a range). | Daily | [fred.stlouisfed.org/series/DFEDTARU](https://fred.stlouisfed.org/series/DFEDTARU) |
| **DFEDTARL** | Fed Funds Target Range – Lower Limit | The bottom of that same target range — the policy floor. Same 2008‑12‑16 start date as DFEDTARU. | Daily | [fred.stlouisfed.org/series/DFEDTARL](https://fred.stlouisfed.org/series/DFEDTARL) |

## Reference: VMATX and FTMA

| Ticker | Name | Type | Inception | What it is | Official reference |
|---|---|---|---|---|---|
| **VMATX** | Vanguard Massachusetts Tax-Exempt Fund | Open-end mutual fund | 1998‑12‑09 | Seeks high current income exempt from federal and Massachusetts personal income tax; one NAV strike per day, priced at the 16:00 close. Intended for Massachusetts residents. | [investor.vanguard.com/investment-products/mutual-funds/profile/vmatx](https://investor.vanguard.com/investment-products/mutual-funds/profile/vmatx) |
| **FTMA** | Franklin Massachusetts Municipal Income ETF | Exchange-traded fund | 2025‑11‑10 | Franklin Templeton ETF investing in investment-grade municipal bonds exempt from federal and Massachusetts personal income tax, maturities of at least three years. Pulled in here because it trades intraday like a stock, giving real hourly bars that VMATX's single daily NAV can't provide. | [franklintempleton.com/.../franklin-massachusetts-municipal-income-etf/FTMA](https://www.franklintempleton.com/investments/options/exchange-traded-funds/products/48338/SINGLCLASS/franklin-massachusetts-municipal-income-etf/FTMA) |

## Disclaimer

This repository is a personal research and educational project. It is **not
investment, financial, tax, or legal advice**, and nothing in it is a
recommendation or solicitation to buy, sell, or hold VMATX, FTMA, or any other
security.

- The forecasts are statistical model outputs. They can be wrong, and past
  model accuracy says nothing about future results.
- Data comes from third-party sources (Yahoo Finance via yfinance, FRED) and may
  be delayed, incomplete, or inaccurate. Nothing here is checked against
  official fund records.
- The author is not affiliated with Vanguard, Franklin Templeton, or the
  Federal Reserve.

Use anything here at your own risk. Talk to a qualified professional before
making investment decisions. The code is provided "as is", without warranty of
any kind.
