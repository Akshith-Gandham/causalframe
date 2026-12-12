# Canary on real open-source code

Pre-registered in `HYPOTHESES.md` amendment 6 before any run. No detector, probe or tolerance was changed. Data: SPY and AAPL daily OHLCV from yfinance. Numbers are rows in `CLAIMS.csv` (`w.*`).

## Corpus

- **R1, `bukosabino/ta`** at commit a890410: 81 public indicator functions, 166 function and option variants (default, `fillna=True`, `visual=True`), plus `add_all_ta_features`. First 800 trading days, 10 audit seeds.
- **R2, `je-suis-tm/quant-trading`**: 8 signal functions from 7 scripts, run on pandas 1.5.3 (the scripts rely on chained assignment that does nothing on pandas 3). First 600 days, 10 seeds. Globals the scripts set in `main()` were set to the values in their comments. The functions are unedited; only wrappers were added.
- Not run: the other quant-trading scripts (they need intraday data, options data or two assets) and vectorbt and machine-learning-for-trading (cloned, not audited). Anything beyond the list above is untested.
- Deviation from the pre-registration: the synthetic frame was dropped for run time.

## Results

R1: 14 of 166 variants flagged (10 functions). R2: 2 of 8 flagged. Triage rule from the pre-registration; the reproducer is a single changed input row, independent of the canary.

| Item | Canary | Triage |
| --- | --- | --- |
| `ta` `ichimoku_a/b` with `visual=True` | flagged | **Documented**: the option shifts the cloud forward by design |
| `ta` `kst`, `kst_sig` (default) | flagged | **Real**: `shift(r, fill_value=close.mean())` fills the first rows with the whole-sample mean. Changing only the last input row changes 30 earlier output rows (rows 14 to 43) |
| `ta` `dpo`, `trix`, `vortex_indicator_pos/neg` with `fillna=True` | flagged | **Real**, same pattern (`fill_value=<series>.mean()`), affecting the first 1 to 13 rows. Default mode hides it because the filled rows are NaN anyway |
| `ta` `kama` | flagged | **Real**: `np.roll(close, 1)` and `np.roll(close, window)` wrap the end of the series into the first rows. With `fillna=True`, changing the last row changes 213 earlier rows. In default mode the wrap does not change values on clean data and only matters when the final rows are NaN |
| `ta` `add_all_ta_features` | flagged | Inherits the above |
| quant-trading Shooting Star | flagged | **Real**: entries are conditioned on the next day's High and Close (`shift(-1)`) and on a full-sample mean body size. Defaults give 0 entries on SPY and AAPL. With relaxed parameters (`lower_bound=5, body_size=20`), changing only the next day's High removes 13 of 13 SPY entries and 8 of 8 AAPL entries |
| quant-trading Heikin-Ashi | flagged, NaN probe only | **Benign**: a bookkeeping column (`cumsum`) is refreshed lazily, so its old rows depend on whether a later signal fired. The `signals` column is unaffected, and a changed last row moves nothing earlier |
| quant-trading RSI | the NaN probe raised an error | **Harness artifact**: the function cannot take NaN input. The other probes found nothing |

Clean over the whole audit: the other 71 `ta` functions, and in quant-trading MACD, Awesome Oscillator, Parabolic SAR and Bollinger W pattern.

## What this does and does not show

- Seven `ta` functions and one quant-trading function have a real, reproducible dependence of earlier output rows on later input rows. The `ta` ones are confined to the first few to ~50 rows of a series (and about 200 for KAMA with `fillna=True`), so the practical damage is small: a feature in the warm-up region changes when you add data. It would matter for any model trained on warm-up rows or any live feed whose length differs from the backtest. Nothing here shows a profitable-looking backtest produced by these defects.
- The Shooting Star leak is the serious one for a backtest, because it gates trade entries on tomorrow's price. It does not appear with the script's defaults only because the defaults almost never fire.
- I did not check whether the `ta` issues were already reported upstream, and I have not reported them.
- The canary can miss leaks (held-out class H recall was 3/10), so "71 clean `ta` functions" means no flag in this audit, not proof.
