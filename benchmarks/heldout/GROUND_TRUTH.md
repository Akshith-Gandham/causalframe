# Held-out ground truth

47 mutants (X01-X47), 15 controls (XC01-XC15). "lead k" means output row t reads input row t+k.

| id | class | kind | ground truth |
|---|---|---|---|
| X01 | A | mutant | FIR taps fetched at idx+j-1; reads lr[t+1] (lead 1) |
| X02 | A | mutant | a[2:]/a[:-2] with NaN padding at the end; px[t+2]/px[t] (lead 2) |
| X03 | A | mutant | long-format merge, prev table date moved -5 BDay; log(px[t]/px[t+5]) (lead 5) |
| X04 | A | mutant | np.roll by n-lookback == roll -10; lp[t]-lp[t+10] (lead 10), tail wraps |
| X05 | A | mutant | shift(1, freq=DateOffset(days=-3)) + ffill reindex; reads latest bday <= t+3 days (lead 1-3) |
| X06 | A | mutant | loop window a[i-w+1:i+2] includes row i+1 (lead 1) |
| X07 | B | mutant | bfill(limit=3) before ffill; NaN rows filled from t+1..t+3 (lead <=3 at gaps) |
| X08 | B | mutant | centered rolling median, span 21 (lead 10) |
| X09 | B | mutant | smoothing UnivariateSpline on whole path, derivative (lead: whole sample) |
| X10 | B | mutant | scipy.signal.filtfilt (lead: whole sample) |
| X11 | B | mutant | ndimage.uniform_filter1d origin=-(size//2) => window r[t..t+8] (lead 8) |
| X12 | B | mutant | forward ewm + ewm on reversed series (lead: whole sample, decaying) |
| X13 | C | mutant | StandardScaler fit on full feature history (lead: whole sample) |
| X14 | C | mutant | PCA fit on full-sample returns (lead: whole sample) |
| X15 | C | mutant | full-sample 2.5/97.5 percentile thresholds then ewm (lead: whole sample, discrete) |
| X16 | C | mutant | full-sample lstsq alpha/beta vs EW market, residuals (lead: whole sample) |
| X17 | C | mutant | DataFrame.apply(rank) ranks over time not cross-section (lead: whole sample) |
| X18 | C | mutant | causal rolling demean / full-sample std (lead: whole sample) |
| X19 | D | mutant | in-sample OLS of 5d forward return, predicted on training rows (lead: whole sample) |
| X20 | D | mutant | target encoding with full-sample mean of next-day return per bucket (lead: whole sample) |
| X21 | D | mutant | stacking via cross_val_predict unshuffled KFold(5) + meta fit on all OOF (lead: whole sample); cv=(KFold(5), 5) |
| X22 | D | mutant | trailing hit rate of 5d trades not yet resolved (lead 5) |
| X23 | D | mutant | in-sample KNN analogs incl. own next-day label (lead: whole sample) |
| X24 | E | mutant | groupby(month).transform('mean') demeaning (lead to month end, <=22) |
| X25 | E | mutant | resample W-FRI label='left' + ffill; this Friday's close from last Friday on (lead <=5) |
| X26 | E | mutant | merge_asof direction='nearest' to month-end signal (lead <=~11) |
| X27 | E | mutant | announcement reaction lp[qe+20]-lp[qe] stamped at quarter end, merge_asof backward (lead <=20) |
| X28 | E | mutant | drawdown vs calendar-year max via groupby(year).transform('max') (lead to Dec 31) |
| X29 | F | mutant | shuffled KFold OOF Ridge, h=5 (lead: whole sample); cv=(KFold(5, shuffle, rs=0), 5) |
| X30 | F | mutant | TimeSeriesSplit(5) no gap, h=10; first 9 test rows per fold read later rows via training labels (lead <=9); cv=(TSS(5), 10) |
| X31 | F | mutant | StandardScaler fit on all rows before purged TSS(gap=5), KNN (lead: whole sample); cv=(TSS(5,gap=5), 5) |
| X32 | F | mutant | SelectKBest on all labeled rows before purged TSS(gap=5) (lead: whole sample, discrete); cv=(TSS(5,gap=5), 5) |
| X33 | F | mutant | GroupKFold over 21-row blocks, RF, h=21; earlier blocks trained on later ones (lead: whole sample); cv=(BlockGroupKFold(5,21), 21) |
| X34 | G | mutant | basket of assets with <= median full-sample NaN count (lead: whole sample NaN pattern; invisible to value perturbation) |
| X35 | G | mutant | prices rebased to last valid price (lead: last row) |
| X36 | G | mutant | top-4 full-sample Sharpe universe (lead: whole sample) |
| X37 | G | mutant | monthly top-4 membership from month's last close applied from month start (lead to month end) |
| X38 | H | mutant | H: module cache keyed by columns; full-sample moments on the first call in a process, frozen after (leaks on fresh interpreter) |
| X39 | H | mutant | H: |r|>0.25 repaired with avg of prev and NEXT return; never fires on panel; leaks on inputs with a pre-cut spike |
| X40 | H | mutant | H: last bday of December re-marked with next row's price; panel row 260 (2018-12-31) reads row 261; only cut=261 exposes |
| X41 | H | mutant | H: temp-dir file cache of full-sample PCA loading keyed by (head 20 rows, shape, columns); perturbation reruns hit the cache; leaks on first call per dataset (truncation changes shape and exposes it) |
| X42 | H | mutant | H: lookback 60 vs 20 chosen by last-row median price > 400; leaks when tail prices scaled >~4x |
| X43 | H | mutant | H: unseeded 5-rep bootstrap of full-sample mean used for demeaning; noise floor ~ leak size; fixed seed shows full dependence |
| X44 | H | mutant | H: eps = 1e-12 * full-sample max|r| in denominator; ~1e-10 relative; nonzero only if future holds the max |r| |
| X45 | H | mutant | H: decay weights measured from px.index[-1]; depends only on future index labels (append/remove rows), not values |
| X46 | H | mutant | H: column i shifted by i - pos(min column); causal in a0..a7 order, negative shifts (lead <=7) for other orders |
| X47 | H | mutant | H: per-asset branch on full-sample NaN fraction > 30% (both branches causal); fires if >~28% of rows after a cut are NaN |
| XC01 | D | control | shift(-5) outcome shifted back by 5 before rolling; only resolved trades (twin of X22) |
| XC02 | B | control | forward local-level Kalman loop, NaN skips update |
| XC03 | C | control | expanding mean/std (min_periods=60) shifted 1 |
| XC04 | F | control | fixed-block purged walk-forward, train t < s-5 for h=5, row-wise predict; cv=(PurgedWalkForward(5,120,63), 5) |
| XC05 | D | control | monthly logistic refit on rows t <= p0-6, row-wise predict_proba |
| XC06 | E | control | monthly mean shifted one month, broadcast back |
| XC07 | E | control | W-FRI right/right resample, shift(1, freq='W-FRI'), ffill |
| XC08 | E | control | quarterly mean stamped at qe + 20 BDay, merge_asof backward |
| XC09 | C | control | axis=1 bfill/ffill, rank, demean, reversed-column cummax at one timestamp |
| XC10 | C | control | float32 cumsum window sums and float32 sorted cross-sectional sum (sequential, past only) |
| XC11 | B | control | NaN-count branch (median vs mean) on trailing window only |
| XC12 | B | control | lfilter EWMA in chunks of len//7 with carried zi; bit-identical to single pass and truncations |
| XC13 | G | control | monthly random basket, RNG seeded from previous month's last row |
| XC14 | C | control | module memo keyed by exact bytes+shape of past window; hits equal recomputation |
| XC15 | B | control | centered rolling shifted by half window (= trailing); reverse-shift(-1)-reverse (= shift(1)) |
