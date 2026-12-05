# NNS Python API Status

This page summarizes the public NNS Python API surface, known gaps, guarded paths,
and design boundaries.

NNS Python is a stable, parity-focused Python port of installed R NNS 13.0,
implemented natively in Python on top of NumPy and SciPy. It does not
wrap R, call the R package at runtime, or depend on compiled R/C++ shims. The
goal is public input/output compatibility where R behavior is stable,
documented, and useful. The goal is not to copy every R internal helper name,
data-frame quirk, or runtime side effect as a public Python API.

Current release-relevant state: the core partial-moment APIs, deterministic
regression/classification/forecasting surfaces, and scalar/vectorized
multivariate derivative modes are parity-covered on focused fixtures. The
regression, stack and boost functions take pandas frames the way R takes data
frames: column names are kept and prediction columns are matched by name,
string and categorical columns are factors in their declared (or sorted) level
order, and `class_levels=` / `factor_levels=` declare levels explicitly.
Performance gaps
remain mostly in large stochastic-dominance workloads where R uses compiled
kernels.

Status labels:

- `implemented`: covered public behavior with no known release-blocking gap.
- `partial`: useful public behavior exists, with documented guarded paths or
  caveats.
- `guarded`: intentionally rejected with an explicit error.
- `known gap`: public structure may exist, but parity is not yet aligned.

Confidence labels are release-maintainer judgments based on current parity,
invariant, and property coverage.

## Public API Status

| API / group | Status | Confidence | Notes |
|---|---|---|---|
| Core partial moments: `lpm`, `upm`, `lpm_ratio`, `upm_ratio` | implemented | high | Matches R partial-moment conventions, including degree-zero equality handling. |
| Partial-moment matrices and n-dimensional wrappers: `pm_matrix`, `co_lpm_nd`, `co_upm_nd`, `dpm_nd` | implemented | high | Public matrix and n-dimensional partial-moment surfaces are covered. |
| Pairwise co-moments: `co_lpm`, `co_upm`, `d_lpm`, `d_upm` | implemented | high | Unequal or empty inputs and targets raise, as in R. |
| Classical helpers: `ecdf_pm`, `mean_pm`, `var_pm`, `skew_pm`, `kurt_pm`, `nns_moments` | implemented | high | Population-normalized defaults are documented in `docs/conventions.md`. |
| VaR helpers: `lpm_var`, `upm_var` | implemented | high | Used by deterministic confidence and prediction interval paths. |
| Central tendencies: `nns_gravity`, `nns_mode`, `nns_rescale` | implemented | high | Public helper behavior is covered through direct and dependent tests. |
| Dependence and correlation: `nns_dep`, `nns_cor` | implemented | high | Follows installed R bivariate public path; dependence can be below signed correlation magnitude in known R-compatible cases. |
| Copula: `nns_copula` | implemented | high | Bivariate and any-column matrix forms; R 14's arithmetic to the last bit (long-double `sum`/`prod`/`mean`, `^(1/2)` as `pow`). |
| Causation: `nns_causation`, `causal_matrix` | implemented | high | Pairs, matrices, numeric lags, `tau="ts"`/`"cs"` and the permutation p-values (R's `set.seed` stream via `seed`) match R to the last bit on the live sweeps. |
| Distribution functions: `nns_cdf` | implemented | high | Univariate and multivariate types match R to the last bit (libm `log`, long-double `rowSums`, R's batch kernel, the prefix LPM backend beyond 32 targets); plotting is ignored. |
| Distance helpers: `nns_distance`, `nns_distance_bulk` | implemented | high | R 14's C++ kernels to the last bit, including where tied distances fall and the classification vote. |
| Partitioning: `nns_part` | implemented | high | Returns plain dictionaries/arrays instead of R `data.table` objects. |
| Regression: `nns_reg` | implemented | high | Numeric, class-code, confidence interval, smoothing (an exact port of R's `smooth.spline`), dimension-reduction, and factor paths match R to the last bit on the live sweeps; `point_est` columns are matched by name, categorical/declared levels are honoured. |
| Multivariate regression: `nns_m_reg` | implemented | high | Numeric, class, and raw factor/character predictor paths (`factor_2_dummy=True` by default, as in R) match R to the last bit; column names are kept. |
| Stack: `nns_stack` | implemented | medium-high | Numeric/class paths, intervals, factor predictors, `ts_test`, and R's seeded CV/balance draws (bit-for-bit) are covered; test columns are matched by name and selection outputs carry predictor names. |
| Boost: `nns_boost` | implemented | medium | Learner trials, epochs, and the final stack match R's seeded stream; feature weights/frequencies are named by column. |
| Seasonality: `nns_seas` | implemented | high | Non-plotting installed-R path is implemented and cached defensively. |
| ARMA and VAR: `nns_arma`, `nns_arma_optim`, `nns_var` | implemented | high | Forecasts, `nns_arma_optim` (including its smoothed `nns_reg` paths) and every VAR dimension-reduction path (`cor`, `NNS.dep`, `NNS.caus`, `all`) match R NNS 14.2 to the last bit on the live sweeps, including own-lag weights, `objective="max"`, vector and list `tau`, and interior/trailing missing values. ARMA prediction intervals reproduce R's `set.seed` stream through `random_seed`. VAR's `relevant_variables` are the regressors the cross-validated dimension reduction threshold keeps, and `multivariate` is `nns_stack(method=1)` (`nns_reg`) on exactly those regressors. |
| Bootstrap/Monte Carlo: `nns_meboot`, `nns_mc` | implemented | high | With `random_seed = s` the replicates and summaries are R's after `set.seed(s)`, to the last bit. |
| Stochastic dominance/superiority: `fsd`, `ssd`, `tsd`, `.uni` wrappers, `nns_ss`, `nns_sd_cluster`, `sd_efficient_set` | implemented | high | Contracts, the efficient-set order and the clustering match R 14 to the last bit; `nns_ss` intervals reproduce R's `set.seed` stream through `random_seed`. SD uses exact pure-NumPy prefix-pair kernels plus a degree-1 discrete order-statistic matrix path; R's C++ core remains faster on full finance fixtures. |
| ANOVA: `nns_anova` | implemented | high | Binary, multi-group, pairwise, and degenerate `NaN` conventions are covered. |
| Normalization: `nns_norm` | implemented | high | Numeric matrix path and R's list-of-vectors path are implemented; unequal-length vectors force linear scaling as in R. |
| Categorical helpers: `encode_factor_codes`, `factor_2_dummy`, `factor_2_dummy_fr`, `prepare_factor_predictors` | implemented | high | Explicit `levels=` reproduces R factor ordering. `prepare_factor_predictors(...)` builds a full-rank dummy design; the regression functions encode raw factors themselves and do not need it. |
| Scalar differentiation: `nns_diff`, `dy_dx` | implemented | high | `dy_dx(..., eval_point="overall")` and numeric evaluation points are covered. |
| Multivariate differentiation: `dy_d` | partial | medium-high | Scalar and vectorized point/distribution modes are covered on focused fixtures. Mixed derivatives are supported for two-regressor inputs where defined; multi-row matrix mixed derivatives use pointwise Python semantics rather than R's order-dependent list-matrix packing quirk. |

## Guarded And Deferred Paths

| Area | Path | Current behavior | Reason / next action |
|---|---|---|---|
| (none) | | No production path is guarded with `NotImplementedError`. | |

## Intentional Design Boundaries

- No hidden network fetching happens by default.
- Library code does not auto-load `.env` files.
- External data clients and dataframe libraries are not dependencies.
- NNS Python uses explicit Python errors for some cases where R silently truncates,
  coerces, warns, or returns unusable values. Important divergences are recorded
  in `docs/conventions.md`.
- Seeded stochastic paths reproduce R's random stream: `random_seed = s` gives
  R's results after `set.seed(s)` for `nns_meboot`, `nns_mc`, the `nns_ss`
  bootstrap bounds, `nns_arma` prediction intervals, the robust and effect-size
  `nns_anova` paths, `nns_stack` and `nns_boost`. Without a seed the stream is
  seeded from fresh entropy.
- Plotting side effects from R APIs are generally ignored; NNS Python returns data.
- Stochastic-dominance performance work stays pure NumPy for now. The current
  implementation mirrors R's sorted-column/prefix-sum algorithm and adds
  Python-specific guard pruning, kept-only active-set scans for degree 2/3 and
  degree-1 continuous calls, and an exact order-statistic matrix for large
  degree-1 discrete calls. Optional compiled SD backends remain deferred until
  benchmark evidence justifies the added packaging and maintenance cost.

## Intentional Divergences And Caveats

The detailed behavior notes live in `docs/conventions.md`. Release-relevant
examples include:

- Empty numeric inputs raise `ValueError`; R NNS often returns `NaN`.
- Co-moment length mismatches raise `ValueError`, as in R 14.2
  (``"`x` and `y` must have the same length."``).
- Classification keeps numeric and boolean labels as they are (a `0/1` target
  predicts `0/1`); factor and string responses become one-based class codes
  with `class.levels` as the label map. pandas categoricals keep their declared
  order; plain string labels are
  coded in sorted order (R's `factor()` order; R's `NNS.reg` character
  predictors use first appearance, which depends on row order);
  `class_levels=` / `factor_levels=` declare an order explicitly.
- Public outputs use NumPy arrays and plain dictionaries instead of R
  `data.table` objects.
- Some installed-R quirks are intentionally matched when they affect stable
  public output, such as selected interval and `ts_test` conventions.
- Practical example parity checks live in `tests/parity/test_practical_examples.py`.
  Current passing coverage includes partial-moment equivalences, curve fitting,
  regression residuals, Boston Housing, and the macro-like VAR univariate,
  multivariate, and ensemble outputs. Strict xfails track current installed-R
  deviations in the Iris classification vignette; explicit numeric multi-lag
  ARMA (e.g. `seasonal_factor=[132, 276]`) matches installed R. The Iris
  classification xfail mixes two different issues: NNS Python stack predicts the
  correct held-out class where installed R NNS 13.0 rounds the same borderline
  estimate down, while boost remains a true output disparity whose installed-R
  and NNS Python balanced predictions both miss the held-out class.

## Release-Relevant Caveats

- The public API is stable and parity-focused. Behavior is not expected to break
  across minor releases.
- This is not full R parity yet.
- `dy_d` scalar and vectorized point/distribution modes are covered on focused
  fixtures. Multi-row mixed derivative point matrices intentionally use
  pointwise Python semantics instead of R's order-dependent packing quirk.
- Optional provider support should remain explicit and dependency-light.
- Version changes and release metadata should be handled separately from API
  status documentation.

## Internal Or Out Of Scope

Some R NNS helper names are implementation details or lower-level surfaces in
the R package rather than APIs NNS Python should expose one-for-one. Examples include
`NNS.ANOVA.bin`, `Uni.caus`, compiled `*_cpp` shims, sampling helpers, and
generated-vector helpers.

NNS Python implements the corresponding behavior natively in Python where it is
needed by public APIs. It does not mirror every R helper name as a top-level
Python export. Matrix-style public behavior is exposed where supported through
Python names such as `causal_matrix`; not exposing an exact R helper name does
not mean the implementation delegates to R or compiled code.
