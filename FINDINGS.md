# Findings log

Running record of results, conclusions and pending paper tables, for later reference when
writing the paper. Add new entries at the end of each section with the date and the branch.

Numbers are mean test MAE in t/ha over the 168 municipality x crop series unless stated,
for t+1 / t+2. Test target years 2022-2024, validation 2019-2021, seed 42.
Folders under `outputs/` are git-ignored: copy to `results/` whatever the paper will use.

---

## 0. Project framing (2026-12-23)

The project is about climate change impact assessment and adaptation. The key questions are
therefore how sensitive yields are to climate (by crop), how much of the observed trend is
climate vs other factors (technology, management, pests), and which crops and municipalities
are most vulnerable. Short-term forecast skill against persistence is a means, not the goal.
Caveat: the yield trend may itself contain part of the climate change signal (warming is a
trend), so separating trend and climate effects needs care.

## 1. Task and data

- Task: forecast the yield (`rendimiento`, t/ha) of t+1 and t+2 from the last observed year t.
- 168 series: 9 states, 5 crops (Coffee 27, Zucchini 4, Beans 58, Maize 67, Wheat 12); 21 years
  used (2004-2024; 2000-2003 are dropped, as in the original code).
- Columns used by the models (all scripts):

  | Column | Used | How |
  |---|---|---|
  | 120 monthly climate columns (10 TerraClimate variables x 12 months) | yes | LSTM: raw; tabular: summarised (`--climate`) |
  | `cosechada` (harvested area) | yes | LSTM: input with the climate; tabular: value at t |
  | `rendimiento` (yield) | yes | target; tabular also uses lags t..t-3 |
  | `cultivo`, `Estado` | no (dropped) | crop only from the file name, for pooling and crop seasons |
  | `volumenproduccion`, `valorproduccion`, `preciomediorural` | no | `volumen` must not be used for the same year (yield = volume / area) |

- Data issues found (2026-12-22/23, `tabular-baselines`):
  - The January column of `tmin` is named `tmin`, not `tmin_1`, in all 168 CSVs.
  - 37 rows (23 series, almost all 2004-2011) have yield = 0 and harvested area = 0: most likely
    missing records coded as 0, not crop failures. None fall in the test years. Still used as 0
    by all models so far.

## 2. Original vs strict protocol (`strict-protocol`, tag `strict-v1`)

- The original protocol leaks the target: the decoder receives the true yield, the test set
  holds noisy copies of training years, `Std_Dev` adds the mean, test uses the last epoch.
  Original test MAE 0.056 with 100% coverage; mean `Std_Dev` 3.72 for a mean yield of 4.09.
- Strict protocol (two-step decoder, chronological split, scalers on training years, best
  checkpoint, refit on all years for the forecast): LSTM 0.728 / 0.740; persistence
  0.399 / 0.485. LSTM beats persistence in 21% / 28% of series. Coverage95 0.59 / 0.54.
- The published forecast blends 0.9 x last observed + 0.1 x model (method choice kept from the
  original); with it, the error is about that of persistence (0.403 / 0.482).
- Conclusion: the original metrics come from leakage; the per-model LSTM (9 training samples)
  does not beat persistence.

## 3. LSTM variants (`pooled-models`)

| LSTM configuration | t+1 | t+2 | beats persistence |
|---|---|---|---|
| per municipality, level, lr 0.01 | 0.728 | 0.740 | 21% / 28% |
| per municipality, delta, lr 0.001 | 0.487 | 0.547 | 39% / 40% |
| crop x state, level, lr 0.01 | 0.874 | 0.903 | 19% / 23% |
| **crop x state, delta, lr 0.001** | **0.449** | **0.529** | 38% / 49% |
| crop, delta, lr 0.001 | 0.464 | 0.605 | 44% / 41% |
| persistence | 0.399 | 0.485 | - |

- Predicting the change from y[t] (`--target delta`) helps every configuration; lr 0.001 helps
  with delta. Coverage95 of the best: 0.89 / 0.87.
- Pooling alone (level target) is worse than per municipality.
- Median best epoch 30-40 with lr 0.001: 2000 epochs are more than enough; early stopping picks
  almost untrained models (output near zero change = persistence).

## 4. Tabular baselines (`tabular-baselines`, `src/model_tabular.py`)

Same splits and persistence as the strict LSTM (model `zero` reproduces persistence exactly).
Target = change from y[t]; features = yield lags, area at t, climate of year t.

| Crop x state | t+1 | t+2 |
|---|---|---|
| ridge, no climate | **0.431** | 0.592 |
| ridge, seasonal climate | 0.458 | 0.595 |
| random forest | 0.476 | 0.576 |
| gradient boosting (sklearn) | 0.542 | 0.630 |
| XGBoost | 0.564 | 0.586 |
| CBR (kNN over municipality x year cases) | 0.487 | 0.608 |
| CBR, relevance-weighted similarity | 0.513 | 0.634 |
| persistence | 0.399 | 0.485 |

- Nothing beats persistence on average, with any pooling (municipality, crop x state, crop).
- Near-ties: Maize and Beans t+1 (ridge); Wheat t+1 CBR 0.119 vs 0.190 (9 of 12 series),
  but not t+2.
- Climate does not help: no climate is as good or better than any climate summary.
- Crop growing-season and extreme features (`--climate agro`: PDSI min, months with
  PDSI < -2, hottest month, driest month, soil moisture...) do not help either.
- Oracle diagnostic: using the climate of the target year (not available at forecast time)
  gives no gain. So the problem is not the forecast horizon.
- CBR: validation picks k = 40 (the grid maximum) in most groups, i.e. averaging many cases
  -> mean change ~ persistence. Weighting the similarity by |corr| makes it worse: the weights
  follow noisy correlations, so retrieval matches on noise. Climatically similar years do not
  produce similar yield changes.

## 5. Why nothing beats persistence (diagnostics, 2026-12-23)

Year-to-year change of the standardized yield, zero-yield years excluded:

- Climate explains very little: |corr| with the change of the season PDSI minimum / drought
  months <= 0.15 for Maize and Wheat (physically consistent signs: drier -> lower yield),
  ~0 for Beans and Coffee. At most 2-5% of the variance.
- Common state x crop x year effect (share of variance explained by the group-year mean):
  Coffee 28%, Maize 23%, Beans 14%, Wheat 30%, vs about 9%, 10%, 10%, 22% expected by chance.
  A shared shock exists, but municipal climate does not capture it.
- About 70-85% of the change is municipality-specific and unrelated to the measured climate.
- Lag-1 autocorrelation of the change -0.25 (median): partly transient noise (reporting or
  estimation error).
- Market: the change in last year's price correlates with the change in harvested area
  (|r| 0.31-0.46 for Maize, Beans, Wheat), not with yield.
- Chiapas coffee: 2.9 t/ha (2013) -> 1.4 (2017), no recovery: the coffee leaf rust years.
  A structural break, not a monthly climate signal; persistence follows it.
- Hypothesis to check in the SIAP documentation: SIACON municipal yields are administrative
  estimates (DDR/CADER), which would explain the shared state component and the noise.

## 6. Climate-only models (`--inputs climate`, 2026-12-23)

Decision (2026-12-23): yield and harvested area are ground truth only (training targets and
evaluation), never model inputs; production volume is not used either. "Climate" means the
10 TerraClimate variables (Precip, Tmax, tmin, evap, water_deficit, PDSI, Soil, HR, srad, ws).
Target = yield level of t+h. New reference: climatology = municipality mean yield of the
fitting years (model `zero` in this mode): 1.090 / 1.193.

### 6.1 Base configuration (2026-12-23)

Climate only, all 10 variables, all 120 monthly columns (no summary, no selection), climate
of the origin year t, `--climate monthly --inputs climate`. Folders `outputs/base_<pool>_origin`.

| Base | ridge | RF | GBM | XGB | CBR | CBR-w |
|---|---|---|---|---|---|---|
| municipality | 1.108 / 1.033 | **0.913 / 0.910** | 0.987 / 0.925 | 1.043 / 0.955 | 0.980 / 1.006 | 1.037 / 0.977 |
| crop x state | 0.976 / 1.064 | 0.959 / 0.958 | 1.020 / 0.954 | 1.000 / 0.892 | 0.998 / 0.971 | 1.078 / 1.119 |
| crop | 1.088 / 1.110 | 0.950 / 1.023 | 0.894 / 1.066 | 0.936 / 1.052 | 1.023 / 1.053 | 1.094 / 1.056 |

References: climatology 1.090 / 1.193; persistence 0.399 / 0.485.
Best base: RF per municipality, 0.913 / 0.910, beats climatology in 61% / 70% of series,
beats persistence in 21%. Coverage95 0.77.

### 6.2 Variants against the base (best model of each row; RF per municipality unless stated)

| Variant | Assumption added | t+1 | t+2 | vs base t+1 |
|---|---|---|---|---|
| base | - | 0.913 | 0.910 | - |
| seasonal summary | monthly detail is not needed (10 variables x 4 quarters) | 0.914 | 0.916 | +0.001 |
| crop-season + extremes, with ws (CBR-w) | crop windows (AGRO_WINDOWS), monthly extremes | 0.887 | 0.904 | -0.026 |
| crop x state pooling (RF) | municipalities of a state share the response | 0.959 | 0.958 | +0.046 |
| crop pooling (GBM) | all municipalities of a crop share the response | 0.894 | 1.066 | -0.019 |
| climate of the target year (CBR, oracle) | weather of t+h known (not a forecast) | 0.862 | 0.700 | -0.051 |
| oracle + crop-season, with ws (CBR-w) | both | 0.742 | 0.776 | -0.171 |
| past yields and area at t as inputs, target = change (ridge, crop x state, section 4) | yield and area of years <= t allowed | 0.458 | 0.595 | -0.455 |
| persistence | yield of t repeated | 0.399 | 0.485 | -0.514 |

- Summaries do not change the base; crop-season features help slightly; pooling does not help.
- Even with the target-year climate, the climate-only error stays about 2x that of persistence.
- What matters is the last observed yield, not the climate representation.

### 6.3 Climatology with a linear trend (2026-12-23)

Model `trend`: per municipality, a straight line of yield vs year fitted on the years the
stage may see, extrapolated to t+h. No climate. `outputs/trend_climonly`.

| Reference / model | t+1 | t+2 | median t+1 / t+2 | beats trend t+1 / t+2 |
|---|---|---|---|---|
| climatology (mean) | 1.090 | 1.193 | 0.404 / 0.411 | 35% / 36% |
| **trend (no climate)** | **0.634** | **0.674** | 0.309 / 0.363 | - |
| base RF, climate of t | 0.913 | 0.910 | 0.319 / 0.289 | 40% / 45% |
| oracle CBR, climate of t+h | 0.862 | 0.700 | 0.291 / 0.193 | 43% / 61% |
| persistence | 0.399 | 0.485 | 0.065 / 0.118 | - |

By crop (t+1): trend beats the base RF in Maize (0.970 vs 1.425), Wheat (0.440 vs 0.785),
Beans (0.208 vs 0.248) and Zucchini; RF beats trend only in Coffee (0.320 vs 0.390).

- A straight line with no climate beats every climate-only model on the mean error. The gain
  of the climate models over climatology is mostly a trend proxy, and they capture the trend
  worse than a line does.
- On the median, the climate models are close to the trend (t+2 better): some climate signal
  around the trend may exist in part of the series. To test: climate models on the detrended
  yield (trend + climate).

- Climate-only models beat climatology by ~15% (oracle ~30%) but are about 2x worse than
  persistence: the last observed yield carries far more information than the climate.
- Caveat: part of the gain over climatology may come from climate trends acting as a proxy
  for time (yield trends, e.g. the coffee decline), not from the weather effect itself.
- Ridge is unstable with the target-year climate (mean MAE up to 25 from a few outliers).

### 6.4 Trend + climate (`--detrend`, 2026-12-23)

Climate-only models fitted on the yield minus each municipality's linear trend; prediction =
trend + model. `zero` = trend alone (0.634 / 0.674). `outputs/detrend_<pool>_<climate>_<year>`.

| Trend + climate (best model of each row) | t+1 | t+2 | beats trend t+1 / t+2 |
|---|---|---|---|
| trend alone | 0.634 | 0.674 | - |
| municipality, base (monthly), climate of t (ridge) | 0.690 | 0.724 | 34% / 37% |
| crop, crop-season, climate of t (CBR-w) | 0.611 | 0.707 | 42% / 40% |
| crop x state, base, climate of t (ridge) | 0.637 | 0.884 | 38% / 41% |
| municipality, crop-season, climate of target year (CBR, oracle) | 0.678 | 0.719 | 36% / 40% |
| crop x state, base, climate of target year (RF, oracle) | 0.670 | 0.705 | 34% / 42% |
| persistence | 0.399 | 0.485 | - |

- Adding climate to the trend does not improve the out-of-sample error, not even with the
  climate of the target year: no model beats the trend alone in more than ~45% of series.
- At municipal scale with 21 years, the year-to-year climate effect around the trend is too
  small (relative to the other sources of variation) to improve predictions.
- This does not mean there is no climate effect: forecast skill and sensitivity are
  different questions. Next: estimate sensitivities with confidence intervals (panel
  regression, municipality fixed effects + trend + a few agronomic season variables, by crop).
- Caveat: the test covers only 2022-2024 (2 forecasts per horizon per series); a rolling
  evaluation over more years would make these comparisons more robust.

### 6.5 Climate sensitivity by crop: panel regression (2026-12-23)

`scripts/panel_sensitivity.py`, output `results/panel_sensitivity/coefficients.csv`.
Per crop, all municipalities pooled:
`log(yield_it) = a_i + b_i*year + X_it'beta + e_it` (municipality fixed effect and
municipality-specific linear trend), X = growing-season climate of year t (crop window from
`AGRO_WINDOWS`): Precip (100 mm) and Precip^2, mean Tmax (deg C), drought months (PDSI < -2).
SEs clustered two ways (municipality and year). Rows with yield or area 0 dropped (37).
Effects in % of yield per unit; rainfall effect is the marginal effect at the crop's mean.

Main specification (95% CI, two-way clustered):

| Crop (n obs, munis) | Rain +100 mm | Tmax +1 deg C | +1 drought month | Within R^2 |
|---|---|---|---|---|
| Maize (1401, 67) | +0.3% [-0.5, +1.1] | -0.4% [-4.4, +3.8] | -0.5% [-1.2, +0.2] | 0.5% |
| Beans (1202, 58) | +1.1% [-0.2, +2.4] | -0.6% [-5.9, +5.0] | +0.5% [-0.2, +1.3] | 0.5% |
| Wheat (242, 12) | +2.4% [-3.2, +8.4] | -2.9% [-16.7, +13.4] | -0.5% [-2.7, +1.7] | 1.2% |
| Squash (84, 4) | -5.4% [-12.9, +2.8] | -5.7% [-21.2, +12.9] | +0.2% [-6.0, +6.8] | 2.2% |
| Coffee (562, 27) | +3.0% [+0.2, +5.8] | -1.4% [-14.0, +13.0] | +2.1% [-0.8, +5.1] | 4.8% |

- Growing-season climate of the same year explains <= 1% of the detrended log-yield
  variance for maize and beans, ~5% for coffee. No temperature effect is significant.
- Maize: the CI excludes large effects (Tmax: -4.4% to +3.8% per deg C, while field and
  US county studies usually find about -5 to -10% per deg C of season warming). The effect
  is small in this data, or attenuated by measurement (municipal mean of 4 km TerraClimate
  pixels, irrigated and rainfed mixed, SIACON reporting).
- Year fixed effects (`yearfe`, common shocks removed) do not change the picture.
- Placebo (climate of year t+1): no effect, except beans rainfall (+1.3%, p = 0.03): one
  in 15 tests, consistent with chance. No sign of a year misalignment in the join.
- Harvested area and production as the dependent variable: also no climate response
  (within R^2 < 1% for maize and beans). Losses do not move to harvested area either.
- Shift test (within R^2 with the climate of t-2 .. t+2): maize and beans ~0.5% at every
  shift. Coffee 17% (t-2), 10% (t-1), 5% (t); wheat 7% (t-2), 6% (t-1).
- Coffee with the climate of t-1 (`lag1`, within R^2 17%): rainfall of t +4.1%/100 mm
  [+1.5, +6.9]; Tmax of t-1 -14.7%/deg C [-26.3, -1.2]; drought months of t +3.3% [+1.4,
  +5.2] (counterintuitive: collinear with rainfall, or less leaf rust in dry years). The
  2012-2017 leaf rust epidemic (warm, humid years) is a likely confounder. Coffee is the
  only crop with a robust climate signal and it acts with a lag (bud formation in the
  previous year), which matches its forecast gain in 6.4.
- Multiple-testing caveat: ~90 coefficients estimated; isolated p < 0.05 values
  (e.g. squash lagged Tmax, wheat drought in `lag1`) should not be over-read.

Conclusions:
- For maize and beans, the bulk of the dataset, year-to-year municipal yield variation in
  SIACON is not detectably related to growing-season climate. Consistent with 6.4: the
  forecast failures are not a modelling problem, the signal is not in the data at this
  scale.
- For the climate-change framing, the useful outputs are: (a) the CIs, which bound the
  sensitivity (they exclude large maize heat effects); (b) coffee as the climate-sensitive
  crop, with lagged heat and rainfall effects; (c) the data limits (aggregation,
  irrigated + rainfed mixed, sown vs harvested area not available).
- Data issue found: `Campeche/Calabacita_Campeche.csv` has climate rows that differ from
  the other crops of the same municipality in 2005 and 2007 (2007 duplicates 2006). All
  other 60 multi-crop municipalities have identical climate across crop files.

### 6.6 Coffee: leaf rust vs climate (2026-12-23)

Coffee yields by state: Chiapas falls from ~2.9 t/ha (2013) to 1.4 (2017) and stays at
~1.7-1.8 (a permanent step, not a trend); Oaxaca falls in 2015-2016 (1.7 -> 0.6) with a
partial recovery to ~1.2-1.3. 2015-2016 are also the hottest years of the series (El Nino):
the leaf rust drop and the heat coincide in time. Variants in `scripts/panel_sensitivity.py`
(`rust_*`, all with the `lag1` variables), % effect [95% CI, two-way clustered]:

| Variant | n | Tmax of t-1 (+1 deg C) | Rain of t (+100 mm) | Within R^2 |
|---|---|---|---|---|
| lag1 (reference, 6.5) | 537 | -14.7% [-26.3, -1.2] | +4.1% [+1.5, +6.9] | 17.2% |
| + municipality step from 2016 | 537 | -12.8% [-19.8, -5.1] | +2.7% [+0.1, +5.3] | 13.7% |
| Chiapas dropped | 280 | -14.4% [-26.3, -0.5] | +2.8% [-0.7, +6.4] | 18.6% |
| + year FE | 537 | -2.8% [-9.3, +4.2] | +3.1% [+0.3, +6.0] | 3.0% |
| + state x year FE | 537 | +3.1% [-7.6, +15.1] | +1.0% [-2.3, +4.3] | 2.7% |
| rust years 2014-2018 dropped (+ step from 2019) | 402 | -3.5% [-10.1, +3.7] | +1.3% [-0.7, +3.3] | 5.2% |

- The lagged heat effect survives a level step and dropping Chiapas (Oaxaca had the rust
  too), but disappears when the rust years are dropped or common year shocks are absorbed.
  It is identified from the 2015-2017 drop, when heat and rust coincide. With 21 years and
  municipalities of a state sharing the same climate anomalies, heat and rust cannot be
  separated in this data.
- Outside the rust years, no climate variable has a significant effect on coffee; the CI
  for lagged heat (-10% to +4% per deg C) does not exclude a moderate effect.
- Current-year rainfall (+1% to +4% per 100 mm) is the most stable sign, significant in
  half of the variants: weak evidence.
- If the heat helped trigger the epidemic (warm, humid conditions favour the fungus), the
  climate effect is real but runs through the pest; these data cannot tell. For the paper:
  report the coffee climate signal as coincident with the 2013-2018 rust epidemic, not as
  an estimated heat sensitivity. The coffee forecast gain in 6.4 likely has the same origin.

### 6.7 Rebuilt municipal climate: TerraClimate v1.1, area and cropland weighting (2026-12-23, branch `cropland-climate`)

`scripts/build_municipal_climate.py` rebuilds the 120 climate columns from gridded
TerraClimate (current server version v1.1, 1/30 deg) over geoBoundaries municipal polygons
(2012, CC BY 4.0): `area` = mean weighted by the fraction of each cell inside the polygon;
`cropland` = also weighted by the ESA WorldCover 2021 cropland fraction (class 40). Output:
`data/municipalities_joinWeather_tc11_{area,cropland}` (same CSVs, yields unchanged).

What we learned about the original climate:
- `evap` is TerraClimate `vap` (vapour pressure, kPa), not evaporation (best match, units
  ~2.6-2.8 kPa in July). Data card corrected.
- The original values match the own municipal polygon better than any neighbouring one
  (the municipality join is right), but not exactly: monthly r ~0.92-0.94 with the v1.1
  polygon mean. Year-to-year anomalies agree only moderately (annual r, 4 municipalities
  checked: Precip 0.53-0.85, Tmax 0.22-0.64, PDSI 0.71-0.75, srad 0.81-0.86). The original
  was extracted from TerraClimate v1.0 (1/24 deg) yearly files downloaded from the Climatology
  Lab in October 2025, with QGIS Zonal statistics (mean; column names `Tma0_b1_me` = year 0,
  band 1, mean, in the research repo `data/TerraClimate_Mex`); v1.1 (1/30 deg) was published in
  November 2026. The two versions differ substantially in interannual variability.
- WorldCover maps very little cropland in these municipalities (median 0.5% of the area,
  0% in 6 Oaxaca municipalities, where the area mean is used): smallholder maize (milpa)
  on slopes is mostly not detected, and shade coffee is tree cover. The cropland weighting
  therefore rests on few cells and is weak.
- The THREDDS NCSS server sometimes answers concurrent requests with another request's
  subset; the builder checks the bounding box of every file and downloads again.

Panel regression (6.5) rerun on each climate, within R^2 (%) of the main / lag1 spec:

| Crop | original | v1.1 area | v1.1 cropland |
|---|---|---|---|
| Maize | 0.5 / 0.7 | 0.5 / 1.1 | 0.4 / 0.9 |
| Beans | 0.5 / 0.8 | 0.7 / 0.7 | 0.7 / 0.6 |
| Wheat | 1.2 / 7.9 | 1.3 / 4.5 | 1.3 / 5.4 |
| Squash | 2.2 / 7.9 | 1.2 / 3.6 | 1.1 / 3.9 |
| Coffee | 4.8 / 17.2 | 4.8 / 13.0 | 5.4 / 13.6 |

- Nothing changes: with a different climate version, a known aggregation and cropland
  weighting, climate still explains ~0.5% of detrended maize and bean yields. No maize
  effect is significant; beans rainfall +1.3-1.4% per 100 mm (p 0.01) is the only new
  significant coefficient. Coffee keeps its (rust-confounded, 6.6) lagged signal.
- Conclusion: the missing climate signal is not caused by how the climate was extracted or
  aggregated. It lies in the yield data (harvested-area yields, irrigated + rainfed mixed,
  SIACON reporting) or is genuinely small at this scale. Short-term forecasting stays
  closed (no forecasting rerun: with ~0.5% explained there is nothing to gain).
- Open: which TerraClimate version is closer to station data in these municipalities.

### 6.8 Data bug: `rendimiento` is a sum of sub-record yields (2026-12-23, CRITICAL)

`src/preprocessing/05_join_siacon_terraclimate.py` line 69 aggregates the SIACON records of
a municipality x crop x year (water regime x cycle) with `groupby(...).sum()` over all
columns, including `rendimiento` and `preciomediorural`. Areas, production and value are
correctly summed, but yields and prices are summed instead of recomputed, so `rendimiento`
is inflated wherever a municipality has more than one sub-record. Correct yield =
`volumenproduccion / cosechada` (and price = `valorproduccion / volumenproduccion`).

- Only 53 of 168 series have `rendimiento == volumenproduccion / cosechada` in all years.
- Maize: none; median ratio 2.1, up to 3.5 (e.g. Cabo Corrientes 2014: reported 47.9 t/ha,
  real 6.6; Jalisco maize "27-49 t/ha"). Squash ratio ~2. Beans and wheat correct in most
  years (76% / 85%). Coffee correct (one sub-record).
- The reported series jumps when the number of sub-records changes (e.g. irrigation
  appears), which creates steps unrelated to climate or management.
- **Every model in this repo (LSTM, tabular, trend, panel) used the inflated `rendimiento`
  as target**, and so did the original research runs and the app forecasts.
- Panel regression rerun with the computed yield (`--yield-source computed`): climate still
  explains ~1% for maize and beans (within R^2 main: maize 0.9%, beans 0.6%, wheat 2.2%,
  coffee 5.2%; lag1 coffee 18.7%). The climate conclusion holds. Forecast metrics (sections
  2-6.4) were not rerun on the corrected target: their absolute values (MAE in t/ha) are
  not valid for maize and squash, and the persistence comparison may change.
- To decide: fix the join (recompute yield and price) in the dataset before Zenodo, and
  rerun the paper's main tables on the corrected target.

### 6.9 Main tables rerun on the corrected dataset (2026-12-23)

Dataset fixed (`dataset/build_zip.py`, `rendimiento = volumenproduccion / cosechada`,
`preciomediorural = valorproduccion / volumenproduccion`; only those two columns change;
zip v1.0.0 rebuilt, identical to `data/`). The previous data are kept in
`data/municipalities_joinWeather_v0_summed`. Same arguments as the earlier runs, outputs
`outputs/fix_*`, tables in `results/corrected/` (`scripts/main_table.py`,
`scripts/make_tables.py`, `scripts/compare_protocols.py`).

Test MAE (t/ha, mean over 168 series, test years 2022-2024), ratio to persistence, and
share of series that beat persistence:

| Model | Old data t+1 / t+2 | Corrected t+1 / t+2 | Ratio to persistence | Beats persistence t+1 / t+2 |
|---|---|---|---|---|
| Persistence | 0.399 / 0.484 | **0.209 / 0.208** | 1.00 / 1.00 | - |
| Ridge, yield history only | 0.431 / 0.592 | 0.209 / 0.249 | 1.00 / 1.20 | 55% / 48% |
| Pooled LSTM (crop x state, delta, lr 0.001) | 0.449 / 0.530 | 0.221 / 0.230 | 1.06 / 1.11 | 49% / 48% |
| RF, yield history only | 0.472 / 0.634 | 0.218 / 0.277 | 1.05 / 1.33 | 37% / 33% |
| RF, history + climate | 0.476 / 0.576 | 0.236 / 0.254 | 1.13 / 1.22 | 32% / 35% |
| Ridge, history + climate | 0.458 / 0.595 | 0.241 / 0.253 | 1.15 / 1.22 | 43% / 45% |
| XGBoost, history + climate | 0.564 / 0.586 | 0.252 / 0.271 | 1.20 / 1.30 | 32% / 30% |
| CBR, history + climate | 0.487 / 0.608 | 0.258 / 0.262 | 1.24 / 1.26 | 39% / 42% |
| LSTM per municipality (strict) | 0.728 / 0.740 | 0.308 / 0.285 | 1.47 / 1.37 | 27% / 31% |
| Trend (linear, per municipality) | 0.634 / 0.674 | 0.318 / 0.352 | 1.52 / 1.70 | 25% / 29% |
| Climate only (RF, base) | 0.913 / 0.910 | 0.319 / 0.309 | 1.53 / 1.48 | 27% / 26% |
| Trend + climate (crop, agro, CBR-w) | 0.611 / 0.707 | 0.319 / 0.375 | 1.53 / 1.81 | 22% / 26% |
| Climatology | 1.090 / 1.193 | 0.371 / 0.382 | 1.78 / 1.84 | 30% / 27% |
| LSTM original protocol (leaked) | 0.056 | 0.018 | 0.09 | - |

All Seq2Seq LSTM variants on the corrected dataset (ratio to persistence t+1 / t+2, share
of series that beat it at t+1). Level = predicts the yield; delta = predicts the change
from the last observed yield:

| Seq2Seq variant | lr 0.01, level | lr 0.001, level | lr 0.01, delta | lr 0.001, delta |
|---|---|---|---|---|
| Per municipality (strict) | 1.47 / 1.37 (27%) | 1.54 / 1.46 (28%) | 1.29 / 1.27 (32%) | 1.15 / 1.13 (38%) |
| Pooled crop x state | 1.38 / 1.39 (28%) | 1.64 / 1.63 (27%) | 1.14 / 1.25 (46%) | **1.06 / 1.11 (49%)** |
| Pooled crop | 1.57 / 1.56 (27%) | 1.66 / 1.63 (30%) | 1.10 / 1.10 (45%) | 1.07 / 1.13 (50%) |

- Predicting the change and pooling municipalities help; the best Seq2Seq (pooled crop x
  state, delta, lr 0.001) is still 6% / 11% worse than persistence. Same ranking as with
  the old data (section 3). All 41 rows: `results/corrected/main_table.csv`.

- Errors roughly halve because the inflated yields were larger and had steps; the ranking
  and the conclusions do not change: no model beats persistence on average, and every
  climate version is worse than the same model without climate (ridge 1.15 vs 1.00, RF
  1.13 vs 1.05).
- Maize is the only crop with a small gain, from yield history, not climate: ridge without
  climate 0.273 vs persistence 0.293 t/ha at t+1 (-7%), pooled LSTM 0.290.
- The original-protocol LSTM looks 12 times better than persistence (0.018 vs 0.209, 100%
  interval coverage): leakage table for the paper.
- Interval coverage (nominal 95%): strict LSTM 63% / 59% (overconfident); ridge 91% / 90%,
  RF 88% / 86%.
- Panel regression on the corrected dataset = 6.8 (`--yield-source computed`), up to
  rounding; `results/panel_sensitivity/coefficients.csv` now holds it, the old one is
  `coefficients_v0_summed.csv`. Municipal outlook unchanged (it already used production / area).

### 6.10 Oracle and rebuilt-climate panel on the corrected dataset (2026-12-23)

Climate oracle (climate of the target year) rerun on the corrected data,
`results/corrected/oracle_table.csv`, best model per cell, MAE t+1 / t+2:

| Family | Climate of t | Climate of t+h (oracle) |
|---|---|---|
| History + climate (crop x state, seasonal) | 0.236 / 0.253 | 0.240 / 0.259 |
| Climate only (municipality, monthly) | 0.319 / 0.309 | 0.321 / 0.268 |
| Trend + climate (crop, agro) | 0.317 / 0.350 | 0.339 / 0.353 |

Persistence 0.209 / 0.208; trend 0.318 / 0.352. Same conclusion as with the old data:
knowing the weather of the target year does not help (only climate-only t+2 gains, still
1.29x persistence).

Panel on the TerraClimate v1.1 climate (6.7) with corrected yields
(`results/panel_sensitivity/coefficients_tc11_{area,cropland}.csv`), within R^2 main / lag1:
maize 0.4 / 1.2 (area), 0.3 / 1.2 (cropland); beans 0.1 / 0.8, 0.1 / 0.6; coffee 4.2 / 12.5,
4.6 / 12.9. No main-spec coefficient significant. Conclusion of 6.7 holds.


### 6.11 Seq2Seq test refit and rolling-origin evaluation (2026-12-23)

Seq2Seq test refit (`src/model_pooled.py --test-refit`): the test model is retrained on
training + validation years for best_epoch + 1 epochs, as the tabular models are. Best
variant (crop x state, delta, lr 0.001): 0.231 / 0.241 (1.11 / 1.16 x persistence),
coverage 82% / 80%, against 0.221 / 0.230 with the best checkpoint. No gain: the gap to
persistence does not come from the network seeing fewer years.

Rolling origin (`scripts/run_rolling_origin.sh`, `--end-year`, `--test-years 2`): origins
2015-2022, every model refitted on all samples known at the origin, 8 forecasts per series
and horizon. `results/corrected/rolling_origin/`. MAE t+1 / t+2:

| Model | MAE | Ratio | Beats persistence % |
|---|---|---|---|
| Persistence | 0.199 / 0.251 | 1.00 / 1.00 | - |
| RF, history only | 0.220 / 0.292 | 1.10 / 1.16 | 32 / 31 |
| Ridge, history only | 0.223 / 0.291 | 1.12 / 1.16 | 39 / 36 |
| Ridge, history + climate | 0.223 / 0.316 | 1.12 / 1.26 | 33 / 22 |
| Seq2Seq crop x state, delta, lr 0.001, refit | 0.252 / 0.287 | 1.27 / 1.14 | 15 / 25 |
| Trend | 0.271 / 0.316 | 1.36 / 1.26 | 25 / 28 |

- Persistence is best at both horizons; ridge beats it only at origin 2022 (ties 2018).
- The 7% maize gain of the main test does not hold: rolling RF = persistence (0.210),
  ridge 4% worse. Climate still makes the models worse, mostly at t+2.
- Persistence interval from past errors: coverage 93%.
- Caveat: the early origins have 3 training samples per series (10 for the last).
- Corrected-data diagnostics (section 5 recomputed): median lag-1 autocorrelation of
  log-yield changes -0.30 (negative in 92% of series); state x crop x year mean explains
  34% / 25% / 33% / 49% of the standardized yield change (maize / beans / coffee / wheat)
  vs 15% / 17% / 21% / 31% by chance.

### 6.12 State-level coffee check: Chiapas (2026-12-24)

Why: the earlier SABERES coffee study (Orduna-Cabrera et al. 2025, Sustainability 17, 3888) used the
state-level Chiapas coffee series and reported high accuracy (validation MAE 0.041 t/ha), compared
with other networks and ARIMA but not with persistence. Test: does the municipal conclusion hold
for that series? `scripts/state_coffee_check.py` builds it (SIACON state totals, 73-87
municipalities, yield = production / harvested area; climate of the 13 Chiapas coffee
municipalities of the dataset weighted by mean harvested area), then `src/model_seq2seq.py
--protocol strict --test-years 2 --end-year 2017..2024` (new option), origins 2015-2022.
Results in `results/state_coffee/`.

| Model | MAE t+1 | MAE t+2 | x persistence | coverage 95% |
|---|---|---|---|---|
| Persistence | 0.035 | 0.047 | 1 | - |
| Seq2Seq strict, delta, lr 0.001 | 0.062 | 0.099 | 1.80 / 2.12 | 100% |
| Seq2Seq strict, level, lr 0.01 | 0.250 | 0.197 | 7.23 / 4.21 | 50% / 63% |
| Linear trend | 0.204 | 0.281 | 5.91 / 6.01 | - |
| Seq2Seq strict, delta, monthly ppt + Tmax + Tmin only (2025 inputs, from TerraClimate) | 0.053 | 0.088 | 1.52 / 1.88 | 88% |
| Seq2Seq strict, delta, annual mean temperature + rainfall | 0.057 | 0.083 | 1.66 / 1.79 | 88% / 100% |
| Seq2Seq strict, delta, no climate | 0.054 | 0.095 | 1.57 / 2.04 | 88% |
| (level target, lr 0.01, with these inputs: 0.26-0.37 / 0.24-0.32) | | | 7.5-10.7 / 5.0-6.9 | |
| Seq2Seq original protocol (leaky) | 0.008 (test, both horizons) | | | 100% |

- The state series is smooth: 2.6 t/ha (2004) -> 1.46 (2017, rust) -> 1.63 (2024), changes of
  0.00-0.05 t/ha per year after 2018. Persistence is hard to beat; nothing beats it.
- The 2025 study used monthly precip, tmax, tmin (CONAGUA) + harvested area -> yield. With the same
  three variables (TerraClimate) the LSTM still loses (1.5x / 1.9x). The input set barely matters
  (delta: 0.053-0.062 / 0.083-0.099): the gap to persistence does not come from the ten variables.
- The leaky original protocol looks 4x better than persistence on the same series: the same
  artefact as in the municipal models.
- The 2025 study used a different implementation and CONAGUA climate; its evaluation was not
  repeated. Its validation MAE (0.041) is of the order of persistence (0.035 / 0.047), so a
  persistence comparison is needed before claiming forecast skill.
- Paper: no contradiction to hide; cited neutrally in the Introduction, results in 3.5, lesson in 4.3.

### 6.13 State coffee with the data of the 2025 study: CONAGUA station climate (2026-12-24)

Dataset of the 2025 study (research repo `data/chiapas/dataset_chiapas-monthly.csv`, copied to
`results/state_coffee/inputs/`): monthly precip, tmax, tmin (CONAGUA), harvested area and its own
`Yield` (1985-2023; differs from production / area, e.g. 2.39 vs 2.63 t/ha in 2004). Strict
protocol, change target, lr 0.001, origins 2015-2021, 5 seeds (`scripts/state_coffee_check.py`
build / placebos / summarize / permtest; `--first-year` added to `src/model_seq2seq.py`).

| Inputs (same Yield series) | x persistence t+1 / t+2, mean of 5 seeds [range] |
|---|---|
| CONAGUA climate, from 2004 | 0.88 [0.81-0.97] / 0.85 [0.75-0.99] |
| CONAGUA detrended | 0.86 [0.76-0.99] / 0.86 [0.75-0.97] |
| CONAGUA, from 1985 | 1.15 [0.93-1.44] / 0.89 [0.76-1.13] |
| TerraClimate ppt, Tmax, Tmin | 1.24 / 1.34 |
| No climate | 1.39 / 1.29 |

Permutation test (40 shuffles of the climate years, seed 42): real climate better than 39/40
over both horizons (p = 0.05) and at t+2 (p = 0.05); t+1 p = 0.24. But 7/40 shuffles also beat
persistence, the gain vanishes when trained from 1985, it is 0.006 / 0.013 t/ha, and it came after
several variants. CONAGUA has no more significant trends than TerraClimate (9 vs 11 of 36 columns).

- Reading: a weak signal from station climate that gridded TerraClimate does not carry. Not forecast
  skill; supports "better data (yields and local climate) are needed", and SABERES/PIAS as a route.
- Paper: Methods 2.8, Results 3.11 (Table 13, Figure 5), 4.2, 4.3, 4.4, 4.6, Conclusions, abstract.
- Next (not in this paper): station climate at municipal scale where the network allows it.

## 8. Municipal outlook: trajectory and yield gap (2026-12-23, branch `municipal-outlook`)

`scripts/municipal_outlook.py` -> `results/municipal_outlook/` (table for the SABERES and
PIAS apps, data dictionary in its README). Yield = production / harvested area (6.8).
Trajectory: Theil-Sen trend + Mann-Kendall (p < 0.05); "not recovered" = last 5 years below
80% of the best 5-year period. Gap: 8 climate analogs (same crop, nearest in growing-season
climate normals), attainable = 90th percentile of recent yields of the group.

| Crop | Series | Improving / stable / declining | Not recovered | Median trend %/yr | Median recent yield t/ha | Median gap | Area-weighted gap |
|---|---|---|---|---|---|---|---|
| Maize | 67 | 34 / 28 / 5 | 10 | +0.7 | 1.58 | 44% | 50% |
| Beans | 58 | 24 / 32 / 2 | 11 | +0.7 | 0.63 | 34% | 41% |
| Wheat | 12 | 4 / 8 / 0 | 2 | +0.6 | 1.57 | 40% | 46% |
| Squash | 4 | 4 / 0 / 0 | 0 | +4.4 | 15.3 | 13% | 30% |
| Coffee | 27 | 1 / 10 / 16 | 20 | -2.4 | 1.18 | 24% | 35% |

- Coffee is the crop in trouble: 16 of 27 municipalities declining, 20 below 80% of their
  best period (Villaflores, Guevea de Humboldt, Angel Albino Corzo, Villa Corzo: -70% to
  -78% against 2004-2008).
- Maize and beans: half of the municipalities improve slowly (~0.7%/yr), few decline.
- Gaps of 30-50% to climate analogs: consistent with typical rainfed yield gaps; the
  largest (>100%) are low-yield mountain municipalities of Oaxaca and Chiapas compared with
  valleys of similar climate (slope, soils and access are not in the data).
- Climate normals explain little of the between-municipality yield level either
  (leave-one-out R^2 0.16 maize, 0.10 wheat, 0.13 coffee, negative beans): differences
  between municipalities are mostly non-climatic, which supports reading the gap as a
  management / technology gap.

## 7. Pending tables and checks for the paper

- [x] Main table: `results/corrected/main_table*.csv` (section 6.9).
- [x] Table of the original-protocol leakage: `results/corrected/comparison_by_*.csv` (section 6.9).
- [ ] Diagnostics table (section 5): climate correlations by crop, common-year-effect shares.
- [x] Oracle table: climate of the origin year vs target year (section 6.10).
- [ ] State-level aggregation: does climate explain more at state level? (forecast skill checked for Chiapas coffee in 6.12: persistence still wins; climate share not tested)
- [x] Climate rebuilt from TerraClimate v1.1, area and cropland weighted (section 6.7): no change.
- [ ] Crop-specific weights with MapSPAM 2020 when Harvard Dataverse is reachable (WorldCover misses milpa).
- [ ] Rerun with zero-yield rows treated as missing; check whether conclusions change.
- [x] Coverage of the 95% intervals (section 6.9).
- [x] Base configuration and variants (section 6).
- [x] Add `ws` to `--climate agro`.
- [x] Climatology with a linear trend (section 6.3): the climate gain is mostly a trend proxy.
- [x] Trend + climate (section 6.4): no out-of-sample gain over the trend.
- [x] Climate sensitivity by crop: panel regression (section 6.5).
- [ ] Sensitivity with sown area / failed area (superficie sembrada, siniestrada) from
      SIACON, and with rainfed-only (temporal) yields: losses may be hidden there.
- [x] Coffee: leaf rust vs climate (section 6.6): not separable; heat signal coincides
      with the rust years.
- [ ] Coffee: an external rust incidence series (SENASICA / state reports) would allow
      testing the climate -> rust -> yield channel.
- [ ] Fix or document the Campeche calabacita climate rows (2005, 2007) in the dataset.
- [x] Rolling-origin evaluation over more test years (section 6.11): same conclusion.
- [x] CRITICAL: `rendimiento` fixed in the dataset and main tables rerun (section 6.9).
- [x] Municipal outlook: trajectory and yield gap (section 8).
- [ ] Decide what goes in the paper (benchmark with a negative result vs a reframed task).
