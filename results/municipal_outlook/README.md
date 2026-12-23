# Municipal outlook: yield trajectory and yield gap

One row per municipality x crop (168 rows: 9 states, 5 crops), built by
`scripts/municipal_outlook.py` from the dataset in `data/municipalities_joinWeather`.
Meant to be shown directly in the SABERES and PIAS apps.

Files:
- `municipal_outlook.csv`: the table described below (UTF-8 with BOM, opens in Excel).
- `summary_by_crop.csv`: counts and medians by crop, for the paper.

## How to read it

**Trajectory.** Is the yield of this municipality going up, flat or down? It uses a robust
trend (Theil-Sen) over 2004-2024 and a Mann-Kendall test: `improving` or `declining` only
when the trend is significant (p < 0.05), else `stable`. `not_recovered` flags series whose
recent level is below 80% of their best 5-year period (for example coffee after the
2013-2018 leaf rust).

**Yield gap.** How much more do municipalities with a similar climate harvest? For each
municipality, the 8 municipalities growing the same crop with the most similar
growing-season climate (averages over 2004-2024) are its climate analogs. The attainable
yield is the 90th percentile of the recent yields of the group (analogs + the municipality);
the gap is attainable - own recent yield.

The gap is an **improvement potential under a similar climate, not a promise**. Analogs can
also differ in soils, slope, irrigation, varieties, inputs and market access, which the
dataset does not record. Large gaps (above ~100%) mostly come from low-yield mountain
municipalities compared with valleys of similar climate; show them with that caveat.
`analog_similarity` grades how close the analogs are in climate.

Yield is computed as production / harvested area (`volumenproduccion / cosechada`). The
dataset column `rendimiento` is not used (see FINDINGS.md section 6.8). Years with zero
production or area are treated as missing.

## Columns

| Column | Meaning | Unit |
|---|---|---|
| `state`, `municipality`, `crop` | Identification (crop names as in SIACON) | |
| `first_year`, `last_year`, `n_years` | Years with data used | |
| `recent_years` | Period of the recent level | |
| `recent_yield` | Mean yield of the last 5 years | t/ha |
| `recent_area_ha` | Mean harvested area of the last 5 years | ha |
| `mean_yield` | Mean yield over all years | t/ha |
| `trajectory` | `improving`, `stable` or `declining` | |
| `trend_t_ha_per_year` | Theil-Sen slope | t/ha per year |
| `trend_ci_low`, `trend_ci_high` | 95% confidence interval of the slope | t/ha per year |
| `trend_pct_per_year` | Slope as % of the mean yield | % per year |
| `trend_p` | Mann-Kendall p-value | |
| `best_5yr_period`, `best_5yr_yield` | Best 5-year period and its mean yield | t/ha |
| `recent_vs_best_pct` | Recent level against the best period | % |
| `not_recovered` | Recent level below 80% of the best period | true/false |
| `attainable_yield` | 90th percentile of recent yields among climate analogs | t/ha |
| `yield_gap`, `yield_gap_pct` | Attainable - recent yield (0 if negative) | t/ha, % |
| `n_analogs` | Number of analogs (8, fewer for crops with few municipalities) | |
| `analog_similarity` | `high`, `medium` or `low` climate similarity of the analogs | |
| `analog_distance` | Mean standardized climate distance to the analogs | |
| `better_analogs` | Up to 3 analogs with a higher recent yield, with their yield | |
| `season_*_normal` | Growing-season climate normals used to find analogs: precipitation (mm), Tmax and Tmin (deg C), soil moisture (mm), water deficit (mm), solar radiation (W/m2), vapour pressure (kPa) | |

Squash (`Calabacita`) has only 4 municipalities: its analogs are the other 3.
