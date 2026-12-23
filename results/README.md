# Results

**`corrected/` holds the tables for the paper**, computed on the corrected dataset (yield =
production / harvested area; see FINDINGS.md 6.8-6.9). `strict/`, `original/` and the
`comparison_*.csv` files at this level were computed with the earlier dataset, whose
`rendimiento` summed the yields of SIACON sub-records; they are kept only for reference.

- `corrected/main_table.csv`, `corrected/main_table_by_crop.csv`: test MAE by horizon of all
  model families against persistence (`scripts/main_table.py`).
- `corrected/strict/`, `corrected/original/`, `corrected/comparison_*.csv`: same layout as
  described below for version 1.
- `panel_sensitivity/`: climate sensitivity by crop (`coefficients.csv` corrected,
  `coefficients_v0_summed.csv` earlier dataset).
- `municipal_outlook/`: trajectory and yield gap per municipality x crop, for the apps.

# Results: strict protocol, version 1

Run of all 168 municipality × crop models (9 states, 5 crops) with both protocols:
2000 epochs, seed 42, 1 torch thread per model, CPU. Exact arguments and library
versions are in each `run_config.json`. Yields in t/ha. Data: SIACON + TerraClimate,
2004–2024 (21 years per series).

Reproduce:

```bash
python src/model_seq2seq.py --protocol original --workers 7 --output-dir outputs/original
python src/model_seq2seq.py --protocol strict   --workers 7 --output-dir outputs/strict
python scripts/make_tables.py --run outputs/strict
python scripts/compare_protocols.py --original outputs/original --strict outputs/strict
```

## `strict/`

| File | Content |
|---|---|
| `predictions_by_year.csv` | One row per state × municipality × crop × year. `Type = test`: test years 2022–2024, with observed yield, LSTM prediction, LSTM sd and persistence (yield of the forecast origin year). `Type = forecast`: 2025 (t+1) and 2026 (t+2), with the LSTM prediction and the published forecast. |
| `forecasts_by_model.csv` | One row per municipality × crop: observed 2024, forecast 2025 and 2026 (published and LSTM only), test MAE of the LSTM and of persistence per horizon. |
| `summary_by_crop.csv`, `summary_by_crop_state.csv` | Averages of the above, plus the share of models where the LSTM beats persistence. |
| `tables.xlsx` | The four tables as sheets. |
| `summary.csv` | Raw per-model output of `src/model_seq2seq.py`. |

The published forecast is `0.9 × last observed yield + 0.1 × LSTM`. `LSTM sd` is the
standard deviation of the LSTM alone, not of the blended forecast.

## `original/` and comparison

`original/summary.csv` is the same run with the original protocol (test metrics are
inflated by target leakage; see the README of the repository).
`comparison_by_model.csv` and `comparison_by_crop_state.csv` compare both protocols.

## Main result

Test MAE (mean over 168 models): LSTM 0.73 (t+1) and 0.74 (t+2); persistence 0.40 and
0.49. The LSTM beats persistence in 21 % (t+1) and 28 % (t+2) of the models, and the
published blend is on par with persistence. With 9 training samples per model (27
after augmentation), the per-model LSTM does not outperform persistence.
