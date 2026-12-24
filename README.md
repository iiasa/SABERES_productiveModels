# SABERES Productive Models: forecasting municipal agricultural productivity

Code that trains one probabilistic encoder-decoder LSTM per municipality × crop,
for nine Mexican states, and produces test-set predictions and 1- and 2-year-ahead
yield forecasts. The inputs are annual SIACON crop statistics and monthly
TerraClimate variables.

- Paper: in preparation for *Agriculture* (MDPI)
- Dataset (Zenodo): [10.5281/zenodo.25590078](https://doi.org/10.5281/zenodo.25590078)
- This code: release v1.0.0, the version used in the paper: https://github.com/iiasa/SABERES_productiveModels/releases/tag/v1.0.0

## Contents

```
src/model_seq2seq.py         model, training, evaluation, forecast (main script)
src/preprocessing/           scripts that built the dataset (provenance; see dataset/README.md)
scripts/download_data.py     downloads the dataset from Zenodo into data/
dataset/                     data card + script that builds the Zenodo zip
requirements.txt             tested library versions (pip)
environment.yml              same, for conda
```

## Installation

Requires **Python 3.10–3.12**. torch 2.3.1 has no wheels for Python 3.13 or later.
Tested with Python 3.12 on Windows 11, CPU. A clean environment installs and runs
with the commands below.

With venv and pip:

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Or with conda:

```bash
conda env create -f environment.yml
conda activate saberes-productive-models
```

On Windows and macOS, pip installs the CPU build of torch. On Linux, the default
wheel includes CUDA. To choose the build for your hardware (CPU only or a given
CUDA version), install torch first, following
https://pytorch.org/get-started/previous-versions/#v231, and then run
`pip install -r requirements.txt`.

Note: `src/preprocessing/` documents how the dataset was built. Those scripts
need the raw TerraClimate and SIACON exports, which are not distributed here.
Running the models only needs the Zenodo dataset.

## Data

```bash
python scripts/download_data.py
```

This downloads the dataset (https://doi.org/10.5281/zenodo.25590078), checks it and creates
`data/municipalities_joinWeather/<State>/<Crop>_<Municipality>.csv`.
You can also download the zip by hand from Zenodo and unpack it into `data/`.

## Running the models

```bash
# all 168 models (9 states, 5 crops), 2000 epochs each
python src/model_seq2seq.py --seed 42

# one state and one crop, quick test
python src/model_seq2seq.py --states Chiapas --crops "Cafe cereza" --epochs 100
```

Options: `--data-dir`, `--output-dir` (default `outputs/`), `--states`, `--crops`,
`--epochs` (2000), `--lr` (0.01), `--seed` (42), `--protocol` (`original`),
`--seq-len` (5), `--val-years` (3), `--test-years` (3); the last three are for the strict protocol only.
`--workers` (1) trains several models in parallel processes; `--threads` (1) sets the
torch CPU threads per model.

Results are reproducible for a fixed `--seed` **and** `--threads`: the number of
threads changes the floating-point summation order, so a different value gives slightly
different models. With `--threads` fixed, `--workers` does not change the results.

### Evaluation protocols

The task is to forecast the yield of the next two years (t+1, t+2).

`--protocol original` (default) reproduces the original research script exactly.
`--protocol strict` keeps the same network and fixes the evaluation:

1. the decoder produces two steps, t+1 and t+2: step 1 receives the last observed
   yield, step 2 the step-1 prediction; the true target is never a decoder input;
2. each sample is `--seq-len` years of climate and harvested area up to year t, with
   targets t+1 and t+2; samples are split chronologically by target year (last
   `--test-years` for test, the `--val-years` before them for validation, no target
   year shared between splits); scalers are fitted on the training years and the
   noisy copies are made from the training samples only;
3. the predicted standard deviation is rescaled with the target scale only (no mean added);
4. test predictions come from the best checkpoint, and are reported per horizon;
5. the t+1 / t+2 forecast comes from a second model retrained on **all** years
   (scalers included) for `best_epoch + 1` epochs, saved as `models/*_fullRefit_*.pth`.

Both protocols blend the forecast as `0.9 * last observed yield + 0.1 * model`.
With the default settings and 21 years per series (2004–2024), strict has 9 training,
2 validation and 2 test samples (test targets 2022–2024), before augmentation.

```bash
python src/model_seq2seq.py --protocol strict --output-dir outputs/strict
```

Paper tables (forecast for the next two years per municipality x crop, test error of
the LSTM and of the persistence baseline, averages per crop and per crop x state):

```bash
python scripts/make_tables.py --run outputs/strict          # -> outputs/strict/tables/
python scripts/compare_protocols.py --original outputs/original --strict outputs/strict
```

Outputs in `outputs/`:

| Path | Content |
|---|---|
| `models/*_gaussian_lstm.pth` | best checkpoint (lowest validation Gaussian NLL) |
| `predictions/*_test_predictions_*.csv` | `file, Sample, Actual_Yield, Predicted_Yield, Std_Dev`; the last two rows (Sample 9 and 10) are the t+1 and t+2 forecasts |
| `charts/*.png` | training curves; test set and forecast |
| `summary.csv` | best epoch, validation loss, test MAE / RMSE / 95% coverage (strict: also per horizon `_t1`, `_t2`, and the persistence baseline), forecasts per model |
| `run_config.json` | arguments, seed and library versions |

## Method (summary)

- Features: 10 monthly climate variables × 12 months (120 values) plus harvested
  area. Target: yield (t/ha). Years 2000–2003 are dropped and each variable is
  standardised.
- Augmentation: two copies of the data with Gaussian noise (σ = 0.02) are stacked
  after the original.
- Sliding windows over the augmented series, split 70 / 15 / 15 % in order.
- Encoder: 3 LSTM layers (128-64-32). Decoder: 3 LSTM layers (128-64-32) with two
  heads, mean and log-σ. Loss: Gaussian negative log-likelihood. Optimiser: Adam,
  lr = 0.01, full batch, 2000 epochs; the epoch with the lowest validation loss is kept.
- Forecasts: t+1 and t+2, each blended as 0.9 × last observed yield + 0.1 × model output.

## Reproducibility

Every model is trained after `set_seed(--seed)`. On the same hardware and library
versions, results repeat exactly. Across CPU/GPU or library versions, small
numerical differences are expected.

## Citation

See `CITATION.cff`. Please also cite the dataset.

## Licence

Code: MIT (`LICENSE`). Dataset: CC BY 4.0 (see the Zenodo record).
