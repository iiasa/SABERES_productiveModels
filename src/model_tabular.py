"""
Tabular baselines for the two-year yield forecast (t+1, t+2), evaluated with the same
strict protocol as src/model_seq2seq.py --protocol strict, so the results are comparable
with the LSTM runs and with the persistence baseline.

Task: from forecast origin t (the last observed year), predict the yield of t+1 and t+2.
One model per horizon (direct forecast). The target is the change from the last observed
yield, y[t+h] - y[t], in per-municipality scaled units, so a zero prediction equals
persistence.

Features of a sample with origin t (all known at t):
  yield lags y[t], y[t-1], y[t-2], y[t-3]; harvested area at t; climate of year t
  aggregated with --climate: none, annual, seasonal or monthly means of the 10 variables, or
  agro: crop growing-season totals, means and monthly extremes (see AGRO_WINDOWS).
  --climate-year target uses the climate of the target year t+h instead. That climate is
  not known at forecast time: use it only as a diagnostic upper bound (is there a climate
  signal at all?), never as a forecast. No forecast is written in that mode.

--inputs climate: the models see only the climate (no past yield, no harvested area). The
target is then the yield level of t+h (per-municipality scaled), model `zero` becomes the
municipality's mean yield of the fitting years (climatology), and the forecast is the model
output, not blended with the last observed yield. Yield and area are used only as ground
truth for training and evaluation; persistence is still reported as the reference.

--detrend (with --inputs climate): the target is the yield minus each municipality's linear
trend (fitted on the years the stage may see); the prediction is trend + model. Measures the
climate effect beyond the trend. Model `zero` is then the trend alone.

Models (--models):
  zero   persistence (sanity check: must equal the persistence baseline); with --inputs climate,
         climatology (municipality mean yield of the fitting years)
  trend  climatology with a linear trend: per municipality, a straight line of yield vs year
         fitted on the years the stage may see, extrapolated to t+h (no climate)
  ridge  ridge regression
  rf     random forest
  gbm    gradient boosting (sklearn GradientBoostingRegressor)
  xgb    gradient boosting (XGBoost; skipped with a warning if xgboost is not installed)
  cbr    case-based reasoning: k nearest past cases (municipality x year) in feature space,
         the prediction is the (distance-weighted) mean yield change of those cases
  cbrw   CBR with feature-weighted similarity: each standardized feature is weighted by
         |corr(feature, yield change)|^p on the training cases, so irrelevant features do not
         drive the retrieval

Pooling (--pool): one model per municipality x crop, per crop x state, or per crop.
Scalers are per municipality and are fitted only on the years each stage may see.

Stages, with the same splits as the strict LSTM (target years; no sample crosses a split):
  1. tuning: fit on train samples, choose hyperparameters by validation MAE (t/ha);
     the validation residuals give the predictive sd (for the 95% coverage)
  2. test: refit with the chosen hyperparameters on train + validation samples, predict test
  3. forecast: refit on all samples, predict t+1 and t+2 from the last year

Output: <output-dir>/<model>/summary.csv (same columns as the LSTM summaries, readable by
scripts/compare_runs.py) and <output-dir>/test_predictions.csv (long format, all models).

Example:
    python src/model_tabular.py --pool crop_state --output-dir outputs/tabular_crop_state
"""

import argparse
import csv
import unicodedata
import os
import itertools
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")  # silences a joblib core-count warning on Windows
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:  # optional dependency
    XGBRegressor = None

HORIZON = 2
N_LAGS = 4
SABERES_STATES = ["Campeche", "Chiapas", "Hidalgo", "Jalisco", "Michoacán",
                  "Oaxaca", "Puebla", "Tabasco", "Tlaxcala"]  # as in model_seq2seq.py
FIRST_YEAR = 2004  # first year used by the models (as in model_seq2seq.py)
MODELS = ["zero", "trend", "ridge", "rf", "gbm", "xgb", "cbr", "cbrw"]
SEASONS = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)]


# ---------------------------------------------------------------- data
def load_series(csv_file: Path):
    """Same rows and columns as model_seq2seq.load_series, plus the climate column names."""
    df = pd.read_csv(csv_file, encoding="windows-1252")
    full_df = df[df["year"] >= FIRST_YEAR].drop(columns=["Estado", "cultivo"])  # 2004 on, as in model_seq2seq.py
    clim = full_df.iloc[:, 1:-5]
    return (full_df["year"].values, clim.values.astype(float), list(clim.columns),
            full_df["cosechada"].values.astype(float), full_df["rendimiento"].values.astype(float))


# Growing-season windows (months) per crop, read from config/crop_seasons.csv (one row per crop
# and window; edit that file to add crops). The five crops of the paper are mostly rainfed
# spring-summer crops; coffee is perennial: flowering in the dry season, fruit growth in the rains.
# Crop names are matched without accents or case ("Café cereza" == "Cafe cereza").
CROP_SEASONS_FILE = Path(__file__).resolve().parents[1] / "config" / "crop_seasons.csv"


def _norm_crop(name):
    return unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower().strip()


class CropWindows(dict):
    """{crop: {window: range of months}}, looked up without accents or case."""

    def _key(self, crop):
        return next((k for k in self.keys() if _norm_crop(k) == _norm_crop(crop)), None)

    def __missing__(self, crop):
        k = self._key(crop)
        if k is None:
            raise KeyError(f"{crop}: no growing season in {CROP_SEASONS_FILE}; add a row for it")
        return dict.__getitem__(self, k)

    def __contains__(self, crop):
        return self._key(crop) is not None


def load_crop_windows(path=CROP_SEASONS_FILE):
    """Windows within one calendar year (first_month <= last_month), in file order."""
    windows = CropWindows()
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            first, last = int(row["first_month"]), int(row["last_month"])
            if not 1 <= first <= last <= 12:
                raise ValueError(f"{path}: {row['crop']} {row['window']}: months must satisfy 1 <= first <= last <= 12")
            windows.setdefault(row["crop"].strip(), {})[row["window"].strip()] = range(first, last + 1)
    return windows


AGRO_WINDOWS = load_crop_windows()
DROUGHT_PDSI = -2.0  # moderate drought


def month_index(columns):
    """{variable: {month: column index}}; the dataset names January of tmin "tmin", not "tmin_1"."""
    by_var = {}
    for i, c in enumerate(columns):
        var, _, month = c.rpartition("_")
        if not month.isdigit():
            var, month = c, "1"
        by_var.setdefault(var, {})[int(month)] = i
    assert all(len(m) == 12 for m in by_var.values()), "expected 12 months per climate variable"
    return by_var


def agro_features(clim, columns, crop):
    """Raw (unscaled) crop-specific climate features per year: (n_years, k)."""
    idx = month_index(columns)
    col = lambda var, months: clim[:, [idx[var][m] for m in months]]
    feats = [col("Precip", range(1, 13)).sum(axis=1)]  # annual rainfall
    for months in AGRO_WINDOWS[crop].values():
        pdsi = col("PDSI", months)
        feats += [col("Precip", months).sum(axis=1), col("water_deficit", months).sum(axis=1),
                  col("evap", months).sum(axis=1),
                  col("Tmax", months).mean(axis=1), col("Tmax", months).max(axis=1),
                  col("tmin", months).mean(axis=1), col("tmin", months).min(axis=1),
                  pdsi.mean(axis=1), pdsi.min(axis=1), (pdsi < DROUGHT_PDSI).sum(axis=1),
                  col("Soil", months).mean(axis=1), col("Soil", months).min(axis=1),
                  col("Precip", months).min(axis=1),  # driest month
                  col("srad", months).mean(axis=1), col("HR", months).mean(axis=1),
                  col("ws", months).mean(axis=1)]
    return np.column_stack(feats)


def climate_blocks(columns, mode):
    """Column-index groups to average: one block per output feature."""
    if mode == "none":
        return []
    if mode == "monthly":
        return [[i] for i in range(len(columns))]
    by_var = month_index(columns)
    if mode == "annual":
        return [list(m.values()) for m in by_var.values()]
    return [[m[k] for k in season] for m in by_var.values() for season in SEASONS]


def split_rows(n_years, seq_len, val_years, test_years):
    test_start = n_years - test_years
    val_start = test_start - val_years
    if test_years < HORIZON or val_years < HORIZON or val_start - HORIZON - seq_len + 1 < 1:
        raise ValueError(f"Series of {n_years} years too short")
    return val_start, test_start


class Series:
    """One municipality x crop series."""

    def __init__(self, csv_file, town, args):
        self.town = town
        self.years, self.clim, cols, self.area, self.y = load_series(csv_file)
        if args.end_year is not None:  # rolling-origin evaluation: only years known at end_year
            keep = self.years <= args.end_year
            self.years, self.clim, self.area, self.y = self.years[keep], self.clim[keep], self.area[keep], self.y[keep]
        self.n = len(self.y)
        self.agro = args.climate == "agro"
        crop = town.split("_", 2)[1]
        self.blocks = [] if self.agro else climate_blocks(cols, args.climate)
        if self.agro:
            self.clim = agro_features(self.clim, cols, crop)
        self.val_start, self.test_start = split_rows(self.n, args.seq_len, args.val_years, args.test_years)
        # Same forecast origins as the strict LSTM: first target row t+1 in seq_len .. n-HORIZON
        self.origins = np.arange(args.seq_len - 1, self.n - HORIZON)
        self.climate_year = args.climate_year
        self.climate_only = args.inputs == "climate"
        self.detrend = args.detrend

    def scaled(self, fit_end):
        """Per-municipality scaling fitted on rows < fit_end."""
        f = slice(0, fit_end)
        cs = StandardScaler().fit(self.clim[f])
        clim = cs.transform(self.clim)
        if not self.agro:  # agro features are already one column per feature
            clim = np.column_stack([clim[:, b].mean(axis=1) for b in self.blocks]) if self.blocks \
                else np.zeros((self.n, 0))
        a = StandardScaler().fit(self.area[f].reshape(-1, 1)).transform(self.area.reshape(-1, 1))[:, 0]
        ys = StandardScaler().fit(self.y[f].reshape(-1, 1))
        return clim, a, ys.transform(self.y.reshape(-1, 1))[:, 0], ys.scale_[0], ys.mean_[0]

    def features(self, t, h, clim, a, y):
        c = t if self.climate_year == "origin" else t + h
        if self.climate_only:
            return clim[c]
        return np.concatenate([[y[t - k] for k in range(N_LAGS)], [a[t]], clim[c]])

    def trend(self, fit_end, h, origins):
        """Linear trend of the scaled yield fitted on rows < fit_end, evaluated at t+h, in the
        same units as the target (level, or change from y[t])."""
        y = self.scaled(fit_end)[2]
        coef = np.polyfit(np.arange(fit_end), y[:fit_end], 1)
        origins = np.asarray(origins)
        level = np.polyval(coef, origins + h)
        return level if self.climate_only else level - y[origins]

    def samples(self, fit_end, h, origins):
        clim, a, y, scale, mean = self.scaled(fit_end)
        X = np.array([self.features(t, h, clim, a, y) for t in origins])
        if self.climate_only:  # yield level of the target year (minus the trend with --detrend)
            Y = np.array([y[t + h] for t in origins])
            if self.detrend:
                Y = Y - self.trend(fit_end, h, origins)
        else:  # change from the last observed yield
            Y = np.array([y[t + h] - y[t] for t in origins])
        return X, Y, y[origins], scale, mean

    def origins_in(self, stage):
        """Origins whose both targets fall in the stage's rows (as split in the strict LSTM)."""
        first, last = self.origins + 1, self.origins + HORIZON
        if stage == "train":
            return self.origins[last < self.val_start]
        if stage == "val":
            return self.origins[(first >= self.val_start) & (last < self.test_start)]
        if stage == "train_val":
            return self.origins[last < self.test_start]
        if stage == "test":
            return self.origins[first >= self.test_start]
        return self.origins  # all


# ---------------------------------------------------------------- models
class WeightedCBR:
    """k-nearest-case retrieval with relevance-weighted features (weights from training cases only)."""

    def __init__(self, k, weights="uniform", power=1.0):
        self.k, self.weights, self.power = k, weights, power

    def fit(self, X, Y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        ok = Xs.std(axis=0) > 0
        r = np.zeros(X.shape[1])
        if Y.std() > 0:
            r[ok] = [np.corrcoef(Xs[:, j], Y)[0, 1] for j in np.flatnonzero(ok)]
        w = np.abs(np.nan_to_num(r)) ** self.power
        self.w = w / w.sum() if w.sum() > 0 else np.ones_like(w) / len(w)
        self.knn = KNeighborsRegressor(n_neighbors=self.k, weights=self.weights).fit(Xs * self.w, Y)
        return self

    def predict(self, X):
        return self.knn.predict(self.scaler.transform(X) * self.w)


def grid(name, n_train, seed):
    """(label, factory) pairs; n_train caps k for the CBR."""
    if name == "zero":
        return [("zero", None)]
    if name == "trend":
        return [("linear", "trend")]
    if name == "ridge":
        return [(f"alpha={a}", lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a)))
                for a in (0.1, 1, 10, 100, 1000)]
    if name == "rf":
        return [(f"leaf={l},maxf={m}", lambda l=l, m=m: RandomForestRegressor(
            n_estimators=300, min_samples_leaf=l, max_features=m, random_state=seed, n_jobs=1))
                for l, m in itertools.product((1, 3, 5, 10), (0.33, 1.0))]
    if name == "gbm":
        return [(f"n={n},lr={lr},depth={d}", lambda n=n, lr=lr, d=d: GradientBoostingRegressor(
            n_estimators=n, learning_rate=lr, max_depth=d, subsample=0.8, random_state=seed))
                for n, lr, d in itertools.product((100, 300), (0.03, 0.1), (2, 3))]
    if name == "xgb":
        return [(f"n={n},lr={lr},depth={d}", lambda n=n, lr=lr, d=d: XGBRegressor(
            n_estimators=n, learning_rate=lr, max_depth=d, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", n_jobs=1, random_state=seed))
                for n, lr, d in itertools.product((100, 300), (0.03, 0.1), (2, 3))]
    if name == "cbr":
        ks = sorted({min(k, n_train) for k in (1, 3, 5, 10, 20, 40)})
        return [(f"k={k},w={w}", lambda k=k, w=w: make_pipeline(
            StandardScaler(), KNeighborsRegressor(n_neighbors=k, weights=w)))
                for k, w in itertools.product(ks, ("uniform", "distance"))]
    if name == "cbrw":
        ks = sorted({min(k, n_train) for k in (1, 3, 5, 10, 20, 40)})
        return [(f"k={k},w={w},p={p}", lambda k=k, w=w, p=p: WeightedCBR(k, w, p))
                for k, w, p in itertools.product(ks, ("uniform", "distance"), (1, 2))]
    raise ValueError(name)


def fit_predict(factory, X, Y, Xp):
    if factory is None:
        return np.zeros(len(Xp))
    return factory().fit(X, Y).predict(Xp)


def stack(series, fit_end_of, h, stage):
    """Pooled samples of a stage; fit_end_of(s) gives the rows each scaler may see."""
    parts = [(s, *s.samples(fit_end_of(s), h, s.origins_in(stage))) for s in series]
    parts = [p for p in parts if len(p[1])]
    X = np.vstack([p[1] for p in parts])
    Y = np.concatenate([p[2] for p in parts])
    return X, Y, parts


# ---------------------------------------------------------------- one group
def run_group(group, members, args):
    series = [Series(f, town, args) for f, town in members]
    rows, summaries = [], {m: [] for m in args.models}
    per_series = {(s.town, m): {} for s in series for m in args.models}

    for h in range(1, HORIZON + 1):
        X_tr, Y_tr, _ = stack(series, lambda s: s.val_start, h, "train")
        X_va, Y_va, va_parts = stack(series, lambda s: s.val_start, h, "val")
        X_tv, Y_tv, _ = stack(series, lambda s: s.test_start, h, "train_val")
        X_te, _, te_parts = stack(series, lambda s: s.test_start, h, "test")
        va_scale = np.concatenate([np.full(len(p[2]), p[4]) for p in va_parts])
        if args.climate_year == "origin":
            X_all, Y_all, _ = stack(series, lambda s: s.n, h, "all")

        for m in args.models:
            # 1. tuning on validation (MAE in t/ha)
            best = None
            for label, factory in grid(m, len(Y_tr), args.seed):
                pv = (np.concatenate([s.trend(s.val_start, h, s.origins_in("val")) for s, *_ in va_parts])
                      if factory == "trend" else fit_predict(factory, X_tr, Y_tr, X_va))
                res = (pv - Y_va) * va_scale
                mae = float(np.mean(np.abs(res)))
                if best is None or mae < best[0]:
                    best = (mae, label, factory, res / va_scale)
            val_mae, label, factory, res_scaled = best
            sd_scaled = float(np.sqrt(np.mean(res_scaled ** 2)))  # predictive sd, scaled units

            # 2. test: refit on train + validation
            pred = (np.concatenate([s.trend(s.test_start, h, s.origins_in("test")) for s, *_ in te_parts])
                    if factory == "trend" else fit_predict(factory, X_tv, Y_tv, X_te))
            k = 0
            for s, Xs, Ys, base, scale, mean in te_parts:
                p = pred[k:k + len(Ys)]
                k += len(Ys)
                for t, yhat in zip(s.origins_in("test"), p):
                    rows.append({"town": s.town, "model": m, "params": label, "horizon": h,
                                 "year": int(s.years[t + h]), "origin_year": int(s.years[t]),
                                 "actual": s.y[t + h],
                                 "predicted": (mean + (s.trend(s.test_start, h, [t])[0] + yhat) * scale
                                               if s.detrend else
                                               (mean if s.climate_only else s.y[t]) + yhat * scale),
                                 "sd": sd_scaled * scale, "persistence": s.y[t]})

            # 3. forecast: refit on all years, from the last year
            if args.climate_year == "origin":
                f = factory().fit(X_all, Y_all) if factory not in (None, "trend") else None
                for s in series:
                    clim, a, y, scale, mean = s.scaled(s.n)
                    x = s.features(s.n - 1, h, clim, a, y).reshape(1, -1)
                    if factory == "trend":
                        d = s.trend(s.n, h, [s.n - 1])[0]
                    else:
                        d = f.predict(x)[0] if f is not None else 0.0
                    if s.detrend:
                        d += s.trend(s.n, h, [s.n - 1])[0]
                    fc = (mean if s.climate_only else s.y[-1]) + d * scale
                    published = fc if s.climate_only else 0.9 * s.y[-1] + 0.1 * fc
                    per_series[(s.town, m)].update({
                        f"forecast_t{h}_model": fc, f"forecast_t{h}": published,
                        f"forecast_t{h}_year": int(s.years[-1]) + h})
            for s in series:
                per_series[(s.town, m)].update({f"params_t{h}": label, f"val_mae_t{h}": val_mae})

    pred = pd.DataFrame(rows)
    for (town, m), extra in per_series.items():
        r = pred[(pred.town == town) & (pred.model == m)]
        row = {"town": town, "model": m, "group": group, "n_municipalities": len(series),
               "pool": args.pool, "climate": args.climate, "climate_year": args.climate_year,
               "inputs": args.inputs, "detrend": args.detrend}
        for name, sel in [("", r), ("_t1", r[r.horizon == 1]), ("_t2", r[r.horizon == 2])]:
            err, perr = sel.predicted - sel.actual, sel.persistence - sel.actual
            row[f"test_mae{name}"] = float(err.abs().mean())
            row[f"test_rmse{name}"] = float(np.sqrt((err ** 2).mean()))
            row[f"test_coverage95{name}"] = float((err.abs() <= 1.96 * sel.sd).mean())
            row[f"persistence_mae{name}"] = float(perr.abs().mean())
            row[f"persistence_rmse{name}"] = float(np.sqrt((perr ** 2).mean()))
        summaries[m].append({**row, **extra})
    print(f"  {group}: {len(series)} series done", flush=True)
    return summaries, rows


def run_group_task(task, args):
    return run_group(*task, args)


# ---------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/municipalities_joinWeather")
    p.add_argument("--output-dir", default="outputs/tabular")
    p.add_argument("--pool", choices=["municipality", "crop_state", "crop"], default="crop_state")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--climate", choices=["none", "annual", "seasonal", "monthly", "agro"], default="seasonal",
                   help="How the 120 monthly climate columns of a year are summarised")
    p.add_argument("--inputs", choices=["all", "climate"], default="all",
                   help="all = yield lags, area at t and climate; climate = climate only")
    p.add_argument("--detrend", action="store_true",
                   help="with --inputs climate: model the yield minus each municipality's linear trend")
    p.add_argument("--climate-year", choices=["origin", "target"], default="origin",
                   help="target = climate of the target year: diagnostic only, not a forecast")
    p.add_argument("--states", nargs="+", default=SABERES_STATES)
    p.add_argument("--crops", nargs="+", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=5, help="Only sets the first origin, as in the LSTM")
    p.add_argument("--val-years", type=int, default=3)
    p.add_argument("--test-years", type=int, default=3)
    p.add_argument("--end-year", type=int, default=None,
                   help="Use only years <= end-year (rolling-origin evaluation; see scripts/rolling_origin.py)")
    p.add_argument("--workers", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")
    if "xgb" in args.models and XGBRegressor is None:
        print("Warning: xgboost is not installed; skipping model xgb")
        args.models = [m for m in args.models if m != "xgb"]
    if args.detrend:
        if args.inputs != "climate":
            raise SystemExit("--detrend needs --inputs climate")
        args.models = [m for m in args.models if m != "trend"]  # `zero` is the trend in this mode
    if args.inputs == "climate" and args.climate == "none":
        raise SystemExit("--inputs climate needs a --climate summary other than none")
    if args.seq_len < N_LAGS:
        raise SystemExit(f"--seq-len must be >= {N_LAGS} (yield lags)")
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "script": "src/model_tabular.py",
                   "started": datetime.now().isoformat(timespec="seconds"),
                   "python": platform.python_version(), "numpy": np.__version__,
                   "pandas": pd.__version__, "scikit-learn": sklearn.__version__}, f, indent=2, ensure_ascii=False)

    groups = {}
    for state in args.states:
        for csv_file in sorted((data_dir / state).glob("*.csv")):
            crop = csv_file.name.split("_", 1)[0]
            if args.crops and crop not in args.crops:
                continue
            town = f"{state}_{csv_file.name}"
            key = {"municipality": town, "crop_state": f"{state}_{crop}", "crop": crop}[args.pool]
            groups.setdefault(key, []).append((csv_file, town))
    tasks = sorted(groups.items(), key=lambda kv: -len(kv[1]))
    print(f"{len(tasks)} groups, {sum(len(m) for _, m in tasks)} series, models {args.models}")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(run_group_task, tasks, [args] * len(tasks)))
    else:
        results = [run_group_task(t, args) for t in tasks]

    for m in args.models:
        d = output_dir / m
        d.mkdir(exist_ok=True)
        pd.DataFrame([r for summ, _ in results for r in summ[m]]).sort_values("town") \
            .to_csv(d / "summary.csv", index=False)
    pd.DataFrame([r for _, rows in results for r in rows]).sort_values(["model", "town", "year", "horizon"]) \
        .to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(f"Done. Summaries in {output_dir}/<model>/summary.csv")


if __name__ == "__main__":
    main()
