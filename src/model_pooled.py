"""
Pooled Gaussian Seq2Seq LSTM: one model per crop x state (or per crop), trained on all
its municipalities together. Same network, samples, split, augmentation, test and
forecast as the strict protocol of src/model_seq2seq.py; the only change is that a
model sees the training samples of several municipalities instead of one.

  --pool crop_state  (default) one model per state x crop, with all its municipalities
  --pool crop        one model per crop, with all municipalities of all states

Each municipality's climate, harvested area and yield are standardised with its own
training years (per-series scaling), so the pooled model learns the response to
climate, not the yield level of each municipality; predictions are converted back
with the municipality's own scaler.

Outputs (same formats as the strict protocol, so scripts/make_tables.py works):
  <output-dir>/models/       best checkpoint and full-refit model per group
  <output-dir>/predictions/  one file per municipality x crop: test rows + 2 forecast rows
  <output-dir>/summary.csv   one row per municipality x crop (group-level best epoch)
  <output-dir>/run_config.json

Example:
    python src/model_pooled.py --workers 7 --output-dir outputs/pooled_crop_state
    python src/model_pooled.py --pool crop --workers 5 --output-dir outputs/pooled_crop
"""

import argparse
import json
import platform
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch

from model_seq2seq import (HORIZON, SABERES_STATES, augment_samples, eval_metrics, load_series,
                           set_seed, split_strict, strict_samples, train_strict)


def prepare_series(csv_file: Path, town: str, seq_len: int, val_years: int, test_years: int, delta: bool,
                   end_year=None):
    """Samples of one municipality x crop, scaled with its own training years."""
    years, features, hectareas, target = load_series(csv_file, end_year)
    val_start, test_start = split_strict(len(target), seq_len, val_years, test_years)
    X, Y, D, first, _, _, scalers = strict_samples(features, hectareas, target, seq_len, slice(0, val_start), delta)
    last = first + HORIZON - 1
    return dict(town=town, years=years, features=features, hectareas=hectareas, target=target,
                X=X, Y=Y, D=D, first=first, scaler=scalers[2], test_start=test_start,
                tr=last < val_start, tv=last < test_start, va=(first >= val_start) & (last < test_start), te=first >= test_start)


def run_group(group: str, members: list, args, out: dict):
    """Train, evaluate and forecast one pooled model; returns one summary row per municipality."""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_t = lambda a: torch.tensor(a, dtype=torch.float32).to(device)
    print(f"[{group}] {len(members)} municipalities", flush=True)

    delta = args.target == "delta"
    series = [prepare_series(f, town, args.seq_len, args.val_years, args.test_years, delta, args.end_year)
              for f, town in members]
    cat = lambda key, mask: np.concatenate([s[key][s[mask]] for s in series])

    # ---- 1. Evaluation model: pooled training samples, early stopping on pooled validation ----
    set_seed(args.seed)
    X_tr, Y_tr, D_tr = augment_samples([cat("X", "tr"), cat("Y", "tr"), cat("D", "tr")])
    val = (cat("X", "va"), cat("Y", "va"), cat("D", "va"))
    ckpt = lambda epoch, loss: out["models"] / (
        f"{current_time}_{group}_bestEpoch_{epoch}_loss_{loss}_gaussian_lstm.pth")
    model, best_epoch, best_val_loss, best_path, _ = train_strict(
        X_tr, Y_tr, D_tr, args.epochs, args.lr, device, val=val, ckpt=ckpt, log=False)
    model.load_state_dict(torch.load(best_path, weights_only=True))
    model.eval()

    if args.test_refit:
        # ---- 1b. Test model retrained on training + validation years (scalers fitted on all rows
        # before the test years) for best_epoch + 1 epochs, as the tabular models are refitted
        # before the test. Same sample order, so the test mask still holds.
        for s in series:
            X, Y, D, _, _, _, sc = strict_samples(s["features"], s["hectareas"], s["target"], args.seq_len,
                                                  slice(0, s["test_start"]), delta)
            s.update(X=X, Y=Y, D=D, scaler=sc[2])
        set_seed(args.seed)
        X_tv, Y_tv, D_tv = augment_samples([cat("X", "tv"), cat("Y", "tv"), cat("D", "tv")])
        model, *_ = train_strict(X_tv, Y_tv, D_tv, best_epoch + 1, args.lr, device)

    # ---- 2. Forecast model: all years of all municipalities, best_epoch + 1 epochs ----
    n_refit = best_epoch + 1
    full = []
    for s in series:
        Xf, Yf, Df, _, X_all, y_all, f_scalers = strict_samples(
            s["features"], s["hectareas"], s["target"], args.seq_len, slice(None), delta)  # all loaded years
        full.append(dict(X=Xf, Y=Yf, D=Df, X_all=X_all, y_all=y_all, scaler=f_scalers[2]))
    set_seed(args.seed)
    Xf, Yf, Df = augment_samples([np.concatenate([f[k] for f in full]) for k in ("X", "Y", "D")])
    f_model, *_ = train_strict(Xf, Yf, Df, n_refit, args.lr, device)
    torch.save(f_model.state_dict(), out["models"] / (
        f"{current_time}_{group}_fullRefit_epochs_{n_refit}_gaussian_lstm.pth"))

    rows = []
    for s, f in zip(series, full):
        town, years, target = s["town"], s["years"], s["target"]

        # Test predictions with the best checkpoint, back-transformed with the municipality's scaler
        with torch.no_grad():
            mu, sigma = model.forecast(to_t(s["X"][s["te"]]), to_t(s["D"][s["te"]]).reshape(-1, 1))
        scale, mean = s["scaler"].scale_[0], s["scaler"].mean_[0]
        base = s["D"][s["te"]] if delta else 0.0  # delta mode: predictions are changes from the last observed yield
        pred, std = (mu.cpu().numpy() + base) * scale + mean, sigma.cpu().numpy() * scale
        actual = (s["Y"][s["te"]] + base) * scale + mean
        test = pd.DataFrame([{"file": town, "Sample": 0, "Actual_Yield": actual[k, h],
                              "Predicted_Yield": pred[k, h], "Std_Dev": std[k, h],
                              "Horizon": h + 1, "Year": int(years[t1 + h])}
                             for k, t1 in enumerate(s["first"][s["te"]]) for h in range(HORIZON)])
        test["Sample"] = np.arange(1, len(test) + 1)

        metrics = {}
        year_to_yield = dict(zip(years.tolist(), target[:, 0].tolist()))
        persistence = np.array([year_to_yield[y - h] for y, h in zip(test["Year"], test["Horizon"])])
        for name, sel in [("", np.ones(len(test), bool)), ("_t1", (test["Horizon"] == 1).values),
                          ("_t2", (test["Horizon"] == 2).values)]:
            r = test[sel]
            mae, rmse, cov = eval_metrics(r["Actual_Yield"], r["Predicted_Yield"], r["Std_Dev"])
            metrics.update({f"test_mae{name}": mae, f"test_rmse{name}": rmse, f"test_coverage95{name}": cov})
            err = persistence[sel] - r["Actual_Yield"].values
            metrics[f"persistence_mae{name}"] = float(np.mean(np.abs(err)))
            metrics[f"persistence_rmse{name}"] = float(np.sqrt(np.mean(err ** 2)))

        # Forecast t+1, t+2 with the refit model, from the last seq_len years
        with torch.no_grad():
            last_seq = f["X_all"][-args.seq_len:].reshape(1, args.seq_len, f["X_all"].shape[1])
            fmu, fsigma = f_model.forecast(to_t(last_seq), to_t(f["y_all"][-1].reshape(1, 1)))
        f_scale, f_mean = f["scaler"].scale_[0], f["scaler"].mean_[0]
        model_fc = (fmu.cpu().numpy()[0] + (f["y_all"][-1, 0] if delta else 0.0)) * f_scale + f_mean
        std_fc = fsigma.cpu().numpy()[0] * f_scale
        blended = 0.9 * float(target[-1][0]) + 0.1 * model_fc  # same blend as the other protocols
        future_years = [int(years[-1]) + 1, int(years[-1]) + 2]

        csv_path = out["predictions"] / (
            f"{current_time}_{town}_test_predictions_bestEpoch_{best_epoch}_loss_{best_val_loss}.csv")
        fc = pd.DataFrame([{"file": town, "Sample": 9 + h, "Actual_Yield": 0.0, "Predicted_Yield": blended[h],
                            "Std_Dev": std_fc[h], "Horizon": h + 1, "Year": future_years[h]} for h in range(HORIZON)])
        pd.concat([test, fc], ignore_index=True).to_csv(csv_path, index=False)

        rows.append({"town": town, "protocol": f"pooled_{args.pool}", "target": args.target, "group": group,
                     "n_municipalities": len(series), "best_epoch": best_epoch, "best_val_loss": best_val_loss,
                     "n_train": int(s["tr"].sum()), "n_val": int(s["va"].sum()), "n_test": int(s["te"].sum()),
                     "n_train_group": int(sum(x["tr"].sum() for x in series)), **metrics,
                     "forecast_t1": float(blended[0]), "forecast_t2": float(blended[1]),
                     "forecast_t1_model": float(model_fc[0]), "forecast_t2_model": float(model_fc[1]),
                     "forecast_refit_epochs": n_refit, "predictions_file": csv_path.name})
    return rows


def run_group_task(task, args, out):
    return run_group(task[0], task[1], args, out)


def init_worker(threads):
    torch.set_num_threads(threads)
    warnings.filterwarnings("ignore", message="dropout option adds dropout")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/municipalities_joinWeather")
    p.add_argument("--output-dir", default="outputs/pooled")
    p.add_argument("--pool", choices=["crop_state", "crop"], default="crop_state",
                   help="crop_state: one model per state x crop; crop: one model per crop (all states)")
    p.add_argument("--states", nargs="+", default=SABERES_STATES)
    p.add_argument("--crops", nargs="+", default=None)
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seq-len", type=int, default=5)
    p.add_argument("--val-years", type=int, default=3)
    p.add_argument("--test-years", type=int, default=3)
    p.add_argument("--target", choices=["level", "delta"], default="level",
                   help="Predict the yield level, or its change from the last observed year (delta)")
    p.add_argument("--test-refit", action="store_true",
                   help="Evaluate the test years with a model retrained on training + validation years "
                        "(best_epoch + 1 epochs) instead of the best checkpoint trained on training years only")
    p.add_argument("--end-year", type=int, default=None,
                   help="Use only years <= end-year (rolling-origin evaluation; see scripts/rolling_origin.py)")
    p.add_argument("--workers", type=int, default=1, help="Groups trained in parallel processes")
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads per process (results depend on it)")
    return p.parse_args()


def main():
    args = parse_args()
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}")
    out = {k: output_dir / k for k in ("models", "predictions")}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "script": "src/model_pooled.py",
                   "started": datetime.now().isoformat(timespec="seconds"),
                   "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
                   "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                   "device": "cuda" if torch.cuda.is_available() else "cpu"}, f, indent=2, ensure_ascii=False)

    groups = {}
    for state in args.states:
        for csv_file in sorted((data_dir / state).glob("*.csv")):
            crop = csv_file.name.split("_", 1)[0]
            if args.crops and crop not in args.crops:
                continue
            key = f"{state}_{crop}" if args.pool == "crop_state" else crop
            groups.setdefault(key, []).append((csv_file, f"{state}_{csv_file.name}"))
    tasks = sorted(groups.items(), key=lambda kv: -len(kv[1]))  # largest groups first
    print(f"{len(tasks)} groups, {sum(len(m) for _, m in tasks)} municipality x crop series")

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(args.threads,)) as pool:
            results = list(pool.map(run_group_task, tasks, [args] * len(tasks), [out] * len(tasks)))
    else:
        init_worker(args.threads)
        results = [run_group_task(t, args, out) for t in tasks]

    summary = pd.DataFrame([row for rows in results for row in rows]).sort_values("town")
    summary.to_csv(output_dir / "summary.csv", index=False)
    print(f"Done: {len(tasks)} models, {len(summary)} series. Summary in {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
