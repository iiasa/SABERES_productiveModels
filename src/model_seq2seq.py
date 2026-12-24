"""
Gaussian Seq2Seq LSTM for municipal crop-yield prediction (SABERES project).

One model is trained per municipality x crop CSV file found in
<data-dir>/<State>/*.csv. The task is to forecast the yield of the next two
years (t+1, t+2) with a Gaussian output (mean, standard deviation).
For each model the script writes:

  <output-dir>/models/       best checkpoint (.pth, lowest validation loss)
  <output-dir>/predictions/  test-set predictions + t+1 / t+2 forecast rows (.csv)
  <output-dir>/charts/       training curves and test/forecast chart (.png)
  <output-dir>/run_config.json  arguments, seed and library versions of the run
  <output-dir>/summary.csv   one row per model: best epoch, test metrics, forecasts

Two evaluation protocols are available (--protocol):

  original  (default) Same training logic as the original research script
            (src/gaussian/TerraClimate_Siacon/CHI_Municip_GAUSSIAN_Seq2seq.py,
            branch TerraClima). Reproduces the results already obtained.

  strict    Same network, with these methodological fixes:
            - The decoder produces two steps, t+1 and t+2. Step 1 receives the last
              observed yield (year t); step 2 receives the step-1 prediction. The
              true target is never a decoder input.
            - Each sample: climate + harvested area of years t-seq_len+1 .. t
              -> yields of t+1 and t+2. Both horizons are trained and evaluated.
            - Samples are split chronologically by target year (the last
              --test-years for test, the --val-years before them for validation),
              with no target year shared between splits. Scalers are fitted on the
              training years and the Gaussian-noise copies are made from the
              training samples only.
            - Std_Dev is rescaled with target_scaler.scale_ (no mean added).
            - Test predictions come from the best checkpoint.
            - The t+1 / t+2 forecast comes from a second model retrained on all
              years (scalers included) for best_epoch + 1 epochs (*_fullRefit_*.pth).

Both protocols blend the forecast as 0.9 * last observed yield + 0.1 * model.

Example:
    python src/model_seq2seq.py --data-dir data/municipalities_joinWeather --seed 42
    python src/model_seq2seq.py --protocol strict --output-dir outputs/strict
    python src/model_seq2seq.py --states Chiapas --crops "Cafe cereza" --epochs 200
"""

import argparse
import csv
import json
import os
import platform
import random
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

SABERES_STATES = ["Campeche", "Chiapas", "Hidalgo", "Jalisco", "Michoacán",
                  "Oaxaca", "Puebla", "Tabasco", "Tlaxcala"]
FIRST_YEAR = 2004  # first year used by the models
HORIZON = 2  # strict protocol: years forecast by the decoder (t+1, t+2)


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- #
# Model: encoder-decoder LSTM with Gaussian output (mean, std)
# --------------------------------------------------------------------------- #
class Encoder(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, 128, batch_first=True, dropout=0.2)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True, dropout=0.2)
        self.lstm3 = nn.LSTM(64, 32, batch_first=True, dropout=0.2)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        output, (h_n, c_n) = self.lstm3(x)
        return output, (h_n, c_n)


class Decoder(nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.lstm1 = nn.LSTM(output_size, 128, batch_first=True, dropout=0.2)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True, dropout=0.2)
        self.lstm3 = nn.LSTM(64, 32, batch_first=True, dropout=0.2)
        self.fc_mean = nn.Linear(32, 1)
        self.fc_std = nn.Linear(32, 1)

    def forward(self, x, hidden):
        """Original protocol: one decoder step from the encoder state."""
        x = x.unsqueeze(1)  # (batch, 1, features)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x, _ = self.lstm3(x, hidden)
        h = x[:, -1, :]
        return self.fc_mean(h), torch.exp(self.fc_std(h))

    def step(self, x, states):
        """Strict protocol: one decoder step that also returns the LSTM states for the next step."""
        s1, s2, s3 = states
        x = x.unsqueeze(1)  # (batch, 1, features)
        x, s1 = self.lstm1(x, s1)
        x, s2 = self.lstm2(x, s2)
        x, s3 = self.lstm3(x, s3)
        h = x[:, -1, :]
        return self.fc_mean(h), torch.exp(self.fc_std(h)), (s1, s2, s3)


class Seq2Seq(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.encoder = Encoder(input_size)
        self.decoder = Decoder(output_size)

    def forward(self, src, tgt):
        _, hidden = self.encoder(src)
        return self.decoder(tgt, hidden)

    def forecast(self, src, y_last, horizon=HORIZON):
        """Strict protocol: decode `horizon` steps. Step 1 gets the last observed yield,
        each later step gets the previous step's predicted mean.
        Returns mean and std, each of shape (batch, horizon)."""
        _, hidden = self.encoder(src)
        states, x = (None, None, hidden), y_last
        means, stds = [], []
        for _ in range(horizon):
            mu, sigma, states = self.decoder.step(x, states)
            means.append(mu)
            stds.append(sigma)
            x = mu
        return torch.cat(means, dim=1), torch.cat(stds, dim=1)


def gaussian_nll_loss(y_true, mu, sigma):
    return torch.mean(0.5 * torch.log(2 * torch.pi * sigma ** 2) + (y_true - mu) ** 2 / (2 * sigma ** 2))


def augment_data(X, y, noise_level=0.02, n_augments=2):
    """Stack the original data with n_augments Gaussian-noise copies."""
    X_augmented, y_augmented = [X], [y]
    for _ in range(n_augments):
        X_augmented.append(X + np.random.normal(0, noise_level, X.shape))
        y_augmented.append(y + np.random.normal(0, noise_level, y.shape))
    return np.vstack(X_augmented), np.vstack(y_augmented)


def augment_samples(arrays, noise_level=0.02, n_augments=2):
    """Strict protocol: stack each array of samples with n_augments Gaussian-noise copies."""
    out = [[a] for a in arrays]
    for _ in range(n_augments):
        for lst, a in zip(out, arrays):
            lst.append(a + np.random.normal(0, noise_level, a.shape))
    return [np.concatenate(lst, axis=0) for lst in out]


def eval_metrics(actual, predicted, std):
    err = np.asarray(predicted) - np.asarray(actual)
    return (float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err ** 2))),
            float(np.mean(np.abs(err) <= 1.96 * np.asarray(std))))


# --------------------------------------------------------------------------- #
# Original protocol: train + evaluate + forecast one municipality x crop
# --------------------------------------------------------------------------- #
def municipal_model(csv_file: Path, town: str, out: dict, num_epochs: int, lr: float):
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")

    df = pd.read_csv(csv_file, encoding="windows-1252")

    # First 4 years (2000-2003) are dropped from training data
    full_df = df.copy()
    full_df.drop(full_df.index[0:4], inplace=True)
    full_df.drop(columns=["Estado", "cultivo"], inplace=True)

    # Features: all monthly climate columns (between 'year' and the 5 SIACON columns)
    features = full_df.iloc[:, 1:-5].values
    hectareas = full_df["cosechada"].values.reshape(-1, 1)
    target = full_df["rendimiento"].values.reshape(-1, 1)

    feature_scaler, hectareas_scaler, target_scaler = StandardScaler(), StandardScaler(), StandardScaler()
    features_scaled = feature_scaler.fit_transform(features)
    hectareas_scaled = hectareas_scaler.fit_transform(hectareas)
    target_scaled = target_scaler.fit_transform(target)

    X_scaled = np.hstack((features_scaled, hectareas_scaled))
    y_scaled = target_scaled
    X_scaled, y_scaled = augment_data(X_scaled, y_scaled)

    sequence_length = len(features)
    X_sequences, y_sequences = [], []
    for i in range(sequence_length, len(X_scaled) - 1):
        X_sequences.append(X_scaled[i - sequence_length:i])
        y_sequences.append(y_scaled[i + 1])
    X_sequences, y_sequences = np.array(X_sequences), np.array(y_sequences)

    # Split: 70% train, 15% validation, 15% test (by index order)
    train_end = int(0.7 * len(X_sequences))
    val_end = int(0.85 * len(X_sequences))
    X_train, X_val, X_test = X_sequences[:train_end], X_sequences[train_end:val_end], X_sequences[val_end:]
    y_train, y_val, y_test = y_sequences[:train_end], y_sequences[train_end:val_end], y_sequences[val_end:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_t = lambda a: torch.tensor(a, dtype=torch.float32).to(device)
    X_train_t, y_train_t = to_t(X_train), to_t(y_train)
    X_val_t, y_val_t = to_t(X_val), to_t(y_val)
    X_test_t, y_test_t = to_t(X_test), to_t(y_test)

    model = Seq2Seq(input_size=X_train.shape[2], output_size=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss, best_epoch, best_model_path = float("inf"), -1, None
    train_mae_history, val_mae_history, rmse_history = [], [], []
    inv = lambda t: target_scaler.inverse_transform(t.detach().cpu().numpy())

    for epoch in range(num_epochs):
        model.train()
        optimizer.zero_grad()
        mean_pred, std_pred = model(X_train_t, y_train_t.reshape(-1, 1))
        loss = gaussian_nll_loss(y_train_t, mean_pred, std_pred)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            model.eval()
            test_mean_t, test_std_t = model(X_test_t, y_test_t.reshape(-1, 1))
            test_mean_pred, test_std_pred = inv(test_mean_t), inv(test_std_t)
            val_mean_pred, val_std_pred = model(X_val_t, y_val_t.reshape(-1, 1))
            val_loss = gaussian_nll_loss(y_val_t, val_mean_pred, val_std_pred).item()

            train_mae = np.mean(np.abs(inv(mean_pred) - inv(y_train_t)))
            val_mae = np.mean(np.abs(inv(val_mean_pred) - inv(y_val_t)))
            rmse = np.sqrt(np.mean((inv(mean_pred) - inv(y_train_t)) ** 2))
            train_mae_history.append(train_mae)
            val_mae_history.append(val_mae)
            rmse_history.append(rmse)

            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch
                best_model_path = out["models"] / (
                    f"{current_time}_{town}_bestEpoch_{best_epoch}_loss_{best_val_loss}_gaussian_lstm.pth")
                torch.save(model.state_dict(), best_model_path)

        if (epoch + 1) % 50 == 0:
            print(f"  Epoch [{epoch + 1}/{num_epochs}] - Train Loss: {loss.item():.4f} - Val Loss: {val_loss:.4f}")

    # Reload best checkpoint
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval()

    # Test predictions (from the last epoch's evaluation pass, as in the original script)
    actual_yields = inv(y_test_t)
    results_df = pd.DataFrame({
        "file": town,
        "Sample": np.arange(1, len(actual_yields) + 1),
        "Actual_Yield": actual_yields.flatten(),
        "Predicted_Yield": test_mean_pred.flatten(),
        "Std_Dev": test_std_pred.flatten(),
    })
    csv_path = out["predictions"] / (
        f"{current_time}_{town}_test_predictions_bestEpoch_{best_epoch}_loss_{best_val_loss}.csv")
    results_df.to_csv(csv_path, index=False)

    # Forecast t+1 and t+2 with the best checkpoint
    with torch.no_grad():
        real_X_scaled = np.hstack((feature_scaler.transform(features), hectareas_scaler.transform(hectareas)))
        last_seq = real_X_scaled[-sequence_length:].reshape(1, sequence_length, real_X_scaled.shape[1])

        m1, s1 = model(to_t(last_seq), to_t([[0.0]]))
        next_mean_1, next_std_1 = inv(m1), inv(s1)

        updated_seq = np.copy(last_seq)
        updated_seq[:, :-1, :] = last_seq[:, 1:, :]
        updated_seq[:, -1, -1] = target_scaler.transform(next_mean_1)[0][0]
        m2, s2 = model(to_t(updated_seq), to_t([[next_mean_1[0][0]]]))
        next_mean_2, next_std_2 = inv(m2), inv(s2)

    # Correction based on last known true value
    y_last_real = target_scaler.inverse_transform(y_test[-1].reshape(1, -1))[0][0]
    next_mean_1[0][0] = 0.9 * y_last_real + 0.1 * next_mean_1[0][0]
    next_mean_2[0][0] = 0.9 * y_last_real + 0.1 * next_mean_2[0][0]

    # Forecast rows appended to the predictions file (Sample 9 = t+1, 10 = t+2)
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f, delimiter=",")
        writer.writerow([town, "9", "0.0", next_mean_1[0][0], next_std_1[0][0]])
        writer.writerow([town, "10", "0.0", next_mean_2[0][0], next_std_2[0][0]])

    # Chart: training curves
    epochs_axis = range(1, num_epochs + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_axis, train_mae_history, label="Train MAE", color="blue")
    plt.plot(epochs_axis, val_mae_history, label="Val MAE", color="orange")
    plt.plot(epochs_axis, rmse_history, label="Train RMSE", color="green")
    plt.scatter(best_epoch + 1, val_mae_history[best_epoch], color="black", s=150, marker="*", label="Best Model")
    plt.xlabel("Epochs")
    plt.ylabel("MAE and RMSE")
    plt.title("Train & Validation MAE and RMSE Over Epochs")
    plt.legend()
    plt.savefig(out["charts"] / f"{current_time}_{town}_MAE_RMSE_bestEpoch_{best_epoch}_loss_{best_val_loss}.png")
    plt.close()

    # Chart: test set + forecast
    test_years = full_df["year"].values[-len(y_test):]
    future_years = [test_years[-1] + 1, test_years[-1] + 2]
    plt.figure(figsize=(12, 6))
    plt.plot(test_years, test_mean_pred, label="Predicted Yield", linestyle="--", color="red")
    plt.plot(test_years, target_scaler.inverse_transform(y_test), label="Actual Yield", linestyle="-", color="blue")
    plt.scatter(future_years[0], next_mean_1[0][0], color="black", marker="*", s=150, label="1-Step Ahead Prediction")
    plt.scatter(future_years[1], next_mean_2[0][0], color="purple", marker="*", s=150, label="2-Step Ahead Prediction")
    plt.xticks(list(test_years) + future_years, rotation=45)
    plt.xlabel("Years")
    plt.ylabel("Yield (Ton/ha)")
    plt.title(f"Gaussian Seq2Seq LSTM yield prediction - {town}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out["charts"] / f"{current_time}_{town}_TestSetAndForecast_bestEpoch_{best_epoch}_loss_{best_val_loss}.png")
    plt.close()

    test_mae, test_rmse, test_cov95 = eval_metrics(actual_yields, test_mean_pred, test_std_pred)
    return {"town": town, "protocol": "original", "best_epoch": best_epoch, "best_val_loss": best_val_loss,
            "n_train": len(y_train), "n_val": len(y_val), "n_test": len(y_test),
            "test_mae": test_mae, "test_rmse": test_rmse, "test_coverage95": test_cov95,
            "forecast_t1": float(next_mean_1[0][0]), "forecast_t2": float(next_mean_2[0][0]),
            "predictions_file": csv_path.name}


# --------------------------------------------------------------------------- #
# Strict protocol: train + evaluate + forecast one municipality x crop
# --------------------------------------------------------------------------- #
def load_series(csv_file: Path, end_year=None, first_year=FIRST_YEAR):
    """Years first_year (2004) onwards; with end_year, only years <= end_year (rolling-origin evaluation)."""
    df = pd.read_csv(csv_file, encoding="windows-1252")
    # years before FIRST_YEAR (2000-2003) are dropped, as in the original (which dropped the first 4 rows)
    full_df = df[df["year"] >= first_year].drop(columns=["Estado", "cultivo"])
    if end_year is not None:
        full_df = full_df[full_df["year"] <= end_year]
    features = full_df.iloc[:, 1:-5].values  # monthly climate columns
    hectareas = full_df["cosechada"].values.reshape(-1, 1)
    target = full_df["rendimiento"].values.reshape(-1, 1)
    return full_df["year"].values, features, hectareas, target


def strict_samples(features, hectareas, target, seq_len, fit_rows, delta=False):
    """Scale with scalers fitted on `fit_rows`, then build one sample per forecast origin t.

    Sample with origin t (row index): input = rows t-seq_len+1 .. t, decoder start = y[t],
    targets = y[t+1], y[t+2]. Returns the samples, their first target row (t+1), the
    scaled full series and the scalers.
    """
    feature_scaler = StandardScaler().fit(features[fit_rows])
    hectareas_scaler = StandardScaler().fit(hectareas[fit_rows])
    target_scaler = StandardScaler().fit(target[fit_rows])
    X_all = np.hstack((feature_scaler.transform(features), hectareas_scaler.transform(hectareas)))
    y_all = target_scaler.transform(target)

    first_target = np.arange(seq_len, len(target) - HORIZON + 1)  # row of t+1
    X = np.array([X_all[i - seq_len:i] for i in first_target])
    Y = np.array([y_all[i:i + HORIZON, 0] for i in first_target])  # (n, HORIZON)
    D = np.array([y_all[i - 1] for i in first_target])  # last observed yield (year t)
    if delta:  # target = change from the last observed yield (zero output = persistence)
        Y = Y - D
    return X, Y, D, first_target, X_all, y_all, (feature_scaler, hectareas_scaler, target_scaler)


def split_strict(n_years, seq_len, val_years, test_years):
    """Rows where the validation and test target years start; raises if a split would be empty."""
    test_start = n_years - test_years
    val_start = test_start - val_years
    n_train = val_start - HORIZON - seq_len + 1  # samples whose two targets are both < val_start
    if test_years < HORIZON or val_years < HORIZON or n_train < 1:
        raise ValueError(f"Series of {n_years} years too short for --seq-len {seq_len}, "
                         f"--val-years {val_years}, --test-years {test_years} "
                         f"(val/test years must be >= {HORIZON})")
    return val_start, test_start


def train_strict(X, Y, D, n_epochs, lr, device, val=None, ckpt=None, log=False):
    """Full-batch training on (X, D) -> Y. With `val` = (Xv, Yv, Dv) the checkpoint with the
    lowest validation loss is saved via ckpt(epoch, loss) -> path. Returns model, best epoch,
    best val loss, best path and per-epoch train/val MAE and train RMSE (scaled units)."""
    to_t = lambda a: torch.tensor(a, dtype=torch.float32).to(device)
    X_t, Y_t, D_t = to_t(X), to_t(Y), to_t(D).reshape(-1, 1)
    if val is not None:
        Xv_t, Yv_t, Dv_t = to_t(val[0]), to_t(val[1]), to_t(val[2]).reshape(-1, 1)

    model = Seq2Seq(input_size=X_t.shape[2], output_size=1).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    best_val_loss, best_epoch, best_path = float("inf"), -1, None
    hist = {"train_mae": [], "val_mae": [], "train_rmse": []}

    for epoch in range(n_epochs):
        model.train()
        optimizer.zero_grad()
        mu, sigma = model.forecast(X_t, D_t)
        loss = gaussian_nll_loss(Y_t, mu, sigma)
        loss.backward()
        optimizer.step()
        if val is None:
            continue

        with torch.no_grad():
            model.eval()
            vmu, vsigma = model.forecast(Xv_t, Dv_t)
            val_loss = gaussian_nll_loss(Yv_t, vmu, vsigma).item()
            hist["train_mae"].append((mu - Y_t).abs().mean().item())
            hist["val_mae"].append((vmu - Yv_t).abs().mean().item())
            hist["train_rmse"].append(((mu - Y_t) ** 2).mean().sqrt().item())
            if val_loss < best_val_loss:
                best_val_loss, best_epoch = val_loss, epoch
                best_path = ckpt(epoch, val_loss)
                torch.save(model.state_dict(), best_path)

        if log and (epoch + 1) % 50 == 0:
            print(f"  Epoch [{epoch + 1}/{n_epochs}] - Train Loss: {loss.item():.4f} - Val Loss: {val_loss:.4f}")

    model.eval()
    return model, best_epoch, best_val_loss, best_path, hist


CROP_NAMES = {"Cafe cereza": "Coffee (cherry)", "Calabacita": "Zucchini", "Frijol": "Beans",
              "Maiz grano": "Maize (grain)", "Trigo grano": "Wheat (grain)"}


def chart_title(town: str) -> str:
    """'Chiapas_Cafe cereza_Angel_Albino_Corzo.csv' -> 'Coffee (cherry) - Angel Albino Corzo, Chiapas'."""
    state, rest = town.split("_", 1)
    crop, municipality = rest.removesuffix(".csv").split("_", 1)
    return f"{CROP_NAMES.get(crop, crop)} - {municipality.replace('_', ' ')}, {state}"


def plot_test_and_forecast(path, town, years, actual, results_df, future_years, forecast, forecast_std,
                           n_years_shown=7):
    """Paper chart: last `n_years_shown` observed years, test predictions for t+1 and t+2,
    and the t+1 / t+2 forecast (stars) with ±1.96 sd bars. Saved at 300 dpi."""
    shown = slice(max(0, len(years) - n_years_shown), len(years))
    plt.figure(figsize=(12, 6))
    plt.plot(years[shown], actual[shown], label="Actual Yield", linestyle="-", color="blue")
    for h, color in [(1, "red"), (2, "darkorange")]:
        r = results_df[results_df["Horizon"] == h]
        plt.plot(r["Year"], r["Predicted_Yield"], label=f"Predicted Yield, test (t+{h})",
                 linestyle="--", marker="o", color=color)
    for h, (color, label) in enumerate([("black", "1-Step Ahead Prediction"), ("purple", "2-Step Ahead Prediction")]):
        plt.errorbar(future_years[h], forecast[h], yerr=1.96 * forecast_std[h], fmt="none", color=color, capsize=5)
        plt.scatter(future_years[h], forecast[h], color=color, marker="*", s=150, label=label, zorder=3)
    plt.xticks(list(years[shown]) + list(future_years), rotation=45)
    plt.xlabel("Years")
    plt.ylabel("Yield (Ton/ha)")
    plt.title(f"Gaussian Seq2Seq LSTM yield prediction: {chart_title(town)}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def municipal_model_strict(csv_file: Path, town: str, out: dict, num_epochs: int, lr: float,
                           seq_len: int, val_years: int, test_years: int, seed: int, target_mode: str = "level",
                           end_year=None, first_year=FIRST_YEAR):
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    to_t = lambda a: torch.tensor(a, dtype=torch.float32).to(device)

    years, features, hectareas, target = load_series(csv_file, end_year, first_year)
    n = len(target)
    val_start, test_start = split_strict(n, seq_len, val_years, test_years)

    # ---- 1. Evaluation model: scalers on training years only, chronological split ----
    delta = target_mode == "delta"
    X, Y, D, first, _, _, scalers = strict_samples(features, hectareas, target, seq_len, slice(0, val_start), delta)
    target_scaler = scalers[2]
    last_target = first + HORIZON - 1
    tr = last_target < val_start
    va = (first >= val_start) & (last_target < test_start)
    te = first >= test_start

    X_tr, Y_tr, D_tr = augment_samples([X[tr], Y[tr], D[tr]])
    ckpt = lambda epoch, loss: out["models"] / (
        f"{current_time}_{town}_bestEpoch_{epoch}_loss_{loss}_gaussian_lstm.pth")
    model, best_epoch, best_val_loss, best_model_path, hist = train_strict(
        X_tr, Y_tr, D_tr, num_epochs, lr, device, val=(X[va], Y[va], D[va]), ckpt=ckpt, log=True)

    # Test predictions with the best checkpoint, both horizons
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    model.eval()
    with torch.no_grad():
        mu, sigma = model.forecast(to_t(X[te]), to_t(D[te]).reshape(-1, 1))
    scale, mean = target_scaler.scale_[0], target_scaler.mean_[0]
    base = D[te] if delta else 0.0  # delta mode: predictions are changes from the last observed yield
    pred = (mu.cpu().numpy() + base) * scale + mean
    std = sigma.cpu().numpy() * scale  # no mean added to the std
    actual = (Y[te] + base) * scale + mean

    rows = []
    for k, t1 in enumerate(first[te]):
        for h in range(HORIZON):
            rows.append({"file": town, "Sample": len(rows) + 1, "Actual_Yield": actual[k, h],
                         "Predicted_Yield": pred[k, h], "Std_Dev": std[k, h],
                         "Horizon": h + 1, "Year": int(years[t1 + h])})
    results_df = pd.DataFrame(rows)

    metrics = {}
    for name, sel in [("", slice(None)), ("_t1", results_df["Horizon"] == 1), ("_t2", results_df["Horizon"] == 2)]:
        r = results_df[sel]
        mae, rmse, cov = eval_metrics(r["Actual_Yield"], r["Predicted_Yield"], r["Std_Dev"])
        metrics.update({f"test_mae{name}": mae, f"test_rmse{name}": rmse, f"test_coverage95{name}": cov})
    # Persistence baseline: the last observed yield (year t) as the forecast for t+1 and t+2
    year_to_yield = dict(zip(years.tolist(), target[:, 0].tolist()))
    persistence = np.array([year_to_yield[y - h] for y, h in zip(results_df["Year"], results_df["Horizon"])])
    for name, sel in [("", np.ones(len(results_df), bool)), ("_t1", (results_df["Horizon"] == 1).values),
                      ("_t2", (results_df["Horizon"] == 2).values)]:
        err = persistence[sel] - results_df["Actual_Yield"].values[sel]
        metrics[f"persistence_mae{name}"] = float(np.mean(np.abs(err)))
        metrics[f"persistence_rmse{name}"] = float(np.sqrt(np.mean(err ** 2)))

    # ---- 2. Forecast model: retrained on all years for best_epoch + 1 epochs ----
    n_refit = best_epoch + 1
    Xf, Yf, Df, _, X_all, y_all, f_scalers = strict_samples(features, hectareas, target, seq_len, slice(None), delta)
    set_seed(seed)
    Xf, Yf, Df = augment_samples([Xf, Yf, Df])
    f_model, *_ = train_strict(Xf, Yf, Df, n_refit, lr, device)
    torch.save(f_model.state_dict(), out["models"] / (
        f"{current_time}_{town}_fullRefit_epochs_{n_refit}_gaussian_lstm.pth"))

    with torch.no_grad():
        last_seq = X_all[-seq_len:].reshape(1, seq_len, X_all.shape[1])  # years t-seq_len+1 .. t
        fmu, fsigma = f_model.forecast(to_t(last_seq), to_t(y_all[-1].reshape(1, 1)))
    f_scale, f_mean = f_scalers[2].scale_[0], f_scalers[2].mean_[0]
    model_fc = (fmu.cpu().numpy()[0] + (y_all[-1, 0] if delta else 0.0)) * f_scale + f_mean  # (t+1, t+2)
    std_fc = fsigma.cpu().numpy()[0] * f_scale

    # Correction based on last known true value (same blend as the original protocol)
    y_last_real = float(target[-1][0])
    blended = 0.9 * y_last_real + 0.1 * model_fc
    future_years = [int(years[-1]) + 1, int(years[-1]) + 2]

    # Predictions file: test rows, then forecast rows (Sample 9 = t+1, 10 = t+2, as in the original)
    csv_path = out["predictions"] / (
        f"{current_time}_{town}_test_predictions_bestEpoch_{best_epoch}_loss_{best_val_loss}.csv")
    fc_rows = pd.DataFrame([{"file": town, "Sample": 9 + h, "Actual_Yield": 0.0, "Predicted_Yield": blended[h],
                             "Std_Dev": std_fc[h], "Horizon": h + 1, "Year": future_years[h]}
                            for h in range(HORIZON)])
    pd.concat([results_df, fc_rows], ignore_index=True).to_csv(csv_path, index=False)

    # Chart: training curves (scaled units, both horizons)
    epochs_axis = range(1, num_epochs + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs_axis, hist["train_mae"], label="Train MAE", color="blue")
    plt.plot(epochs_axis, hist["val_mae"], label="Val MAE", color="orange")
    plt.plot(epochs_axis, hist["train_rmse"], label="Train RMSE", color="green")
    plt.scatter(best_epoch + 1, hist["val_mae"][best_epoch], color="black", s=150, marker="*", label="Best Model")
    plt.xlabel("Epochs")
    plt.ylabel("MAE and RMSE (standardised yield, t+1 and t+2)")
    plt.title("Train & Validation MAE and RMSE Over Epochs")
    plt.legend()
    plt.savefig(out["charts"] / f"{current_time}_{town}_MAE_RMSE_bestEpoch_{best_epoch}_loss_{best_val_loss}.png")
    plt.close()

    # Chart (same style as the original TestSetAndForecast charts): actual yield, test
    # predictions per horizon, and the t+1 / t+2 forecast
    plot_test_and_forecast(
        out["charts"] / f"{current_time}_{town}_TestSetAndForecast_bestEpoch_{best_epoch}_loss_{best_val_loss}.png",
        town, years, target[:, 0], results_df, future_years, blended, std_fc)

    return {"town": town, "protocol": "strict", "best_epoch": best_epoch, "best_val_loss": best_val_loss,
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "n_test": int(te.sum()), **metrics,
            "forecast_t1": float(blended[0]), "forecast_t2": float(blended[1]),
            "forecast_t1_model": float(model_fc[0]), "forecast_t2_model": float(model_fc[1]),
            "forecast_refit_epochs": n_refit, "predictions_file": csv_path.name}


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data/municipalities_joinWeather",
                   help="Folder with one sub-folder per state containing the <crop>_<municipality>.csv files")
    p.add_argument("--output-dir", default="outputs", help="Where models, predictions and charts are written")
    p.add_argument("--states", nargs="+", default=SABERES_STATES, help="States to process")
    p.add_argument("--crops", nargs="+", default=None,
                   help='Only these crops (file prefix), e.g. "Cafe cereza" Frijol "Maiz grano". Default: all')
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--protocol", choices=["original", "strict"], default="original",
                   help="original: same as the research script; strict: methodology fixes (see above)")
    p.add_argument("--seq-len", type=int, default=5,
                   help="Strict only: years of climate + harvested area per input window (default 5)")
    p.add_argument("--val-years", type=int, default=3, help="Strict only: validation target years (default 3)")
    p.add_argument("--target", choices=["level", "delta"], default="level",
                   help="Strict only: predict the yield level, or its change from the last observed year (delta)")
    p.add_argument("--workers", type=int, default=1,
                   help="Models trained in parallel processes (default 1 = sequential, as in the original)")
    p.add_argument("--threads", type=int, default=1,
                   help="torch CPU threads per model (default 1). Results depend on it: keep it fixed to reproduce a run")
    p.add_argument("--test-years", type=int, default=3, help="Strict only: last target years held out for test (default 3)")
    p.add_argument("--end-year", type=int, default=None,
                   help="Strict only: use only years <= END_YEAR (rolling-origin evaluation)")
    p.add_argument("--first-year", type=int, default=FIRST_YEAR,
                   help=f"Strict only: first year used (default {FIRST_YEAR})")
    return p.parse_args()


def run_one(task, args, out):
    csv_file, town = task
    print(f"[{town.split('_', 1)[0]}] {csv_file.name}", flush=True)
    set_seed(args.seed)  # same seed per model -> each model is reproducible on its own
    if args.protocol == "strict":
        return municipal_model_strict(csv_file, town, out, args.epochs, args.lr, args.seq_len,
                                      args.val_years, args.test_years, args.seed, args.target, args.end_year, args.first_year)
    return municipal_model(csv_file, town, out, args.epochs, args.lr)


def init_worker(threads):
    # The number of torch threads changes floating-point summation order and hence the
    # results, so it is fixed (default 1) instead of torch's default of one per physical core.
    torch.set_num_threads(threads)
    warnings.filterwarnings("ignore", message="dropout option adds dropout")


def main():
    args = parse_args()
    data_dir, output_dir = Path(args.data_dir), Path(args.output_dir)
    if not data_dir.is_dir():
        raise SystemExit(f"Data folder not found: {data_dir}\nRun: python scripts/download_data.py  (see README)")

    out = {k: output_dir / k for k in ("models", "predictions", "charts")}
    for d in out.values():
        d.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "started": datetime.now().isoformat(timespec="seconds"),
                   "python": platform.python_version(), "torch": torch.__version__,
                   "numpy": np.__version__, "pandas": pd.__version__,
                   "scikit-learn": sklearn.__version__, "device": "cuda" if torch.cuda.is_available() else "cpu"},
                  f, indent=2, ensure_ascii=False)

    tasks = []
    for state in args.states:
        state_dir = data_dir / state
        if not state_dir.is_dir():
            print(f"[skip] no folder for state {state}")
            continue
        for csv_file in sorted(state_dir.glob("*.csv")):
            if args.crops and not any(csv_file.name.startswith(c + "_") for c in args.crops):
                continue
            tasks.append((csv_file, f"{state}_{csv_file.name}"))

    if args.workers > 1:
        # Models are independent: train them in parallel processes. Each model resets the seed and
        # uses --threads torch threads, so results do not depend on --workers or on the order.
        print(f"{len(tasks)} models, {args.workers} workers")
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(args.threads,)) as pool:
            summary = list(pool.map(run_one, tasks, [args] * len(tasks), [out] * len(tasks)))
    else:
        init_worker(args.threads)
        summary = [run_one(task, args, out) for task in tasks]

    pd.DataFrame(summary).to_csv(output_dir / "summary.csv", index=False)
    print(f"Done: {len(summary)} models. Summary in {output_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
