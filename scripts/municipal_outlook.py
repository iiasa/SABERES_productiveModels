"""Municipal outlook per municipality x crop: yield trajectory and yield gap to climate analogs.

Two indicators meant to be shown directly to users (SABERES and PIAS apps):

1. Trajectory. Robust linear trend of the yield series (Theil-Sen slope, Mann-Kendall test
   via Kendall's tau), classified as improving / stable / declining (p < 0.05), plus the
   recent level (mean of the last 5 years) against the best 5-year period of the series,
   which flags series that have not recovered from a drop (e.g. coffee after the leaf rust).

2. Yield gap to climate analogs. Municipalities growing the same crop are compared by their
   climate normals (growing-season climate averaged over all years, crop windows as in
   AGRO_WINDOWS). For each municipality, its k most similar municipalities in climate are
   its analogs; the attainable yield is the 90th percentile of the recent yields of the
   group (analogs + itself), and the gap is attainable - own recent yield. The gap is an
   improvement potential under a similar climate, not a promise: analogs can also differ in
   soils, irrigation, varieties and market access, which the dataset does not record.

Yield is computed as volumenproduccion / cosechada. The dataset column `rendimiento` is NOT
used: the upstream join (src/preprocessing/05_join_siacon_terraclimate.py) summed the yields
of the SIACON sub-records (water regime x cycle) of a municipality instead of recomputing
them, so it is inflated wherever there is more than one sub-record (FINDINGS.md 6.8).
Yield rows equal to 0 are treated as missing (FINDINGS.md section 1).

Usage:
    python scripts/municipal_outlook.py --output-dir results/municipal_outlook
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, theilslopes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_tabular import AGRO_WINDOWS, FIRST_YEAR, SABERES_STATES, load_series, month_index  # noqa: E402

RECENT_YEARS = 5
BEST_WINDOW = 5
NOT_RECOVERED = 0.80   # recent level below 80% of the best 5-year period
ALPHA = 0.05
K_ANALOGS = 8
ATTAINABLE_Q = 0.90
NORMAL_VARS = ["Precip", "Tmax", "tmin", "Soil", "water_deficit", "srad", "evap"]  # evap = vapour pressure


def season_normals(clim, columns, crop):
    """Growing-season climate per year (sum for rain and deficit, mean otherwise)."""
    idx = month_index(columns)
    months = list(AGRO_WINDOWS[crop]["season"])
    out = {}
    for v in NORMAL_VARS:
        x = clim[:, [idx[v][m] for m in months]]
        out[v] = x.sum(axis=1) if v in ("Precip", "water_deficit") else x.mean(axis=1)
    return out


def load(data_dir, states=SABERES_STATES):
    rows, years_rows = [], []
    for state in states:
        for f in sorted((data_dir / state).glob("*.csv")):
            crop, town = f.stem.split("_", 1)
            years, clim, cols, area, _ = load_series(f)
            raw = pd.read_csv(f, encoding="windows-1252")
            vol = raw.loc[raw["year"] >= FIRST_YEAR, "volumenproduccion"].values.astype(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                y = np.where((area > 0) & (vol > 0), vol / area, np.nan)
            normals = {k: float(np.mean(v)) for k, v in season_normals(clim, cols, crop).items()}
            rows.append({"state": state, "municipality": town.replace("_", " "), "crop": crop,
                         "years": years.astype(int), "yield": y, "area": area, **normals})
    return rows


def trajectory(r):
    yrs, y = r["years"], r["yield"]
    ok = ~np.isnan(y)
    yrs, y = yrs[ok], y[ok]
    slope, intercept, lo, hi = theilslopes(y, yrs, alpha=0.95)  # alpha here is the confidence level
    tau, p = kendalltau(yrs, y)
    recent = y[yrs > yrs.max() - RECENT_YEARS]
    roll = pd.Series(y, index=yrs).reindex(range(yrs.min(), yrs.max() + 1)).rolling(BEST_WINDOW, min_periods=3).mean()
    best_end = int(roll.idxmax())
    mean_y = float(np.mean(y))
    if p < ALPHA and slope > 0:
        traj = "improving"
    elif p < ALPHA and slope < 0:
        traj = "declining"
    else:
        traj = "stable"
    recent_mean = float(np.mean(recent))
    return {
        "first_year": int(yrs.min()), "last_year": int(yrs.max()), "n_years": int(len(y)),
        "mean_yield": mean_y, "recent_yield": recent_mean,
        "recent_years": f"{int(yrs.max()) - RECENT_YEARS + 1}-{int(yrs.max())}",
        "trend_t_ha_per_year": slope, "trend_ci_low": lo, "trend_ci_high": hi,
        "trend_pct_per_year": 100 * slope / mean_y, "trend_p": p, "trajectory": traj,
        "best_5yr_yield": float(roll.max()), "best_5yr_period": f"{max(best_end - BEST_WINDOW + 1, int(yrs.min()))}-{best_end}",
        "recent_vs_best_pct": 100 * (recent_mean / float(roll.max()) - 1),
        "not_recovered": bool(recent_mean < NOT_RECOVERED * float(roll.max())),
        "recent_area_ha": float(np.nanmean(r["area"][r["years"] > r["years"].max() - RECENT_YEARS])),
    }


def analog_gaps(df):
    """Adds attainable yield, gap and analogs per crop (climate-normal nearest neighbours)."""
    out = []
    for crop, d in df.groupby("crop"):
        d = d.reset_index(drop=True)
        Z = d[NORMAL_VARS].values
        Z = (Z - Z.mean(0)) / np.where(Z.std(0) > 0, Z.std(0), 1)
        D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        k = min(K_ANALOGS, len(d) - 1)
        # typical distance between municipalities of this crop, to grade analog similarity
        typical = np.median(D[np.triu_indices(len(d), 1)]) if len(d) > 1 else np.nan
        for i in range(len(d)):
            nn = [j for j in np.argsort(D[i]) if j != i][:k]
            group = d.loc[nn + [i], "recent_yield"].values
            attainable = float(np.quantile(group, ATTAINABLE_Q))
            own = d.loc[i, "recent_yield"]
            peers = d.loc[nn].assign(dist=D[i, nn]).sort_values("recent_yield", ascending=False)
            top = [f"{p.municipality} ({p.state}, {p.recent_yield:.2f} t/ha)"
                   for p in peers.head(3).itertuples() if p.recent_yield > own]
            out.append({**d.loc[i, ["state", "municipality", "crop"]].to_dict(),
                        "n_analogs": k, "analog_distance": float(np.mean(D[i, nn])),
                        "analog_similarity": "high" if np.mean(D[i, nn]) < 0.5 * typical
                        else "medium" if np.mean(D[i, nn]) < typical else "low",
                        "attainable_yield": attainable,
                        "yield_gap": max(0.0, attainable - own),
                        "yield_gap_pct": 100 * max(0.0, attainable - own) / own,
                        "better_analogs": "; ".join(top)})
    return pd.DataFrame(out)


def cross_section_check(df):
    """How much of the between-municipality yield level does the climate normal explain?
    Leave-one-out R^2 of a ridge regression of log recent yield on the normals, by crop."""
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import LeaveOneOut, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rows = []
    for crop, d in df.groupby("crop"):
        if len(d) < 8:
            rows.append({"crop": crop, "n": len(d), "loo_r2": np.nan})
            continue
        y = np.log(d["recent_yield"].values)
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20)))
        pred = cross_val_predict(model, d[NORMAL_VARS].values, y, cv=LeaveOneOut())
        rows.append({"crop": crop, "n": len(d),
                     "loo_r2": 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data/municipalities_joinWeather")
    ap.add_argument("--output-dir", default="results/municipal_outlook")
    args = ap.parse_args()
    raw = load(Path(args.data_dir))
    base = pd.DataFrame([{k: r[k] for k in ["state", "municipality", "crop"] + NORMAL_VARS} | trajectory(r)
                         for r in raw])
    gaps = analog_gaps(base)
    out = base.merge(gaps, on=["state", "municipality", "crop"])
    normals = {v: f"season_{v.lower()}_normal" for v in NORMAL_VARS}
    normals["evap"] = "season_vap_normal"
    out = out.rename(columns=normals)
    cols = ["state", "municipality", "crop", "first_year", "last_year", "n_years", "recent_years",
            "recent_yield", "recent_area_ha", "mean_yield", "trajectory", "trend_t_ha_per_year",
            "trend_ci_low", "trend_ci_high", "trend_pct_per_year", "trend_p", "best_5yr_period",
            "best_5yr_yield", "recent_vs_best_pct", "not_recovered", "attainable_yield", "yield_gap",
            "yield_gap_pct", "n_analogs", "analog_similarity", "analog_distance", "better_analogs"] \
        + list(normals.values())
    out = out[cols].sort_values(["crop", "state", "municipality"])
    od = Path(args.output_dir)
    od.mkdir(parents=True, exist_ok=True)
    out.to_csv(od / "municipal_outlook.csv", index=False, encoding="utf-8-sig", float_format="%.4g")

    # summaries for the paper
    summ = out.groupby("crop").agg(
        series=("municipality", "size"),
        improving=("trajectory", lambda s: (s == "improving").sum()),
        stable=("trajectory", lambda s: (s == "stable").sum()),
        declining=("trajectory", lambda s: (s == "declining").sum()),
        not_recovered=("not_recovered", "sum"),
        median_trend_pct_per_year=("trend_pct_per_year", "median"),
        median_recent_yield=("recent_yield", "median"),
        median_gap=("yield_gap", "median"),
        median_gap_pct=("yield_gap_pct", "median"),
        area_weighted_gap_pct=("yield_gap_pct", lambda s: np.average(
            s, weights=out.loc[s.index, "recent_area_ha"].clip(lower=1))),
    )
    summ = summ.join(cross_section_check(out.rename(columns={v: k for k, v in normals.items()}))
                     .set_index("crop").rename(columns={"loo_r2": "climate_normals_loo_r2", "n": "n_cs"})
                     ["climate_normals_loo_r2"])
    summ.to_csv(od / "summary_by_crop.csv", float_format="%.4g")
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(summ.round(2).to_string())
    print(f"Saved {od / 'municipal_outlook.csv'} ({len(out)} rows) and summary_by_crop.csv")


if __name__ == "__main__":
    main()
