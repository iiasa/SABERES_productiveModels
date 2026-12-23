"""Climate sensitivity of municipal yields: panel regression per crop.

The forecasting experiments (src/model_tabular.py) ask whether climate improves an
out-of-sample forecast for one municipality. This script asks a different question:
how much does yield respond, on average, to growing-season climate? It pools all the
municipalities of a crop and estimates

    log(yield_it) = a_i + b_i * year + X_it' beta + e_it

where a_i is a municipality fixed effect, b_i a municipality-specific linear trend
(technology, management) and X_it the growing-season climate of year t (window per
crop from AGRO_WINDOWS). beta is identified from year-to-year climate anomalies
around each municipality's own trend.

Standard errors are clustered two ways, by municipality and by year (Cameron,
Gelbach & Miller 2011), because climate shocks are shared by nearby municipalities
in the same year. One-way (municipality) SEs are also reported.

Specifications:
  main      Precip, Precip^2, Tmax mean, drought months (PDSI < -2)
  yearfe    main + year fixed effects (common shocks: prices, pests, national policy);
            identified only from differences between municipalities within a year
  soil      main + mean soil moisture
  tmin      main + Tmin mean
  flowering main + Precip and Tmax of the flowering window (coffee only)
  lag1      main + the main variables of year t-1 (perennial crops, carry-over effects)
  placebo   main variables of year t+1 instead of t; should show no effect

Coffee only, to separate the 2013-2018 leaf rust (roya) epidemic from climate. All use
the lag1 variables, because coffee responds to the climate of the previous year:
  rust_yearfe       + year fixed effects
  rust_stateyearfe  + state x year fixed effects (rust, prices and any shock common to a
                    state in a year); identified only from differences between
                    municipalities of the same state
  rust_step         + municipality-specific step from 2016 (permanent post-rust drop)
  rust_excl         years 2014-2018 dropped, plus the municipality step (from 2019)
  rust_nochiapas    Chiapas dropped
Note: if climate caused the epidemic (warm, humid years favour the fungus), these
variants also remove that part of the climate effect: they give the climate effect not
mediated by the rust.

Rows with yield or harvested area equal to 0 are dropped (log undefined; they look
like missing records, see FINDINGS.md section 1). Years as in the models (2004-2024).

Usage:
    python scripts/panel_sensitivity.py --data-dir data/municipalities_joinWeather \
        --output-dir results/panel_sensitivity
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from model_tabular import AGRO_WINDOWS, DROUGHT_PDSI, FIRST_YEAR, SABERES_STATES, load_series, month_index  # noqa: E402

MAIN = ["precip", "precip2", "tmax", "drought"]
SPECS = {
    "main": (MAIN, []),
    "yearfe": (MAIN, ["year"]),
    "soil": (MAIN + ["soil"], []),
    "tmin": (MAIN + ["tmin"], []),
    "flowering": (MAIN + ["fl_precip", "fl_tmax"], []),
    "lag1": (MAIN + ["lag_" + v for v in MAIN], []),
    "placebo": (["lead_" + v for v in MAIN], []),
}
LAG1 = MAIN + ["lag_" + v for v in MAIN]
# name: (terms, absorbed effects, row filter)
COFFEE_SPECS = {
    "rust_yearfe": (LAG1, ["year"], None),
    "rust_stateyearfe": (LAG1, ["state_year"], None),
    "rust_step": (LAG1, ["step2016"], None),
    "rust_excl": (LAG1, ["step2019"], lambda d: ~d["year"].between(2014, 2018)),
    "rust_nochiapas": (LAG1, [], lambda d: d["state"] != "Chiapas"),
}
UNITS = {"precip": "100 mm", "tmax": "1 °C", "drought": "1 month", "soil": "10 mm",
         "tmin": "1 °C", "fl_precip": "100 mm", "fl_tmax": "1 °C"}


# ---------------------------------------------------------------- data
def season_climate(clim, columns, months, prefix=""):
    idx = month_index(columns)
    col = lambda var: clim[:, [idx[var][m] for m in months]]
    p = col("Precip").sum(axis=1) / 100.0  # 100 mm
    return {prefix + "precip": p, prefix + "tmax": col("Tmax").mean(axis=1),
            prefix + "drought": (col("PDSI") < DROUGHT_PDSI).sum(axis=1).astype(float),
            prefix + "soil": col("Soil").mean(axis=1) / 10.0, prefix + "tmin": col("tmin").mean(axis=1)}


def load_panel(data_dir, yield_source="reported"):
    rows = []
    for state in SABERES_STATES:
        for f in sorted((data_dir / state).glob("*.csv")):
            crop = f.name.split("_", 1)[0]
            years, clim, cols, area, y = load_series(f)
            if yield_source == "computed":  # production / harvested area (FINDINGS.md 6.8)
                raw = pd.read_csv(f, encoding="windows-1252")
                vol = raw.loc[raw["year"] >= FIRST_YEAR, "volumenproduccion"].values.astype(float)
                with np.errstate(divide="ignore", invalid="ignore"):
                    y = np.where(area > 0, vol / area, 0.0)
            windows = AGRO_WINDOWS[crop]
            d = pd.DataFrame({"crop": crop, "state": state, "muni": f"{state}_{f.stem}",
                              "year": years.astype(int), "area": area, "yield": y,
                              **season_climate(clim, cols, windows["season"])})
            if "flowering" in windows:
                fl = season_climate(clim, cols, windows["flowering"], "fl_")
                d["fl_precip"], d["fl_tmax"] = fl["fl_precip"], fl["fl_tmax"]
            for v in ["precip", "tmax", "drought"]:
                d["lead_" + v] = d[v].shift(-1)  # climate of the next year (placebo)
                d["lag_" + v] = d[v].shift(1)
            rows.append(d)
    df = pd.concat(rows, ignore_index=True)
    df["precip2"] = df["precip"] ** 2
    df["lead_precip2"] = df["lead_precip"] ** 2
    df["lag_precip2"] = df["lag_precip"] ** 2
    return df


# ---------------------------------------------------------------- estimation
def absorb(M, muni, t, fe=(), step=None, tol=1e-10, max_iter=1000):
    """Residualise the columns of M on municipality FE + municipality trends (+ a
    municipality-specific step where `step` is 1) + the categorical fixed effects in `fe`,
    by alternating projections."""
    M = M.copy()
    groups = [np.flatnonzero(muni == g) for g in np.unique(muni)]
    fe_groups = [[np.flatnonzero(f == g) for g in np.unique(f)] for f in fe]
    for _ in range(max_iter):
        prev = M.copy()
        for ix in groups:
            cols = [np.ones(len(ix)), t[ix] - t[ix].mean()]
            if step is not None:
                cols.append(step[ix])
            Z = np.column_stack(cols)
            M[ix] -= Z @ np.linalg.lstsq(Z, M[ix], rcond=None)[0]
        for f in fe_groups:
            for ix in f:
                M[ix] -= M[ix].mean(axis=0)
        if not fe_groups or np.abs(M - prev).max() < tol:
            break
    return M


def cluster_vcov(X, e, groups, bread):
    G = np.unique(groups)
    meat = np.zeros((X.shape[1], X.shape[1]))
    for g in G:
        s = X[groups == g].T @ e[groups == g]
        meat += np.outer(s, s)
    n, k = X.shape
    c = len(G) / (len(G) - 1) * (n - 1) / (n - k) if len(G) > 1 else 1.0
    return c * bread @ meat @ bread, len(G)


def fit(d, terms, extra, keep=None):
    if keep is not None:
        d = d[keep(d)]
    d = d.dropna(subset=terms)
    muni, year = d["muni"].values, d["year"].values
    fe = [year] if "year" in extra else []
    if "state_year" in extra:
        fe.append((d["state"] + "_" + d["year"].astype(str)).values)
    step = next(((year >= int(e[4:])).astype(float) for e in extra if e.startswith("step")), None)
    M = absorb(np.column_stack([np.log(d["yield"].values), d[terms].values]), muni,
               year.astype(float), fe, step)
    yv, X = M[:, 0], M[:, 1:]
    bread = np.linalg.inv(X.T @ X)
    beta = bread @ X.T @ yv
    e = yv - X @ beta
    v_m, g_m = cluster_vcov(X, e, muni, bread)
    v_y, g_y = cluster_vcov(X, e, year, bread)
    v_my, _ = cluster_vcov(X, e, np.arange(len(e)), bread)  # muni x year cell = one row
    v_2 = v_m + v_y - v_my
    w, Q = np.linalg.eigh(v_2)  # two-way estimate may be non-PSD: clip (CGM 2011)
    v_2 = Q @ np.diag(np.clip(w, 0, None)) @ Q.T
    r2_within = 1 - (e @ e) / (yv @ yv)  # share of detrended log-yield variance explained
    return dict(beta=beta, v_m=v_m, v_2=v_2, n=len(e), g_m=g_m, g_y=g_y, r2=r2_within,
                terms=terms, means=d[[t for t in terms if t.endswith("precip")]].mean().to_dict(),
                mean_precip=d["precip"].mean())


def tdist_p(z):
    from math import erf, sqrt
    return 2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2))))  # normal approximation


def report(crop, spec, r):
    out = []
    b, v2, vm = r["beta"], r["v_2"], r["v_m"]
    terms = list(r["terms"])
    lin = {t: (np.eye(len(terms))[i], t) for i, t in enumerate(terms) if not t.endswith("precip2")}
    for pre in ["", "lead_", "lag_"]:  # marginal effect of rainfall at the crop's mean rainfall
        if pre + "precip" in terms and pre + "precip2" in terms:
            a = np.zeros(len(terms))
            pm = r["means"][pre + "precip"]
            a[terms.index(pre + "precip")] = 1
            a[terms.index(pre + "precip2")] = 2 * pm
            lin[pre + "precip"] = (a, pre + "precip (marginal at mean)")
    for t, (a, label) in lin.items():
        coef = a @ b
        se2, sem = np.sqrt(a @ v2 @ a), np.sqrt(a @ vm @ a)
        out.append(dict(crop=crop, spec=spec, term=label, unit=UNITS.get(t.replace("lead_", "").replace("lag_", ""), ""),
                        coef=coef, se_2way=se2, se_muni=sem, p_2way=tdist_p(coef / se2) if se2 > 0 else np.nan,
                        pct_effect=100 * np.expm1(coef),
                        pct_lo=100 * np.expm1(coef - 1.96 * se2), pct_hi=100 * np.expm1(coef + 1.96 * se2),
                        n_obs=r["n"], n_muni=r["g_m"], n_years=r["g_y"], r2_within=r["r2"],
                        mean_season_precip_mm=100 * r["mean_precip"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data/municipalities_joinWeather")
    ap.add_argument("--output-dir", default="results/panel_sensitivity")
    ap.add_argument("--yield-source", choices=["reported", "computed"], default="reported",
                    help="reported: the dataset column rendimiento (summed over SIACON sub-records "
                         "upstream, see FINDINGS.md 6.8); computed: volumenproduccion / cosechada")
    args = ap.parse_args()
    df = load_panel(Path(args.data_dir), args.yield_source)
    n0 = len(df)
    df = df[(df["yield"] > 0) & (df["area"] > 0)]
    print(f"{len(df)} municipality-years ({n0 - len(df)} with zero yield or area dropped)")
    rows = []
    for crop, d in df.groupby("crop"):
        for spec, (terms, extra) in SPECS.items():
            if spec == "flowering" and ("fl_precip" not in d or d["fl_precip"].isna().all()):
                continue  # flowering window only for coffee
            rows += report(crop, spec, fit(d, terms, extra))
        if crop == "Cafe cereza":
            for spec, (terms, extra, keep) in COFFEE_SPECS.items():
                rows += report(crop, spec, fit(d, terms, extra, keep))
    out = pd.DataFrame(rows)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    out.to_csv(Path(args.output_dir) / "coefficients.csv", index=False, float_format="%.5g")
    show = out[out.spec.isin(["main", "yearfe", "placebo", "lag1"]) | out.spec.str.startswith("rust")]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show[["crop", "spec", "term", "pct_effect", "pct_lo", "pct_hi", "p_2way",
                    "n_obs", "n_muni", "r2_within"]].round(3).to_string(index=False))
    print(f"Saved {Path(args.output_dir) / 'coefficients.csv'}")


if __name__ == "__main__":
    main()
