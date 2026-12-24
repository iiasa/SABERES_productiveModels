"""State-level check of the coffee result: Chiapas coffee cherry yield, whole state.

The earlier SABERES coffee study (Orduna-Cabrera et al. 2025, Sustainability 17, 3888) used the
state-level Chiapas series. This script tests whether the conclusion of the municipal benchmark
(no model beats persistence) also holds for that series, with the same strict protocol.

    build      writes data/state_coffee<suffix>/Chiapas/Cafe cereza_Chiapas.csv in the dataset
               format: SIACON state totals (all coffee municipalities of Chiapas; yield =
               production / harvested area) joined with the climate of the 13 Chiapas coffee
               municipalities of the dataset, weighted by their mean harvested area.
               --inputs all: the ten monthly TerraClimate variables of the dataset;
               ppt_tmax_tmin: monthly precipitation, Tmax and Tmin only (the inputs of the 2025
               study, there from CONAGUA, with harvested area); temp_rain: annual mean
               temperature and annual rainfall; none: no climate (a constant column);
               conagua: the dataset of the 2025 study as is (--conagua: CONAGUA monthly precip,
               tmax, tmin, harvested area and its Yield column, 1985-2023); conagua_noclimate:
               that Yield and area with no climate; conagua_tc: that Yield and area with the
               TerraClimate monthly precipitation, Tmax and Tmin (2000-2023).
    placebos   writes the detrended CONAGUA climate (data/state_coffee_conagua_detrended) and
               --n permutations with the climate years shuffled (data/state_coffee_conagua_perm<k>),
               years >= 2004.
    permtest   permutation p-values of the run with the real CONAGUA climate against the
               permutation runs (same seed), from the summarize output.
    summarize  reads the rolling-origin runs of src/model_seq2seq.py (--end-year 2017..2024,
               --test-years 2) and compares them with persistence and a linear trend.

    python scripts/state_coffee_check.py build --siacon ../SABERES_LSTMa/data/siacondb/Chiapas.csv
    python src/model_seq2seq.py --protocol strict --data-dir data/state_coffee --states Chiapas \\
        --test-years 2 --end-year 2024 --output-dir outputs/state_coffee/level/end2024
    python scripts/state_coffee_check.py summarize --runs outputs/state_coffee --out results/state_coffee
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MUNI = ROOT / "data" / "municipalities_joinWeather" / "Chiapas"
DEST = ROOT / "data" / "state_coffee" / "Chiapas" / "Cafe cereza_Chiapas.csv"
SUFFIX = {"all": "", "conagua": "_conagua", "conagua_noclimate": "_conagua_noclimate",
          "conagua_tc": "_conagua_tc", "ppt_tmax_tmin": "_ppt_tmax_tmin", "temp_rain": "_temp_rain", "none": "_noclimate"}


def dest(inputs="all"):
    return ROOT / "data" / f"state_coffee{SUFFIX[inputs]}" / "Chiapas" / "Cafe cereza_Chiapas.csv"
SIACON_COLS = ["cultivo", "cosechada", "volumenproduccion", "valorproduccion", "rendimiento", "preciomediorural"]
FIRST_YEAR = 2004


def build_conagua(conagua_csv, inputs="conagua"):
    c = pd.read_csv(conagua_csv)
    clim = [x for x in c.columns if x.startswith(("precip", "tmax", "tmin"))]
    if inputs == "conagua_tc":
        tc = pd.read_csv(dest("ppt_tmax_tmin"), encoding="cp1252").set_index("year")
        c = c[c["Year"].isin(tc.index)]
        clim_df = tc.loc[c["Year"].astype(int), [x for x in tc.columns if x.startswith(("Precip_", "Tmax_")) or x.lower().startswith("tmin")]]
    elif inputs == "conagua_noclimate":
        clim_df = pd.DataFrame({"constant": np.ones(len(c))})
    else:
        clim_df = c[clim]
    out = pd.DataFrame({"Estado": "Chiapas", "year": c["Year"].astype(int).values})
    out[list(clim_df.columns)] = clim_df.values
    out["cultivo"] = "Cafe cereza"
    out["cosechada"] = c["hectareas_cosechadas"].values
    out["volumenproduccion"] = np.nan
    out["valorproduccion"] = np.nan
    out["rendimiento"] = c["Yield"].values
    out["preciomediorural"] = np.nan
    target = dest(inputs)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False, encoding="cp1252")
    print(f"{target}: {len(out)} years {out.year.min()}-{out.year.max()}, {clim_df.shape[1]} climate columns")


def build(siacon_csv, inputs="all"):
    s = pd.read_csv(siacon_csv, encoding="cp1252")
    s = s[s["cultivo"] == "Cafe cereza"]
    g = s.groupby("anio")[["cosechada", "volumenproduccion", "valorproduccion"]].sum()
    g["rendimiento"] = g["volumenproduccion"] / g["cosechada"]
    g["preciomediorural"] = g["valorproduccion"] / g["volumenproduccion"]

    files = sorted(MUNI.glob("Cafe cereza_*.csv"))
    frames, weights = [], []
    for f in files:
        d = pd.read_csv(f, encoding="cp1252")
        frames.append(d.set_index("year"))
        weights.append(d.loc[d["year"] >= FIRST_YEAR, "cosechada"].mean())
    climate_cols = [c for c in frames[0].columns if c not in SIACON_COLS + ["Estado"]]
    w = np.array(weights) / np.sum(weights)
    climate = sum(wi * fr[climate_cols] for wi, fr in zip(w, frames))

    if inputs == "ppt_tmax_tmin":
        climate = climate[[c for c in climate_cols if c.startswith(("Precip_", "Tmax_")) or c.lower().startswith("tmin")]]
    elif inputs == "temp_rain":
        tmin = [c for c in climate_cols if c.lower().startswith("tmin")]
        tmax = [c for c in climate_cols if c.startswith("Tmax_")]
        rain = [c for c in climate_cols if c.startswith("Precip_")]
        climate = pd.DataFrame({"Tmean_annual": (climate[tmax].values.mean(1) + climate[tmin].values.mean(1)) / 2,
                                "Precip_annual": climate[rain].sum(1).values}, index=climate.index)
    elif inputs == "none":
        climate = pd.DataFrame({"constant": 1.0}, index=climate.index)
    climate_cols = list(climate.columns)
    years = [y for y in climate.index if y in g.index]
    out = climate.loc[years].reset_index()
    out.insert(0, "Estado", "Chiapas")
    out["cultivo"] = "Cafe cereza"
    for c in SIACON_COLS[1:]:
        out[c] = g.loc[years, c].values
    out = out[["Estado", "year"] + climate_cols + SIACON_COLS]
    target = dest(inputs)
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(target, index=False, encoding="cp1252")
    print(f"{target}: {len(out)} years {out.year.min()}-{out.year.max()}, climate of {len(files)} municipalities")
    print(out[["year", "cosechada", "rendimiento"]].round(3).to_string(index=False))


def placebos(n):
    src = dest("conagua")
    d = pd.read_csv(src, encoding="cp1252")
    d = d[d.year >= FIRST_YEAR].reset_index(drop=True)
    clim = [c for c in d.columns if c.startswith(("precip", "tmax", "tmin"))]
    det = d.copy()
    for c in clim:
        b = np.polyfit(d.year, d[c], 1)
        det[c] = d[c] - np.polyval(b, d.year) + d[c].mean()
    out = ROOT / "data" / "state_coffee_conagua_detrended" / "Chiapas"
    out.mkdir(parents=True, exist_ok=True)
    det.to_csv(out / src.name, index=False, encoding="cp1252")
    for k in range(1, n + 1):
        perm = np.random.default_rng(k).permutation(len(d))
        p = d.copy()
        p[clim] = d[clim].values[perm]
        out = ROOT / "data" / f"state_coffee_conagua_perm{k}" / "Chiapas"
        out.mkdir(parents=True, exist_ok=True)
        p.to_csv(out / src.name, index=False, encoding="cp1252")
    print(f"detrended + {n} permutations written")


def permtest(results, real="conagua_from2004_s42"):
    t = pd.read_csv(Path(results) / "state_coffee_by_origin.csv")
    t["err"] = (t.seq2seq - t.actual).abs()
    t["perr"] = (t.persistence - t.actual).abs()
    stat = lambda v: t[t.variant == v].groupby("horizon").err.mean().tolist() + [t[t.variant == v].err.mean()]
    perms = [v for v in t.variant.unique() if "perm" in v]
    P = np.array([stat(v) for v in perms])
    r = stat(real)
    g = t[t.variant == real]
    pers = g.groupby("horizon").perr.mean().tolist() + [g.perr.mean()]
    for i, name in enumerate(["t+1", "t+2", "both"]):
        better = int(np.sum(P[:, i] <= r[i]))
        print(f"{name}: real {r[i]:.4f} ({r[i] / pers[i]:.2f} x persistence), permutations median "
              f"{np.median(P[:, i]):.4f}, {better}/{len(perms)} at least as good, "
              f"{int(np.sum(P[:, i] < pers[i]))} beat persistence, p = {(1 + better) / (len(perms) + 1):.3f}")


def trend_forecast(years, yld, origin, h):
    m = years <= origin
    b = np.polyfit(years[m], yld[m], 1)
    return np.polyval(b, origin + h)


def summarize(runs, out):
    rows = []
    for variant in sorted(p for p in Path(runs).iterdir() if p.is_dir()):
        for run in sorted(variant.glob("end*")):
            end = int(run.name[3:])
            cfg = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
            d = pd.read_csv(next((ROOT / cfg["data_dir"] / "Chiapas").glob("*.csv")), encoding="cp1252")
            d = d[d.year >= cfg.get("first_year", FIRST_YEAR)]
            years, yld = d.year.values.astype(float), d.rendimiento.values
            obs = dict(zip(d.year, yld))
            preds = list((run / "predictions").glob("*.csv"))
            if not preds:
                continue
            p = pd.read_csv(preds[0])
            p = p[p.Actual_Yield != 0]
            origin = end - 2  # --test-years 2: the last sample has origin end-2 (targets end-1, end)
            p = p[p.Year - p.Horizon == origin]
            for _, r in p.iterrows():
                h, y = int(r.Horizon), int(r.Year)
                rows.append({"variant": variant.name, "origin": origin, "horizon": h, "year": y,
                             "actual": r.Actual_Yield, "seq2seq": r.Predicted_Yield, "std": r.Std_Dev,
                             "persistence": obs[origin], "trend": trend_forecast(years, yld, origin, h)})
    t = pd.DataFrame(rows)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "state_coffee_by_origin.csv", index=False)
    summ = []
    for (v, h), g in t.groupby(["variant", "horizon"]):
        e = {m: np.mean(np.abs(g[m] - g.actual)) for m in ["seq2seq", "persistence", "trend"]}
        cov = np.mean(np.abs(g.seq2seq - g.actual) <= 1.96 * g["std"])
        summ.append({"variant": v, "horizon": h, "n_origins": len(g), "mae_seq2seq": e["seq2seq"],
                     "mae_persistence": e["persistence"], "mae_trend": e["trend"],
                     "ratio_seq2seq": e["seq2seq"] / e["persistence"], "ratio_trend": e["trend"] / e["persistence"],
                     "coverage95_seq2seq": cov})
    s = pd.DataFrame(summ)
    s.to_csv(out / "state_coffee_summary.csv", index=False)
    print(t.round(3).to_string(index=False))
    print(s.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--siacon", required=True, help="SIACON state export of Chiapas (cp1252 CSV)")
    b.add_argument("--inputs", choices=list(SUFFIX), default="all")
    b.add_argument("--conagua", help="Dataset of the 2025 study (dataset_chiapas-monthly.csv), for --inputs conagua")
    pl = sub.add_parser("placebos")
    pl.add_argument("--n", type=int, default=40)
    pt = sub.add_parser("permtest")
    pt.add_argument("--results", default=str(ROOT / "results" / "state_coffee" / "seeds"))
    s = sub.add_parser("summarize")
    s.add_argument("--runs", default=str(ROOT / "outputs" / "state_coffee"))
    s.add_argument("--out", default=str(ROOT / "results" / "state_coffee"))
    a = ap.parse_args()
    if a.cmd == "build":
        build_conagua(a.conagua, a.inputs) if a.inputs.startswith("conagua") else build(a.siacon, a.inputs)
    elif a.cmd == "placebos":
        placebos(a.n)
    elif a.cmd == "permtest":
        permtest(a.results)
    else:
        summarize(a.runs, a.out)


if __name__ == "__main__":
    main()
