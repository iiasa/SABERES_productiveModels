"""Update pipeline: re-run the SABERES Productive Models methodology when new data arrive.

Meant to be run when PIAS reports a new upload (farmer or cooperative records in the same
structure as the released dataset: <State>/<Crop>_<Unit>.csv, 128 columns). The methodology
is the one of the paper (FINDINGS.md); what improves with each upload is the data.

Steps
  1. merge     the folders given in --data-dir, in order: a file present in several folders is
               merged by year, and a later folder wins for a repeated year (an upload can add
               2025 to an existing series, or correct a year)
  2. validate  structure (columns of the reference dataset), years, values. Yield and price
               are always recomputed: yield = volumenproduccion / cosechada, price =
               valorproduccion / volumenproduccion (reported values are never trusted; see
               FINDINGS.md 6.8). Rows with production but no area are set to missing.
               Writes the checked copy to <output-dir>/data (same structure, cp1252).
  3. forecast  persistence forecast for t+1 and t+2 (the most accurate method in the paper)
               with empirical 80% and 95% intervals: quantiles of the h-year log change of
               yield, pooled by crop. Their coverage is backtested over the last 8 origins.
  4. outlook   trajectory (Theil-Sen + Mann-Kendall) and yield gap to climate analogs, as in
               scripts/municipal_outlook.py, for series with enough years.
  5. benchmark (--benchmark) tabular models against persistence with the strict protocol of
               the paper (src/model_tabular.py), on series with at least 13 consecutive years.
               Tells whether the new data let a model beat persistence.

Outputs in --output-dir: validation_issues.csv, series_inventory.csv, forecast.csv,
interval_backtest.csv, outlook.csv, benchmark/ (optional) and report.md.

Usage:
    python scripts/update_pipeline.py --data-dir data/municipalities_joinWeather <uploads folder> \\
        --output-dir outputs/update_2027-01-15 [--benchmark] [--previous results/municipal_outlook/municipal_outlook.csv]
"""

import argparse
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import municipal_outlook as mo  # noqa: E402
from model_tabular import AGRO_WINDOWS, FIRST_YEAR  # noqa: E402

ENC = "windows-1252"
SIACON = ["cosechada", "volumenproduccion", "valorproduccion", "rendimiento", "preciomediorural"]
MIN_YEARS_OUTLOOK = 8      # valid years needed for a trajectory
MIN_YEARS_BENCHMARK = 13   # consecutive years needed by the strict split (3 test + 3 val + 2 + seq_len 5)
OUTLIER_FACTOR = 4.0       # recomputed yield above 4x or below 1/4 of the series median: warning
BACKTEST_ORIGINS = 8
TIE = 0.05                 # ratios to persistence within 1 +- 5% count as a tie


# ---------------------------------------------------------------- 1. merge
def read_folders(folders):
    series, source = {}, {}
    for k, folder in enumerate(folders):
        for f in sorted(Path(folder).glob("*/*.csv")):
            key = (f.parent.name, f.name)
            d = pd.read_csv(f, encoding=ENC)
            if key in series:
                d = pd.concat([series[key], d]).drop_duplicates("year", keep="last")
                source[key] = "updated"
            else:
                source[key] = "base" if k == 0 else "new"
            series[key] = d.sort_values("year").reset_index(drop=True)
    return series, source


# ---------------------------------------------------------------- 2. validate
def validate(series, template_cols):
    issues, clean = [], {}
    add = lambda key, level, msg, year=None: issues.append(
        {"state": key[0], "file": key[1], "year": year, "level": level, "issue": msg})
    for key, d in series.items():
        missing = [c for c in template_cols if c not in d.columns]
        if missing:
            add(key, "error", f"missing columns: {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}; skipped")
            continue
        d = d[template_cols].copy()
        if "_" not in Path(key[1]).stem:
            add(key, "error", "file name must be <Crop>_<Unit>.csv; skipped")
            continue
        try:
            d["year"] = d["year"].astype(int)
        except (ValueError, TypeError):
            add(key, "error", "non-integer years; skipped")
            continue
        for c in ["cosechada", "volumenproduccion", "valorproduccion"]:
            d[c] = pd.to_numeric(d[c], errors="coerce")
            bad = d[c].isna() | (d[c] < 0)
            for y in d.loc[bad, "year"]:
                add(key, "error", f"{c} missing or negative: set to 0 (missing)", y)
            d.loc[bad, c] = 0.0
        orphan = (d.volumenproduccion > 0) & (d.cosechada <= 0)
        for y in d.loc[orphan, "year"]:
            add(key, "error", "production without harvested area: set to missing", y)
        d.loc[orphan, ["volumenproduccion", "valorproduccion"]] = 0.0
        used = d[d.year >= FIRST_YEAR]
        gaps = sorted(set(range(used.year.min(), used.year.max() + 1)) - set(used.year)) if len(used) else []
        if gaps:
            add(key, "warning", f"missing years {gaps}: excluded from the benchmark")
        clim = [c for c in template_cols if c not in ["Estado", "year", "cultivo"] + SIACON]
        nan_clim = d.loc[d.year >= FIRST_YEAR, clim].isna().any(axis=1)
        for y in d.loc[d.year >= FIRST_YEAR].loc[nan_clim, "year"]:
            add(key, "warning", "climate values missing", y)
        reported = pd.to_numeric(d["rendimiento"], errors="coerce")
        area, vol, val = d.cosechada, d.volumenproduccion, d.valorproduccion
        d["rendimiento"] = (vol / area).where(area > 0, 0.0).round(4)
        d["preciomediorural"] = (val / vol).where(vol > 0, 0.0).round(2)
        diff = (reported - d.rendimiento).abs() > 0.01 * d.rendimiento.clip(lower=0.01)
        if diff.any():
            add(key, "info", f"reported yield differs from production / area in {int(diff.sum())} years: recomputed")
        y = d.loc[(d.year >= FIRST_YEAR) & (d.rendimiento > 0), ["year", "rendimiento"]]
        if len(y) >= 5:
            med = y.rendimiento.median()
            for yr, v in y[(y.rendimiento > OUTLIER_FACTOR * med) | (y.rendimiento < med / OUTLIER_FACTOR)].values:
                add(key, "warning", f"yield {v:.2f} t/ha far from the series median {med:.2f}: check", int(yr))
        clean[key] = d
    return clean, pd.DataFrame(issues, columns=["state", "file", "year", "level", "issue"])


def write_clean(clean, out_dir):
    for (state, name), d in clean.items():
        p = out_dir / state / name
        p.parent.mkdir(parents=True, exist_ok=True)
        d.to_csv(p, index=False, encoding=ENC)


def yields(d):
    """Valid (year, yield) pairs from FIRST_YEAR on; zero area or production = missing."""
    d = d[(d.year >= FIRST_YEAR) & (d.cosechada > 0) & (d.volumenproduccion > 0)]
    return pd.Series((d.volumenproduccion / d.cosechada).values, index=d.year.values)


# ---------------------------------------------------------------- 3. forecast
def log_changes(clean, h, max_target=None):
    rows = []
    for (state, name), d in clean.items():
        s = yields(d)
        crop = name.split("_", 1)[0]
        for t, v in s.items():
            if (t + h) in s.index and (max_target is None or t + h <= max_target):
                rows.append((crop, np.log(s[t + h] / v)))
    return pd.DataFrame(rows, columns=["crop", "dlog"])


def quantiles(ch, crop):
    """Quantiles of the log change for a crop; all crops pooled if the crop has < 30 changes."""
    x = ch.loc[ch.crop == crop, "dlog"]
    pooled = len(x) < 30
    if pooled:
        x = ch["dlog"]
    return x.quantile([0.025, 0.10, 0.90, 0.975]).values, pooled


def forecast(clean):
    ch = {h: log_changes(clean, h) for h in (1, 2)}
    rows = []
    for (state, name), d in clean.items():
        s = yields(d)
        crop, unit = Path(name).stem.split("_", 1)
        if s.empty:
            continue
        last_year, last = int(s.index.max()), float(s.iloc[-1])
        row = {"state": state, "unit": unit.replace("_", " "), "crop": crop, "last_year": last_year,
               "last_yield": last}
        for h in (1, 2):
            q, pooled = quantiles(ch[h], crop)
            row.update({f"year_t{h}": last_year + h, f"forecast_t{h}": last,
                        f"lo95_t{h}": last * np.exp(q[0]), f"lo80_t{h}": last * np.exp(q[1]),
                        f"hi80_t{h}": last * np.exp(q[2]), f"hi95_t{h}": last * np.exp(q[3]),
                        f"interval_pooled_t{h}": pooled})
        rows.append(row)
    return pd.DataFrame(rows)


def backtest(clean):
    """Coverage of the intervals over the last BACKTEST_ORIGINS origins: the quantiles of each
    origin T use only changes whose target year is <= T."""
    last = max(int(yields(d).index.max()) for d in clean.values() if not yields(d).empty)
    rows = []
    for h in (1, 2):
        for T in range(last - h - BACKTEST_ORIGINS + 1, last - h + 1):
            ch = log_changes(clean, h, max_target=T)
            for (state, name), d in clean.items():
                s = yields(d)
                crop = name.split("_", 1)[0]
                if T in s.index and (T + h) in s.index and len(ch):
                    q, _ = quantiles(ch, crop)
                    dl = np.log(s[T + h] / s[T])
                    rows.append({"crop": crop, "horizon": h, "origin": T,
                                 "in95": q[0] <= dl <= q[3], "in80": q[1] <= dl <= q[2],
                                 "abs_error": abs(s[T + h] - s[T])})
    bt = pd.DataFrame(rows)
    if bt.empty:
        return bt
    return bt.groupby(["crop", "horizon"]).agg(forecasts=("in95", "size"), coverage95=("in95", "mean"),
                                               coverage80=("in80", "mean"),
                                               persistence_mae=("abs_error", "mean")).reset_index()


# ---------------------------------------------------------------- 4. outlook
def outlook(clean_dir, states):
    for crop in sorted({p.stem.split("_", 1)[0] for p in clean_dir.glob("*/*.csv")}):
        if crop in AGRO_WINDOWS:
            continue
        print(f"  note: crop '{crop}' has no growing season in config/crop_seasons.csv; "
              "all 12 months are used for its climate normals (add a row to fix it)")
        AGRO_WINDOWS[crop] = {"season": range(1, 13)}
    raw = mo.load(clean_dir, states)
    ok = [r for r in raw if np.isfinite(r["yield"]).sum() >= MIN_YEARS_OUTLOOK]
    short = [r for r in raw if np.isfinite(r["yield"]).sum() < MIN_YEARS_OUTLOOK]
    base = pd.DataFrame([{k: r[k] for k in ["state", "municipality", "crop"] + mo.NORMAL_VARS} | mo.trajectory(r)
                         for r in ok])
    multi = base.groupby("crop").crop.transform("size") >= 3
    gaps = mo.analog_gaps(base[multi])
    out = base.merge(gaps, on=["state", "municipality", "crop"], how="left")
    short_rows = pd.DataFrame([{"state": r["state"], "municipality": r["municipality"], "crop": r["crop"],
                                "n_years": int(np.isfinite(r["yield"]).sum()),
                                "trajectory": "insufficient data"} for r in short])
    return pd.concat([out, short_rows], ignore_index=True).sort_values(["crop", "state", "municipality"])


# ---------------------------------------------------------------- 5. benchmark
def benchmark(clean, out_dir, workers):
    bdir = out_dir / "benchmark_data"
    n = 0
    for (state, name), d in clean.items():
        used = d[d.year >= FIRST_YEAR]
        consecutive = len(used) and used.year.max() - used.year.min() + 1 == len(used)
        if consecutive and len(used) >= MIN_YEARS_BENCHMARK:
            p = bdir / state / name
            p.parent.mkdir(parents=True, exist_ok=True)
            d.to_csv(p, index=False, encoding=ENC)
            n += 1
    states = sorted(p.name for p in bdir.iterdir()) if bdir.exists() else []
    if not n:
        return None, 0
    res = out_dir / "benchmark"
    cmd = [sys.executable, str(ROOT / "src" / "model_tabular.py"), "--data-dir", str(bdir), "--output-dir", str(res),
           "--pool", "crop_state", "--climate", "none", "--models", "zero", "trend", "ridge", "rf", "cbr",
           "--workers", str(workers), "--states", *states]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    rows = []
    for m in ["zero", "trend", "ridge", "rf", "cbr"]:
        s = pd.read_csv(res / m / "summary.csv")
        s["crop"] = s.town.str.removesuffix(".csv").str.split("_", n=2).str[1]
        for crop, g in [("all", s)] + list(s.groupby("crop")):
            rows.append({"model": "persistence" if m == "zero" else m, "crop": crop, "series": len(g),
                         "mae_t1": g.test_mae_t1.mean(), "mae_t2": g.test_mae_t2.mean(),
                         "ratio_t1": g.test_mae_t1.mean() / g.persistence_mae_t1.mean(),
                         "ratio_t2": g.test_mae_t2.mean() / g.persistence_mae_t2.mean(),
                         "beats_persistence_t1_pct": 100 * (g.test_mae_t1 < g.persistence_mae_t1).mean()})
    return pd.DataFrame(rows), n


# ---------------------------------------------------------------- report
def report(path, source, clean, issues, fc, bt, ol, bench, n_bench, previous):
    inv = pd.Series(source).value_counts()
    lines = [f"# Update report ({date.today().isoformat()})", "",
             f"Series read: {len(source)} (base {inv.get('base', 0)}, new {inv.get('new', 0)}, "
             f"updated {inv.get('updated', 0)}); passed validation: {len(clean)}.", ""]
    if len(issues):
        lines += ["## Validation", "", issues.groupby("level").size().to_string(), "",
                  "Details in `validation_issues.csv`. Errors must be fixed at the source (PIAS upload).", ""]
    lines += ["## Two-year outlook (persistence with empirical intervals)", "",
              "Persistence (next years' yield = last observed yield) was the most accurate forecast in the "
              "paper. Intervals are quantiles of past yield changes of the same crop.", ""]
    if len(bt):
        lines += ["Interval backtest (last 8 origins):", "", bt.round(3).to_string(index=False), ""]
    if len(ol):
        lines += ["## Trajectory", "", ol.groupby(["crop", "trajectory"]).size().unstack(fill_value=0).to_string(), ""]
        if previous is not None:
            m = ol.merge(previous[["state", "municipality", "crop", "trajectory"]],
                         on=["state", "municipality", "crop"], how="left", suffixes=("", "_previous"))
            changed = m[m.trajectory_previous.notna() & (m.trajectory != m.trajectory_previous)]
            lines += [f"Trajectory changed since the previous outlook: {len(changed)} series.", ""]
            if len(changed):
                lines += [changed[["state", "municipality", "crop", "trajectory_previous", "trajectory"]]
                          .to_string(index=False), ""]
    if bench is not None:
        allc = bench[bench.crop == "all"].set_index("model")
        best = allc.drop("persistence").ratio_t1.idxmin()
        r = allc.loc[best, "ratio_t1"]
        verdict = ("a model beats persistence by more than 5% at t+1: review it before using it" if r < 1 - TIE
                   else "the best model ties with persistence (within 5%): keep persistence" if r <= 1 + TIE
                   else "persistence is still the best forecast")
        lines += ["## Benchmark against persistence (strict protocol)", "",
                  f"Series with >= {MIN_YEARS_BENCHMARK} consecutive years: {n_bench}. Verdict: **{verdict}** "
                  f"(best model {best}, ratio t+1 {allc.loc[best, 'ratio_t1']:.2f}).", "",
                  bench[bench.crop == "all"].round(3).to_string(index=False), ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", nargs="+", default=["data/municipalities_joinWeather"],
                    help="Folders with <State>/<Crop>_<Unit>.csv; later folders update earlier ones")
    ap.add_argument("--output-dir", default=f"outputs/update_{date.today().isoformat()}")
    ap.add_argument("--benchmark", action="store_true", help="Also run the tabular benchmark against persistence")
    ap.add_argument("--previous", default=None, help="Previous outlook CSV, to report trajectory changes")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    template = pd.read_csv(next(Path(args.data_dir[0]).glob("*/*.csv")), encoding=ENC, nrows=1).columns.tolist()

    print("1-2. merge and validate")
    series, source = read_folders(args.data_dir)
    clean, issues = validate(series, template)
    issues.to_csv(out / "validation_issues.csv", index=False, encoding="utf-8-sig")
    write_clean(clean, out / "data")
    pd.DataFrame([{"state": k[0], "file": k[1], "source": v, "valid": k in clean} for k, v in source.items()]) \
        .to_csv(out / "series_inventory.csv", index=False, encoding="utf-8-sig")
    print(f"   {len(clean)} of {len(series)} series valid; {len(issues)} issues")

    print("3. persistence forecast with empirical intervals")
    fc = forecast(clean)
    fc.to_csv(out / "forecast.csv", index=False, encoding="utf-8-sig", float_format="%.4g")
    bt = backtest(clean)
    bt.to_csv(out / "interval_backtest.csv", index=False, float_format="%.4g")

    print("4. trajectory and yield gap")
    states = sorted(p.name for p in (out / "data").iterdir() if p.is_dir())
    ol = outlook(out / "data", states)
    ol.to_csv(out / "outlook.csv", index=False, encoding="utf-8-sig", float_format="%.4g")

    bench, n_bench = None, 0
    if args.benchmark:
        print("5. benchmark against persistence")
        bench, n_bench = benchmark(clean, out, args.workers)
        if bench is not None:
            bench.to_csv(out / "benchmark_summary.csv", index=False, float_format="%.4g")

    previous = pd.read_csv(args.previous, encoding="utf-8-sig") if args.previous else None
    report(out / "report.md", source, clean, issues, fc, bt, ol, bench, n_bench, previous)
    print(f"Done. Report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
