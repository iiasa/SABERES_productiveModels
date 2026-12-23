"""Summarise the rolling-origin evaluation (scripts/run_rolling_origin.sh).

Each run folder <rolling-dir>/<family>/end<Y> holds one model fitted on the years <= Y and
evaluated on a single forecast from origin Y-2 (t+1 = Y-1, t+2 = Y). Seq2Seq folders have a
summary.csv; tabular folders have one <model>/summary.csv per model.

Per series, the MAE is the mean absolute error over all origins; the tables average it over
the series, as in scripts/main_table.py, and compare it with persistence (y of the origin).

Outputs in --out:
  rolling_table.csv          one row per model: MAE t+1 / t+2, ratio to persistence,
                             share of series that beat persistence, 95% coverage
  rolling_table_by_crop.csv  the same by crop
  rolling_by_origin.csv      MAE by origin year (is any year different?)

Usage:
    python scripts/rolling_origin.py --rolling-dir outputs/rolling --out results/corrected/rolling_origin
"""

import argparse
from pathlib import Path

import pandas as pd


def collect(rolling_dir: Path) -> pd.DataFrame:
    frames = []
    for fam in sorted(p for p in rolling_dir.iterdir() if p.is_dir()):
        for end in sorted(fam.glob("end*")):
            year = int(end.name[3:])
            files = [(fam.name, end / "summary.csv")] if (end / "summary.csv").exists() else \
                [(f"{fam.name}_{m.name}", m / "summary.csv") for m in sorted(end.iterdir())
                 if (m / "summary.csv").exists()]
            for name, f in files:
                s = pd.read_csv(f)
                s["run"], s["end_year"] = name, year
                frames.append(s)
    df = pd.concat(frames, ignore_index=True)
    parts = df["town"].str.removesuffix(".csv").str.split("_", n=2)
    df["crop"] = parts.str[1]
    return df


def table(df: pd.DataFrame, by: list) -> pd.DataFrame:
    # Per series: mean over origins; then mean over series
    per = df.groupby(by + ["town"]).agg(
        mae_t1=("test_mae_t1", "mean"), mae_t2=("test_mae_t2", "mean"),
        p_t1=("persistence_mae_t1", "mean"), p_t2=("persistence_mae_t2", "mean"),
        cov_t1=("test_coverage95_t1", "mean"), cov_t2=("test_coverage95_t2", "mean"),
        origins=("end_year", "nunique")).reset_index()
    per["b1"], per["b2"] = per.mae_t1 < per.p_t1, per.mae_t2 < per.p_t2
    g = per.groupby(by, sort=False)
    out = g.agg(series=("town", "size"), origins=("origins", "max"), mae_t1=("mae_t1", "mean"),
                mae_t2=("mae_t2", "mean"), persistence_t1=("p_t1", "mean"), persistence_t2=("p_t2", "mean"),
                beats_persistence_t1_pct=("b1", "mean"), beats_persistence_t2_pct=("b2", "mean"),
                coverage95_t1=("cov_t1", "mean"), coverage95_t2=("cov_t2", "mean"))
    out["ratio_t1"] = out.mae_t1 / out.persistence_t1
    out["ratio_t2"] = out.mae_t2 / out.persistence_t2
    for c in ("beats_persistence_t1_pct", "beats_persistence_t2_pct"):
        out[c] *= 100
    return out.reset_index()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rolling-dir", default="outputs/rolling")
    p.add_argument("--out", default="results/corrected/rolling_origin")
    args = p.parse_args()
    df = collect(Path(args.rolling_dir))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overall = table(df, ["run"]).sort_values("ratio_t1")
    overall.to_csv(out / "rolling_table.csv", index=False, float_format="%.4g")
    table(df, ["crop", "run"]).to_csv(out / "rolling_table_by_crop.csv", index=False, float_format="%.4g")
    by_origin = df.assign(origin=df.end_year - 2).groupby(["run", "origin"]).agg(
        mae_t1=("test_mae_t1", "mean"), mae_t2=("test_mae_t2", "mean"),
        persistence_t1=("persistence_mae_t1", "mean"), persistence_t2=("persistence_mae_t2", "mean")).reset_index()
    by_origin.to_csv(out / "rolling_by_origin.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(overall.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
