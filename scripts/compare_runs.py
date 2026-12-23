"""
Compare runs that use the strict evaluation (src/model_seq2seq.py --protocol strict and
src/model_pooled.py) on the same test years, against the persistence baseline.

Writes <out>/runs_by_crop.csv and <out>/runs_by_crop_state.csv and prints the overall
and per-crop tables (mean test MAE in t/ha, and the share of municipality x crop series
where the LSTM beats persistence).

Example:
    python scripts/compare_runs.py per_municipality=outputs/strict \\
        pooled_crop_state=outputs/pooled_crop_state pooled_crop=outputs/pooled_crop
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=folder pairs, each folder with a summary.csv")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    frames = []
    for spec in args.runs:
        name, folder = spec.split("=", 1)
        s = pd.read_csv(Path(folder) / "summary.csv")
        parts = s["town"].str.removesuffix(".csv").str.split("_", n=2)
        frames.append(pd.DataFrame({
            "run": name, "town": s["town"], "state": parts.str[0], "crop": parts.str[1],
            "mae_t1": s["test_mae_t1"], "mae_t2": s["test_mae_t2"],
            "persistence_t1": s["persistence_mae_t1"], "persistence_t2": s["persistence_mae_t2"],
            "coverage95_t1": s["test_coverage95_t1"], "coverage95_t2": s["test_coverage95_t2"],
            "beats_t1": s["test_mae_t1"] < s["persistence_mae_t1"],
            "beats_t2": s["test_mae_t2"] < s["persistence_mae_t2"],
        }))
    d = pd.concat(frames, ignore_index=True)
    n = d.groupby("run")["town"].nunique()
    if n.nunique() != 1:
        print(f"Warning: runs have different numbers of series: {n.to_dict()}")

    cols = ["mae_t1", "persistence_t1", "beats_t1", "mae_t2", "persistence_t2", "beats_t2",
            "coverage95_t1", "coverage95_t2"]
    order = [spec.split("=", 1)[0] for spec in args.runs]
    overall = d.groupby("run")[cols].mean().loc[order]
    by_crop = d.groupby(["crop", "run"])[cols].mean()
    by_crop_state = d.groupby(["crop", "state", "run"])[cols].mean()
    by_crop_state["series"] = d.groupby(["crop", "state", "run"]).size()

    out = Path(args.out)
    by_crop.to_csv(out / "runs_by_crop.csv")
    by_crop_state.to_csv(out / "runs_by_crop_state.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("Overall (mean over series; beats = share of series where LSTM MAE < persistence MAE)")
    print(overall.round(3).to_string(), "\n")
    print("Median MAE")
    print(d.groupby("run")[["mae_t1", "persistence_t1", "mae_t2", "persistence_t2"]].median().loc[order]
          .round(3).to_string(), "\n")
    print("By crop")
    print(by_crop.round(3).to_string())
    print(f"\nWritten: {out / 'runs_by_crop.csv'}, {out / 'runs_by_crop_state.csv'}")


if __name__ == "__main__":
    main()
