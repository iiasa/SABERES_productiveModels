"""Main paper table: test MAE by horizon for several runs, against persistence.

Each run is name=folder, where folder has a summary.csv from src/model_seq2seq.py
(--protocol strict or original), src/model_pooled.py or src/model_tabular.py (one
sub-folder per model). All strict runs share the test years 2022-2024 and the same
persistence baseline. Original-protocol runs only have a pooled test MAE (its test set
is noisy copies of training years, see FINDINGS.md section 2), reported in the t+1 column.

Writes <out>/main_table.csv (overall) and <out>/main_table_by_crop.csv.

Example:
    python scripts/main_table.py lstm=outputs/fix_strict ridge=outputs/fix_tabular_crop_state_origin/ridge \
        --out results/corrected
"""

import argparse
from pathlib import Path

import pandas as pd


def load(name, folder):
    s = pd.read_csv(Path(folder) / "summary.csv")
    parts = s["town"].str.removesuffix(".csv").str.split("_", n=2)
    s["state"], s["crop"] = parts.str[0], parts.str[1]
    s["run"] = name
    if "test_mae_t1" not in s:  # original protocol: one pooled metric
        s["test_mae_t1"], s["test_mae_t2"] = s["test_mae"], float("nan")
    return s


def table(df, by):
    g = df.groupby(by, sort=False)
    out = pd.DataFrame({
        "series": g.size(),
        "mae_t1": g["test_mae_t1"].mean(), "mae_t2": g["test_mae_t2"].mean(),
        "persistence_t1": g["persistence_mae_t1"].mean() if "persistence_mae_t1" in df else float("nan"),
        "persistence_t2": g["persistence_mae_t2"].mean() if "persistence_mae_t2" in df else float("nan"),
    })
    if "persistence_mae_t1" in df:
        beat = df.assign(b1=df["test_mae_t1"] < df["persistence_mae_t1"],
                         b2=df["test_mae_t2"] < df["persistence_mae_t2"]).groupby(by, sort=False)
        out["beats_persistence_t1_pct"] = 100 * beat["b1"].mean()
        out["beats_persistence_t2_pct"] = 100 * beat["b2"].mean()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", nargs="+", help="name=folder pairs, each folder with a summary.csv")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    df = pd.concat([load(*spec.split("=", 1)) for spec in args.runs], ignore_index=True)
    overall = table(df, ["run"])
    by_crop = table(df, ["crop", "run"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    overall.to_csv(out / "main_table.csv", float_format="%.4g")
    by_crop.to_csv(out / "main_table_by_crop.csv", float_format="%.4g")
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(overall.round(3).to_string())
        print()
        print(by_crop.round(3).to_string())


if __name__ == "__main__":
    main()
