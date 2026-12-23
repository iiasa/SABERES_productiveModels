"""
Compare the original and strict protocols from their summary.csv files.

Writes <out>/comparison_by_model.csv and <out>/comparison_by_crop_state.csv and
prints the overall and per-crop tables. For strict, the LSTM test error is
compared with the persistence baseline (last observed yield used for t+1 and t+2).

Example:
    python scripts/compare_protocols.py --original outputs/original --strict outputs/strict
"""

import argparse
from pathlib import Path

import pandas as pd


def load(folder: Path) -> pd.DataFrame:
    df = pd.read_csv(folder / "summary.csv")
    parts = df["town"].str.removesuffix(".csv").str.split("_", n=2)
    df["state"], df["crop"], df["municipality"] = parts.str[0], parts.str[1], parts.str[2]
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--original", default="outputs/original")
    p.add_argument("--strict", default="outputs/strict")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()

    o, s = load(Path(args.original)), load(Path(args.strict))
    keys = ["town", "state", "crop", "municipality"]
    m = o[keys + ["test_mae", "test_rmse", "test_coverage95", "forecast_t1", "forecast_t2"]].merge(
        s[keys + ["test_mae_t1", "test_mae_t2", "test_rmse_t1", "test_rmse_t2",
                  "test_coverage95_t1", "test_coverage95_t2",
                  "persistence_mae_t1", "persistence_mae_t2",
                  "forecast_t1", "forecast_t2", "forecast_t1_model", "forecast_t2_model"]],
        on=keys, suffixes=("_original", "_strict"))
    m = m.rename(columns={"test_mae": "orig_test_mae", "test_rmse": "orig_test_rmse",
                          "test_coverage95": "orig_test_coverage95"})
    for h in ("t1", "t2"):
        m[f"strict_beats_persistence_{h}"] = m[f"test_mae_{h}"] < m[f"persistence_mae_{h}"]

    out = Path(args.out)
    m.to_csv(out / "comparison_by_model.csv", index=False)

    cols = ["orig_test_mae", "orig_test_coverage95",
            "test_mae_t1", "persistence_mae_t1", "test_mae_t2", "persistence_mae_t2",
            "test_coverage95_t1", "test_coverage95_t2",
            "strict_beats_persistence_t1", "strict_beats_persistence_t2"]
    by_cs = m.groupby(["crop", "state"])[cols].mean().assign(n_models=m.groupby(["crop", "state"]).size())
    by_cs.to_csv(out / "comparison_by_crop_state.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"Models: {len(m)}  (original {len(o)}, strict {len(s)})\n")
    print("Overall (mean over models; 'beats' = share of models where strict LSTM MAE < persistence MAE)")
    print(m[cols].mean().round(3).to_string(), "\n")
    print("Median over models")
    print(m[cols[:-2]].median().round(3).to_string(), "\n")
    print("By crop")
    print(m.groupby("crop")[cols].mean().assign(n=m.groupby("crop").size()).round(3).to_string())
    print(f"\nWritten: {out / 'comparison_by_model.csv'}, {out / 'comparison_by_crop_state.csv'}")


if __name__ == "__main__":
    main()
