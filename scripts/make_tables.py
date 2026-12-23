"""
Paper tables from a model run (summary.csv + the input data).

Writes to <run>/tables/:
  forecasts_by_model.csv      one row per municipality x crop: last observed yield,
                              forecast for the next two years (published value, i.e. the
                              0.9 * last observed + 0.1 * model blend, and the model alone),
                              and, for the strict protocol, the test MAE of the LSTM and of
                              the persistence baseline for each horizon
  summary_by_crop.csv         the same, averaged per crop
  summary_by_crop_state.csv   the same, averaged per crop and state
  tables.xlsx                 the three tables as sheets (only if openpyxl is installed)

Yields in t/ha. Example:
    python scripts/make_tables.py --run outputs/strict
"""

import argparse
from pathlib import Path

import pandas as pd

CROP_NAMES = {"Cafe cereza": "Coffee (cherry)", "Calabacita": "Zucchini", "Frijol": "Beans",
              "Maiz grano": "Maize (grain)", "Trigo grano": "Wheat (grain)"}


def last_observation(data_dir: Path, town: str):
    state, file_name = town.split("_", 1)
    df = pd.read_csv(data_dir / state / file_name, encoding="windows-1252")
    return int(df["year"].iloc[-1]), float(df["rendimiento"].iloc[-1])


def predictions_long(run: Path, s: pd.DataFrame, data_dir: Path) -> pd.DataFrame:
    """Strict protocol: one row per state x municipality x crop x year, for the test years
    (observed yield, LSTM prediction, persistence) and the two forecast years."""
    rows = []
    for _, m in s.iterrows():
        state, file_name = m["town"].split("_", 1)
        crop, municipality = file_name.removesuffix(".csv").split("_", 1)
        data = pd.read_csv(data_dir / state / file_name, encoding="windows-1252")
        observed = dict(zip(data["year"], data["rendimiento"]))
        pred = pd.read_csv(run / "predictions" / m["predictions_file"], encoding="utf-8")
        for _, r in pred.iterrows():
            year, h = int(r["Year"]), int(r["Horizon"])
            base = {"State": state, "Municipality": municipality.replace("_", " "),
                    "Crop": CROP_NAMES.get(crop, crop), "Year": year, "Horizon": f"t+{h}",
                    "Forecast origin": year - h}
            if r["Sample"] < 9:  # test year
                rows.append({**base, "Type": "test", "Observed yield": r["Actual_Yield"],
                             "LSTM prediction": r["Predicted_Yield"], "LSTM sd": r["Std_Dev"],
                             "Persistence": observed[year - h], "Published forecast": None})
            else:  # forecast year: published value = 0.9 * last observed + 0.1 * LSTM
                rows.append({**base, "Type": "forecast", "Observed yield": None,
                             "LSTM prediction": m[f"forecast_t{h}_model"], "LSTM sd": r["Std_Dev"],
                             "Persistence": observed[year - h], "Published forecast": r["Predicted_Yield"]})
    df = pd.DataFrame(rows)
    return df.sort_values(["State", "Municipality", "Crop", "Type", "Year", "Horizon"],
                          key=lambda c: c.map({"test": 0, "forecast": 1}) if c.name == "Type" else c
                          ).reset_index(drop=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="outputs/strict", help="Output folder of a run (contains summary.csv)")
    p.add_argument("--data-dir", default="data/municipalities_joinWeather")
    args = p.parse_args()

    run, data_dir = Path(args.run), Path(args.data_dir)
    s = pd.read_csv(run / "summary.csv")
    strict = "test_mae_t1" in s.columns

    parts = s["town"].str.removesuffix(".csv").str.split("_", n=2)
    obs = [last_observation(data_dir, t) for t in s["town"]]
    last_year = obs[0][0]
    if any(y != last_year for y, _ in obs):
        raise SystemExit("Series do not all end in the same year")
    y1, y2 = last_year + 1, last_year + 2

    t = pd.DataFrame({
        "State": parts.str[0],
        "Crop": parts.str[1].map(lambda c: CROP_NAMES.get(c, c)),
        "Municipality": parts.str[2].str.replace("_", " "),
        f"Observed {last_year}": [v for _, v in obs],
        f"Forecast {y1}": s["forecast_t1"],
        f"Forecast {y2}": s["forecast_t2"],
    })
    if "forecast_t1_model" in s.columns:
        t[f"LSTM only {y1}"] = s["forecast_t1_model"]
        t[f"LSTM only {y2}"] = s["forecast_t2_model"]
    if strict:
        t["Test MAE LSTM t+1"] = s["test_mae_t1"]
        t["Test MAE LSTM t+2"] = s["test_mae_t2"]
        t["Test MAE persistence t+1"] = s["persistence_mae_t1"]
        t["Test MAE persistence t+2"] = s["persistence_mae_t2"]
    t = t.sort_values(["Crop", "State", "Municipality"]).reset_index(drop=True)

    value_cols = [c for c in t.columns if c not in ("State", "Crop", "Municipality")]

    def summarise(keys):
        g = t.groupby(keys)
        out = g[value_cols].mean()
        out.insert(0, "Models", g.size())
        if strict:
            for h in ("t+1", "t+2"):
                beats = t[f"Test MAE LSTM {h}"] < t[f"Test MAE persistence {h}"]
                out[f"LSTM beats persistence {h} (%)"] = 100 * beats.groupby([t[k] for k in keys]).mean()
        return out.reset_index()

    by_crop = summarise(["Crop"])
    by_crop_state = summarise(["Crop", "State"])

    out_dir = run / "tables"
    out_dir.mkdir(exist_ok=True)
    tables = {"forecasts_by_model": t, "summary_by_crop": by_crop, "summary_by_crop_state": by_crop_state}
    if strict:
        tables = {"predictions_by_year": predictions_long(run, s, data_dir), **tables}
    for name, df in tables.items():
        df.round(3).to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out_dir / "tables.xlsx") as xw:
            for name, df in tables.items():
                df.round(3).to_excel(xw, sheet_name=name[:31], index=False)
        xlsx = ", tables.xlsx"
    except ImportError:
        xlsx = " (tables.xlsx skipped: openpyxl not installed)"

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(by_crop.round(2).to_string(index=False))
    print(f"\nWritten to {out_dir}: " + ", ".join(f"{n}.csv" for n in tables) + xlsx)


if __name__ == "__main__":
    main()
