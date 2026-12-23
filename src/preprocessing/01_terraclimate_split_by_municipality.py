#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create one CSV per register (Estado+Municipio) from 'evap 2000-2024.csv'.

ASSUMPTIONS (as requested):
- The input columns are ordered as:
    Estado, Municipio, <12 columns for 2000>, <12 columns for 2001>, ..., etc.
- We do NOT rely on any column name patterns; we use strict positional blocks of 12.
- The first year is 2000. The number of years = floor((num_columns_after_first_two)/12).

OUTPUT per file:
  Estado, Municipio, Year, 1, 2, ..., 12
  One row per Year. Months 1..12 are the monthly values for that year.

Adjust INPUT_CSV / OUTPUT_DIR if needed.
"""

import os
import re
import sys
import math
import pandas as pd
from typing import Optional, List

# === Paths (edit if needed) ===
INPUT_CSV  = r"data\TerraClimate_Mex\ws 2000-2024.csv"
OUTPUT_DIR = r"data\TerraClimate_Mex\ws 2000-2024"   # folder will be created if missing

# === Config ===
REQUIRED_COLS = ["Estado", "Municipio"]
START_YEAR = 2000
MONTH_COLS = [str(m) for m in range(1, 13)]  # "1".."12"


def read_csv_robust(path: str) -> pd.DataFrame:
    """Try a few encodings and auto-detect delimiter."""
    last_err: Optional[Exception] = None
    for enc in ("utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except Exception as e:
            last_err = e
    assert last_err is not None
    raise last_err


def sanitize_filename(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"[^\w\-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unknown"


def ensure_unique_path(base_path: str) -> str:
    """If base_path exists, append a counter to keep files unique."""
    if not os.path.exists(base_path):
        return base_path
    root, ext = os.path.splitext(base_path)
    i = 1
    while True:
        candidate = f"{root}__{i}{ext}"
        if not os.path.exists(candidate):
            return candidate
        i += 1


def main() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df = read_csv_robust(INPUT_CSV)

    # Validate required columns
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in input: {missing}")

    # Determine monthly blocks by position: after first two columns
    # We ignore headers and just slice by position.
    all_cols: List[str] = list(df.columns)
    if all_cols[0] != "Estado" or all_cols[1] != "Municipio":
        print("⚠️ Note: The first two columns are not exactly named 'Estado' and 'Municipio'. "
              "We will still use the first two columns as Estado/Municipio by position.",
              file=sys.stderr)

    # Positional monthly data starts at index 2
    total_after_two = len(all_cols) - 2
    if total_after_two < 12:
        raise RuntimeError("Not enough monthly columns after the first two columns.")

    years_count = total_after_two // 12
    if years_count * 12 != total_after_two:
        print(f"⚠️ Warning: Found {total_after_two} columns after the first two; "
              f"this is not a multiple of 12. Only the first {years_count * 12} "
              "columns will be used; the rest will be ignored.",
              file=sys.stderr)

    # Build year list (consecutive from START_YEAR)
    years = [START_YEAR + i for i in range(years_count)]

    created = 0

    for idx, row in df.iterrows():
        estado = row.iloc[0]  # first column by position
        municipio = row.iloc[1]  # second column by position

        out_rows = []
        # For each year block, slice the 12 month values by position
        for y_i, year in enumerate(years):
            start = 2 + y_i * 12
            end = start + 12
            months_slice = row.iloc[start:end]

            # Safety: pad/truncate to 12 entries
            months_vals = list(months_slice.values.tolist())[:12]
            if len(months_vals) < 12:
                months_vals += [None] * (12 - len(months_vals))

            out_row = {"Estado": estado, "Municipio": municipio, "Year": year}
            for m_idx, m in enumerate(MONTH_COLS):
                out_row[m] = months_vals[m_idx]
            out_rows.append(out_row)

        out_df = pd.DataFrame(out_rows, columns=["Estado", "Municipio", "Year"] + MONTH_COLS)

        # Write file (unique name per Estado+Municipio)
        fname = f"{sanitize_filename(estado)}__{sanitize_filename(municipio)}.csv"
        fpath = ensure_unique_path(os.path.join(OUTPUT_DIR, fname))
        out_df.to_csv(fpath, index=False, encoding="utf-8")
        created += 1

    print(f"✅ Done. Files created: {created}")
    if years:
        print(f"Years detected by position: {years[0]}..{years[-1]}")
    print(f"Output folder: {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("❌ Error:", e, file=sys.stderr)
        sys.exit(1)
