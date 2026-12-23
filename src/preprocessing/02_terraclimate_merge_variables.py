#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Merge TerraClimate_Mex files across multiple variable folders by filename.

For each filename found in ALL listed subfolders, read the CSV from each folder,
rename the month columns 1..12 with a variable-specific prefix, then merge
horizontally on ['Estado', 'Municipio', 'Year'] and save to 'merged' folder
using the same filename.

Assumptions:
- Each CSV has columns: Estado, Municipio, Year, and monthly columns labeled 1..12
  (either as strings "1".."12" or numerics 1..12).
- Delimiter may vary; encoding may vary.

Adjust BASE_DIR if needed.
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Set
import pandas as pd

# -------- CONFIG --------
BASE_DIR = Path("data") / "TerraClimate_Mex"

SUBFOLDERS = [
    "evaporation",
    "PDSI 2000-2024",
    "Precipitation 2000-2024",
    "Soil 2000-2024",
    "srad 2000-2024",
    "Tmax 2000-2024",
    "tmin 2000-2024",
    "water_deficit 2000-2024",
    "ws 2000-2024",
]

# Mapping of subfolder → month prefix rule (1..12)
# NOTE: 'tmin' follows your exact specification: month 1 -> 'tmin' (no suffix),
#       months 2..12 -> 'tmin_2'..'tmin_12'
PREFIX_MAP: Dict[str, List[str]] = {}

def _make_prefixes(base: str, special_first: bool = False) -> List[str]:
    if special_first:
        # month 1 = base (no _1), months 2..12 = base_2..base_12
        return [base] + [f"{base}_{m}" for m in range(2, 13)]
    else:
        return [f"{base}_{m}" for m in range(1, 13)]

PREFIX_MAP["evaporation"]              = _make_prefixes("evap")
PREFIX_MAP["PDSI 2000-2024"]           = _make_prefixes("PDSI")
PREFIX_MAP["Precipitation 2000-2024"]  = _make_prefixes("Precip")
PREFIX_MAP["Soil 2000-2024"]           = _make_prefixes("Soil")
PREFIX_MAP["srad 2000-2024"]           = _make_prefixes("srad")
PREFIX_MAP["Tmax 2000-2024"]           = _make_prefixes("Tmax")
PREFIX_MAP["tmin 2000-2024"]           = _make_prefixes("tmin", special_first=True)  # per your spec
PREFIX_MAP["water_deficit 2000-2024"]  = _make_prefixes("water_deficit")
PREFIX_MAP["ws 2000-2024"]             = _make_prefixes("ws")

KEYS = ["Estado", "Municipio", "Year"]
MERGED_DIR = BASE_DIR / "merged"
# ------------------------


def read_csv_robust(path: Path) -> pd.DataFrame:
    """Read CSV trying common encodings and autodetect delimiter."""
    last_err = None
    for enc in ("utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(path, sep=None, engine="python", encoding=enc)
        except Exception as e:
            last_err = e
    raise last_err


def detect_month_columns(df: pd.DataFrame) -> List[str]:
    """Return the list of 12 month columns (as strings '1'..'12' if present).
    Accept both numeric 1..12 and string '1'..'12'. Preserve original column labels for renaming."""
    cols = list(df.columns)
    # Identify candidates by exact match to 1..12, accepting ints or strings
    month_map = {}
    for col in cols:
        label = str(col).strip()
        if label.isdigit():
            val = int(label)
            if 1 <= val <= 12:
                month_map[val] = col  # original label
    # If not found as strings, try numeric columns (rare case)
    if len(month_map) < 12:
        # Sometimes columns might be ints already
        for m in range(1, 13):
            if m in df.columns and m not in month_map:
                month_map[m] = m
    # Ensure we have all 12
    if len(month_map) != 12:
        raise ValueError(
            f"Could not detect 12 month columns (1..12). Detected: {sorted(month_map.keys())}"
        )
    return [month_map[m] for m in range(1, 13)]  # in order


def rename_months(df: pd.DataFrame, subfolder: str) -> pd.DataFrame:
    """Rename month columns 1..12 with the prefix rules for the given subfolder."""
    if subfolder not in PREFIX_MAP:
        raise KeyError(f"No prefix map defined for subfolder '{subfolder}'")
    new_labels = PREFIX_MAP[subfolder]  # length 12
    months = detect_month_columns(df)

    rename_dict = {months[i]: new_labels[i] for i in range(12)}
    # Ensure keys exist
    for k in KEYS:
        if k not in df.columns:
            raise KeyError(f"Key column '{k}' not found in file for '{subfolder}'")

    # Do not touch key columns; rename only months
    df_renamed = df.rename(columns=rename_dict)
    # Keep key columns first, then all others (with new names)
    ordered_cols = KEYS + [c for c in df_renamed.columns if c not in KEYS]
    return df_renamed[ordered_cols]


def filenames_in_folder(folder: Path) -> Set[str]:
    if not folder.exists():
        return set()
    return {p.name for p in folder.glob("*.csv") if p.is_file()}


def main():
    # Validate folders
    sub_paths = [BASE_DIR / s for s in SUBFOLDERS]
    missing = [str(p) for p in sub_paths if not p.exists()]
    if missing:
        print("⚠️ Warning: These subfolders do not exist:", *missing, sep="\n  ")
    # Compute intersection of filenames across all existing subfolders
    existing_subs = [p for p in sub_paths if p.exists()]
    if not existing_subs:
        print("❌ No existing subfolders found. Check BASE_DIR and SUBFOLDERS.", file=sys.stderr)
        sys.exit(1)

    filename_sets = [filenames_in_folder(p) for p in existing_subs]
    common_names = set.intersection(*filename_sets) if filename_sets else set()

    if not common_names:
        print("⚠️ No common filenames across the listed subfolders.", file=sys.stderr)
        sys.exit(0)

    MERGED_DIR.mkdir(parents=True, exist_ok=True)
    processed = 0
    skipped = 0

    for name in sorted(common_names):
        try:
            # Load, rename, then merge across all subfolders (only those that exist)
            dfs = []
            for sub, sub_path in zip(SUBFOLDERS, sub_paths):
                if not sub_path.exists():
                    continue
                file_path = sub_path / name
                if not file_path.exists():
                    # Must be in ALL to be processed — but common_names already ensures this.
                    continue
                df = read_csv_robust(file_path)
                df = rename_months(df, sub)
                dfs.append(df)

            if len(dfs) != len(existing_subs):
                # Safety check: if some existing folder didn't produce a df, skip
                print(f"Skipping '{name}': not found in one or more existing subfolders.", file=sys.stderr)
                skipped += 1
                continue

            # Merge sequentially on KEYS; use inner join to ensure alignment
            merged = dfs[0]
            for other in dfs[1:]:
                merged = merged.merge(other, on=KEYS, how="inner", validate="one_to_one")

            out_path = MERGED_DIR / name
            merged.to_csv(out_path, index=False, encoding="utf-8")
            processed += 1
            print(f"✅ Merged: {name} -> {out_path}")
        except Exception as e:
            print(f"❌ Error processing '{name}': {e}", file=sys.stderr)
            skipped += 1

    print(f"\nDone. Processed: {processed}, Skipped: {skipped}")
    print(f"Output folder: {MERGED_DIR.resolve()}")

if __name__ == "__main__":
    main()
