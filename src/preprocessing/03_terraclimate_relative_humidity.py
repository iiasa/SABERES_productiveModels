#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute Relative Humidity (RH%) per month for all CSVs in data/merged.

Rules:
- Use Tmax_m and tmin_m (m=1..12) to compute HR_m:
      es = 0.6108 * exp(17.27 * Tmax / (Tmax + 237.3))
      ea = 0.6108 * exp(17.27 * Tmin / (Tmin + 237.3))
      RH% = (ea / es) * 100
- Accept special case for month 1: tmin may be named "tmin" (no suffix).
- Append HR_1..HR_12 **after the last existing column** in each CSV, preserving original order.
- Overwrite the same file in place.

References:
- FAO-56 Penman–Monteith: https://www.fao.org/3/x0490e/x0490e00.htm
- Tetens (1930); Murray (1967).
"""

import os
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import numpy as np
import pandas as pd


class RHProcessor:
    def __init__(self, folder: Path):
        self.folder = Path(folder)

    # ---------- I/O ----------
    def load_csv(self, file_path: Path) -> pd.DataFrame:
        """Robust CSV reader (encoding + delimiter autodetect)."""
        last_err = None
        for enc in ("utf-8-sig", "latin-1", "cp1252"):
            try:
                return pd.read_csv(file_path, sep=None, engine="python", encoding=enc)
            except Exception as e:
                last_err = e
        raise last_err

    def save_csv(self, df: pd.DataFrame, file_path: Path) -> None:
        df.to_csv(file_path, index=False, encoding="utf-8")

    # ---------- Core RH computation ----------
    def compute_relative_humidity(self, tmax: pd.Series, tmin: pd.Series) -> pd.Series:
        """
        Computes Relative Humidity (RH%) using Tmax and Tmin (°C).
        es/ea via Tetens/Murray; FAO-56 context.
        """
        tmax_arr = pd.to_numeric(tmax, errors="coerce").to_numpy(copy=False)
        tmin_arr = pd.to_numeric(tmin, errors="coerce").to_numpy(copy=False)

        es = 0.6108 * np.exp((17.27 * tmax_arr) / (tmax_arr + 237.3))  # kPa
        ea = 0.6108 * np.exp((17.27 * tmin_arr) / (tmin_arr + 237.3))  # kPa

        with np.errstate(divide="ignore", invalid="ignore"):
            rh = (ea / es) * 100.0
        return pd.Series(rh, index=tmax.index, name="RH")

    # ---------- Column-resolution helpers ----------
    def _lower_map(self, columns: List[str]) -> Dict[str, str]:
        """lowercased name -> original name"""
        out: Dict[str, str] = {}
        for c in columns:
            lc = str(c).strip().lower()
            if lc not in out:
                out[lc] = c
        return out

    def _find_first(self, lower_map: Dict[str, str], candidates: List[str]) -> Optional[str]:
        """Return original name for first candidate that exists (case-insensitive)."""
        for cand in candidates:
            key = cand.strip().lower()
            if key in lower_map:
                return lower_map[key]
        return None

    def _resolve_tmax_tmin_cols(self, df: pd.DataFrame, m: int) -> Optional[Tuple[str, str]]:
        """
        Resolve (Tmax_m, tmin_m) for month m.
        Accepted, case-insensitive:
          Tmax: "Tmax_m" or "tmax_m"
          Tmin: "tmin_m" (and for m=1 also "tmin")
        """
        lm = self._lower_map(list(df.columns))
        tmax_col = self._find_first(lm, [f"Tmax_{m}", f"tmax_{m}"])
        tmin_candidates = [f"tmin_{m}"] if m != 1 else ["tmin_1", "tmin"]
        tmin_col = self._find_first(lm, tmin_candidates)
        if tmax_col is None or tmin_col is None:
            return None
        return (tmax_col, tmin_col)

    # ---------- Per-file processing ----------
    def add_HR_columns_at_end(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute HR_1..HR_12 and append these columns AFTER the last existing column.
        If HR_* columns already exist, drop them first so we can append fresh ones at the end.
        """
        # 1) Remember original column order (sans any existing HR_*).
        hr_names = [f"HR_{m}" for m in range(1, 13)]
        base_cols = [c for c in df.columns if str(c) not in hr_names]
        df = df[base_cols].copy()  # lock original order

        # 2) Compute each HR_m and append at the end.
        for m in range(1, 13):
            resolved = self._resolve_tmax_tmin_cols(df, m)
            out_col = f"HR_{m}"
            if resolved is None:
                # Missing Tmax_m or tmin_m → append NaNs
                df[out_col] = np.nan
                continue
            tmax_col, tmin_col = resolved
            rh = self.compute_relative_humidity(df[tmax_col], df[tmin_col])
            df[out_col] = rh.values  # assignment appends as new last column
        return df

    # ---------- Batch folder processing ----------
    def process_HR_all_csv_in_folder(self) -> None:
        """
        For every CSV in self.folder:
          - Load
          - Append HR_1..HR_12 at the end
          - Save back (overwrite same file)
        """
        if not self.folder.exists():
            raise FileNotFoundError(f"Folder not found: {self.folder}")

        files = sorted(p for p in self.folder.glob("*.csv") if p.is_file())
        if not files:
            print(f"No CSV files found in: {self.folder}")
            return

        processed = skipped = 0
        for fp in files:
            try:
                df = self.load_csv(fp)
                df = self.add_HR_columns_at_end(df)
                self.save_csv(df, fp)  # overwrite in place
                processed += 1
                print(f"✅ Processed: {fp.name}")
            except Exception as e:
                skipped += 1
                print(f"❌ Skipped {fp.name}: {e}")
        print(f"\nDone. Processed: {processed}, Skipped: {skipped}, Folder: {self.folder.resolve()}")


def main():
    # Your folder: 'data\\mer0ged'  (use Path for cross-platform)
    target_folder = Path("data/TerraClimate_Mex") / "merged"
    RHProcessor(target_folder).process_HR_all_csv_in_folder()


if __name__ == "__main__":
    main()
