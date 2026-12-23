"""
Build the Zenodo dataset package from the research repository.

Copies only the files the model uses (<State>/<crop>_<municipality>.csv, top level
of each state folder; sub-folders such as No/ and reports/ are excluded), adds the
data card (dataset/README.md), a file inventory and SHA-256 checksums, and zips it.

Yield and price are recomputed: the research-repo join
(src/preprocessing/05_join_siacon_terraclimate.py, before the fix) summed `rendimiento` and
`preciomediorural` over the SIACON sub-records of a municipality (cycle x water regime x
variety) instead of recomputing them. Here:
    rendimiento      = volumenproduccion / cosechada   (0 when cosechada is 0)
    preciomediorural = valorproduccion / volumenproduccion   (0 when volumenproduccion is 0)
All other columns are copied unchanged.

    python dataset/build_zip.py --source ../SABERES_LSTMa/data/siacondb/saberesStates/municipalities_joinWeather --version 1.0.0

Output: dataset/dist/SABERES_municipal_yield_climate_v<version>.zip  (git-ignored)
"""

import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STATES = ["Campeche", "Chiapas", "Hidalgo", "Jalisco", "Michoacán",
          "Oaxaca", "Puebla", "Tabasco", "Tlaxcala"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fix_yield_price(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute municipal yield and price from the summed quantities."""
    df = df.copy()
    area, vol, val = (df[c].astype(float) for c in ("cosechada", "volumenproduccion", "valorproduccion"))
    df["rendimiento"] = (vol / area).where(area > 0, 0.0).round(4)
    df["preciomediorural"] = (val / vol).where(vol > 0, 0.0).round(2)
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="municipalities_joinWeather folder of the research repo")
    p.add_argument("--version", default="1.0.0")
    args = p.parse_args()

    src = Path(args.source)
    name = f"SABERES_municipal_yield_climate_v{args.version}"
    stage = HERE / "dist" / name
    if stage.exists():
        shutil.rmtree(stage)
    data_root = stage / "municipalities_joinWeather"

    rows = []
    for state in STATES:
        files = sorted((src / state).glob("*.csv"))
        (data_root / state).mkdir(parents=True, exist_ok=True)
        for f in files:
            dst = data_root / state / f.name
            df = fix_yield_price(pd.read_csv(f, encoding="windows-1252"))
            df.to_csv(dst, index=False, encoding="windows-1252")
            crop, municipality = f.stem.split("_", 1)
            rows.append({
                "path": f"municipalities_joinWeather/{state}/{f.name}",
                "state": state, "crop": crop, "municipality": municipality.replace("_", " "),
                "first_year": int(df["year"].min()), "last_year": int(df["year"].max()),
                "n_rows": len(df), "n_columns": df.shape[1],
                "years_with_harvest": int((df["cosechada"] > 0).sum()),
                "sha256": sha256(dst),
            })

    inventory = pd.DataFrame(rows)
    inventory.to_csv(stage / "inventory.csv", index=False, encoding="utf-8")
    with open(stage / "SHA256SUMS.txt", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(f"{r['sha256']}  {r['path']}\n")
    shutil.copy2(HERE / "README.md", stage / "README.md")

    zip_path = HERE / "dist" / f"{name}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(stage.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(stage.parent))

    print(f"{len(rows)} CSV files, {inventory['state'].nunique()} states, crops: "
          f"{inventory.groupby('crop').size().to_dict()}")
    print(f"Zip: {zip_path}  ({zip_path.stat().st_size / 1e6:.1f} MB)  sha256={sha256(zip_path)}")


if __name__ == "__main__":
    main()
