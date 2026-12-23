# We'll load the shared CSV, infer the municipio column, split by unique municipio values,
# and save each subset to its own CSV named after the municipio.
import os
import re
import pandas as pd
from pathlib import Path

state = "Tabasco"
p = os.getcwd()
src_path = Path(f"/data/siacondb/saberesStates/{state}.csv")
src_path = f"{p}{src_path}"
out_dir = Path(f"/data/siacondb/saberesStates/municipalities/{state}//")
out_dir = f"{p}{out_dir}"


# Load CSV
df = pd.read_csv(src_path,encoding="windows-1252")

# Try to detect the municipio column (case-insensitive)
candidates_order = [
    "municipio",
    "nommunicipio",
    "nombre_municipio",
    "municipality",
    "mun",
]

lower_map = {c.lower(): c for c in df.columns}
municipio_col = None
for c in candidates_order:
    if c in lower_map:
        municipio_col = lower_map[c]
        break

# If not found, try any column containing "municip" substring
if municipio_col is None:
    for col in df.columns:
        if "municip" in col.lower():
            municipio_col = col
            break

if municipio_col is None:
    raise ValueError(
        f"Couldn't find a municipio column. Columns are: {list(df.columns)}"
    )

# Helper to sanitize filenames
def sanitize_filename(name: str) -> str:
    if pd.isna(name):
        name = "UNKNOWN"
    name = str(name).strip()
    name = re.sub(r"[\\/:*?\"<>|]+", "_", name)
    name = re.sub(r"\s+", "_", name)
    # Limit length to avoid filesystem issues
    return name[:120] if len(name) > 120 else name

created = []

# Group by municipio value and write files
for muni_value, sub in df.groupby(municipio_col, dropna=False):
    safe_name = sanitize_filename(muni_value)
    # Ensure non-empty filename
    if not safe_name:
        safe_name = "UNKNOWN"
    out_path = f"{out_dir}\\{safe_name}.csv"
    sub.to_csv(out_path, index=False, encoding="windows-1252")
#     created.append({"municipio": muni_value, "rows": len(sub), "file": str(out_path)})

# summary_df = pd.DataFrame(created).sort_values(by="municipio", key=lambda s: s.astype(str).str.lower())

# # Also, show a small sample preview of the base file and the first export for quick inspection.
# preview = {
#     "detected_municipio_column": municipio_col,
#     "total_rows_in_source": len(df),
#     "unique_municipios": summary_df.shape[0],
#     "first_export_path": created[0]["file"] if created else None,
#     "first_export_rows": created[0]["rows"] if created else 0,
# }
# preview
