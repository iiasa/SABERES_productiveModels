# Configuration

## `crop_seasons.csv`: growing-season windows per crop

Used for the crop-season climate features (`src/model_tabular.py --climate agro`), the panel
regression (`scripts/panel_sensitivity.py`), the climate normals of the yield-gap analogs
(`scripts/municipal_outlook.py`) and the update pipeline (`scripts/update_pipeline.py`).

| Column | Meaning |
|---|---|
| `crop` | Crop name as in the data file names (`<Crop>_<Unit>.csv`), SIACON spelling. Matched without accents or case: `Café cereza` = `Cafe cereza`. |
| `window` | `season` (main growing season; required) or another window such as `flowering`. The order of the rows of a crop is the order of its features. |
| `first_month`, `last_month` | Months 1-12, within one calendar year (`first_month <= last_month`). |
| `status` | `paper`: used in the published results (do not change). `default - review`: first guess, to be checked with agronomists for the region. |
| `notes` | Cycle, region and caveats. |

Rules:
- To add a crop uploaded to PIAS, add at least its `season` row. A crop with no row still works:
  the pipeline uses the 12 months and prints a note.
- Windows cannot cross the new year. For an autumn-winter cycle (e.g. sown in November,
  harvested in March), use the months of the harvest year (e.g. 1-3) and say so in `notes`.
- The rows marked `paper` reproduce the results of the paper; changing them changes the results.
- One window per crop applies to all states. If a crop has different seasons in different
  regions or cycles, use separate crop names (e.g. `Sorgo grano OI`) in the uploaded files.
