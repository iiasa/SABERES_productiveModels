# SABERES municipal crop yield and climate dataset (Mexico, 2000–2024)

## Summary

Annual crop production statistics for selected municipalities in nine Mexican
states, joined with monthly climate variables from TerraClimate, 2000–2024.
The dataset is the input of the yield forecasting benchmark, climate-sensitivity and
yield-gap analyses described in a paper in preparation for *Agriculture* (MDPI). The code is
available at https://github.com/iiasa/SABERES_productiveModels.

| | |
|---|---|
| Spatial unit | Municipality (INEGI municipal boundaries) |
| States | Campeche, Chiapas, Hidalgo, Jalisco, Michoacán, Oaxaca, Puebla, Tabasco, Tlaxcala |
| Crops | Cafe cereza (coffee cherry), Frijol (bean), Maiz grano (grain maize), Trigo grano (wheat), Calabacita (zucchini squash) |
| Period | 2000–2024, one row per year |
| Files | 168 CSV files, one per state × crop × municipality |
| Encoding | windows-1252 (cp1252) for compatibility with the model code |

## Folder structure

```
municipalities_joinWeather/
  <State>/<Crop>_<Municipality>.csv
inventory.csv      one row per file: state, crop, municipality, years, rows, SHA-256
SHA256SUMS.txt     checksums
README.md          this file
```

## Columns (128 per file)

| Column(s) | Description | Unit | Source |
|---|---|---|---|
| `Estado` | State name | – | – |
| `year` | Calendar year | – | – |
| `evap_1` … `evap_12` | Monthly vapour pressure, months 1–12 (the name is misleading: it matches TerraClimate `vap`, not aet or pet; see FINDINGS.md 6.7) | kPa | TerraClimate `vap` |
| `PDSI_1` … `PDSI_12` | Palmer Drought Severity Index | unitless | TerraClimate `pdsi` |
| `Precip_1` … `Precip_12` | Accumulated precipitation | mm | TerraClimate `ppt` |
| `Soil_1` … `Soil_12` | Soil moisture | mm | TerraClimate `soil` |
| `srad_1` … `srad_12` | Downward shortwave radiation | W/m² | TerraClimate `srad` |
| `Tmax_1` … `Tmax_12` | Mean maximum temperature | °C | TerraClimate `tmax` |
| `tmin`, `tmin_2` … `tmin_12` | Mean minimum temperature (**month 1 has no suffix**) | °C | TerraClimate `tmin` |
| `water_deficit_1` … `_12` | Climatic water deficit | mm | TerraClimate `def` |
| `ws_1` … `ws_12` | Wind speed | m/s | TerraClimate `ws` |
| `HR_1` … `HR_12` | Relative humidity (derived) | % | Derived: `100 · e°(Tmin) / e°(Tmax)`, Tetens/FAO-56 |
| `cultivo` | Crop name (SIACON) | – | SIACON |
| `cosechada` | Harvested area | ha | SIACON |
| `volumenproduccion` | Production | t | SIACON |
| `valorproduccion` | Production value | MXN (current) | SIACON |
| `rendimiento` | Yield (model target) = `volumenproduccion / cosechada`, recomputed for the municipality (see note below) | t/ha | SIACON |
| `preciomediorural` | Mean rural price = `valorproduccion / volumenproduccion`, recomputed (see note below) | MXN/t | SIACON |

**Note on yield and price.** SIACON reports each municipality and crop in several sub-records
(cycle: autumn-winter / spring-summer; water regime: irrigated / rainfed; variety). Areas,
production and value are summed over the sub-records; yield and price are then recomputed
from the sums. An earlier internal version of these files summed the sub-record yields and
prices, which inflated them (maize by a median factor of 2.1); that version was used in the
research runs before this release and must not be used.

Notes:
- Municipal climate values are the mean of the TerraClimate grid cells (version 1.0, 1/24°,
  about 4 km) of each municipal polygon, computed with the QGIS *Zonal statistics* tool
  (statistic: mean) on the yearly 12-band TerraClimate files (one band per month) downloaded
  from the Climatology Lab in October 2025. Municipal boundaries: INEGI, Marco Geoestadístico, most
  recent edition available in October 2025 (https://www.inegi.org.mx/temas/mg/). TerraClimate version 1.1 (1/30°, November 2026)
  gives somewhat different interannual anomalies; the analyses in the paper are robust to the
  version (rebuilt with `scripts/build_municipal_climate.py`; see `FINDINGS.md` 6.7).
- SIACON sub-records of the same year, municipality and crop were combined over production
  cycles (autumn-winter and spring-summer), water regimes (**irrigated and rainfed together**)
  and varieties. Yields therefore refer to the total harvested area of the crop.
- Years with no SIACON record for the crop have **0** in all SIACON columns (37 rows in 23
  series, almost all 2004–2011; most likely missing records rather than crop failures).
  The models use the years from 2004 on.

## Known issues

- The January column of minimum temperature is named `tmin`, not `tmin_1`.
- The `evap_*` columns hold vapour pressure (kPa, TerraClimate `vap`), not evaporation.
- `Campeche/Calabacita_Campeche.csv` has climate rows for 2005 and 2007 that differ from the
  other crop files of the same municipality (2007 repeats 2006). All other municipalities with
  several crops have identical climate across their files.
- Yield is per harvested area: area lost to drought or pests (*superficie siniestrada*) is
  not in the denominator.

## Processing

The scripts that produced these files are in the code repository under
`src/preprocessing/`, in this order:

1. `01_terraclimate_split_by_municipality.py`: one CSV per municipality and variable
2. `02_terraclimate_merge_variables.py`: merges all variables per municipality
3. `03_terraclimate_relative_humidity.py`: adds `HR_1..12`
4. `04_siacon_split_by_municipality.py`: splits the state SIACON export by municipality
5. `05_join_siacon_terraclimate.py`: joins climate and crop data by year

## Sources and licences

- **TerraClimate**: Abatzoglou, J.T., Dobrowski, S.Z., Parks, S.A., Hegewisch, K.C. (2018).
  TerraClimate, a high-resolution global dataset of monthly climate and climatic
  water balance from 1958–2015. *Scientific Data* 5, 170191.
  https://doi.org/10.1038/sdata.2017.191 (CC0).
- **SIACON / SIAP**: Servicio de Información Agroalimentaria y Pesquera (SIAP),
  Secretaría de Agricultura y Desarrollo Rural, México. Sistema de Información
  Agroalimentaria de Consulta (SIACON), municipal agricultural production closing
  (*cierre de la producción agrícola municipal*), years 2000–2024, exported on
  10 November 2025 (fields: sown, harvested and failed area, production, value, yield and
  rural price by cycle, water regime and variety), using the SIACON-NG desktop application
  distributed by SIAP: https://www.gob.mx/agricultura/dgsiap/documentos/siacon-ng-161430

SIAP production statistics are public open government data under the *Libre Uso MX* terms,
which allow their use, reuse and redistribution with attribution to the source (SIAP,
Secretaría de Agricultura y Desarrollo Rural). TerraClimate is CC0. This derived dataset is
released under **CC BY 4.0**.

## How to cite

Orduna Cabrera, F.; Rios Ochoa, A.; Frank, F. (2026). *SABERES municipal crop yield and climate dataset
(Mexico, 2000–2024)* (v1.0.0) [Data set]. Zenodo. https://doi.org/10.5281/zenodo.25590078

## Funding

SABERES project, funded by the International Climate Initiative (IKI), project number 22_II_180_MEX_A, “Land-use planning and financial innovation”.
