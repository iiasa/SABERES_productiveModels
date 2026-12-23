"""Rebuild the municipal climate of the dataset from gridded TerraClimate, optionally
weighted by cropland area.

The climate in data/municipalities_joinWeather was aggregated upstream (outside this repo).
This script rebuilds it from the current TerraClimate (v1.1, 1/30 deg, THREDDS server of
the Northwest Knowledge Network) so that the aggregation is known and can be weighted:

  area      mean of the cells over the municipal polygon, weighted by the fraction of each
            cell inside the polygon
  cropland  same, times the cropland fraction of the cell (ESA WorldCover 2021, class 40,
            read at ~80 m). Shade coffee is mapped as tree cover by WorldCover, so for
            coffee this weighting does not target the crop.

Each output folder has the same CSVs as the input, with the 120 climate columns replaced
(years 2000-2024); yields and areas are copied unchanged, so every model script can run on
it with --data-dir. Column mapping (dataset -> TerraClimate): Precip ppt, Tmax tmax,
tmin tmin, Soil soil, PDSI PDSI, water_deficit def, srad srad, ws ws, evap vap (vapour
pressure, kPa: the dataset's "evap" matches vap, not aet or pet), HR from tmax and tmin
as in src/preprocessing/03_terraclimate_relative_humidity.py.

Sources (downloaded and cached under --geo-dir):
  municipal polygons  geoBoundaries MEX ADM2 (2012, World Bank / INEGI, CC BY 4.0)
  state polygons      geoBoundaries MEX ADM1 (to assign each municipality to its state)
  climate             TerraClimate, http://thredds.northwestknowledge.net:8080
  cropland            ESA WorldCover 2021 v200, s3 esa-worldcover (CC BY 4.0)

Usage:
    python scripts/build_municipal_climate.py --workers 4
"""

import argparse
import io
import os
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import requests
import xarray as xr
from rasterio.enums import Resampling
from rasterio.windows import from_bounds
from shapely.geometry import box

GB_API = "https://www.geoboundaries.org/api/current/gbOpen/MEX/{level}/"
TC_URL = ("http://thredds.northwestknowledge.net:8080/thredds/ncss/agg_terraclimate_{v}_1950_CurrentYear_GLOBE.nc"
          "?var={v}&north={n}&west={w}&east={e}&south={s}"
          "&time_start=2000-01-01T00:00:00Z&time_end=2024-12-31T00:00:00Z&accept=netcdf")
WC_URL = ("/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
          "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
WC_CROPLAND = 40
WC_DECIMATE = 8  # read WorldCover at ~80 m
YEARS = np.arange(2000, 2025)
# dataset variable -> TerraClimate variable
TC_VARS = {"evap": "vap", "PDSI": "PDSI", "Precip": "ppt", "Soil": "soil", "Tmax": "tmax",
           "tmin": "tmin", "srad": "srad", "water_deficit": "def", "ws": "ws"}
BUFFER = 0.05  # deg around the polygon bounds


def norm(s):
    s = unicodedata.normalize("NFKD", str(s).replace("_", " ")).encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def get(url, path, timeout=600, tries=4):
    if path.exists() and path.stat().st_size > 0:
        return path
    for k in range(tries):
        try:
            r = requests.get(url, timeout=timeout)
            r.raise_for_status()
            if not r.content:
                raise IOError("empty response")
            tmp = path.with_suffix(path.suffix + ".part")
            tmp.write_bytes(r.content)
            tmp.replace(path)
            return path
        except Exception as e:  # network hiccups: retry with backoff
            if k == tries - 1:
                raise RuntimeError(f"{url}: {e}")
            time.sleep(5 * (k + 1))


def municipalities(geo_dir, data_dir, states):
    """GeoDataFrame of the dataset's municipalities: state, town (file name part), geometry."""
    for level in ["ADM1", "ADM2"]:
        path = geo_dir / f"geoBoundaries-MEX-{level}.geojson"
        if not path.exists():
            url = requests.get(GB_API.format(level=level), timeout=60).json()["gjDownloadURL"]
            get(url, path)
    a2 = gpd.read_file(geo_dir / "geoBoundaries-MEX-ADM2.geojson")
    a1 = gpd.read_file(geo_dir / "geoBoundaries-MEX-ADM1.geojson")
    pts = a2.copy()
    pts["geometry"] = a2.representative_point()
    st = gpd.sjoin(pts, a1[["shapeName", "geometry"]].rename(columns={"shapeName": "st"}),
                   predicate="within")["st"]
    a2["key"] = st.reindex(a2.index).fillna("").map(lambda s: norm(s).split(" ")[0] if s else "") \
        + "|" + a2.shapeName.map(norm)
    rows = []
    for state in states:
        for town in sorted({f.stem.split("_", 1)[1] for f in (data_dir / state).glob("*.csv")}):
            key = norm(state).split(" ")[0] + "|" + norm(town)
            m = a2[a2.key == key]
            if len(m) != 1:
                raise SystemExit(f"{state}/{town}: {len(m)} polygons match")
            rows.append({"state": state, "town": town, "geometry": m.geometry.iloc[0]})
    return gpd.GeoDataFrame(rows, crs=a2.crs)


def climate_cube(state, town, poly, cache):
    """{TerraClimate var: (time, lat, lon) array}, lat, lon of the cells around the polygon."""
    w, s, e, n = poly.bounds
    out, lat, lon = {}, None, None
    for v in sorted(set(TC_VARS.values())):
        path = cache / f"{norm(state).replace(' ', '_')}__{norm(town).replace(' ', '_')}__{v}.nc"
        url = TC_URL.format(v=v, n=n + BUFFER, s=s - BUFFER, w=w - BUFFER, e=e + BUFFER)
        for attempt in range(5):
            get(url, path)
            with xr.open_dataset(path) as ds:
                da = ds[v].load() if v in ds else None
            # The server sometimes answers concurrent requests with another request's subset:
            # check that the file covers the box asked for, else download again.
            if da is not None and abs(float(da.lat.max()) - n) < 0.1 and abs(float(da.lat.min()) - s) < 0.1 \
                    and abs(float(da.lon.max()) - e) < 0.1 and abs(float(da.lon.min()) - w) < 0.1:
                break
            path.unlink()
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"{town} {v}: server keeps returning a wrong subset")
        if lat is None:
            lat, lon = da.lat.values, da.lon.values
        assert np.allclose(da.lat.values, lat) and np.allclose(da.lon.values, lon)
        assert len(da.time) == 12 * len(YEARS), f"{town} {v}: {len(da.time)} months"
        out[v] = da.values.astype(float)
    return out, lat, lon


def area_fraction(poly, lat, lon):
    res_y, res_x = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    frac = np.zeros((len(lat), len(lon)))
    for i, y in enumerate(lat):
        for j, x in enumerate(lon):
            cell = box(x - res_x / 2, y - res_y / 2, x + res_x / 2, y + res_y / 2)
            if poly.intersects(cell):
                frac[i, j] = poly.intersection(cell).area / cell.area
    return frac


def cropland_fraction(lat, lon):
    """Fraction of WorldCover cropland in each TerraClimate cell."""
    res_y, res_x = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
    south, north = lat.min() - res_y / 2, lat.max() + res_y / 2
    west, east = lon.min() - res_x / 2, lon.max() + res_x / 2
    crop, total = np.zeros((len(lat), len(lon))), np.zeros((len(lat), len(lon)))
    for tlat in range(int(np.floor(south / 3) * 3), int(np.floor(north / 3) * 3) + 1, 3):
        for tlon in range(int(np.floor(west / 3) * 3), int(np.floor(east / 3) * 3) + 1, 3):
            tile = f"{'N' if tlat >= 0 else 'S'}{abs(tlat):02d}{'E' if tlon >= 0 else 'W'}{abs(tlon):03d}"
            b = (max(west, tlon), max(south, tlat), min(east, tlon + 3), min(north, tlat + 3))
            if b[0] >= b[2] or b[1] >= b[3]:
                continue
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="4",
                              GDAL_HTTP_RETRY_DELAY="5"):
                with rasterio.open(WC_URL.format(tile=tile)) as src:
                    win = from_bounds(*b, transform=src.transform).round_offsets().round_lengths()
                    h, w = max(1, int(win.height // WC_DECIMATE)), max(1, int(win.width // WC_DECIMATE))
                    a = src.read(1, window=win, out_shape=(h, w), resampling=Resampling.nearest)
                    tr = src.window_transform(win) * rasterio.Affine.scale(win.width / w, win.height / h)
            cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
            xs, ys = tr * (cols, rows)
            ci = np.rint((lat[0] - ys) / res_y).astype(int) if lat[0] > lat[-1] else np.rint((ys - lat[0]) / res_y).astype(int)
            cj = np.rint((xs - lon[0]) / res_x).astype(int)
            ok = (ci >= 0) & (ci < len(lat)) & (cj >= 0) & (cj < len(lon)) & (a > 0)
            np.add.at(total, (ci[ok], cj[ok]), 1)
            np.add.at(crop, (ci[ok], cj[ok]), (a[ok] == WC_CROPLAND).astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, crop / total, 0.0)


def weighted_monthly(cube, weights):
    """(25, 12) weighted mean per dataset variable, NaN cells (sea) excluded."""
    out = {}
    for col, v in TC_VARS.items():
        x = cube[v]
        wv = np.where(np.isnan(x), 0.0, weights[None])
        out[col] = (np.nansum(x * wv, axis=(1, 2)) / wv.sum(axis=(1, 2))).reshape(len(YEARS), 12)
    tmax, tmin = out["Tmax"], out["tmin"]  # HR as in preprocessing/03 (Tetens, tmin as dew point)
    es = 0.6108 * np.exp(17.27 * tmax / (tmax + 237.3))
    ea = 0.6108 * np.exp(17.27 * tmin / (tmin + 237.3))
    out["HR"] = ea / es * 100.0
    return out


def process(row, args):
    cube, lat, lon = climate_cube(row.state, row.town, row.geometry, args.cache)
    area = area_fraction(row.geometry, lat, lon)
    crop = cropland_fraction(lat, lon) if "cropland" in args.weightings else None
    result = {"area": weighted_monthly(cube, area)}
    info = {"state": row.state, "town": row.town, "cells": int((area > 0).sum()),
            "area_km2_approx": float(area.sum() * (111.32 / 30) ** 2 * np.cos(np.radians(lat.mean())))}
    if crop is not None:
        wc = area * crop
        info["cropland_share"] = float(wc.sum() / area.sum())
        if wc.sum() > 0:
            result["cropland"] = weighted_monthly(cube, wc)
        else:  # no mapped cropland: fall back to the area mean
            result["cropland"] = result["area"]
            info["cropland_fallback"] = True
    print(f"  {row.state}/{row.town}: {info['cells']} cells"
          + (f", cropland {100 * info.get('cropland_share', 0):.1f}%" if crop is not None else ""), flush=True)
    return row.state, row.town, result, info


def write_dataset(data_dir, out_dir, state, town, monthly):
    for f in (data_dir / state).glob(f"*_{town}.csv"):
        if f.stem.split("_", 1)[1] != town:
            continue
        df = pd.read_csv(f, encoding="windows-1252")
        rows = df["year"].isin(YEARS).values
        yi = (df.loc[rows, "year"].values - YEARS[0]).astype(int)
        for var, arr in monthly.items():
            for m in range(1, 13):
                col = "tmin" if var == "tmin" and m == 1 else f"{var}_{m}"
                df.loc[rows, col] = arr[yi, m - 1]
        if (~rows).any():  # years outside 2000-2024: no rebuilt climate
            df.loc[~rows, [c for c in df.columns if c.split("_")[0] in set(monthly) | {"tmin"}]] = np.nan
        (out_dir / state).mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / state / f.name, index=False, encoding="windows-1252")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default="data/municipalities_joinWeather")
    ap.add_argument("--geo-dir", default="data/geo")
    ap.add_argument("--out-prefix", default="data/municipalities_joinWeather_tc11")
    ap.add_argument("--weightings", nargs="+", default=["area", "cropland"], choices=["area", "cropland"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--towns", nargs="*", help="limit to these towns (file-name form)")
    args = ap.parse_args()
    data_dir, geo_dir = Path(args.data_dir), Path(args.geo_dir)
    args.cache = geo_dir / "terraclimate"
    args.cache.mkdir(parents=True, exist_ok=True)
    states = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    munis = municipalities(geo_dir, data_dir, states)
    if args.towns:
        munis = munis[munis.town.isin(args.towns)]
    print(f"{len(munis)} municipalities")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda r: process(r, args), munis.itertuples()))
    infos = []
    for state, town, result, info in results:
        infos.append(info)
        for name in args.weightings:
            write_dataset(data_dir, Path(f"{args.out_prefix}_{name}"), state, town, result[name])
    pd.DataFrame(infos).to_csv(geo_dir / "municipal_weights_summary.csv", index=False)
    print(f"Done: {', '.join(f'{args.out_prefix}_{w}' for w in args.weightings)}")


if __name__ == "__main__":
    os.environ.setdefault("GDAL_HTTP_TIMEOUT", "120")
    main()
