"""Bring the inputs up to date, month by month, after the published 2001-2024 record.

For every month from January 2025 that is complete in all three live sources, the same quantities
as in the original export are computed for each 0.25-degree vegetated cell:

  vegetation  MODIS MOD13A3 NDVI over vegetated pixels, and the QA-screened MOD13Q1 NDVI with the
              share of good pixels (as in notebooks/earth_engine_export_025.ipynb)
  rainfall    CHIRPS pentads summed over the month
  climate     ERA5-Land monthly mean, minimum and maximum 2 m temperature, soil moisture 0-7 and
              7-28 cm (TerraClimate, used in the main run, is published once a year and cannot serve)

GRACE/GRACE-FO storage comes from the JPL RL06.3 CRI mascons at NASA PO.DAAC: Earth Engine's copy
stops in September 2024. It is averaged over each 1-degree cell, as in the original export, and
every 0.25-degree cell takes the value of the 1-degree cell that contains it. The whole record,
2002 onwards, is kept from this one release (data/live/grace_podaac_1deg.parquet), so that the
operational forecast never mixes two versions of the product.

New months are appended to data/live/. The published record in data/ is never modified.

    python scripts/live_data.py                 update to the latest complete month
    python scripts/live_data.py --verify 2024-06   recompute a month already in the record and
                                                compare (outputs/tables/live_extraction_check.csv)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
DATA, LIVE, TAB = ROOT / "data", ROOT / "data" / "live", ROOT / "outputs" / "tables"
START = pd.Timestamp("2025-01-01")
GRID_COLS = ["ndvi", "rainfall", "e_t", "e_tmin", "e_tmax", "e_sm1", "e_sm2", "ndvi_qa", "good_share"]
CHUNK = 2500   # Earth Engine returns at most 5,000 features per request


# ----------------------------------------------------------------------------- Earth Engine

def ee_setup():
    import ee
    from check_inputs import connect
    connect()
    lcc = ee.ImageCollection("MODIS/061/MCD12C1").filterDate("2015-01-01", "2016-01-01").first().select("Majority_Land_Cover_Type_1")
    lc = ee.ImageCollection("MODIS/061/MCD12Q1").filterDate("2015-01-01", "2016-01-01").first().select("LC_Type1")
    return {"ee": ee,
            "vegetated": lcc.gte(1).And(lcc.lte(12)).Or(lcc.eq(14)),
            "veg_500m": lc.gte(1).And(lc.lte(12)).Or(lc.eq(14)),
            "mod13a3": ee.ImageCollection("MODIS/061/MOD13A3").select("NDVI"),
            "mod13q1": ee.ImageCollection("MODIS/061/MOD13Q1"),
            "rain": ee.ImageCollection("UCSB-CHG/CHIRPS/PENTAD").select("precipitation"),
            "era": ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")}


def cell_table() -> pd.DataFrame:
    """The vegetated 0.25-degree cells that carry the monthly record, with their centres."""
    ids = pd.read_parquet(DATA / "mena_monthly_grid_2001_2024.parquet", columns=["cell_id"]).cell_id.unique()
    cells = pd.read_csv(DATA / "mena_cells.csv")
    return cells[cells.cell_id.isin(ids)][["cell_id", "lon", "lat"]].reset_index(drop=True)


def features(E, cells: pd.DataFrame):
    ee = E["ee"]
    feats = [ee.Feature(ee.Geometry.Rectangle([r.lon - 0.125, r.lat - 0.125, r.lon + 0.125, r.lat + 0.125], "EPSG:4326", False),
                        {"cell_id": int(r.cell_id)}) for r in cells.itertuples()]
    return [ee.FeatureCollection(feats[i:i + CHUNK]) for i in range(0, len(feats), CHUNK)]


def month_images(E, month: pd.Timestamp):
    ee = E["ee"]
    s = ee.Date(month.strftime("%Y-%m-%d")); e = s.advance(1, "month")
    q1 = E["mod13q1"].filterDate(s, e)
    good = q1.map(lambda i: i.select("SummaryQA").lte(1))
    nd = q1.map(lambda i: i.select("NDVI").multiply(1e-4).updateMask(i.select("SummaryQA").lte(1))).mean()
    era = E["era"].filterDate(s, e).first()
    veg = ee.Image.cat([E["mod13a3"].filterDate(s, e).mean().multiply(1e-4).updateMask(E["vegetated"]).rename("ndvi"),
                        E["rain"].filterDate(s, e).sum().rename("rainfall")])
    qa = ee.Image.cat([nd.updateMask(E["veg_500m"]).rename("ndvi_qa"), good.mean().updateMask(E["veg_500m"]).rename("good_share")])
    clim = ee.Image.cat([era.select("temperature_2m").subtract(273.15).rename("e_t"),
                         era.select("temperature_2m_min").subtract(273.15).rename("e_tmin"),
                         era.select("temperature_2m_max").subtract(273.15).rename("e_tmax"),
                         era.select("volumetric_soil_water_layer_1").rename("e_sm1"),
                         era.select("volumetric_soil_water_layer_2").rename("e_sm2")])
    return [(veg, 1000), (qa, 1000), (clim, 11132)]


def extract_month(E, fcs, month: pd.Timestamp) -> pd.DataFrame:
    parts = []
    for img, scale in month_images(E, month):
        rows = []
        for fc in fcs:
            got = img.reduceRegions(fc, E["ee"].Reducer.mean(), scale, tileScale=4).getInfo()["features"]
            rows += [f["properties"] for f in got]
        parts.append(pd.DataFrame(rows).set_index("cell_id"))
    out = pd.concat(parts, axis=1).reset_index()
    out["date"] = month
    return out.reindex(columns=["cell_id", "date"] + GRID_COLS)


def complete_months(E) -> list[pd.Timestamp]:
    """Months from START that every source covers in full."""
    def last(col):
        return pd.Timestamp(col.aggregate_max("system:time_start").getInfo(), unit="ms")
    ndvi, era = last(E["mod13a3"]), last(E["era"])
    rain = last(E["rain"])                      # a month is complete once its last pentad (the 26th) exists
    rain_month = rain.to_period("M").to_timestamp() if rain.day >= 26 else (rain.to_period("M") - 1).to_timestamp()
    end = min(ndvi.to_period("M").to_timestamp(), era.to_period("M").to_timestamp(), rain_month)
    return list(pd.date_range(START, end, freq="MS"))


# ----------------------------------------------------------------------------- GRACE from PO.DAAC

def grace_update() -> pd.DataFrame:
    """JPL mascons for every month after the stored record, mapped to the 0.25-degree cells."""
    import earthaccess
    import xarray as xr
    earthaccess.login(strategy="environment")   # EARTHDATA_USERNAME / EARTHDATA_PASSWORD
    found = earthaccess.search_data(short_name="TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4")
    path = earthaccess.download(found[-1:], str(LIVE / "_grace"))[0]
    ds = xr.open_dataset(path)
    lwe = ds["lwe_thickness"]
    lon = ((lwe.lon + 180) % 360) - 180
    lwe = lwe.assign_coords(lon=lon).sortby("lon").sel(lon=slice(-17, 65), lat=slice(12, 42))
    # 1-degree means, keyed like the stored 1-degree cell ids (cell_id // 100)
    gx = np.floor((lwe.lon.values + 17)).astype(int); gy = np.floor((lwe.lat.values - 12)).astype(int)
    rows = []
    stored_end = pd.read_parquet(DATA / "mena_grace_2002_2024.parquet").date.max()
    for t in range(lwe.sizes["time"]):
        date = pd.Timestamp(lwe.time.values[t])
        a = lwe.isel(time=t).values
        df = pd.DataFrame({"gx": np.repeat(gx[None, :], len(gy), 0).ravel(), "gy": np.repeat(gy[:, None], len(gx), 1).ravel(),
                           "v": a.ravel()}).dropna()
        m = df.groupby(["gx", "gy"]).v.mean().reset_index()
        m["deg_id"] = m.gx * 30 + m.gy
        m["date"] = date
        rows.append(m[["deg_id", "date", "v"]])
    g = pd.concat(rows)
    deg = g.rename(columns={"v": "tws_cm"}).assign(date=lambda x: x.date.dt.to_period("M").dt.to_timestamp("M"))
    deg[["deg_id", "date", "tws_cm"]].to_parquet(LIVE / "grace_podaac_1deg.parquet", index=False)   # the whole record, one release
    cells = cell_table()
    cells["deg_id"] = cells.cell_id // 100
    out = cells[["cell_id", "deg_id"]].merge(g, on="deg_id").rename(columns={"v": "tws_cm"})
    out["date"] = out.date.dt.to_period("M").dt.to_timestamp("M")   # month end, as stored
    return out[["cell_id", "date", "tws_cm"]], stored_end


# ----------------------------------------------------------------------------- main

def verify(month: str):
    """Recompute a month that is already in the record and compare it with the stored values."""
    E = ee_setup(); cells = cell_table(); fcs = features(E, cells)
    m = pd.Timestamp(month + "-01")
    new = extract_month(E, fcs, m)
    old = (pd.read_parquet(DATA / "mena_monthly_grid_2001_2024.parquet").query("date == @m.strftime('%Y-%m-%d')")
           .merge(pd.read_parquet(DATA / "era5land_2001_2024.parquet").assign(date=lambda x: x.date.astype(str)),
                  on=["cell_id", "date"], how="left")
           .merge(pd.read_parquet(DATA / "mena_ndvi_qa_2001_2024.parquet").assign(date=lambda x: x.date.astype(str)),
                  on=["cell_id", "date"], how="left"))
    j = new.drop(columns="date").merge(old, on="cell_id", suffixes=("_new", "_stored"))
    rows = []
    for c in GRID_COLS:
        a, b = j[f"{c}_new"], j[f"{c}_stored"]
        ok = a.notna() & b.notna()
        rows.append({"month": month, "variable": c, "cells": int(ok.sum()),
                     "correlation": round(float(np.corrcoef(a[ok], b[ok])[0, 1]), 4) if ok.sum() > 2 else np.nan,
                     "mean_abs_difference": round(float((a[ok] - b[ok]).abs().mean()), 4),
                     "mean_stored": round(float(b[ok].mean()), 4)})
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "live_extraction_check.csv", index=False)
    print(t.to_string(index=False))


def main():
    LIVE.mkdir(parents=True, exist_ok=True)
    E = ee_setup(); cells = cell_table(); fcs = features(E, cells)
    f = LIVE / "grid_live.parquet"
    have = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["cell_id", "date"] + GRID_COLS)
    done = set(pd.to_datetime(have.date))
    todo = [m for m in complete_months(E) if m not in done]
    print(f"months to add: {[m.strftime('%Y-%m') for m in todo]}", flush=True)
    for m in todo:
        part = extract_month(E, fcs, m)
        have = pd.concat([have, part], ignore_index=True)
        have.to_parquet(f, index=False)   # saved after every month, so a failure keeps what was done
        print(f"{m:%Y-%m}: {part.ndvi.notna().sum()} cells with NDVI", flush=True)

    if os.environ.get("EARTHDATA_USERNAME"):
        try:
            g, stored_end = grace_update()
        except Exception as err:   # a failed NASA login must not stop the vegetation and climate update
            print(f"GRACE update skipped: {err}", flush=True)
            return
        stored = pd.read_parquet(DATA / "mena_grace_2002_2024.parquet")
        both = stored.assign(date=pd.to_datetime(stored.date).dt.to_period("M").dt.to_timestamp("M")).merge(
            g, on=["cell_id", "date"], suffixes=("_stored", "_new"))
        check = {"months_overlap": int(both.date.nunique()),
                 "correlation": round(float(both[["tws_cm_stored", "tws_cm_new"]].corr().iloc[0, 1]), 4),
                 "mean_difference_cm": round(float((both.tws_cm_new - both.tws_cm_stored).mean()), 3),
                 "last_month": g.date.max().strftime("%Y-%m")}
        pd.DataFrame([check]).to_csv(TAB / "live_grace_check.csv", index=False)
        print("GRACE check:", check, flush=True)
        g[g.date > pd.Timestamp(stored_end)].to_parquet(LIVE / "grace_live.parquet", index=False)
    else:
        print("no Earthdata login in the environment: storage is extended by forecast only", flush=True)


if __name__ == "__main__":
    if "--verify" in sys.argv:
        verify(sys.argv[sys.argv.index("--verify") + 1])
    else:
        main()
