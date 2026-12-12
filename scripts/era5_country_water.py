"""Soil moisture and snow by country and month, 2002-2024, from ERA5-Land.

GRACE sees total water storage. To say how much of a drought's loss was groundwater and surface
water, the soil-moisture and snow parts must be taken out. ERA5-Land gives volumetric soil water in
four layers down to 2.89 m and snow water equivalent; each is converted to a volume and summed over
every land pixel of each country (LSIB 2017 boundaries).

Output: data/era5land_country_water_2002_2024.csv (km3)
"""
from pathlib import Path

import ee
import pandas as pd

from check_inputs import connect

ROOT = Path(__file__).resolve().parents[1]
COUNTRIES = ["Algeria", "Egypt", "Iran", "Iraq", "Libya", "Mauritania", "Morocco", "Oman", "Saudi Arabia",
             "Sudan", "Syria", "Tunisia", "Yemen"]
DEPTHS = {"volumetric_soil_water_layer_1": 0.07, "volumetric_soil_water_layer_2": 0.21,
          "volumetric_soil_water_layer_3": 0.72, "volumetric_soil_water_layer_4": 1.89}


def main():
    connect()
    fc = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017").filter(ee.Filter.inList("country_na", COUNTRIES))
    area = ee.Image.pixelArea()
    era = ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")

    def volumes(img):
        img = ee.Image(img)
        soil = ee.Image.cat([img.select(b).multiply(d) for b, d in DEPTHS.items()]).reduce(ee.Reducer.sum())
        out = ee.Image.cat([soil.multiply(area).divide(1e9).rename("soil_km3"),
                            img.select("snow_depth_water_equivalent").multiply(area).divide(1e9).rename("snow_km3")])
        return out.reduceRegions(fc, ee.Reducer.sum(), 11132, tileScale=4).map(
            lambda f: ee.Feature(None, {"country": f.get("country_na"), "date": img.date().format("YYYY-MM-dd"),
                                        "soil_km3": f.get("soil_km3"), "snow_km3": f.get("snow_km3")}))

    rows = []
    for year in range(2002, 2025):
        got = era.filterDate(f"{year}-01-01", f"{year + 1}-01-01").map(volumes).flatten().getInfo()["features"]
        rows += [f["properties"] for f in got]
        print(year, len(got), flush=True)
    t = pd.DataFrame(rows).groupby(["country", "date"], as_index=False).sum()
    t.round(3).to_csv(ROOT / "data" / "era5land_country_water_2002_2024.csv", index=False)
    print(t.groupby("country").soil_km3.agg(["mean", "std"]).round(1))


if __name__ == "__main__":
    main()
