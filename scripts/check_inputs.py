"""Which months of each live input are already published in Earth Engine.

Run before each monthly update: the outlook can only be issued once vegetation, rainfall and
climate data for the month are all available. Prints one line per source and writes
outputs/tables/live_input_availability.csv.
"""
from __future__ import annotations

import os
from pathlib import Path

import ee
import google.auth
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROJECT = os.environ.get("EE_PROJECT", "mena-drought-risk-mapping")
SOURCES = {
    "vegetation (MODIS MOD13A3)": "MODIS/061/MOD13A3",
    "rainfall (CHIRPS pentad)": "UCSB-CHG/CHIRPS/PENTAD",
    "climate (ERA5-Land monthly)": "ECMWF/ERA5_LAND/MONTHLY_AGGR",
    "storage (GRACE-FO JPL mascons)": "NASA/GRACE/MASS_GRIDS_V04/MASCON",
}


def latest(collection: str) -> str | None:
    try:
        ms = ee.ImageCollection(collection).aggregate_max("system:time_start").getInfo()
    except Exception:
        return None
    return pd.Timestamp(ms, unit="ms").strftime("%Y-%m-%d") if ms else None


def connect():
    """Use the credentials of the running environment (the workflow's federated identity), else a local login."""
    try:
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine",
                                               "https://www.googleapis.com/auth/cloud-platform"])
        ee.Initialize(creds, project=PROJECT)
    except google.auth.exceptions.DefaultCredentialsError:
        ee.Initialize(project=PROJECT)


def main():
    connect()
    rows = [{"source": name, "collection": c, "latest_image": latest(c)} for name, c in SOURCES.items()]
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "outputs" / "tables" / "live_input_availability.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
