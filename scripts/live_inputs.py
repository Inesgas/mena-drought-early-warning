"""Can the forecast run on data that exist when it is issued?

TerraClimate, which supplies reference evapotranspiration, soil moisture, maximum temperature,
vapour pressure deficit and PDSI in the main run, is published once a year. A forecast issued at
the end of a month cannot use it. ERA5-Land appears about five days after the month ends, CHIRPS
rainfall within three weeks, MODIS NDVI within a few weeks, and GRACE storage is already lagged by
two months. This script rebuilds the inputs from ERA5-Land and refits the boosted trees with drought
memory and storage, with everything else unchanged:

  reference ET   Hargreaves (Hargreaves and Samani, 1985) from ERA5-Land temperatures
  soil moisture  ERA5-Land, top two layers (0-28 cm), weighted by depth
  temperature    ERA5-Land monthly maximum
  VPD, PDSI      dropped (ERA5-Land has no direct equivalent)

Both versions are fitted here in the same way, so the difference is the inputs alone.
Output: outputs/tables/live_inputs_skill.csv

With the argument "baseline", the same model is fitted on a target whose greening trend is held at
its 2015 level instead of being extended into the validation and test years
(outputs/tables/baseline_check_skill.csv).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew import indices  # noqa: E402

DROPPED = ["vpd_z", "pdsi"]


def hargreaves(date: pd.Series, lat: pd.Series, t, tmax, tmin) -> np.ndarray:
    """Monthly reference evapotranspiration (mm) from temperature and extraterrestrial radiation."""
    phi = np.radians(lat.to_numpy())
    doy = (date.dt.dayofyear + 14).to_numpy()
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    dec = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(dec), -1, 1))
    ra = 24 * 60 / np.pi * 0.082 * dr * (ws * np.sin(phi) * np.sin(dec) + np.cos(phi) * np.cos(dec) * np.sin(ws))
    return 0.0023 * ra * 0.408 * (t + 17.8) * np.sqrt(np.clip(tmax - tmin, 0, None)) * date.dt.days_in_month.to_numpy()


def era5_inputs(grid: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    e = pd.read_parquet(R.DATA / "era5land_2001_2024.parquet")
    g = grid.merge(e, on=["cell_id", "date"], how="left")
    lat = g.cell_id.map(cells.set_index("cell_id").lat)
    g["pet"] = hargreaves(g.date, lat, g.e_t, g.e_tmax, g.e_tmin)
    g["soil"] = (7 * g.e_sm1 + 21 * g.e_sm2) / 28
    g["tmax_c"] = g.e_tmax
    g["vpd"] = np.nan
    g["pdsi"] = np.nan
    return g.drop(columns=[c for c in e.columns if c.startswith("e_")])


def frame(grid: pd.DataFrame, extrapolate: bool = True) -> pd.DataFrame:
    """The steps of run_forecasts.main up to the feature table."""
    df = indices.prepare(grid, pd.read_csv(R.DATA / "mena_cells.csv"))
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, R.TRAIN_END)), (2001, R.TRAIN_END), extrapolate)
    cells = df.groupby("cell_id")[["veg_frac"]].first()
    keep = cells.index[df.groupby("cell_id").vci_dt.count().ge(200) & cells.veg_frac.ge(0.1)]
    df = df[df.cell_id.isin(keep)]
    storage = F.storage_features(R.grace_input(R.GRACE_OPTION), R.TRAIN_END)
    return F.build(df, F.cell_traits(df, R.TRAIN_END), storage)


def score(variants, out_name):
    """variants: (name, grid, inputs, extrapolate the greening trend). Boosted trees with memory and
    storage, fitted as in run_forecasts; scored against climatology and against persistence."""
    rows = []
    for name, g, cols, extrapolate in variants:
        d = frame(g, extrapolate)
        gb = d.groupby("cell_id", sort=False)
        tr0, va0 = d.year.between(2002, R.TRAIN_END), d.year.between(R.TRAIN_END + 1, R.VALID_END)
        te = d.year.between(R.VALID_END + 1, 2024)
        for h in R.LEADS:
            y = (gb.vci.shift(-h) < R.THR).astype(float).where(gb.vci.shift(-h).notna())
            y = y.where(~gb.ndvi_filled.shift(-h).fillna(True).astype(bool)).where(~R.crosses(d, h))
            m = y.notna()
            tr = tr0 & R.known_by(d, R.TRAIN_END, h) & m
            va = va0 & R.known_by(d, R.VALID_END, h) & m
            fit = (tr0 | va0) & R.known_by(d, R.VALID_END, h) & m
            tm = ((d.month - 1 + h) % 12) + 1
            clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": y})[tr].groupby(["c", "tm"]).y.mean()
            pc = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[tr].mean())
            model = R.gbm(d.loc[tr, cols], y[tr], d.loc[va, cols], y[va], d.loc[fit, cols], y[fit])
            s = te & m
            p = model.predict_proba(d.loc[s, cols])[:, 1]
            pp = (d.vci[s] < R.THR).astype(float)
            ref = brier_score_loss(y[s], pc[s])
            rows.append(dict(variant=name, lead_months=h, validation_brier=model.validation_brier_,
                             test_drought_rate=y[s].mean(), test_bss=1 - brier_score_loss(y[s], p) / ref,
                             test_bss_persistence=1 - brier_score_loss(y[s], pp) / ref,
                             test_gain_over_persistence=(brier_score_loss(y[s], pp) - brier_score_loss(y[s], p)) / ref,
                             test_auc=roc_auc_score(y[s], p), test_cases=int(s.sum())))
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.round(4).to_csv(R.TAB / out_name, index=False)
    print(out.round(3).to_string(index=False))


def main():
    grid = R.load_inputs()
    cells = pd.read_csv(R.DATA / "mena_cells.csv")
    full = F.BASE + F.MEMORY + F.STORAGE
    live = [c for c in F.BASE if c not in DROPPED] + F.MEMORY + F.STORAGE
    if "baseline" in sys.argv:
        # how much of the test-year skill depends on extending the 2001-2015 greening trend
        score([("greening trend extended (main)", grid, full, True),
               ("baseline held at its 2015 level", grid, full, False)], "baseline_check_skill.csv")
        return
    score([("TerraClimate (published yearly)", grid, full, True),
           ("ERA5-Land (about five days after the month)", era5_inputs(grid, cells), live, True)],
          "live_inputs_skill.csv")


if __name__ == "__main__":
    main()
