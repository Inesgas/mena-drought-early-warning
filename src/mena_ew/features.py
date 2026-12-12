"""Forecast features. Everything a model sees is known at the issue month, and every per-cell
trait is estimated on the training years only."""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd

BASE = ["vci", "vci_l1", "vci_l2", "vci_d1", "spei_1", "spei_3", "spei_6", "spei_12", "spi_3",
        "soil_z", "tmax_z", "vpd_z", "pdsi", "m_sin", "m_cos"]
MEMORY = ["spei_best", "k_best", "r_best", "green_share"]
STORAGE = ["tws_z", "tws_d3"]


def cell_traits(df: pd.DataFrame, train_end: int) -> pd.DataFrame:
    """Drought memory (best SPEI period and its correlation with NDVI) and the share of dry months that stay green."""
    trn = df[df.year <= train_end]
    rows = []
    for cid, g in trn.groupby("cell_id"):
        rs = {k: g[["ndvi_z", f"spei_{k}"]].corr().iloc[0, 1] for k in (1, 3, 6, 12)}
        rs = {k: v for k, v in rs.items() if not np.isnan(v)}
        if not rs:
            continue
        k = max(rs, key=rs.get)
        dry = g[(g.spei_6 <= -1) & g.vci_dt.notna()]
        rows.append((cid, k, rs[k], (dry.vci_dt >= 0.5).mean() if len(dry) >= 8 else np.nan))
    return pd.DataFrame(rows, columns=["cell_id", "k_best", "r_best", "green_share"]).set_index("cell_id")


def build(df: pd.DataFrame, traits: pd.DataFrame, storage: pd.DataFrame | None = None) -> pd.DataFrame:
    d = df.join(traits, on="cell_id").copy()
    d["vci"] = d["vci_dt"]
    g = d.groupby("cell_id", sort=False)
    d["vci_l1"], d["vci_l2"] = g.vci.shift(1), g.vci.shift(2)
    d["vci_d1"] = d.vci - d.vci_l1
    d["spei_best"] = np.select([d.k_best == k for k in (1, 3, 6, 12)], [d[f"spei_{k}"] for k in (1, 3, 6, 12)], np.nan)
    d["m_sin"], d["m_cos"] = np.sin(2 * np.pi * d.month / 12), np.cos(2 * np.pi * d.month / 12)
    if storage is not None:
        d = d.merge(storage, on=["cell_id", "date"], how="left")
    return d


def storage_features(grace: pd.DataFrame, train_end: int, latency_months: int = 2) -> pd.DataFrame:
    """GRACE storage anomaly as it would have been available at the issue month.

    GRACE-FO products appear roughly two months after the observation month, so the value used at
    month t is the one observed at t - latency. Standardised per cell and calendar month on the
    training years; tws_d3 is the three-month change. Missing months stay missing here: how they
    are treated is decided before (see scripts/missing_data_options.py).
    """
    s = grace.copy()
    s["date"] = s.date.dt.to_period("M").dt.to_timestamp()
    s = s.groupby(["cell_id", "date"], as_index=False).tws_cm.mean()
    full = pd.MultiIndex.from_product([s.cell_id.unique(), pd.date_range("2002-01-01", os.environ.get("MENA_END", "2024-12-01"), freq="MS")],
                                      names=["cell_id", "date"])
    s = s.set_index(["cell_id", "date"]).reindex(full).reset_index()
    s["m"], s["y"] = s.date.dt.month, s.date.dt.year
    ref = s[s.y <= train_end].groupby(["cell_id", "m"]).tws_cm.agg(["mean", "std"])
    s = s.join(ref, on=["cell_id", "m"])
    s["tws_z"] = (s.tws_cm - s["mean"]) / s["std"]
    s["tws_d3"] = s.groupby("cell_id").tws_cm.diff(3)
    s[["tws_z", "tws_d3"]] = s.groupby("cell_id")[["tws_z", "tws_d3"]].shift(latency_months)
    return s[["cell_id", "date", "tws_z", "tws_d3"]]


WARNING = ["margin", "vci_d3", "vci_min3", "dry12", "since_dry", "soil_d1", "spei3_d1", "tws_d1",
           "nb_dry", "nb_vci_d1"]


def warning_signs(d: pd.DataFrame, thr: float, train_end: int, windows=(1, 3, 6)) -> pd.DataFrame:
    """Signs that a cell out of drought may be heading into one, all known at the issue month.

    margin       distance of VCI above the drought line
    vci_d3       VCI change over three months; vci_min3 its lowest value in that time
    dry12        share of the last twelve months in drought; since_dry months since the last one
    soil_d1, spei3_d1, tws_d1   one-month change in soil moisture, SPEI-3 and storage
    nb_dry       share of the surrounding cells already in drought; nb_vci_d1 their VCI change
    rain_ahead_h share of the year's rain that normally falls in the next h months (2001-train_end)
    """
    d = d.sort_values(["cell_id", "date"]).copy()
    g = d.groupby("cell_id", sort=False)
    dry = (d.vci < thr).astype(float).where(d.vci.notna())
    d["margin"] = d.vci - thr
    d["vci_d3"] = d.vci - g.vci.shift(3)
    d["vci_min3"] = g.vci.transform(lambda s: s.rolling(3, min_periods=1).min())
    d["dry12"] = dry.groupby(d.cell_id).transform(lambda s: s.rolling(12, min_periods=6).mean())
    run = dry.fillna(0).groupby(d.cell_id).cumsum()
    last = run.where(dry.eq(1)).groupby(d.cell_id).ffill()
    since = d.groupby([d.cell_id, last.fillna(-1)]).cumcount()
    d["since_dry"] = np.where(last.isna(), 60, np.minimum(since.where(~dry.eq(1), 0), 60))
    d["soil_d1"] = d.soil_z - g.soil_z.shift(1)
    d["spei3_d1"] = d.spei_3 - g.spei_3.shift(1)
    d["tws_d1"] = d.tws_z - g.tws_z.shift(1)
    lons = np.unique(np.round(d.lon.to_numpy(), 3))
    step = float(np.median(np.diff(lons))) if len(lons) > 1 else 1.0
    key = d.assign(lon=d.lon.round(3), lat=d.lat.round(3)).set_index(["lon", "lat", "date"])
    kdry = (key.vci < thr).astype(float).where(key.vci.notna())
    nd, nv = [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                idx = pd.MultiIndex.from_arrays([(d.lon + dx * step).round(3), (d.lat + dy * step).round(3), d.date])
                nd.append(kdry.reindex(idx).to_numpy())
                nv.append(key.vci_d1.reindex(idx).to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)   # cells with no neighbours
        d["nb_dry"] = np.nanmean(np.vstack(nd), axis=0)
        d["nb_vci_d1"] = np.nanmean(np.vstack(nv), axis=0)
    rc = d[d.year <= train_end].groupby(["cell_id", "month"]).rainfall.mean().unstack()
    rc = rc.div(rc.sum(axis=1), axis=0)
    for h in windows:
        sh = pd.DataFrame({m: rc[[((m - 1 + k) % 12) + 1 for k in range(1, h + 1)]].sum(axis=1)
                           for m in range(1, 13)}).stack().rename(f"rain_ahead_{h}")
        sh.index.names = ["cell_id", "month"]
        d = d.join(sh, on=["cell_id", "month"])
    return d
