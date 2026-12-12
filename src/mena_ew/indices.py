"""Monthly drought indices on the MENA grid.

Everything is standardised per cell and calendar month against a reference
period, so a value of -1 means "one standard deviation drier than a normal
June in this cell", not drier than the regional average.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

MENA = [
    "Morocco", "Western Sahara", "Algeria", "Tunisia", "Libya", "Egypt", "Sudan", "Mauritania",
    "Jordan", "Lebanon", "Syria", "Iraq", "Iran", "Palestine", "Saudi Arabia",
    "Yemen", "Oman", "United Arab Emirates", "Kuwait", "Djibouti", "Halaib Triangle",
]


def prepare(grid: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Join the monthly grid table to the cell table and keep MENA cells only."""
    g = grid.copy()
    g["date"] = pd.to_datetime(g["date"])
    df = g.merge(cells, on="cell_id", how="left")
    df = df[df["country"].isin(MENA)].copy()
    df["month"] = df["date"].dt.month
    df["year"] = df["date"].dt.year
    return df.sort_values(["cell_id", "date"]).reset_index(drop=True)


def _empirical_z(values: np.ndarray, ref_mask: np.ndarray) -> np.ndarray:
    """Non-parametric standardisation (Gringorten plotting position -> normal quantile).

    Avoids forcing a gamma or log-logistic fit onto very dry cells, where many
    months are zero and parametric SPI/SPEI fits are unstable.
    """
    out = np.full(values.shape, np.nan)
    ref = values[ref_mask & ~np.isnan(values)]
    if ref.size < 8:
        return out
    ref_sorted = np.sort(ref)
    n = ref_sorted.size
    ok = ~np.isnan(values)
    # rank of each value within the reference sample (ties take the mid rank)
    lo = np.searchsorted(ref_sorted, values[ok], side="left")
    hi = np.searchsorted(ref_sorted, values[ok], side="right")
    rank = (lo + hi) / 2.0 + 0.5
    p = (rank - 0.44) / (n + 0.12)
    out[ok] = norm.ppf(np.clip(p, 0.001, 0.999))
    return out


def standardise(df: pd.DataFrame, col: str, ref_years: tuple[int, int]) -> pd.Series:
    """_empirical_z for every cell and calendar month, computed in one pass.

    Values are ranked against their own (cell, month) reference sample by broadcasting, which gives
    exactly what the per-group loop gives (same ties, same clipping, same minimum of 8 values).
    """
    v = df[col].to_numpy(dtype=float)
    ref = df["year"].between(*ref_years).to_numpy()
    key = df.groupby(["cell_id", "month"], sort=False).ngroup().to_numpy()
    order = np.lexsort((np.arange(len(v)), key))
    k_sorted = key[order]
    starts = np.r_[0, np.flatnonzero(np.diff(k_sorted)) + 1]
    sizes = np.diff(np.r_[starts, len(v)])
    width = int(sizes.max())
    pos = np.arange(len(v)) - np.repeat(starts, sizes)
    grid = np.full((len(starts), width), np.nan)
    grid[np.repeat(np.arange(len(starts)), sizes), pos] = v[order]
    rgrid = np.full_like(grid, np.nan)
    use = ref[order] & ~np.isnan(v[order])
    rgrid[np.repeat(np.arange(len(starts)), sizes)[use], pos[use]] = v[order][use]
    n = np.sum(~np.isnan(rgrid), axis=1)
    out = np.full(grid.shape, np.nan)
    for a in range(0, len(starts), 20000):                       # chunks keep memory small
        g, r = grid[a:a + 20000, :, None], rgrid[a:a + 20000, None, :]
        lo = np.sum(r < g, axis=2); hi = np.sum(r <= g, axis=2)
        nn = n[a:a + 20000, None]
        p = ((lo + hi) / 2.0 + 0.5 - 0.44) / (nn + 0.12)
        z = norm.ppf(np.clip(p, 0.001, 0.999))
        z[np.isnan(grid[a:a + 20000]) | (nn < 8)] = np.nan
        out[a:a + 20000] = z
    res = np.full(len(v), np.nan)
    res[order] = out[np.repeat(np.arange(len(starts)), sizes), pos]
    return pd.Series(res, index=df.index)


def add_indices(df: pd.DataFrame, ref_years: tuple[int, int] = (2001, 2020)) -> pd.DataFrame:
    df = df.copy()
    by_cell = df.groupby("cell_id", sort=False)
    df["cwb"] = df["rainfall"] - df["pet"]  # climatic water balance, mm/month
    for k in (1, 3, 6, 12):
        df[f"cwb_{k}"] = by_cell["cwb"].transform(lambda s: s.rolling(k, min_periods=k).sum())
        df[f"spei_{k}"] = standardise(df, f"cwb_{k}", ref_years)
    for k in (3, 6):
        df[f"rain_{k}"] = by_cell["rainfall"].transform(lambda s: s.rolling(k, min_periods=k).sum())
        df[f"spi_{k}"] = standardise(df, f"rain_{k}", ref_years)
    df["soil_z"] = standardise(df, "soil", ref_years)
    df["tmax_z"] = standardise(df, "tmax_c", ref_years)
    df["vpd_z"] = standardise(df, "vpd", ref_years)
    df["ndvi_z"] = standardise(df, "ndvi", ref_years)

    # Vegetation Condition Index (Kogan 1995), per cell and calendar month
    ref = df["year"].between(*ref_years)
    stats = df[ref].groupby(["cell_id", "month"])["ndvi"].agg(["min", "max"])
    df = df.join(stats, on=["cell_id", "month"])
    span = (df["max"] - df["min"]).where(lambda s: s > 0.02)
    df["vci"] = ((df["ndvi"] - df["min"]) / span).clip(0, 1)
    return df.drop(columns=["min", "max"])


def add_detrended_vci(df: pd.DataFrame, ref_years: tuple[int, int] = (2001, 2020),
                      extrapolate: bool | str = True) -> pd.DataFrame:
    """VCI computed on NDVI after removing each cell's linear trend (per calendar month).

    Large parts of MENA have greened since 2001 (irrigation expansion, CO2, wetter recent
    years in the south). With a fixed min-max window that trend makes early years look
    like drought and recent years look normal. Removing it measures drought against the
    evolving baseline instead. After the reference period the trend is extended by default;
    extrapolate=False holds the baseline at its level in the last reference year instead;
    extrapolate="refit" refits each cell's trend every year on all the years before it, as an
    operator would, so no year is measured against a line extended far beyond its data.
    """
    if extrapolate == "refit":
        return _detrended_vci_refit(df, ref_years)
    df = df.copy()
    t_fit = (df["year"] - 2012).astype(float).to_numpy()
    t = t_fit if extrapolate else (df["year"].clip(upper=ref_years[1]) - 2012).astype(float).to_numpy()
    y = df["ndvi"].to_numpy()
    ref = df["year"].between(*ref_years).to_numpy()
    resid = np.full(len(df), np.nan)
    for _, idx in df.groupby(["cell_id", "month"]).indices.items():
        m = ref[idx] & ~np.isnan(y[idx])
        if m.sum() < 8:
            continue
        b = np.polyfit(t_fit[idx][m], y[idx][m], 1)
        resid[idx] = y[idx] - b[0] * t[idx]
    df["ndvi_dt"] = resid
    stats = df[df["year"].between(*ref_years)].groupby(["cell_id", "month"])["ndvi_dt"].agg(["min", "max"])
    df = df.join(stats, on=["cell_id", "month"])
    span = (df["max"] - df["min"]).where(lambda s: s > 0.02)
    df["vci_dt"] = ((df["ndvi_dt"] - df["min"]) / span).clip(0, 1)
    return df.drop(columns=["min", "max"])


def _detrended_vci_refit(df: pd.DataFrame, ref_years: tuple[int, int]) -> pd.DataFrame:
    """As add_detrended_vci, but the trend used for year Y after the reference period is fitted on
    every year before Y. Within the reference period the result is identical to the default."""
    df = df.copy()
    t = (df["year"] - 2012).astype(float).to_numpy()
    yr = df["year"].to_numpy()
    y = df["ndvi"].to_numpy()
    resid = np.full(len(df), np.nan)
    later = sorted(set(yr[yr > ref_years[1]]))
    for _, idx in df.groupby(["cell_id", "month"]).indices.items():
        ti, yi, ri = t[idx], y[idx], yr[idx]
        ok = ~np.isnan(yi)
        m = ok & (ri >= ref_years[0]) & (ri <= ref_years[1])
        if m.sum() < 8:
            continue
        b = np.polyfit(ti[m], yi[m], 1)
        sel = ri <= ref_years[1]
        resid[idx[sel]] = yi[sel] - (b[0] * ti[sel] + b[1])
        for Y in later:
            cur = ri == Y
            if not cur.any():
                continue
            fit = ok & (ri >= ref_years[0]) & (ri < Y)
            bY = np.polyfit(ti[fit], yi[fit], 1)
            resid[idx[cur]] = yi[cur] - (bY[0] * ti[cur] + bY[1])
    df["ndvi_dt"] = resid
    stats = df[df["year"].between(*ref_years)].groupby(["cell_id", "month"])["ndvi_dt"].agg(["min", "max"])
    df = df.join(stats, on=["cell_id", "month"])
    span = (df["max"] - df["min"]).where(lambda s: s > 0.02)
    df["vci_dt"] = ((df["ndvi_dt"] - df["min"]) / span).clip(0, 1)
    return df.drop(columns=["min", "max"])
