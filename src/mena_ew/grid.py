"""Grid geometry, read from the cell table so the same code runs on any regular grid."""
from __future__ import annotations

import numpy as np
import pandas as pd

KM_PER_DEG = 111.32


def step(cells: pd.DataFrame) -> float:
    """Cell size in degrees (1.0 or 0.25), from the spacing of the cell centres."""
    lons = np.unique(np.round(cells.lon.to_numpy(), 4))
    d = np.diff(lons)
    return float(np.round(d[d > 1e-6].min(), 4)) if len(d) else 1.0


def area_km2(cells: pd.DataFrame) -> pd.Series:
    """Land area of each cell."""
    s = step(cells)
    land = cells.land_frac if "land_frac" in cells else 1.0
    return (KM_PER_DEG * s) ** 2 * np.cos(np.radians(cells.lat)) * land


def cells_per_square_degree(cells: pd.DataFrame) -> float:
    return 1.0 / step(cells) ** 2
