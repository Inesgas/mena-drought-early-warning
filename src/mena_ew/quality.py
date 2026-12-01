"""Data screening before any index is computed.

Three steps, each reported rather than hidden:
1. NDVI comes from the MODIS SummaryQA-screened export (good or marginal pixels only). A cell-month
   is kept only if at least 30% of its vegetated pixels passed; otherwise it is left missing.
2. Single-month NDVI spikes (a value far from both neighbours while the neighbours agree, the
   signature of residual cloud, dust or snow) are removed.
3. Physically implausible climate values are clipped (PDSI beyond +/-10) and counted.
Nothing is gap-filled: missing months stay missing and are counted in the completeness table.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_GOOD_SHARE = 0.3
SPIKE = 0.15   # departure from the neighbours' mean, NDVI units
CALM = 0.05    # neighbours must agree within this


def apply_qa(grid: pd.DataFrame, qa: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    g = grid.copy()
    g["date"] = pd.to_datetime(g.date)
    q = qa.copy()
    q["date"] = pd.to_datetime(q.date)
    g = g.merge(q[["cell_id", "date", "ndvi_qa", "good_share"]], on=["cell_id", "date"], how="left")
    log = {"ndvi_raw_present": int(g.ndvi.notna().sum())}
    g["ndvi"] = g.ndvi_qa.where(g.good_share >= MIN_GOOD_SHARE)
    log["ndvi_after_qa"] = int(g.ndvi.notna().sum())

    g = g.sort_values(["cell_id", "date"])
    prev = g.groupby("cell_id").ndvi.shift(1)
    nxt = g.groupby("cell_id").ndvi.shift(-1)
    spike = ((g.ndvi - (prev + nxt) / 2).abs() > SPIKE) & ((prev - nxt).abs() < CALM)
    log["ndvi_spikes_removed"] = int(spike.sum())
    g.loc[spike, "ndvi"] = np.nan

    log["pdsi_clipped"] = int((g.pdsi.abs() > 10).sum())
    g["pdsi"] = g.pdsi.clip(-10, 10)
    return g.drop(columns=["ndvi_qa"]), log


def completeness(g: pd.DataFrame, cells: pd.DataFrame, grace: pd.DataFrame | None = None) -> pd.DataFrame:
    """Share of months with usable data, per cell."""
    if "good_share" not in g:
        g = g.assign(good_share=np.nan)
    out = g.groupby("cell_id").agg(ndvi_months_valid=("ndvi", lambda s: s.notna().mean()),
                                   mean_good_pixel_share=("good_share", "mean"),
                                   rainfall_months_valid=("rainfall", lambda s: s.notna().mean()))
    if grace is not None:
        months = pd.period_range("2002-04", "2024-09", freq="M")
        gm = grace.dropna(subset=["tws_cm"]).assign(m=lambda x: pd.to_datetime(x.date).dt.to_period("M"))
        out["grace_months_valid"] = gm.groupby("cell_id").m.nunique() / len(months)
    return cells.set_index("cell_id")[["lon", "lat", "country"]].join(out.round(3))


def load_grid(data_dir) -> tuple[pd.DataFrame, dict]:
    """Monthly grid with quality screening applied when the QA-screened NDVI export is present."""
    from pathlib import Path

    data_dir = Path(data_dir)
    grid = pd.read_parquet(data_dir / "mena_monthly_grid_2001_2024.parquet")
    qa_path = data_dir / "mena_ndvi_qa_2001_2024.parquet"
    if not qa_path.exists():
        return grid, {"note": "QA export missing; raw NDVI used"}
    return apply_qa(grid, pd.read_parquet(qa_path))
