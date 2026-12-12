"""Issue the drought outlook from the latest month of data, and check the months already issued.

The forecast is the boosted-tree model with drought memory and storage, on the inputs that exist a
few days after each month ends (ERA5-Land in place of TerraClimate; scripts/live_inputs.py shows that
the swap costs no skill on 2019-2024). It is fitted exactly as in the published run: training
2002-2015 to choose its size, then 2002-2018, with every standardisation fitted on 2001-2015. It is
not refitted on the new months, so every forecast issued from 2025 on is a genuine forecast.

Outputs (outputs/live/):
  outlook_cells.parquet   drought probability per cell, issue month and lead time
  outlook_country.csv     country summaries: mean probability and share of land likely in drought
  verification.csv        forecasts issued from December 2024 whose outcome is now observed, scored
  status.json             the months of data behind the latest outlook
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
DATA, LIVE, OUT = ROOT / "data", ROOT / "data" / "live", ROOT / "outputs" / "live"
FIRST_ISSUE = pd.Timestamp("2024-12-01")


def combined_inputs():
    grid = pd.read_parquet(DATA / "mena_monthly_grid_2001_2024.parquet")
    qa = pd.read_parquet(DATA / "mena_ndvi_qa_2001_2024.parquet")
    era = pd.read_parquet(DATA / "era5land_2001_2024.parquet")
    grace = pd.read_parquet(DATA / "mena_grace_2002_2024.parquet")
    grid["date"], qa["date"] = pd.to_datetime(grid.date), pd.to_datetime(qa.date)
    if (LIVE / "grid_live.parquet").exists():
        new = pd.read_parquet(LIVE / "grid_live.parquet")
        new["date"] = pd.to_datetime(new.date)
        grid = pd.concat([grid, new[["cell_id", "date", "ndvi", "rainfall"]]], ignore_index=True)
        qa = pd.concat([qa, new[["cell_id", "date", "ndvi_qa", "good_share"]]], ignore_index=True)
        era = pd.concat([era, new[["cell_id", "date", "e_t", "e_tmin", "e_tmax", "e_sm1", "e_sm2"]]], ignore_index=True)
    if (LIVE / "grace_live.parquet").exists():
        grace = pd.concat([grace, pd.read_parquet(LIVE / "grace_live.parquet")], ignore_index=True)
    return grid, qa, era, grace


def main():
    grid, qa, era, grace = combined_inputs()
    end = grid.date.max()
    grace_last = pd.to_datetime(grace.date).max().to_period("M").to_timestamp()
    # storage enters with a two-month delay; the causal fill carries it to the month it is needed
    os.environ["MENA_END"] = end.strftime("%Y-%m-%d")
    os.environ["MENA_GRACE_END"] = max(grace_last, end - pd.DateOffset(months=2)).strftime("%Y-%m-%d")

    import run_forecasts as R          # imported after the environment is set
    from live_inputs import hargreaves, DROPPED
    from mena_ew import features as F, gapfill, indices, quality

    grid, _ = quality.apply_qa(grid, qa)
    cells = pd.read_csv(DATA / "mena_cells.csv")
    CELLS = cells[cells.country.isin(indices.MENA)]
    grid = gapfill.fill_ndvi(grid, CELLS, gapfill.vegetated_ids(CELLS), R.NDVI_FILL, clim_until=R.TRAIN_END)
    g = grid.merge(era, on=["cell_id", "date"], how="left")
    lat = g.cell_id.map(cells.set_index("cell_id").lat)
    g["pet"] = hargreaves(g.date, lat, g.e_t, g.e_tmax, g.e_tmin)
    g["soil"] = (7 * g.e_sm1 + 21 * g.e_sm2) / 28
    g["tmax_c"], g["vpd"], g["pdsi"] = g.e_tmax, np.nan, np.nan
    g = g.drop(columns=[c for c in g.columns if c.startswith("e_")])
    storage_raw = gapfill.fill_grace(grace, grid, CELLS, "ar_causal", fit_until=R.TRAIN_END)

    df = indices.prepare(g, cells)
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, R.TRAIN_END)), (2001, R.TRAIN_END), True)
    cf = df.groupby("cell_id")[["veg_frac"]].first()
    keep = cf.index[df.groupby("cell_id").vci_dt.count().ge(200) & cf.veg_frac.ge(0.1)]
    df = df[df.cell_id.isin(keep)]
    d = F.build(df, F.cell_traits(df, R.TRAIN_END), F.storage_features(storage_raw, R.TRAIN_END))
    cols = [c for c in F.BASE if c not in DROPPED] + F.MEMORY + F.STORAGE
    gb = d.groupby("cell_id", sort=False)
    tr0, va0 = d.year.between(2002, R.TRAIN_END), d.year.between(R.TRAIN_END + 1, R.VALID_END)
    issue = d.date >= FIRST_ISSUE

    rows = []
    for h in R.LEADS:
        y = (gb.vci.shift(-h) < R.THR).astype(float).where(gb.vci.shift(-h).notna())
        y = y.where(~gb.ndvi_filled.shift(-h).fillna(True).astype(bool))
        yt = y.where(~R.crosses(d, h))
        m = yt.notna()
        tr = tr0 & R.known_by(d, R.TRAIN_END, h) & m
        va = va0 & R.known_by(d, R.VALID_END, h) & m
        fit = (tr0 | va0) & R.known_by(d, R.VALID_END, h) & m
        tm = ((d.month - 1 + h) % 12) + 1
        clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": yt})[tr].groupby(["c", "tm"]).y.mean()
        model = R.gbm(d.loc[tr, cols], yt[tr], d.loc[va, cols], yt[va], d.loc[fit, cols], yt[fit])
        q = d.loc[issue, ["cell_id", "date", "country"]].copy()
        q["lead"] = h
        q["target"] = q.date + pd.DateOffset(months=h)
        q["p"] = model.predict_proba(d.loc[issue, cols])[:, 1]
        q["clim"] = pd.MultiIndex.from_arrays([q.cell_id, tm[issue]]).map(clim).to_numpy()
        q["observed"] = y[issue].to_numpy()
        rows.append(q.rename(columns={"date": "issue"}))
        print(f"lead {h}: fitted, {issue.sum()} cell-months issued", flush=True)
    P = pd.concat(rows, ignore_index=True)

    OUT.mkdir(parents=True, exist_ok=True)
    P[["cell_id", "issue", "lead", "target", "p"]].assign(p=lambda x: x.p.round(3)).to_parquet(OUT / "outlook_cells.parquet", index=False)
    C = P.groupby(["country", "issue", "lead", "target"]).agg(mean_p=("p", "mean"), share_likely=("p", lambda s: (s >= 0.5).mean()),
                                                              observed_share=("observed", "mean"), cells=("p", "size")).reset_index()
    C.round(3).to_csv(OUT / "outlook_country.csv", index=False)

    from sklearn.metrics import brier_score_loss, roc_auc_score
    ver = []
    for h, q in P.dropna(subset=["observed", "clim"]).groupby("lead"):
        ok = q.observed.nunique() == 2
        ver.append({"lead_months": h, "issue_months": q.issue.nunique(), "cases": len(q), "drought_rate": round(q.observed.mean(), 3),
                    "bss_vs_climatology": round(1 - brier_score_loss(q.observed, q.p) / brier_score_loss(q.observed, q.clim), 3),
                    "auc": round(roc_auc_score(q.observed, q.p), 3) if ok else np.nan})
    pd.DataFrame(ver).to_csv(OUT / "verification.csv", index=False)
    status = {"data_to": end.strftime("%Y-%m"), "latest_issue": P.issue.max().strftime("%Y-%m"),
              "storage_observed_to": grace_last.strftime("%Y-%m"),
              "storage_source": "JPL RL06.3 CRI mascons (PO.DAAC)" if (LIVE / "grace_live.parquet").exists() else "stored record, extended by forecast",
              "model": "boosted trees with drought memory and storage, ERA5-Land inputs, fitted on 2002-2018"}
    (OUT / "status.json").write_text(json.dumps(status, indent=1))
    print(json.dumps(status, indent=1)); print(pd.DataFrame(ver).to_string(index=False))


if __name__ == "__main__":
    main()
