"""The operational forecast: its track record since 2019, its checks since 2025, and the latest outlook.

One model serves everything that is published from this repository from 2025 on: the monthly
outlook, the dashboard and its triggers. It is the boosted-tree model with drought memory and
storage on the inputs that exist a few days after each month ends (ERA5-Land in place of
TerraClimate; scripts/live_inputs.py shows that the swap costs no skill on 2019-2024), fitted
exactly as in the published run: training 2002-2015 to choose its size, then 2002-2018, with every
standardisation fitted on 2001-2015. It is never refitted, so every forecast from 2019 on is out of
sample. Its probabilities are recalibrated each year on its own forecasts of the three previous
years whose outcomes are known (the method of run_forecasts.rolling_recalibration).

Water storage for the whole record comes from one release of the JPL mascons (PO.DAAC), when it has
been downloaded (data/live/grace_podaac_1deg.parquet); otherwise from the stored Earth Engine export.

    python scripts/live_outlook.py                     operational run
    python scripts/live_outlook.py --baseline held     drought baseline held at its 2015 level
    python scripts/live_outlook.py --baseline refit    baseline refitted every year on the years before it

Outputs (outputs/live/): outlook_cells.parquet (from December 2024), outlook_country.csv (from 2019),
verification.csv, status.json, and issued/<month>_country.csv and _cells.parquet, each outlook
as first issued and never rewritten; a baseline variant writes verification_baseline_<name>.csv only.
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
FIRST_ISSUE = pd.Timestamp("2019-01-01")
CELLS_FROM = pd.Timestamp("2024-12-01")
BASELINES = {"extended": True, "held": False, "refit": "refit"}


def grace_record(cells: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    f = LIVE / "grace_podaac_1deg.parquet"
    if f.exists():
        g = pd.read_parquet(f)
        ids = cells[["cell_id"]].assign(deg_id=cells.cell_id // 100)
        return ids.merge(g, on="deg_id")[["cell_id", "date", "tws_cm"]], "JPL RL06.3 CRI mascons, PO.DAAC (whole record)"
    g = pd.read_parquet(DATA / "mena_grace_2002_2024.parquet")
    if (LIVE / "grace_live.parquet").exists():
        g = pd.concat([g, pd.read_parquet(LIVE / "grace_live.parquet")], ignore_index=True)
    return g, "Earth Engine export to 2024-09, then PO.DAAC"


def combined_inputs():
    grid = pd.read_parquet(DATA / "mena_monthly_grid_2001_2024.parquet")
    qa = pd.read_parquet(DATA / "mena_ndvi_qa_2001_2024.parquet")
    era = pd.read_parquet(DATA / "era5land_2001_2024.parquet")
    grid["date"], qa["date"] = pd.to_datetime(grid.date), pd.to_datetime(qa.date)
    if (LIVE / "grid_live.parquet").exists():
        new = pd.read_parquet(LIVE / "grid_live.parquet")
        new["date"] = pd.to_datetime(new.date)
        grid = pd.concat([grid, new[["cell_id", "date", "ndvi", "rainfall"]]], ignore_index=True)
        qa = pd.concat([qa, new[["cell_id", "date", "ndvi_qa", "good_share"]]], ignore_index=True)
        era = pd.concat([era, new[["cell_id", "date", "e_t", "e_tmin", "e_tmax", "e_sm1", "e_sm2"]]], ignore_index=True)
    return grid, qa, era


def scores(P: pd.DataFrame, col: str, draws: int = 1000, auc_draws: int = 200) -> list[dict]:
    """Brier skill against climatology and AUC by period and lead, with 90% ranges.

    Cells in the same month share the same weather, so they are not independent cases. The ranges
    resample whole target months with replacement (a block bootstrap), which keeps that dependence."""
    from sklearn.metrics import brier_score_loss, roc_auc_score
    rng = np.random.default_rng(1)
    rows = []
    q0 = P.dropna(subset=["observed", "clim"])
    for (period, h), q in q0.groupby([np.where(q0.target.dt.year <= 2024, "2019-2024", "2025 on"), "lead"]):
        m = q.assign(bf=(q[col] - q.observed) ** 2, bc=(q.clim - q.observed) ** 2,
                     br=(q.recent - q.observed) ** 2).groupby("target")[["bf", "bc", "br"]].sum()
        months = m.index.to_numpy()
        bss, bssr = [], []
        for _ in range(draws):
            i = rng.integers(0, len(m), len(m))
            bss.append(1 - m.bf.to_numpy()[i].sum() / m.bc.to_numpy()[i].sum())
            bssr.append(1 - m.bf.to_numpy()[i].sum() / m.br.to_numpy()[i].sum())
        by_month = dict(tuple(q.groupby("target")))
        auc = []
        for _ in range(auc_draws if q.observed.nunique() == 2 else 0):
            pick = rng.choice(months, len(months))
            b = pd.concat([by_month[t] for t in pick])
            if b.observed.nunique() == 2:
                auc.append(roc_auc_score(b.observed, b[col]))
        rows.append({"period": period, "lead_months": h, "forecast": col, "issue_months": q.issue.nunique(),
                     "target_months": len(months), "cases": len(q), "drought_rate": round(q.observed.mean(), 3),
                     "bss_vs_climatology": round(1 - brier_score_loss(q.observed, q[col]) / brier_score_loss(q.observed, q.clim), 3),
                     "bss_90pct_low": round(float(np.percentile(bss, 5)), 3), "bss_90pct_high": round(float(np.percentile(bss, 95)), 3),
                     "bss_vs_recent": round(1 - brier_score_loss(q.observed, q[col]) / brier_score_loss(q.observed, q.recent), 3),
                     "bss_recent_90pct_low": round(float(np.percentile(bssr, 5)), 3),
                     "bss_recent_90pct_high": round(float(np.percentile(bssr, 95)), 3),
                     "auc": round(roc_auc_score(q.observed, q[col]), 3) if q.observed.nunique() == 2 else np.nan,
                     "auc_90pct_low": round(float(np.percentile(auc, 5)), 3) if auc else np.nan,
                     "auc_90pct_high": round(float(np.percentile(auc, 95)), 3) if auc else np.nan})
    return rows


def main(baseline: str = "extended"):
    grid, qa, era = combined_inputs()
    end = grid.date.max()
    cells = pd.read_csv(DATA / "mena_cells.csv")
    grace, grace_source = grace_record(cells)
    grace_last = pd.to_datetime(grace.date).max().to_period("M").to_timestamp()
    os.environ["MENA_END"] = end.strftime("%Y-%m-%d")
    os.environ["MENA_GRACE_END"] = max(grace_last, end - pd.DateOffset(months=2)).strftime("%Y-%m-%d")

    import run_forecasts as R          # imported after the environment is set
    from live_inputs import hargreaves, DROPPED
    from mena_ew import evaluation as ev
    from mena_ew import features as F, gapfill, indices, quality

    grid, _ = quality.apply_qa(grid, qa)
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
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, R.TRAIN_END)), (2001, R.TRAIN_END), BASELINES[baseline])
    cf = df.groupby("cell_id")[["veg_frac"]].first()
    keep = cf.index[df.groupby("cell_id").vci_dt.count().ge(200) & cf.veg_frac.ge(0.1)]
    df = df[df.cell_id.isin(keep)]
    d = F.build(df, F.cell_traits(df, R.TRAIN_END), F.storage_features(storage_raw, R.TRAIN_END))
    cols = [c for c in F.BASE if c not in DROPPED] + F.MEMORY + F.STORAGE
    gb = d.groupby("cell_id", sort=False)
    tr0, va0 = d.year.between(2002, R.TRAIN_END), d.year.between(R.TRAIN_END + 1, R.VALID_END)
    issue = (d.date >= FIRST_ISSUE).to_numpy()

    rows, cal = [], {}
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
        p = model.predict_proba(d[cols])[:, 1]
        p_cal, cal[h] = R.rolling_recalibration(d, p, yt, issue, h)
        q = d.loc[issue, ["cell_id", "date", "country"]].copy()
        q["lead"] = h
        q["target"] = q.date + pd.DateOffset(months=h)
        q["p_raw"], q["p"] = p[issue], p_cal[issue]
        q["clim"] = pd.MultiIndex.from_arrays([q.cell_id, tm[issue]]).map(clim).to_numpy()
        # second reference: the cell's own record in the same calendar month over the three previous years
        rec = ev.recent_frequency(d.cell_id, d.year + (d.month - 1 + h) // 12, tm, y)
        q["recent"] = np.where(np.isnan(rec[issue]), q["clim"], rec[issue])
        q["observed"] = y[issue].to_numpy()
        rows.append(q.rename(columns={"date": "issue"}))
        print(f"lead {h}: fitted; recalibration slope {cal[h][0]:.2f}, intercept {cal[h][1]:.2f}", flush=True)
    P = pd.concat(rows, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ver = pd.DataFrame(scores(P, "p") + scores(P, "p_raw"))
    if baseline != "extended":
        ver.insert(0, "baseline", baseline)
        ver.to_csv(OUT / f"verification_baseline_{baseline}.csv", index=False)
        print(ver.to_string(index=False)); return

    P.loc[P.issue >= CELLS_FROM, ["cell_id", "issue", "lead", "target", "p"]].assign(p=lambda x: x.p.round(3)).to_parquet(
        OUT / "outlook_cells.parquet", index=False)
    C = P.groupby(["country", "issue", "lead", "target"]).agg(
        mean_p=("p", "mean"), share_likely=("p", lambda s: (s >= 0.5).mean()), mean_p_raw=("p_raw", "mean"),
        observed_share=("observed", "mean"), cells=("p", "size")).reset_index()
    C.round(3).to_csv(OUT / "outlook_country.csv", index=False)
    ver.to_csv(OUT / "verification.csv", index=False)
    status = {"data_to": end.strftime("%Y-%m"), "latest_issue": P.issue.max().strftime("%Y-%m"),
              "storage_observed_to": grace_last.strftime("%Y-%m"), "storage_source": grace_source,
              "recalibration": {str(h): [round(a, 3), round(b, 3)] for h, (a, b) in cal.items()},
              "model": "boosted trees with drought memory and storage, ERA5-Land inputs, fitted on 2002-2018, "
                       "recalibrated yearly on its own record"}
    (OUT / "status.json").write_text(json.dumps(status, indent=1))

    # Each new outlook is also kept exactly as issued. Later runs recompute the whole record with
    # the data then available; the archive is the forecast as it stood on the day, against which
    # the real-time record is scored.
    arch = OUT / "issued"; arch.mkdir(exist_ok=True)
    latest = P.issue.max(); tag = latest.strftime("%Y-%m")
    if not (arch / f"{tag}_country.csv").exists():
        today = pd.Timestamp.today().strftime("%Y-%m-%d")
        C[C.issue == latest].assign(issued_on=today).round(3).to_csv(arch / f"{tag}_country.csv", index=False)
        P.loc[P.issue == latest, ["cell_id", "lead", "target", "p"]].assign(p=lambda x: x.p.round(3)).to_parquet(
            arch / f"{tag}_cells.parquet", index=False)
    print(json.dumps(status, indent=1)); print(ver.to_string(index=False))


if __name__ == "__main__":
    b = sys.argv[sys.argv.index("--baseline") + 1] if "--baseline" in sys.argv else "extended"
    main(b)
