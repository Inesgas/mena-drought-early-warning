"""Does the forecast story depend on the drought threshold?

Reruns persistence, climatology and gradient boosting with drought memory for VCI
thresholds 0.25, 0.35 (main) and 0.45, and reports Brier skill against climatology.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from mena_ew import features as F  # noqa: E402
from mena_ew import indices
from run_forecasts import crosses, load_inputs  # noqa: E402

DATA, TAB = ROOT / "data", ROOT / "outputs" / "tables"


def main():
    df = indices.prepare(load_inputs(), pd.read_csv(DATA / "mena_cells.csv"))
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, 2015)), (2001, 2015))
    cells = df.groupby("cell_id")[["veg_frac"]].first()
    keep = cells.index[cells.veg_frac.ge(0.1) & df.groupby("cell_id").vci_dt.count().ge(200)]
    df = df[df.cell_id.isin(keep)]
    d = F.build(df, F.cell_traits(df, 2015))
    g = d.groupby("cell_id", sort=False)
    fit, te = d.year.between(2002, 2018), d.year.between(2019, 2024)
    cols = F.BASE + F.MEMORY
    rows = []
    for thr in (0.25, 0.35, 0.45):
        for h in (1, 3, 6):
            y = (g.vci.shift(-h) < thr).astype(float).where(g.vci.shift(-h).notna())
            y = y.where(~g.ndvi_filled.shift(-h).fillna(True).astype(bool)).where(~crosses(d, h))
            m = y.notna()
            tm = ((d.month - 1 + h) % 12) + 1
            clim = pd.DataFrame({"c": d.cell_id, "t": tm, "y": y})[d.year.between(2002, 2015) & m].groupby(["c", "t"]).y.mean()
            pc = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[fit & m].mean())
            pp = (d.vci < thr).astype(float)
            model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=31,
                                                   l2_regularization=1.0, early_stopping=False, random_state=0)
            pg = pd.Series(model.fit(d.loc[fit & m, cols], y[fit & m]).predict_proba(d[cols])[:, 1], index=d.index)
            ref = brier_score_loss(y[te & m], pc[te & m])
            rows.append({"vci_threshold": thr, "lead_months": h, "base_rate": round(y[te & m].mean(), 3),
                         "bss_persistence": round(1 - brier_score_loss(y[te & m], pp[te & m]) / ref, 3),
                         "bss_model": round(1 - brier_score_loss(y[te & m], pg[te & m]) / ref, 3)})
    out = pd.DataFrame(rows)
    out.to_csv(TAB / "sensitivity_threshold.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
