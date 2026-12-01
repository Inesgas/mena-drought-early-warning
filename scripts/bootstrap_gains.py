"""Are the gains from drought memory and from GRACE storage real, or noise?

Resamples whole cells (with replacement) 500 times and recomputes the difference in Brier
skill score. Resampling cells, not months, keeps the strong autocorrelation inside each
cell's series intact, so the intervals are not too narrow.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TAB = Path(__file__).resolve().parents[1] / "outputs" / "tables"
P = pd.read_parquet(TAB / "test_predictions.parquet")
rng = np.random.default_rng(0)
pairs = [("gbm", "gbm_memory"), ("gbm_memory", "gbm_memory_storage"), ("persist", "gbm_memory_storage")]
rows = []
for lead, q in P.groupby("lead"):
    cells = q.cell_id.unique()
    sq = {m: ((q[m] - q.y) ** 2).groupby(q.cell_id).sum() for m in set(sum(pairs, ())) | {"clim"}}
    n = q.groupby("cell_id").size()
    for a, b in pairs:
        diffs = []
        for _ in range(500):
            s = rng.choice(cells, len(cells), replace=True)
            ref = sq["clim"].loc[s].sum()
            diffs.append((sq[a].loc[s].sum() - sq[b].loc[s].sum()) / ref)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        point = (sq[a].sum() - sq[b].sum()) / sq["clim"].sum()
        rows.append((lead, f"{b} vs {a}", round(point, 3), round(lo, 3), round(hi, 3)))
out = pd.DataFrame(rows, columns=["lead_months", "comparison", "bss_gain", "ci95_low", "ci95_high"])
out.to_csv(TAB / "skill_gain_bootstrap.csv", index=False)
print(out.to_string(index=False))
