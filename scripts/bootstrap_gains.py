"""Are the gains from drought memory and from GRACE storage real, or noise?

Neighbouring 0.25° cells share their weather, and every cell shares the same six test years, so
resampling single cells or months would give intervals far too narrow. Instead the test set is cut
into 2° tiles and calendar years, and both are resampled with replacement (a two-way block
bootstrap, 1,000 times): a draw keeps the chosen tiles for the chosen years. The gain is also
reported year by year, since with six test years the question is as much "does it hold every
year?" as "how wide is the interval?".
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
TILE = 2.0
P = pd.read_parquet(TAB / "test_predictions.parquet")
cells = pd.read_csv(ROOT / "data" / "mena_cells.csv").set_index("cell_id")
P["tile"] = (np.floor(P.cell_id.map(cells.lon) / TILE).astype(int) * 1000
             + np.floor(P.cell_id.map(cells.lat) / TILE).astype(int))
P["year"] = pd.to_datetime(P.date).dt.year
rng = np.random.default_rng(0)
pairs = [("gbm", "gbm_memory"), ("gbm_memory", "gbm_memory_storage"), ("persist", "gbm_memory_storage")]
models = sorted(set(sum(pairs, ())) | {"clim"})
rows, by_year = [], []
for lead, q in P.groupby("lead"):
    sq = q.assign(**{m: (q[m] - q.y) ** 2 for m in models}).groupby(["tile", "year"])[models].sum()
    S = {m: sq[m].unstack("year").fillna(0.0) for m in models}      # tiles x years
    tiles, years = S["clim"].index.to_numpy(), S["clim"].columns.to_numpy()
    arr = {m: S[m].to_numpy() for m in models}
    draws = []
    for _ in range(1000):
        ti = rng.integers(0, len(tiles), len(tiles))
        yi = rng.integers(0, len(years), len(years))
        sub = {m: arr[m][np.ix_(ti, yi)].sum() for m in models}
        draws.append({f"{b} vs {a}": (sub[a] - sub[b]) / sub["clim"] for a, b in pairs})
    draws = pd.DataFrame(draws)
    for a, b in pairs:
        point = (arr[a].sum() - arr[b].sum()) / arr["clim"].sum()
        lo, hi = np.percentile(draws[f"{b} vs {a}"], [2.5, 97.5])
        yearly = (S[a].sum() - S[b].sum()) / S["clim"].sum()
        rows.append((lead, f"{b} vs {a}", round(point, 3), round(lo, 3), round(hi, 3),
                     int((yearly > 0).sum()), len(yearly)))
        by_year += [(lead, f"{b} vs {a}", int(y), round(v, 3)) for y, v in yearly.items()]
out = pd.DataFrame(rows, columns=["lead_months", "comparison", "bss_gain", "ci95_low", "ci95_high",
                                  "test_years_with_gain", "test_years"])
out.to_csv(TAB / "skill_gain_bootstrap.csv", index=False)
pd.DataFrame(by_year, columns=["lead_months", "comparison", "year", "bss_gain"]).to_csv(
    TAB / "skill_gain_by_year.csv", index=False)
print(out.to_string(index=False))
