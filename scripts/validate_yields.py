"""Do the forecasts anticipate real harvest losses?

Takes the forecast issued in January for April (3-month lead), averages it over each country's
vegetated cells, and compares it with that year's wheat and barley yield departure from trend
(FAOSTAT). Test years only (2019-2023), so this is a small sample and is reported as such.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FAO_NAMES = {"Iran (Islamic Republic of)": "Iran", "Syrian Arab Republic": "Syria"}
RAINFED = ["Morocco", "Algeria", "Tunisia", "Libya", "Syria", "Iraq", "Iran", "Jordan"]

fao = pd.read_csv(ROOT / "data" / "validation" / "faostat_wheat_barley.csv")
fao = fao[(fao.Element == "Yield") & (fao.Flag == "A")].assign(country=lambda x: x.Area.replace(FAO_NAMES))  # official figures only
rows = []
for (c, item), g in fao.groupby(["country", "Item"]):
    g = g.set_index("Year").Value.sort_index().loc[2001:2023]
    if len(g) < 18 or c not in RAINFED + ["Egypt", "Saudi Arabia"]:
        continue
    trn = g.loc[:2018]
    b = np.polyfit(trn.index, np.log(trn.values), 1)  # trend fitted on pre-test years only
    rows.append(pd.DataFrame({"country": c, "item": item, "year": g.index, "yield_anom": np.log(g.values) - np.polyval(b, g.index)}))
y = pd.concat(rows).groupby(["country", "year"]).yield_anom.mean().reset_index()

P = pd.read_parquet(TAB / "test_predictions.parquet")
jan = P[(P.lead == 3) & (P.date.dt.month == 1)]
best = "best" if "best" in jan else "gbm_memory"
f = jan.groupby(["country", jan.date.dt.year]).agg(p_drought_april=(best, "mean"), persistence=("persist", "mean")).reset_index().rename(columns={"date": "year"})
m = f.merge(y, on=["country", "year"])
out = []
for grp, q in (("rain-fed", m[m.country.isin(RAINFED)]), ("Egypt and Saudi Arabia", m[m.country.isin(["Egypt", "Saudi Arabia"])])):
    if len(q) >= 6:
        out.append({"group": grp, "country_years": len(q), "years": f"{q.year.min()}-{q.year.max()}",
                    "spearman_forecast_vs_yield": round(spearmanr(q.p_drought_april, q.yield_anom)[0], 2),
                    "spearman_persistence_vs_yield": round(spearmanr(q.persistence, q.yield_anom)[0], 2)})
res = pd.DataFrame(out)
res.to_csv(TAB / "validation_forecast_vs_yield.csv", index=False)
m.round(3).to_csv(TAB / "validation_forecast_vs_yield_detail.csv", index=False)
print(res.to_string(index=False))
