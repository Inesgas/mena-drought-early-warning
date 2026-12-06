"""Why the forecasts run on a 0.25-degree grid.

The system first ran on 1-degree cells (data/grid_1deg/). The same inputs were then exported from
Google Earth Engine on a 0.25-degree grid (data/; GRACE storage, which is far coarser than either
grid, is taken from the 1-degree cell that contains each fine cell). Two models are scored on the same 0.25-degree targets: the
1-degree model, whose forecast for a 1-degree cell is given to every fine cell inside it, and the
same boosted trees trained on the fine grid itself. Both use the operational inputs (current
conditions, drought memory, storage), learn from 2002-2015 for the validation years 2016-2018 and
from 2002-2018 for the test years 2019-2024, and are scored against each fine cell's own seasonal
average for the same calendar month.

The three steps run as separate processes because the 1-degree grid is loaded through MENA_DATA:
    forecast_1deg -> outputs/tables/fine_grid_forecast_1deg.parquet
    compare       -> outputs/tables/fine_grid_skill.csv
    figure        -> outputs/tables/fine_grid_example.csv, outputs/figures/fine_grid.png
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

COARSE = ROOT / "data" / "grid_1deg"
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
P1 = TAB / "fine_grid_forecast_1deg.parquet"
PERIODS = ((2015, (2016, 2018), "validation 2016-18"), (2018, (2019, 2024), "test 2019-24"))
EXAMPLE = dict(issued="2022-02-01", lead=1, extent=(-10.5, 11.8, 28.5, 37.6))


def _model():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def _inputs():
    import insights as I
    from mena_ew import features as F
    d, cells, _ = I.prepare()
    return I, d, cells, F.BASE + F.MEMORY + F.STORAGE


def forecast_1deg():
    """1-degree forecasts for the validation and test years (run on the 1-degree data)."""
    import run_forecasts as R
    I, d, _, cols = _inputs()
    out = []
    for h in R.LEADS:
        y = I.target(d, h)
        for fit_end, (a, b), _ in PERIODS:
            tr, te = d.year.between(2002, fit_end) & y.notna(), d.year.between(a, b)
            p = _model().fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[te, cols])[:, 1]
            out.append(pd.DataFrame({"parent": d.loc[te, "cell_id"].values, "date": d.loc[te, "date"].values,
                                     "lead": h, "p1": p}))
    pd.concat(out).to_parquet(P1)


def _parents(d):
    """The 1-degree cell containing each fine cell."""
    one = pd.read_csv(COARSE / "mena_cells.csv")
    key = pd.Series(one.cell_id.values, index=pd.MultiIndex.from_arrays([one.lon, one.lat]))
    lon, lat = np.floor(d.lon) + 0.5, np.floor(d.lat) + 0.5
    return pd.MultiIndex.from_arrays([lon, lat]).map(key)


def compare():
    """Both models on the fine-grid targets (run on the fine-grid data)."""
    import run_forecasts as R
    from sklearn.metrics import brier_score_loss, roc_auc_score
    I, d, cells, cols = _inputs()
    d["parent"] = _parents(d)
    P = pd.read_parquet(P1)
    rows = []
    for h in R.LEADS:
        y = I.target(d, h)
        tm = ((d.month - 1 + h) % 12) + 1
        for fit_end, (a, b), label in PERIODS:
            tr, te = d.year.between(2002, fit_end) & y.notna(), d.year.between(a, b) & y.notna()
            clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": y})[tr].groupby(["c", "tm"]).y.mean()
            cl = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[tr].mean())
            pq = _model().fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[te, cols])[:, 1]
            p1 = d.loc[te, ["parent", "date"]].assign(lead=h).merge(P, on=["parent", "date", "lead"], how="left").p1.to_numpy()
            ok = ~np.isnan(p1)
            yt, c = y[te].to_numpy()[ok], cl[te].to_numpy()[ok]
            ref = brier_score_loss(yt, c)
            bss = lambda p: 1 - brier_score_loss(yt, p[ok]) / ref
            rows.append(dict(lead=h, period=label, cases=int(ok.sum()), bss_1deg_model=bss(p1), bss_025_model=bss(pq),
                             bss_mean_of_both=bss((p1 + pq) / 2), auc_1deg=roc_auc_score(yt, p1[ok]),
                             auc_025=roc_auc_score(yt, pq[ok])))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).round(4).to_csv(TAB / "fine_grid_skill.csv", index=False)


def figure():
    """One forecast on both grids next to what happened (run on the fine-grid data)."""
    I, d, cells, cols = _inputs()
    h, issued = EXAMPLE["lead"], pd.Timestamp(EXAMPLE["issued"])
    y = I.target(d, h)
    tr = d.year.between(2002, 2018) & y.notna()
    now = d.date.eq(issued)
    fine = d.loc[now, ["cell_id"]].merge(cells, on="cell_id")
    fine["p"] = _model().fit(d.loc[tr, cols], y[tr]).predict_proba(d.loc[now, cols])[:, 1]
    fine["obs"] = y[now].to_numpy()
    P = pd.read_parquet(P1)
    P = P[(P.lead == h) & (pd.to_datetime(P.date) == issued)]
    one = pd.read_csv(COARSE / "mena_cells.csv").merge(P, left_on="cell_id", right_on="parent")
    pd.concat([one[["lon", "lat", "p1"]].rename(columns={"p1": "p"}).assign(grid="1deg"),
               fine[["lon", "lat", "p", "obs"]].assign(grid="025")]).round(4).to_csv(TAB / "fine_grid_example.csv", index=False)
    plot()


def plot():
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.colors import ListedColormap, Normalize
    from mena_ew import grid_maps as G
    E = pd.read_csv(TAB / "fine_grid_example.csv")
    one, fine = E[E.grid == "1deg"], E[E.grid == "025"]
    G.style()
    fig = plt.figure(figsize=(13.5, 3.6))
    axes = [fig.add_axes([0.01 + k * 0.33, 0.3, 0.31, 0.62]) for k in range(3)]
    norm, cmap = Normalize(0, 1), plt.get_cmap("YlOrBr")
    two = ListedColormap(["#cfdccf", "#7a3b12"])
    panels = ((one, "p", 1.0, cmap, "Forecast, 1° model"), (fine, "p", 0.25, cmap, "Forecast, 0.25° model"),
              (fine, "obs", 0.25, two, "What happened"))
    for ax, (v, col, size, cm, title) in zip(axes, panels):
        G.base_map(ax, EXAMPLE["extent"])
        v = v.dropna(subset=[col])
        ax.add_collection(PatchCollection([plt.Rectangle((x - size / 2, yy - size / 2), size, size) for x, yy in zip(v.lon, v.lat)],
                                          facecolor=cm(norm(v[col].to_numpy())), edgecolor="none", zorder=3))
        G.overlay(ax)
        ax.set_title(title, loc="left", pad=6)
    cax = fig.add_axes([0.12, 0.2, 0.42, 0.04])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("Probability of vegetation drought in March 2022, issued at the start of February", color=G.MUTED)
    for k, (c, t) in enumerate((("#7a3b12", "In drought"), ("#cfdccf", "Not in drought"))):
        fig.patches.append(plt.Rectangle((0.71 + k * 0.12, 0.2), 0.012, 0.04, transform=fig.transFigure, color=c))
        fig.text(0.726 + k * 0.12, 0.22, t, va="center", fontsize=9, color=G.MUTED)
    save_figure(fig, FIG / "fine_grid.png", dpi=150, bbox_inches="tight")


def main():
    coarse = dict(os.environ, MENA_DATA=str(COARSE))
    run = lambda step, e=None: subprocess.run([sys.executable, __file__, step], env=e, check=True)
    run("forecast_1deg", coarse)
    run("compare")
    run("figure")


if __name__ == "__main__":
    {"forecast_1deg": forecast_1deg, "compare": compare, "figure": figure, "plot": plot}.get(
        sys.argv[1] if len(sys.argv) > 1 else "", main)()
