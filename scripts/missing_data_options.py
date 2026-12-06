"""How should the forecast treat missing GRACE and NDVI months? Pick on the validation years.

Each option is run through the full model (boosted trees with drought memory and storage). The
choice is made on the validation years 2016-2018, which contain the 11-month gap between GRACE and
GRACE-FO; the test years 2019-2024 are reported only to show what the choice costs or gains.

Writes outputs/tables/missing_data_options.csv.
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
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew import indices, quality  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

OPTIONS = [("neighbours", "gap"), ("neighbours", "carry"), ("neighbours", "climate"), ("neighbours", "eof"),
           ("neighbours", "linear"), ("neighbours", "interp2"), ("none", "gap"), ("neighbours", "ar"),
           ("neighbours", "wb")]


def frame(ndvi_option: str):
    if ndvi_option == "none":
        grid, _ = quality.load_grid(R.DATA)
        grid["date"] = pd.to_datetime(grid.date)
        grid["ndvi_filled"] = False
        cells = pd.read_csv(R.DATA / "mena_cells.csv")
        R.CELLS = cells[cells.country.isin(indices.MENA)]
        R.GRID = grid
    else:
        grid = R.load_inputs()
    df = indices.prepare(grid, pd.read_csv(R.DATA / "mena_cells.csv"))
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, R.TRAIN_END)), (2001, R.TRAIN_END))
    cells = df.groupby("cell_id")[["veg_frac"]].first()
    keep = cells.index[cells.veg_frac.ge(0.1) & df.groupby("cell_id").vci_dt.count().ge(200)]
    return df[df.cell_id.isin(keep)]


def bss(y, p, c):
    return 1 - brier_score_loss(y, p) / brier_score_loss(y, c)


def main():
    rows, cache = [], {}
    only = [a for a in sys.argv[1:] if not a.startswith("--")]  # optionally a subset, e.g. "interp2"
    cols = F.BASE + F.MEMORY + F.STORAGE
    for ndvi_opt, grace_opt in OPTIONS:
        if only and grace_opt not in only:
            continue
        if ndvi_opt not in cache:
            cache[ndvi_opt] = frame(ndvi_opt)
        df = cache[ndvi_opt]
        d = F.build(df, F.cell_traits(df, R.TRAIN_END), F.storage_features(R.grace_input(grace_opt), R.TRAIN_END))
        g = d.groupby("cell_id", sort=False)
        tr, va, te = d.year.between(2002, R.TRAIN_END), d.year.between(R.TRAIN_END + 1, R.VALID_END), d.year.between(R.VALID_END + 1, 2024)
        for h in R.LEADS:
            y = (g.vci.shift(-h) < R.THR).astype(float).where(g.vci.shift(-h).notna())
            y = y.where(~g.ndvi_filled.shift(-h).fillna(True).astype(bool)).where(~R.crosses(d, h))
            m = y.notna()
            tm = ((d.month - 1 + h) % 12) + 1
            clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": y})[tr & m].groupby(["c", "tm"]).y.mean()
            c = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[tr & m].mean())
            mk = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                        l2_regularization=1.0, random_state=0)
            m1 = mk().fit(d.loc[tr & m, cols], y[tr & m])
            v = bss(y[va & m], m1.predict_proba(d.loc[va & m, cols])[:, 1], c[va & m])
            m2 = mk().fit(d.loc[(tr | va) & m, cols], y[(tr | va) & m])
            t = bss(y[te & m], m2.predict_proba(d.loc[te & m, cols])[:, 1], c[te & m])
            rows.append(dict(ndvi=ndvi_opt, grace=grace_opt, lead_months=h, bss_validation=round(v, 3), bss_test=round(t, 3)))
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out["usable_live"] = ~out.grace.isin(["linear", "interp2"])
    f = R.TAB / "missing_data_options.csv"
    if only and f.exists():  # a subset was rerun: keep the other options' rows
        prev = pd.read_csv(f)
        out = pd.concat([prev[~prev.grace.isin(out.grace.unique())], out], ignore_index=True)
    out.to_csv(f, index=False)
    print(out.pivot_table(index=["ndvi", "grace"], columns="lead_months", values=["bss_validation", "bss_test"]))


FOLDS = [(2009, (2010, 2012)), (2012, (2013, 2015)), (2015, (2016, 2018))]
LIVE = ["carry", "gap", "climate", "eof", "ar", "wb"]


def cv():
    """Rolling-origin check of the live options: train up to a year, score the next three years.

    Three folds give the choice more than the three validation years alone. The test years
    2019-2024 stay untouched. Writes outputs/tables/missing_data_cv.csv.
    """
    df = frame("neighbours")
    cols = F.BASE + F.MEMORY + F.STORAGE
    rows = []
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    for opt in [o for o in LIVE if not only or o in only]:
        d = F.build(df, F.cell_traits(df, R.TRAIN_END), F.storage_features(R.grace_input(opt), R.TRAIN_END))
        g = d.groupby("cell_id", sort=False)
        for h in R.LEADS:
            y = (g.vci.shift(-h) < R.THR).astype(float).where(g.vci.shift(-h).notna())
            y = y.where(~g.ndvi_filled.shift(-h).fillna(True).astype(bool)).where(~R.crosses(d, h))
            m = y.notna()
            tm = ((d.month - 1 + h) % 12) + 1
            for end, (a, b) in FOLDS:
                tr, te = d.year.between(2002, end), d.year.between(a, b)
                clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": y})[tr & m].groupby(["c", "tm"]).y.mean()
                c = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[tr & m].mean())
                mod = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                     l2_regularization=1.0, random_state=0).fit(d.loc[tr & m, cols], y[tr & m])
                rows.append(dict(grace=opt, lead_months=h, fold=f"{a}-{b}",
                                 bss=round(bss(y[te & m], mod.predict_proba(d.loc[te & m, cols])[:, 1], c[te & m]), 3)))
                print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    f = R.TAB / "missing_data_cv.csv"
    if only and f.exists():
        prev = pd.read_csv(f)
        out = pd.concat([prev[~prev.grace.isin(out.grace.unique())], out], ignore_index=True)
    out.to_csv(f, index=False)
    print(out.groupby("grace").bss.mean().sort_values())


LABELS = {"carry": "Repeat last observed month", "gap": "Leave empty (trees handle it)",
          "climate": "Boosted trees on climate", "eof": "EOFs regressed on climate",
          "interp2": "Interpolate gaps ≤ 2 months", "linear": "Interpolate all gaps",
          "ar": "Autoregressive forecast", "wb": "Water-balance bridge, forward"}


def plot():
    import matplotlib.pyplot as plt
    from mena_ew.grid_maps import INK, MUTED, style
    style()
    o = pd.read_csv(R.TAB / "missing_data_options.csv")
    o = o[o.ndvi == "neighbours"]
    v = o.groupby("grace").bss_validation.mean()
    t6 = o[o.lead_months == 6].set_index("grace").bss_test
    order = v.sort_values().index
    chosen = R.GRACE_OPTION  # chosen on the validation years and the rolling check together
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, series, title, xl in ((axes[0], v, "Validation 2016–2018 (used to choose)", "Brier skill, mean of 1, 3, 6 months"),
                                  (axes[1], t6, "Test 2019–2024, 6 months ahead", "Brier skill")):
        for i, g in enumerate(order):
            live = g not in ("linear", "interp2")
            c = "#1f6f8b" if g == chosen else ("#b9c6cc" if live else "#e3c9b0")
            ax.barh(i, series[g], color=c, hatch=None if live else "///", edgecolor="white")
            ax.text(series[g] + 0.002, i, f"{series[g]:.3f}", va="center", fontsize=8.5,
                    color=INK if g == chosen else MUTED)
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.set_xlabel(xl, color=MUTED)
        lo = series.min() - 0.03
        ax.set_xlim(max(0, lo), series.max() + 0.03)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([LABELS.get(g, g) for g in order])
    fig.suptitle("Treating missing GRACE months in a forecast", x=0.01, ha="left", y=1.04, fontsize=14,
                 fontweight="semibold", color=INK)
    fig.text(0.01, -0.06, "Blue: the treatment used, chosen on the validation years and the rolling check together. Hatched: uses months a forecaster would "
             "not yet have, shown for reference only. Axes start above zero to show the differences.",
             fontsize=8.5, color=MUTED)
    save_figure(fig, R.FIG / "missing_data_options.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    elif "--cv" in sys.argv:
        cv(); plot()
    else:
        main(); plot()
