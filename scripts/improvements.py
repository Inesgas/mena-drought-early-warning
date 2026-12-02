"""Three fixes for the weak points of the forecasts.

    safeguard   per country, a blend of the model and persistence fitted on the validation years,
                so the forecast is never worse than "same as now" where that rule is hard to beat
    irrigation  inputs that describe irrigation (mapped irrigated area, dry-season greenness) so the
                model can recognise irrigated land in a country it has not seen
    harvest     a direct model of harvest losses from January information, including cropland-only
                greenness at 250 m every 16 days

Tables go to outputs/tables, figures to outputs/figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import insights as I  # noqa: E402
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew.grid_maps import INK, MUTED, style  # noqa: E402

TAB, FIG, DATA = R.TAB, R.FIG, R.DATA
IRR = ["irr_frac", "dry_green"]


def bss(y, p, c):
    return 1 - brier_score_loss(y, p) / brier_score_loss(y, c)


def logit(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def add_irrigation(d):
    """Mapped irrigated share (GFSAD1000, 2010) and dry-season greenness relative to the wet season,
    both fixed per cell and computed from years before the test period."""
    g = pd.read_csv(DATA / "irrigation_gfsad.csv").set_index("cell_id")
    trn = d[d.year <= R.TRAIN_END]
    rain = trn.groupby(["cell_id", "month"]).rainfall.mean().unstack()
    ndvi = trn.groupby(["cell_id", "month"]).ndvi.mean().unstack()
    dry = rain.apply(lambda r: list(r.nsmallest(3).index), axis=1)
    wet = rain.apply(lambda r: list(r.nlargest(3).index), axis=1)
    dg = pd.Series({c: ndvi.loc[c, dry[c]].mean() / max(ndvi.loc[c, wet[c]].mean(), 1e-3) for c in ndvi.index})
    d = d.copy()
    d["irr_frac"] = d.cell_id.map(g.irr_major + g.irr_minor)
    d["dry_green"] = d.cell_id.map(dg)
    return d


# ----------------------------------------------------------------------------- safeguard

def safeguard(d, cells):
    """Country by country, a blend of the model and persistence, learned from out-of-sample years.

    The model is retrained three times (up to 2009, 2012 and 2015) and each time asked about the
    following three years, which gives nine years of out-of-sample forecasts (2010-2018). For each country
    a logistic blend of the model's log-odds and the current drought state is fitted to those
    years and applied to the test-year forecasts of the model trained on 2002-2018. Countries with
    too few cases use the regional blend.
    """
    ctry = cells.set_index("cell_id").country
    d = d.assign(country=d.cell_id.map(ctry))
    te = d.year.between(R.VALID_END + 1, 2024)
    tr_all = d.year.between(2002, R.VALID_END)
    per = (d.vci < R.THR).astype(float)
    folds = [(2009, (2010, 2012)), (2012, (2013, 2015)), (2015, (2016, 2018))]
    rows, preds = [], []

    def feats(idx, p):
        return np.column_stack([logit(p.loc[idx]), per.loc[idx]])

    for h in R.LEADS:
        y = I.target(d, h)
        m = y.notna()
        tm = ((d.month - 1 + h) % 12) + 1
        clim = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(y[tr_all & m].groupby([d.cell_id, tm]).mean()),
                         index=d.index).fillna(y[tr_all & m].mean())
        oos = []
        for end, (a0, b0) in folds:
            mf = I.model().fit(d.loc[d.year.between(2002, end) & m, I.COLS], y[d.year.between(2002, end) & m])
            idx = d.index[d.year.between(a0, b0) & m]
            oos.append(pd.Series(mf.predict_proba(d.loc[idx, I.COLS])[:, 1], index=idx))
        pv = pd.concat(oos)
        m2 = I.model().fit(d.loc[tr_all & m, I.COLS], y[tr_all & m])
        pt = pd.Series(m2.predict_proba(d.loc[te & m, I.COLS])[:, 1], index=d.index[te & m])
        glob = LogisticRegression(C=1.0).fit(feats(pv.index, pv), y[pv.index])
        out = pd.Series(index=pt.index, dtype=float)
        for c in d.country.unique():
            vi = pv.index[d.loc[pv.index, "country"] == c]
            ti = pt.index[d.loc[pt.index, "country"] == c]
            if len(ti) == 0:
                continue
            ok = len(vi) >= 100 and y[vi].nunique() == 2 and min(y[vi].sum(), (1 - y[vi]).sum()) >= 20
            lr = LogisticRegression(C=1.0).fit(feats(vi, pv), y[vi]) if ok else glob
            out.loc[ti] = lr.predict_proba(feats(ti, pt))[:, 1]
            yy = y[ti]
            if yy.nunique() == 2:
                rows.append({"lead_months": h, "country": c, "cells": int(d.loc[ti, "cell_id"].nunique()),
                             "own_weights": ok, "model": bss(yy, pt[ti], clim[ti]),
                             "persistence": bss(yy, per[ti], clim[ti]), "safeguarded": bss(yy, out[ti], clim[ti])})
        yt = y[pt.index]
        rows.append({"lead_months": h, "country": "All", "cells": int(d.loc[pt.index, "cell_id"].nunique()),
                     "own_weights": True, "model": bss(yt, pt, clim[pt.index]),
                     "persistence": bss(yt, per[pt.index], clim[pt.index]), "safeguarded": bss(yt, out, clim[pt.index])})
        preds.append(pd.DataFrame({"cell_id": d.loc[pt.index, "cell_id"], "date": d.loc[pt.index, "date"],
                                   "lead": h, "y": yt, "model": pt, "safeguarded": out}))
    S = pd.DataFrame(rows)
    S.round(3).to_csv(TAB / "safeguard.csv", index=False)
    pd.concat(preds).to_parquet(TAB / "safeguard_predictions.parquet")
    print(S[S.lead_months == 3].round(3).to_string(index=False))
    print(S[S.country == "All"].round(3).to_string(index=False))
    return S


# ----------------------------------------------------------------------------- irrigation

def irrigation(d, cells, lead=3):
    """Skill with and without the irrigation inputs, for every country and for each one left out."""
    d = add_irrigation(d)
    ctry = cells.set_index("cell_id").country
    d = d.assign(country=d.cell_id.map(ctry))
    y = I.target(d, lead)
    m = y.notna()
    tr, te = d.year.between(2002, R.VALID_END), d.year.between(R.VALID_END + 1, 2024)
    tm = ((d.month - 1 + lead) % 12) + 1
    clim = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(y[tr & m].groupby([d.cell_id, tm]).mean()),
                     index=d.index).fillna(y[tr & m].mean())
    with_irr = I.COLS + IRR
    rows = []
    counts = cells.country.value_counts()
    full0 = I.model().fit(d.loc[tr & m, I.COLS], y[tr & m])
    full1 = I.model().fit(d.loc[tr & m, with_irr], y[tr & m])
    s_all = te & m
    rows.append({"country": "All", "trained_with": bss(y[s_all], full0.predict_proba(d.loc[s_all, I.COLS])[:, 1], clim[s_all]),
                 "trained_with_irr": bss(y[s_all], full1.predict_proba(d.loc[s_all, with_irr])[:, 1], clim[s_all])})
    for c in counts[counts >= 8].index:
        inside = d.country == c
        s = te & m & inside
        if y[s].nunique() < 2:
            continue
        o0 = I.model().fit(d.loc[tr & m & ~inside, I.COLS], y[tr & m & ~inside])
        o1 = I.model().fit(d.loc[tr & m & ~inside, with_irr], y[tr & m & ~inside])
        rows.append({"country": c,
                     "trained_with": bss(y[s], full0.predict_proba(d.loc[s, I.COLS])[:, 1], clim[s]),
                     "trained_with_irr": bss(y[s], full1.predict_proba(d.loc[s, with_irr])[:, 1], clim[s]),
                     "left_out": bss(y[s], o0.predict_proba(d.loc[s, I.COLS])[:, 1], clim[s]),
                     "left_out_irr": bss(y[s], o1.predict_proba(d.loc[s, with_irr])[:, 1], clim[s])})
    T = pd.DataFrame(rows)
    T.round(3).to_csv(TAB / "irrigation_inputs.csv", index=False)
    print(T.round(3).to_string(index=False))
    return T


# ----------------------------------------------------------------------------- harvest

def crop_ndvi_16day():
    p = DATA / "crop_ndvi_16day_2001_2024.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p).dropna(subset=["ndvi"])
    c["date"] = pd.to_datetime(c.date)
    c = c[c.good >= 0.3]
    c["doy"] = c.date.dt.dayofyear
    base = c[c.date.dt.year <= R.TRAIN_END]
    stats = base.groupby(["cell_id", "doy"]).ndvi.agg(["min", "max"])
    c = c.join(stats, on=["cell_id", "doy"])
    c["cvci"] = ((c.ndvi - c["min"]) / (c["max"] - c["min"]).replace(0, np.nan)).clip(0, 1)
    return c


def harvest(d, cells):
    """Country-year harvest losses (official FAOSTAT wheat and barley, at least 15% below trend)
    predicted from what is known by the end of January; each year left out in turn."""
    S = pd.read_parquet(TAB / "season_predictions.parquet")
    S = S[S.issue == "Jan"]
    crop = set(cells.loc[cells.crop_frac >= 0.05, "cell_id"])
    ctry = cells.set_index("cell_id").country
    q = d[d.cell_id.isin(crop)].assign(country=lambda x: x.cell_id.map(ctry))
    # season so far: water balance and soil moisture from October to January, at the end of January
    jan = q[q.month == 1].groupby(["country", "year"]).agg(spei_4=("spei_3", "mean"), soil=("soil_z", "mean"),
                                                           vci_now=("vci", "mean"))
    fc = S.groupby(["country", "year"]).p.mean().rename("p_window")
    X = jan.join(fc, how="inner").reset_index()
    cn = crop_ndvi_16day()
    if cn is not None:
        late = cn[(cn.date.dt.month == 1) & (cn.date.dt.day >= 17)].assign(country=lambda x: x.cell_id.map(ctry))
        late = late[late.cell_id.isin(crop)]
        X = X.merge(late.assign(year=late.date.dt.year).groupby(["country", "year"]).cvci.mean().rename("crop_vci_250m").reset_index(),
                    on=["country", "year"], how="left")
    H = pd.read_csv(TAB / "season_vs_harvest_detail.csv")
    H = H[H.issue == "Jan"][["country", "year", "yield_anom", "loss"]]
    X = X.merge(H, on=["country", "year"]).dropna()
    sets = {"current conditions": ["vci_now"],
            "forecast for March–April": ["p_window"],
            "forecast + season so far": ["p_window", "spei_4", "soil", "vci_now"]}
    if "crop_vci_250m" in X:
        sets["+ cropland greenness at 250 m"] = ["p_window", "spei_4", "soil", "vci_now", "crop_vci_250m"]
    out = []
    for name, cols in sets.items():
        p = pd.Series(index=X.index, dtype=float)
        for yr in X.year.unique():
            tr, tst = X.year != yr, X.year == yr
            if X.loss[tr].nunique() < 2:
                continue
            lr = LogisticRegression(C=0.5, class_weight="balanced").fit(X.loc[tr, cols], X.loss[tr])
            p[tst] = lr.predict_proba(X.loc[tst, cols])[:, 1]
        ok = p.notna()
        fire = p >= 0.5
        out.append({"inputs": name, "country_years": int(ok.sum()), "loss_years": int(X.loss[ok].sum()),
                    "auc": roc_auc_score(X.loss[ok], p[ok]),
                    "loss_years_warned": (fire & X.loss)[ok].sum() / X.loss[ok].sum(),
                    "warnings_followed_by_loss": (fire & X.loss)[ok].sum() / max(fire[ok].sum(), 1)})
    O = pd.DataFrame(out)
    O.round(3).to_csv(TAB / "harvest_model.csv", index=False)

    # how early a harvest loss shows: cropland-only greenness at 250 m against the 1-degree index,
    # month by month through the season (no model, just the index averaged over cropland)
    if cn is not None:
        from scipy.stats import spearmanr
        rows = []
        for mo in (1, 2, 3, 4):
            c250 = cn[(cn.date.dt.month == mo) & cn.cell_id.isin(crop)].assign(country=lambda x: x.cell_id.map(ctry))
            c250 = c250.assign(year=c250.date.dt.year).groupby(["country", "year"]).cvci.mean().rename("v250")
            c1 = q[q.month == mo].groupby(["country", "year"]).vci.mean().rename("v1")
            Z = H.merge(pd.concat([c250, c1], axis=1).reset_index(), on=["country", "year"]).dropna()
            rows.append({"month": I.MONTHS[mo - 1], "country_years": len(Z),
                         "auc_cropland_250m": roc_auc_score(Z.loss, -Z.v250), "auc_1deg": roc_auc_score(Z.loss, -Z.v1),
                         "rho_cropland_250m": spearmanr(Z.v250, Z.yield_anom)[0], "rho_1deg": spearmanr(Z.v1, Z.yield_anom)[0]})
        Bm = pd.DataFrame(rows)
        Bm.round(3).to_csv(TAB / "harvest_by_month.csv", index=False)
        print(Bm.round(3).to_string(index=False))
    print(O.round(3).to_string(index=False))
    return O


def figure():
    style()
    S = pd.read_csv(TAB / "safeguard.csv")
    T = pd.read_csv(TAB / "irrigation_inputs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"wspace": 0.45, "width_ratios": [1.1, 1.1, 1]})
    ax = axes[0]
    q = S[(S.lead_months == 6) & (S.country != "All") & (S.cells >= 5)].sort_values("safeguarded")
    yy = np.arange(len(q))
    ax.scatter(q.model, yy, color="#1f6f8b", s=40, label="model", zorder=3)
    ax.scatter(q.persistence.clip(lower=-0.6), yy, color="#b9b2a5", s=40, marker="s", label="persistence", zorder=3)
    ax.scatter(q.safeguarded, yy, color="#d1495b", s=70, marker="D", label="safeguarded", zorder=4)
    ax.set_yticks(yy); ax.set_yticklabels(q.country)
    ax.axvline(0, color="#8c8478", lw=0.8)
    ax.set_xlim(-0.65, 0.85)
    ax.text(0, -0.19, "Countries with at least five vegetated cells.", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_title("Blending with \"same as now\", 6 months ahead", loc="left", fontsize=12)
    ax.set_xlabel("Brier skill (persistence below −0.6 shown at −0.6)", color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax = axes[1]
    t = T[T.country != "All"].sort_values("left_out")
    yy = np.arange(len(t))
    ax.hlines(yy, t.left_out, t.left_out_irr, color="#c9c3b8", lw=2)
    ax.scatter(t.left_out, yy, color="#e3a46f", s=40, label="left out, without irrigation inputs", zorder=3)
    ax.scatter(t.left_out_irr, yy, color="#1f6f8b", s=55, label="left out, with irrigation inputs", zorder=3)
    ax.set_yticks(yy); ax.set_yticklabels(t.country)
    ax.axvline(0, color="#8c8478", lw=0.8)
    ax.set_title("Countries never seen in training", loc="left", fontsize=12)
    ax.set_xlabel("Brier skill, 3 months ahead", color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax = axes[2]
    Bm = pd.read_csv(TAB / "harvest_by_month.csv")
    ax.plot(Bm.month, Bm.auc_cropland_250m, "-o", color="#1f6f8b", lw=2.2, label="cropland only, 250 m, every 16 days")
    ax.plot(Bm.month, Bm.auc_1deg, "-o", color="#b9b2a5", lw=1.4, label="all vegetation, 1° monthly")
    ax.axhline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
    ax.set_ylim(0.5, 0.85)
    ax.set_title("How early harvest losses show", loc="left", fontsize=12)
    ax.set_xlabel("greenness observed up to the end of", color=INK)
    ax.set_ylabel("ROC AUC, wheat and barley loss ≥ 15%", color=INK)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="y", length=0)
        a.grid(axis="y" if a is axes[2] else "x", color="#eeeae3", lw=0.6); a.set_axisbelow(True)
    fig.suptitle("Fixing the weak points", x=0.07, ha="left", y=1.03, fontsize=15, fontweight="semibold", color=INK)
    fig.savefig(FIG / "improvements.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(which):
    d, cells, _ = I.prepare()
    if "safeguard" in which:
        safeguard(d, cells)
    if "irrigation" in which:
        irrigation(d, cells)
    if "harvest" in which:
        harvest(d, cells)
    if {"safeguard", "irrigation", "harvest"} <= set(which) or "figure" in which:
        figure()


if __name__ == "__main__":
    main(sys.argv[1:] or ["safeguard", "irrigation", "harvest"])
