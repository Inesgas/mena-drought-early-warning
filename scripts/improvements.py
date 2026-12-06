"""Three fixes for the weak points of the forecasts.

    safeguard   per country, a blend of the model and persistence fitted on the validation years,
                so the forecast is never worse than "same as now" where that rule is hard to beat
    irrigation  inputs that describe irrigation (mapped irrigated area, dry-season greenness) so the
                model can recognise irrigated land in a country it has not seen
    harvest     a direct model of harvest losses from what is known by the end of each month from
                January to April: rain so far, water balance and cropland-only greenness at 250 m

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
from mena_ew.grid_maps import INK, MUTED, style  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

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
            mf = I.model(h).fit(d.loc[d.year.between(2002, end) & m, I.COLS], y[d.year.between(2002, end) & m])
            idx = d.index[d.year.between(a0, b0) & m]
            oos.append(pd.Series(mf.predict_proba(d.loc[idx, I.COLS])[:, 1], index=idx))
        pv = pd.concat(oos)
        m2 = I.model(h).fit(d.loc[tr_all & m, I.COLS], y[tr_all & m])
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
    full0 = I.model(lead).fit(d.loc[tr & m, I.COLS], y[tr & m])
    full1 = I.model(lead).fit(d.loc[tr & m, with_irr], y[tr & m])
    s_all = te & m
    rows.append({"country": "All", "trained_with": bss(y[s_all], full0.predict_proba(d.loc[s_all, I.COLS])[:, 1], clim[s_all]),
                 "trained_with_irr": bss(y[s_all], full1.predict_proba(d.loc[s_all, with_irr])[:, 1], clim[s_all])})
    for c in counts[counts >= 8 * R.per_deg()].index:
        inside = d.country == c
        s = te & m & inside
        if y[s].nunique() < 2:
            continue
        o0 = I.model(lead).fit(d.loc[tr & m & ~inside, I.COLS], y[tr & m & ~inside])
        o1 = I.model(lead).fit(d.loc[tr & m & ~inside, with_irr], y[tr & m & ~inside])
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
    """Cropland-only MODIS NDVI at 250 m, one value per grid cell and 16-day composite.

    Composites with less than 30% good-quality cropland pixels are dropped. Each composite is dated
    by the last day it covers, so that a month only counts composites that ended within it. Two
    unsupervised normalisations per cell and composite period are added, both on 2001-2015: a VCI
    (position between the minimum and maximum) and a z-score. They use no harvest information."""
    p = DATA / "crop_ndvi_16day_2001_2024.parquet"
    if not p.exists():
        p = p.with_suffix(".csv")
    if not p.exists():
        return None
    c = (pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)).dropna(subset=["ndvi"])
    c["start"] = pd.to_datetime(c.date)
    c["date"] = c.start + pd.Timedelta(days=15)  # last day covered by the composite
    c = c[c.good >= 0.3]
    c["doy"] = c.start.dt.dayofyear
    base = c[c.start.dt.year <= R.TRAIN_END]
    stats = base.groupby(["cell_id", "doy"]).ndvi.agg(["min", "max", "mean", "std"])
    c = c.join(stats, on=["cell_id", "doy"])
    c["cvci"] = ((c.ndvi - c["min"]) / (c["max"] - c["min"]).replace(0, np.nan)).clip(0, 1)
    c["cz"] = (c.ndvi - c["mean"]) / c["std"].replace(0, np.nan)
    return c


HARVEST_INPUTS = {"rain so far": ["rain_cum"],
                  "water balance": ["rain_cum", "spei_6", "soil_z"],
                  "cropland greenness": ["cvci_mean", "cz_now"],
                  "water + greenness": ["rain_cum", "spei_6", "soil_z", "cvci_mean", "cz_now"]}
ISSUE = {"Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4}
LOSS = np.log(0.85)  # at least 15% below trend


def harvest_series(source: str = "usda"):
    """Wheat and barley figures for the rain-fed producers, 2001-2023, as log values.

    source="usda" (the main record): USDA Production, Supply and Distribution estimates, complete for
    every country and year, which adds Libya and fills the years Iraq did not report officially.
    source="fao": FAOSTAT figures flagged official (A) only, kept as an independent check.

    Yield is kept per crop, so a country-year departure is the mean over the crops. Production is
    the sum of the two crops, so it also counts fields that were sown but never harvested. A series
    needs at least 15 years."""
    out = []
    if source == "usda":
        u = pd.read_csv(DATA / "validation" / "usda_psd_wheat_barley.csv")
        u = u[u.country.isin(I.RAINFED) & u.market_year.between(2001, 2023)]
        u = u[(u.production_1000t > 0) & (u.area_harvested_1000ha > 0)]
        out.append(pd.DataFrame({"target": "yield", "country": u.country, "series": u.crop, "year": u.market_year,
                                 "logv": np.log(u.production_1000t / u.area_harvested_1000ha)}))
        p = u.groupby(["country", "market_year"]).agg(v=("production_1000t", "sum"), n=("crop", "size")).reset_index()
        p = p[p.n == 2]
        out.append(pd.DataFrame({"target": "production", "country": p.country, "series": "wheat+barley",
                                 "year": p.market_year, "logv": np.log(p.v)}))
    else:
        fao = pd.read_csv(DATA / "validation" / "faostat_wheat_barley.csv").assign(country=lambda x: x.Area.replace(I.FAO_NAMES))
        fao = fao[fao.country.isin(I.RAINFED) & fao.Year.between(2001, 2023)]
        y = fao[(fao.Element == "Yield") & (fao.Flag == "A") & (fao.Value > 0)]
        out.append(pd.DataFrame({"target": "yield", "country": y.country, "series": y.Item, "year": y.Year, "logv": np.log(y.Value)}))
        p = fao[fao.Element == "Production"].groupby(["country", "Year"]).agg(v=("Value", "sum"), ok=("Flag", lambda f: (f == "A").all() and len(f) == 2))
        p = p[p.ok & (p.v > 0)].reset_index()
        out.append(pd.DataFrame({"target": "production", "country": p.country, "series": "wheat+barley", "year": p.Year, "logv": np.log(p.v)}))
    L = pd.concat(out, ignore_index=True)
    n = L.groupby(["target", "country", "series"]).year.transform("size")
    return L[n >= 15].reset_index(drop=True)


def harvest_sources():
    """How closely the USDA record agrees with the official FAOSTAT figures where both exist."""
    a = departures(harvest_series("fao")); b = departures(harvest_series("usda"))
    m = a.merge(b, on=["target", "country", "year"], suffixes=("_fao", "_usda"))
    rows = [{"target": t, "country": "All", "years": len(g), "r": g.anom_fao.corr(g.anom_usda),
             "same_loss_flag": (g.loss_fao == g.loss_usda).mean()} for t, g in m.groupby("target")]
    rows += [{"target": t, "country": c, "years": len(g), "r": g.anom_fao.corr(g.anom_usda),
              "same_loss_flag": (g.loss_fao == g.loss_usda).mean()} for (t, c), g in m.groupby(["target", "country"])]
    out = pd.DataFrame(rows)
    out.round(3).to_csv(TAB / "harvest_sources.csv", index=False)
    return out


def departures(L, train_years=None):
    """Country-year departures from each series' log-linear trend, the trend fitted on the training
    years only (all years when none are given), then averaged over the series of a country."""
    rows = []
    for _, g in L.groupby(["target", "country", "series"]):
        fit = g if train_years is None else g[g.year.isin(train_years)]
        b = np.polyfit(fit.year, fit.logv, 1)
        rows.append(g.assign(anom=g.logv - np.polyval(b, g.year)))
    r = pd.concat(rows).groupby(["target", "country", "year"]).anom.mean().reset_index()
    return r.assign(loss=r.anom <= LOSS)


def harvest_targets():
    """Departures with the trend fitted on all years, for description and the area check."""
    return departures(harvest_series())


def season_features(d, cells, cn, month):
    """What is known about the growing season by the end of a month (January to April), averaged
    over each country's cropland with cells weighted by their cropland share. The season starts in
    September of the year before the harvest; harvest years whose season starts before the record
    (2001) are left out. Missing values stay missing here and are filled inside each fold."""
    crop = cells[cells.crop_frac >= 0.05].set_index("cell_id")
    w = crop.crop_frac
    sm = (month - 9) % 12
    start = d.date.min()
    first_hy = start.year + (1 if start.month <= 9 else 2)  # first harvest whose September is on record

    def season(x, m):
        return x.assign(hy=x.year + (m >= 9), sm=(m - 9) % 12)

    q = d[d.cell_id.isin(crop.index)]
    q = season(q, q.month)
    q = q[(q.sm <= sm) & (q.hy >= first_hy)].assign(w=lambda x: x.cell_id.map(w))

    def wavg(x, col, by=("country", "hy")):
        x = x.dropna(subset=[col])
        return x.groupby(list(by)).apply(lambda g: np.average(g[col], weights=g.w))

    now = q[q.sm == sm]
    rain = q.groupby(["country", "hy", "cell_id"]).agg(rainfall=("rainfall", "sum"), months=("rainfall", "count")).reset_index()
    rain = rain[rain.months == sm + 1].assign(w=lambda x: x.cell_id.map(w))  # complete seasons only
    spring = q[q.sm >= 5]  # February onward
    X = pd.DataFrame({"rain_cum": wavg(rain, "rainfall"), "spei_6": wavg(now, "spei_6"),
                      "soil_z": wavg(now, "soil_z"), "vci_grid": wavg(now, "vci"),
                      "spei_3": wavg(now, "spei_3"), "spei_12": wavg(now, "spei_12"), "tws": wavg(now, "tws_z"),
                      "tmax": wavg(spring, "tmax_z") if len(spring) else np.nan,
                      "vpd": wavg(spring, "vpd_z") if len(spring) else np.nan})
    c = cn[cn.cell_id.isin(crop.index)]
    c = season(c.assign(year=c.date.dt.year), c.date.dt.month)
    c = c[(c.sm <= sm) & (c.sm >= 4) & (c.hy >= first_hy)]
    c = c.assign(country=lambda x: x.cell_id.map(crop.country), w=lambda x: x.cell_id.map(w))
    X["cvci_mean"] = wavg(c, "cvci")
    last = c[c.date.dt.month == month]
    last = last[last.date == last.groupby("hy").date.transform("max")]  # latest composite of the month
    X["cz_now"] = wavg(last, "cz")
    X["cvci_now"] = wavg(last, "cvci")
    peak = c.dropna(subset=["cz"]).groupby(["country", "hy", "cell_id"]).cz.max().reset_index().assign(w=lambda x: x.cell_id.map(w))
    X["cz_peak"] = wavg(peak, "cz")
    return X.reset_index().rename(columns={"hy": "year"})


def _within_country(X, train, cols):
    """Each input as a departure from its own country's mean, using the training years only.
    A missing value becomes zero, the country's training mean, so a gap carries no signal."""
    Z = X[cols].copy()
    for col in cols:
        g = X[train].groupby("country")[col]
        Z[col] = (X[col] - X.country.map(g.mean())) / X.country.map(g.std()).replace(0, np.nan)
    return Z.fillna(0)


def harvest_frame(L, season):
    """Country-years that have a harvest figure and season inputs. Departures are attached later,
    fold by fold."""
    keys = L[["target", "country", "year"]].drop_duplicates()
    return keys.merge(season, on=["country", "year"]).reset_index(drop=True)


def fold_labels(L, X, yr):
    """Departures and loss flags for the rows of X, with trends fitted without year yr."""
    D = departures(L[L.target.isin(X.target.unique())], train_years=set(L.year.unique()) - {yr})
    return X[["target", "country", "year"]].merge(D, on=["target", "country", "year"], how="left")


def harvest_loyo(X, L, cols):
    """Ridge regression of the harvest departure, each year left out in turn: the trend, the
    within-country scaling, the gap filling and the penalty all use the other years only. Returns
    the score (minus the predicted departure) and the left-out year's own label."""
    from sklearn.linear_model import RidgeCV
    score, anom, loss = (pd.Series(np.nan, index=X.index) for _ in range(3))
    for yr in np.sort(X.year.unique()):
        tr, te = X.year != yr, X.year == yr
        lab = fold_labels(L, X, yr)
        Z = _within_country(X, tr, cols)
        m = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(Z[tr], lab.anom[tr])
        score[te] = -m.predict(Z[te])
        anom[te], loss[te] = lab.anom[te], lab.loss[te].astype(float)
    return score, anom, loss.astype(bool)


def _auc_ci(y, s, years, n=1000, seed=0):
    """Bootstrap interval for the AUC, resampling whole years (all countries in a year together)."""
    rng = np.random.default_rng(seed)
    uy = np.unique(years)
    idx = {u: np.flatnonzero(years == u) for u in uy}
    vals = []
    for _ in range(n):
        k = np.concatenate([idx[u] for u in rng.choice(uy, len(uy))])
        if y[k].min() != y[k].max():
            vals.append(roc_auc_score(y[k], s[k]))
    return np.percentile(vals, [5, 95])


def harvest_area_share():
    """In years when production fell at least 15% below trend, the share of the fall that is
    harvested area (area departure over production departure), from the USDA record."""
    u = pd.read_csv(DATA / "validation" / "usda_psd_wheat_barley.csv")
    u = u[u.country.isin(I.RAINFED) & u.market_year.between(2001, 2023)]
    w = u.groupby(["country", "market_year"]).agg(area=("area_harvested_1000ha", "sum"), prod=("production_1000t", "sum"),
                                                  n=("crop", "size"))
    w = w[(w.n == 2) & (w.area > 0) & (w["prod"] > 0)]
    dec = []
    for c, g in w.groupby(level=0):
        g = g.droplevel(0)
        if len(g) < 15:
            continue
        a_ = {k: np.log(g[k]) - np.polyval(np.polyfit(g.index, np.log(g[k]), 1), g.index) for k in ("area", "prod")}
        dec.append(pd.DataFrame({"country": c, "year": g.index, "area": a_["area"], "production": a_["prod"]}))
    dec = pd.concat(dec)
    bad = dec[dec.production <= LOSS]
    return pd.DataFrame([{"loss_years": len(bad), "share_from_area": (bad.area / bad.production).clip(0, 1).mean(),
                          "share_from_area_median": (bad.area / bad.production).clip(0, 1).median()}])


def harvest_season_frames(d, cells):
    cn = crop_ndvi_16day()
    return {mon: season_features(d, cells, cn, mo) for mon, mo in ISSUE.items()}


def harvest(d, cells, frames=None):
    """Harvest losses (wheat and barley at least 15% below trend) predicted from what is known by the
    end of each month from January to April, each year left out in turn (see harvest_loyo)."""
    from scipy.stats import spearmanr
    frames = frames or harvest_season_frames(d, cells)
    L = harvest_series()
    rows, scored = [], []
    for mon, Xf in frames.items():
        for target, Lt in L.groupby("target"):
            X = harvest_frame(Lt, Xf)
            for name, cols in HARVEST_INPUTS.items():
                s, anom, loss = harvest_loyo(X, Lt, cols)
                lo, hi = _auc_ci(loss.to_numpy(), s.to_numpy(), X.year.to_numpy())
                rows.append({"target": target, "known_by_end_of": mon, "inputs": name, "country_years": len(X),
                             "loss_years": int(loss.sum()), "auc": roc_auc_score(loss, s), "auc_5": lo, "auc_95": hi,
                             "spearman": spearmanr(-s, anom)[0]})
                if name == "water + greenness":
                    scored.append(X[["country", "year"]].assign(anom=anom, loss=loss, target=target, known_by_end_of=mon, score=s))
            for col, lab in (("vci_grid", "0.25° greenness, all vegetation"), ("cvci_now", "250 m greenness, cropland")):
                ok = X[col].notna()
                rows.append({"target": target, "known_by_end_of": mon, "inputs": lab, "country_years": int(ok.sum()),
                             "loss_years": int(loss[ok].sum()), "auc": roc_auc_score(loss[ok], -X.loc[ok, col]),
                             "spearman": spearmanr(X.loc[ok, col], anom[ok])[0]})
    O = pd.DataFrame(rows)
    O.round(3).to_csv(TAB / "harvest_model.csv", index=False)
    Sc = pd.concat(scored)
    Sc.round(3).to_csv(TAB / "harvest_scores.csv", index=False)
    byc = []
    for (target, mon, c), g in Sc.groupby(["target", "known_by_end_of", "country"]):
        byc.append({"target": target, "known_by_end_of": mon, "country": c, "years": len(g), "loss_years": int(g.loss.sum()),
                    "auc": roc_auc_score(g.loss, g.score) if g.loss.nunique() > 1 else np.nan,
                    "spearman": spearmanr(-g.score, g.anom)[0]})
    B = pd.DataFrame(byc)
    B.round(3).to_csv(TAB / "harvest_by_country.csv", index=False)
    share = harvest_area_share()
    share.round(3).to_csv(TAB / "harvest_area_share.csv", index=False)
    print(harvest_sources().round(2).to_string(index=False))
    # the same model on the official FAOSTAT record, as a check
    chk = []
    Lf = harvest_series("fao")
    for mon, Xf in frames.items():
        for target, Lt in Lf.groupby("target"):
            X = harvest_frame(Lt, Xf)
            s_, a_, l_ = harvest_loyo(X, Lt, HARVEST_INPUTS["water + greenness"])
            chk.append({"source": "FAOSTAT official", "target": target, "known_by_end_of": mon, "country_years": len(X),
                        "loss_years": int(l_.sum()), "auc": roc_auc_score(l_, s_)})
    pd.DataFrame(chk).round(3).to_csv(TAB / "harvest_model_fao_check.csv", index=False)
    print(O.pivot_table(index=["target", "inputs"], columns="known_by_end_of", values="auc")[list(ISSUE)].round(3).to_string())
    print(B[B.known_by_end_of == "Apr"].round(2).to_string(index=False)); print(share.round(3))
    return O


def figure():
    style()
    S = pd.read_csv(TAB / "safeguard.csv")
    T = pd.read_csv(TAB / "irrigation_inputs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), gridspec_kw={"wspace": 0.45, "width_ratios": [1.1, 1.1, 1]})
    ax = axes[0]
    q = S[(S.lead_months == 6) & (S.country != "All") & (S.cells >= 5 * R.per_deg())].sort_values("safeguarded")
    yy = np.arange(len(q))
    ax.scatter(q.model, yy, color="#1f6f8b", s=40, label="model", zorder=3)
    ax.scatter(q.persistence.clip(lower=-0.6), yy, color="#b9b2a5", s=40, marker="s", label="persistence", zorder=3)
    ax.scatter(q.safeguarded, yy, color="#d1495b", s=70, marker="D", label="safeguarded", zorder=4)
    ax.set_yticks(yy); ax.set_yticklabels(q.country)
    ax.axvline(0, color="#8c8478", lw=0.8)
    ax.set_xlim(-0.65, 0.85)
    ax.text(0, -0.19, "Countries with at least five square degrees of vegetated land.", transform=ax.transAxes, fontsize=8, color=MUTED)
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
    Hm = pd.read_csv(TAB / "harvest_model.csv")
    for target, col, lab in (("production", "#1f6f8b", "production loss"), ("yield", "#b9b2a5", "yield loss")):
        h = Hm[(Hm.target == target) & (Hm.inputs == "water + greenness")].set_index("known_by_end_of").loc[list(ISSUE)]
        ax.fill_between(h.index, h.auc_5, h.auc_95, color=col, alpha=0.18, lw=0)
        ax.plot(h.index, h.auc, "-o", color=col, lw=2.2, label=lab)
        ax.text(3.08, h.auc.iloc[-1], f"{h.auc.iloc[-1]:.2f}", va="center", fontsize=8.5, color=INK)
    ax.axhline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
    ax.set_ylim(0.5, 1.0)
    ax.set_title("Wheat and barley losses ≥ 15%", loc="left", fontsize=12)
    ax.set_xlabel("season observed up to the end of", color=INK)
    ax.set_ylabel("ROC AUC, each year left out", color=INK)
    ax.text(0, -0.19, "Band: 90% interval, whole years resampled.", transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False); a.tick_params(axis="y", length=0)
        a.grid(axis="y" if a is axes[2] else "x", color="#eeeae3", lw=0.6); a.set_axisbelow(True)
    fig.suptitle("Fixing the weak points", x=0.07, ha="left", y=1.03, fontsize=15, fontweight="semibold", color=INK)
    save_figure(fig, FIG / "improvements.png", dpi=170, bbox_inches="tight", facecolor="white")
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
