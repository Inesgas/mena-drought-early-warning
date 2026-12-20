"""Train, evaluate and map the drought forecasts; results go to outputs/.

Train 2002-2015, validation 2016-2018 (model size and choice of model), test 2019-2024. All standardisation,
VCI ranges and per-cell traits are fitted on 2001-2015, so nothing from the validation or
test years leaks into the inputs. Training rows whose target month falls after the end of the
training period are dropped too (the last h issue months before each split), so no outcome from
the validation or test years is learnt from.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mena_ew import evaluation as ev  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew import gapfill, indices, quality  # noqa: E402
from mena_ew.grid_maps import INK, MUTED, cell_map, style  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

# MENA_DATA and MENA_OUT point the whole pipeline at another grid (data/grid_1deg, the earlier
# 1-degree run kept for comparison) without touching the main inputs and outputs
DATA = Path(os.environ.get("MENA_DATA", ROOT / "data"))
_OUT = Path(os.environ.get("MENA_OUT", ROOT / "outputs"))
FIG, TAB = _OUT / "figures", _OUT / "tables"


def seas5():
    """ECMWF SEAS5 outlook per cell and issue month, 2002-2020 (parquet on the 0.25-degree grid)."""
    for f in (DATA / "seas5_outlook_2002_2020.parquet", DATA / "seas5_outlook_2002_2020.csv"):
        if f.exists():
            return pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
    return None


def per_deg() -> float:
    """Cells per square degree: 1 on the 1-degree grid, 16 on the 0.25-degree grid."""
    from mena_ew.grid import cells_per_square_degree
    return cells_per_square_degree(pd.read_csv(DATA / "mena_cells.csv"))
TRAIN_END, VALID_END, THR, LEADS = 2015, 2018, 0.35, (1, 3, 6)
FOLD_ENDS = (2009, 2012, TRAIN_END, VALID_END)   # ends of every training period used in this repository
VB_NAMES = ("gbm", "gbm_memory", "gbm_memory_storage", "rf_memory_storage", "blend")   # candidates scored on validation


def known_by(d: pd.DataFrame, year: int, h: int) -> pd.Series:
    """Issue months whose h-month-ahead target is observed by the end of `year`."""
    return d.date <= pd.Timestamp(year, 12, 1) - pd.DateOffset(months=h)


def crosses(d: pd.DataFrame, h: int, ends=FOLD_ENDS) -> pd.Series:
    """Issue months in the last h months of a period whose target falls in the next period. Dropping
    them keeps every training row's outcome inside its own period (and every validation row's)."""
    return pd.concat([d.year.eq(e) & ~known_by(d, e, h) for e in ends], axis=1).any(axis=1)


def gbm(X_tr, y_tr, X_va, y_va, X_fit, y_fit):
    best_n, best = 100, np.inf
    for n in (100, 200, 300, 400):
        m = HistGradientBoostingClassifier(max_iter=n, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, early_stopping=False, random_state=0).fit(X_tr, y_tr)
        b = brier_score_loss(y_va, m.predict_proba(X_va)[:, 1])
        if b < best:
            best, best_n = b, n
    model = HistGradientBoostingClassifier(max_iter=best_n, learning_rate=0.05, max_leaf_nodes=31,
                                           l2_regularization=1.0, early_stopping=False, random_state=0).fit(X_fit, y_fit)
    model.validation_brier_ = best
    model.validation_pred_ = HistGradientBoostingClassifier(max_iter=best_n, learning_rate=0.05, max_leaf_nodes=31,
                                                            l2_regularization=1.0, early_stopping=False,
                                                            random_state=0).fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    return model


def forest():
    """Random forest settings from scripts/model_check.py. Missing inputs (storage before GRACE and
    in its gaps) are filled with medians learnt from the data the forest is fitted on. Each tree is
    grown on a 15% bootstrap sample of the training rows, roughly the whole training set of the
    earlier 1-degree grid, which keeps the fit time manageable on the 0.25-degree grid."""
    return make_pipeline(SimpleImputer(strategy="median"),
                         RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.4,
                                                max_samples=0.15, n_jobs=-1, random_state=0))


class Blend:
    """Weighted average of the boosted trees and the random forest, the weight chosen on the
    validation years (operational_model.csv)."""
    def __init__(self, w_gbm: float):
        self.w = w_gbm

    def fit(self, X, y):
        self.g = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                l2_regularization=1.0, random_state=0).fit(X, y)
        self.f = forest().fit(X, y)
        return self

    def predict_proba(self, X):
        return self.w * self.g.predict_proba(X) + (1 - self.w) * self.f.predict_proba(X)


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def calibrate(lead: int, p):
    """Apply the latest recalibration (Platt scaling of the blend's log-odds, fitted on the deployed
    model's own forecasts of the last three years with known outcomes; see rolling_recalibration)."""
    t = pd.read_csv(TAB / "operational_model.csv").set_index("lead_months")
    if "cal_slope" not in t:
        return np.asarray(p, dtype=float)
    a, b = t.cal_slope[lead], t.cal_intercept[lead]
    return 1 / (1 + np.exp(-(a * logit(p) + b)))


def rolling_recalibration(d, p, y, live, h, years=3, min_rows=1000):
    """Recalibrate the deployed model on its own track record, as an operator would.

    A model first issues forecasts after its training ends, so in its first year there is nothing
    to calibrate it on and it is used as it is. From then on, before each year, a Platt scaling of
    its log-odds is fitted on its forecasts of the previous `years` years whose outcomes are already
    known, and applied to that year. A sliding window of this kind is the standard way to keep
    statistical post-processing in step with a changing climate (Gneiting et al., 2005).
    Returns the recalibrated forecasts and the parameters fitted on everything known at the end of
    the record, for forecasts issued after it."""
    out, last = p.copy(), (1.0, 0.0)
    years_live = sorted(d.loc[live, "year"].unique())
    for Y in years_live + [years_live[-1] + 1]:
        past = live & y.notna() & d.year.between(Y - years, Y - 1) & known_by(d, Y - 1, h)
        if past.sum() < min_rows:
            continue
        m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p[past]).reshape(-1, 1), y[past])
        last = (float(m.coef_[0, 0]), float(m.intercept_[0]))
        cur = live & d.year.eq(Y)
        if cur.any():
            out[cur] = m.predict_proba(logit(p[cur]).reshape(-1, 1))[:, 1]
    return out, last


def blend_weight(lead: int) -> float:
    f = TAB / "operational_model.csv"
    t = pd.read_csv(f).set_index("lead_months")
    return float(t.blend_weight_gbm.get(lead, 0.5)) if "blend_weight_gbm" in t else 0.5


def operational(lead: int):
    """The model family chosen for a lead time on the validation years (operational_model.csv)."""
    f = TAB / "operational_model.csv"
    name = pd.read_csv(f).set_index("lead_months").operational_model.get(lead, "gbm") if f.exists() else "gbm"
    return name


# Gap filling for forecasting must not look ahead. The risk-mapping benchmark found a boosted model
# best for NDVI and linear interpolation best for short GRACE gaps, but both use the following month.
# Here NDVI gaps are filled from the same month's neighbouring cells, and GRACE gaps by an
# autoregressive forecast from the months already observed (see docs/methods.md, "Missing data").
NDVI_FILL = "neighbours"
GRACE_OPTION = "ar"   # chosen on the validation years and rolling check (scripts/missing_data_options.py)
GRID = CELLS = None


def grace_input(option: str) -> pd.DataFrame:
    """GRACE as the forecast sees it, under one way of treating the missing months.

    gap      leave them missing; the boosted trees learn a separate path for "no storage data"
    carry    repeat the last observed month, which is what an operator would actually have
    climate  boosted trees on rainfall, evapotranspiration and soil moisture (fitted on 2002-2015)
    eof      the storage field's leading EOFs regressed on the same month's climate (fitted on 2002-2015),
             the best long-gap method in the risk-mapping benchmark that uses no later months
    ar       autoregressive forecast of the storage field's leading EOFs (after the seasonal cycle,
             fitted on 2002-2015) forward from the last observed month; uses no later months
    wb       water-balance bridge run forward only: storage carried on from the last observed month by
             the month-to-month water balance (rainfall minus actual evapotranspiration), with the
             relation fitted on 2002-2015
    linear   interpolate between neighbours; uses later months, so a reference only, not usable live
    interp2  interpolate gaps of up to two months only, as earlier versions did; also looks ahead
    """
    raw = pd.read_parquet(DATA / "mena_grace_2002_2024.parquet")
    if option == "gap":
        return raw[["cell_id", "date", "tws_cm"]]
    if option == "interp2":
        w = gapfill.grace_monthly(raw).interpolate(limit=2, limit_area="inside")
        return w.stack().rename("tws_cm").reset_index().rename(columns={"level_0": "date"})
    if option == "carry":
        w = gapfill.grace_monthly(raw).ffill()
        return w.stack().rename("tws_cm").reset_index().rename(columns={"level_0": "date"})
    method = {"climate": "boosted", "eof": "eof_climate", "linear": "linear", "ar": "ar_causal",
              "wb": "wb_bridge_causal"}[option]
    return gapfill.fill_grace(raw, GRID, CELLS, method, fit_until=None if option == "linear" else TRAIN_END)


def load_inputs():
    global GRID, CELLS
    grid, _ = quality.load_grid(DATA)
    grid["date"] = pd.to_datetime(grid.date)
    cells = pd.read_csv(DATA / "mena_cells.csv")
    CELLS = cells[cells.country.isin(indices.MENA)]
    GRID = gapfill.fill_ndvi(grid, CELLS, gapfill.vegetated_ids(CELLS), NDVI_FILL, clim_until=TRAIN_END)
    return GRID


def main():
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    df = indices.prepare(load_inputs(), pd.read_csv(DATA / "mena_cells.csv"))
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, TRAIN_END)), (2001, TRAIN_END))
    cells = df.groupby("cell_id")[["lon", "lat", "country", "veg_frac"]].first().reset_index()
    veg_ids = set(cells.loc[cells.cell_id.map(df.groupby("cell_id").vci_dt.count()).ge(200) & cells.veg_frac.ge(0.1), "cell_id"])
    df = df[df.cell_id.isin(veg_ids)]
    traits = F.cell_traits(df, TRAIN_END)
    storage = None
    if (DATA / "mena_grace_2002_2024.parquet").exists():
        storage = F.storage_features(grace_input(GRACE_OPTION), TRAIN_END)
    d = F.build(df, traits, storage)
    g = d.groupby("cell_id", sort=False)
    tr0, va0, te = d.year.between(2002, TRAIN_END), d.year.between(TRAIN_END + 1, VALID_END), d.year.between(VALID_END + 1, 2024)

    skill, preds, vb, chosen, weights, cal = [], [], {}, [], {}, {}
    for h in LEADS:
        y = (g.vci.shift(-h) < THR).astype(float).where(g.vci.shift(-h).notna())
        y = y.where(~g.ndvi_filled.shift(-h).fillna(True).astype(bool))  # score only months actually observed
        y = y.where(~crosses(d, h))   # no row whose outcome lies in the next period
        m = y.notna()
        # purge: a training row is usable only if its target month lies inside the training period
        tr, fit = tr0 & known_by(d, TRAIN_END, h), (tr0 | va0) & known_by(d, VALID_END, h)
        va = va0 & known_by(d, VALID_END, h)   # validation targets stay inside 2016-2018 as well
        tmonth = ((d.month - 1 + h) % 12) + 1
        clim = pd.DataFrame({"cell_id": d.cell_id, "tm": tmonth, "y": y})[tr & m].groupby(["cell_id", "tm"]).y.mean()
        p = {"clim": pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tmonth]).map(clim), index=d.index).fillna(y[tr & m].mean()),
             "persist": (d.vci < THR).astype(float)}
        # second reference: the cell's record in the same calendar month over the three previous years
        tyear = d.year + (d.month - 1 + h) // 12
        p["recent"] = pd.Series(ev.recent_frequency(d.cell_id, tyear, tmonth, y), index=d.index).fillna(p["clim"])
        X = d[F.BASE].fillna(0)
        p["logistic"] = pd.Series(LogisticRegression(max_iter=2000, C=0.5).fit(X[tr & m], y[tr & m]).predict_proba(X)[:, 1], index=d.index)
        sets = {"gbm": F.BASE, "gbm_memory": F.BASE + F.MEMORY}
        if storage is not None:
            sets["gbm_memory_storage"] = F.BASE + F.MEMORY + F.STORAGE
        fitted = {}
        for name, cols in sets.items():
            model = gbm(d.loc[tr & m, cols], y[tr & m], d.loc[va & m, cols], y[va & m], d.loc[fit & m, cols], y[fit & m])
            p[name] = pd.Series(model.predict_proba(d[cols])[:, 1], index=d.index)
            vb[(h, name)] = model.validation_brier_
            fitted[name] = model
        if storage is not None:  # a random forest on the same inputs, the strongest alternative in model_check.py
            cols = F.BASE + F.MEMORY + F.STORAGE
            rf = forest().fit(d.loc[tr & m, cols], y[tr & m])
            pv_rf = rf.predict_proba(d.loc[va & m, cols])[:, 1]
            vb[(h, "rf_memory_storage")] = brier_score_loss(y[va & m], pv_rf)
            rf = forest().fit(d.loc[fit & m, cols], y[fit & m])
            p["rf_memory_storage"] = pd.Series(rf.predict_proba(d[cols])[:, 1], index=d.index)
            # blend of the two, the weight chosen on the validation years
            pv_g = fitted["gbm_memory_storage"].validation_pred_
            ws = np.round(np.linspace(0, 1, 11), 1)
            briers = [brier_score_loss(y[va & m], w * pv_g + (1 - w) * pv_rf) for w in ws]
            wbest = float(ws[int(np.argmin(briers))])
            vb[(h, "blend")] = min(briers)
            weights[h] = wbest
            p["blend"] = wbest * p["gbm_memory_storage"] + (1 - wbest) * p["rf_memory_storage"]
            # Recalibration. Forests and averaged trees pull their probabilities towards the middle
            # (Niculescu-Mizil and Caruana, 2005). Two corrections fitted on the validation-year
            # forecasts of the model trained on 2002-2015 (Platt scaling, isotonic regression) are
            # kept for comparison; the one used recalibrates the deployed model on its own record.
            pv_blend = wbest * pv_g + (1 - wbest) * pv_rf
            platt = LogisticRegression(C=1e6, max_iter=1000).fit(logit(pv_blend).reshape(-1, 1), y[va & m])
            p["blend_platt_validation"] = pd.Series(platt.predict_proba(logit(p["blend"]).reshape(-1, 1))[:, 1], index=d.index)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0.001, y_max=0.999).fit(pv_blend, y[va & m])
            p["blend_isotonic_validation"] = pd.Series(iso.predict(p["blend"]), index=d.index)
            rec, cal[h] = rolling_recalibration(d, p["blend"].to_numpy(), y, te.to_numpy(), h)
            p["blend_calibrated"] = pd.Series(rec, index=d.index)
        # the operational forecast: the blend of the boosted trees and the forest on all inputs, its
        # weight chosen on the validation years (weight 1 is the boosted trees alone, 0 the forest
        # alone). Drought memory and storage stay in: their value was established cell-wise and
        # year by year (bootstrap_gains.py), which three validation years alone cannot do.
        pick = "blend_calibrated" if "blend_calibrated" in p else "gbm_memory"
        chosen.append((h, pick, *(round(vb.get((h, n), np.nan), 5) for n in VB_NAMES)))
        p["best"] = p[pick]
        t = ev.skill_table(y[te & m], {k: v[te & m] for k, v in p.items() if k != "best"})
        t.insert(0, "lead_months", h); t.insert(2, "drought_base_rate", y[te & m].mean())
        skill.append(t)
        preds.append(pd.DataFrame({"lead": h, "cell_id": d.cell_id, "date": d.date, "country": d.country,
                                   "green_share": d.green_share, "y": y, **p})[te & m])
    skill = pd.concat(skill); skill.round(3).to_csv(TAB / "forecast_skill.csv", index=False)
    P = pd.concat(preds, ignore_index=True)
    P.to_parquet(TAB / "test_predictions.parquet")
    best = "best"
    om = pd.DataFrame(chosen, columns=["lead_months", "operational_model"] + [f"validation_brier_{n}" for n in VB_NAMES])
    om.insert(2, "blend_weight_gbm", om.lead_months.map(weights))
    om.insert(3, "cal_slope", om.lead_months.map(lambda k: cal.get(k, (1.0, 0.0))[0]))
    om.insert(4, "cal_intercept", om.lead_months.map(lambda k: cal.get(k, (1.0, 0.0))[1]))
    om.to_csv(TAB / "operational_model.csv", index=False)
    print(om.to_string(index=False))

    # skill by how strongly a cell is buffered by irrigation (green_share terciles, training years)
    P["buffering"] = pd.qcut(P.green_share, 3, labels=["low", "medium", "high"])
    rows = []
    for (lead, b), q in P.dropna(subset=["buffering"]).groupby(["lead", "buffering"], observed=True):
        for name in [c for c in ("clim", "persist", "gbm", "gbm_memory", "gbm_memory_storage", "rf_memory_storage", "blend",
                                 "blend_calibrated", "best") if c in q]:
            rows.append((lead, b, name, 1 - brier_score_loss(q.y, q[name]) / brier_score_loss(q.y, q.clim)))
    pd.DataFrame(rows, columns=["lead_months", "irrigation_buffering", "model", "bss_vs_clim"]).round(3).to_csv(TAB / "skill_by_buffering.csv", index=False)

    # skill horizon per cell
    hz = []
    for (cid, lead), q in P.groupby(["cell_id", "lead"]):
        ok = 3 <= q.y.sum() <= len(q) - 3
        hz.append((cid, lead, 1 - brier_score_loss(q.y, q[best]) / brier_score_loss(q.y, q.clim) if ok else np.nan))
    hz = pd.DataFrame(hz, columns=["cell_id", "lead", "bss"]).pivot(index="cell_id", columns="lead", values="bss")
    hz.columns = [f"bss_{c}m" for c in hz.columns]
    hz["useful_lead_months"] = np.select([hz.bss_6m > 0.1, hz.bss_3m > 0.1, hz.bss_1m > 0.1], [6, 3, 1], 0).astype(float)
    # cells in drought (or out of it) almost every test month cannot be scored; keep them apart from "no skill"
    hz.loc[hz[["bss_1m", "bss_3m", "bss_6m"]].isna().all(axis=1), "useful_lead_months"] = np.nan
    hz = hz.join(cells.set_index("cell_id")); hz.round(3).to_csv(TAB / "skill_horizon.csv")

    # decision value
    alphas = np.round(np.arange(0.05, 0.96, 0.05), 2)
    val = [(lead, name, a, ev.relative_economic_value(q.y.to_numpy(), q[name].to_numpy(), a))
           for lead, q in P.groupby("lead") for name in (best, "persist") for a in alphas]
    val = pd.DataFrame(val, columns=["lead_months", "model", "cost_loss", "value"]); val.round(3).to_csv(TAB / "economic_value.csv", index=False)

    # country triggers: event = at least 40% of the country's vegetated cells in drought
    cty = P.groupby(["lead", "country", "date"]).agg(p=(best, "mean"), share=("y", "mean"), n=("y", "size")).reset_index()
    cty = cty[cty.n >= 3 * per_deg()].sort_values(["lead", "country", "date"]); cty["event"] = cty.share >= 0.4
    # a confirmed trigger needs the forecast above the threshold in two consecutive issue months
    cty["p_confirmed"] = np.minimum(cty.p, cty.groupby(["lead", "country"]).p.shift(1))
    trig = []
    for (lead, c), q in cty.groupby(["lead", "country"]):
        if q.event.sum() >= 3:
            for thr in (0.3, 0.4, 0.5):
                trig.append({"lead_months": lead, "country": c, "threshold": thr, "rule": "single month",
                             **ev.trigger_scores(q.event, q.p, thr)})
                trig.append({"lead_months": lead, "country": c, "threshold": thr, "rule": "two months running",
                             **ev.trigger_scores(q.event, q.p_confirmed.fillna(0), thr)})
    pd.DataFrame(trig).round(2).to_csv(TAB / "country_triggers.csv", index=False)

    figures(skill, hz, val, cells, best)
    print(skill.round(3).to_string(index=False))


def figures(skill, hz, val, cells, best):
    style()
    names = {"persist": "Persistence", "logistic": "Logistic regression", "gbm": "Gradient boosting",
             "gbm_memory": "+ drought memory", "gbm_memory_storage": "+ memory + GRACE storage",
             "rf_memory_storage": "Random forest, same inputs", "blend": "Blend of trees and forest",
             "blend_calibrated": "Blend, recalibrated"}
    colours = {"persist": "#b9b2a5", "logistic": "#9cbcd0", "gbm": "#5a8fb5", "gbm_memory": "#1f6f8b",
               "gbm_memory_storage": "#0b2f4a", "rf_memory_storage": "#c98a3d", "blend": "#7a3e65",
               "blend_calibrated": "#b23a48"}
    models = [m for m in names if m in set(skill.model)]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"wspace": 0.28})
    for ax, metric, title in ((axes[0], "bss_vs_clim", "Brier skill score against seasonal climatology"),
                              (axes[1], "pr_auc", "Precision–recall AUC")):
        ends = {}
        for mname in models:
            q = skill[skill.model == mname].sort_values("lead_months")
            ax.plot([1, 3, 6], q[metric], "-o", color=colours[mname], lw=2.2 if "gbm_memory" in mname else 1.4,
                    ms=6, label=names[mname], zorder=3)
            ends[mname] = q[metric].iloc[-1]
        if metric == "bss_vs_clim":  # end labels, nudged apart so they do not overlap
            order = sorted(ends, key=ends.get)
            ys = [ends[m] for m in order]
            for i in range(1, len(ys)):
                ys[i] = max(ys[i], ys[i - 1] + 0.032)
            for m, y in zip(order, ys):
                ax.text(6.25, y, f"{names[m]}  {ends[m]:.2f}", va="center", fontsize=8.5, color=colours[m])
        if metric == "pr_auc":
            q = skill[skill.model == "clim"].sort_values("lead_months")
            ax.plot([1, 3, 6], q.drought_base_rate, ls=(0, (3, 3)), color="#8c8478", lw=1, label="drought base rate")
            ax.legend(frameon=False, fontsize=8.5, loc="lower left")
        ax.axhline(0, color="#c9c3b8", lw=0.8)
        ax.set_xticks([1, 3, 6]); ax.set_xticklabels(["1 month", "3 months", "6 months"])
        ax.set_xlim(0.6, 8.6 if metric == "bss_vs_clim" else 6.4)
        ax.set_title(title, loc="left", fontsize=11.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeae3", lw=0.6)
    fig.suptitle("Forecasting vegetation drought: test years 2019–2024", x=0.06, ha="left", y=1.02,
                 fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.06, -0.03, "Persistence: next month looks like this month. 1 = perfect; 0 = no better than the "
             "drought frequency for that cell and month in 2002–2015.", fontsize=8.5, color=MUTED)
    save_figure(fig, FIG / "forecast_skill.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)

    from matplotlib.patches import Patch
    cols = ["#d8d2c6", "#c98b5b", "#cfe1ec", "#6fa3c7", "#0b3c5d"]
    cmap = plt.matplotlib.colors.ListedColormap(cols)
    hc = hz.useful_lead_months.map({0: 1, 1: 2, 3: 3, 6: 4}).fillna(0)
    fig = plt.figure(figsize=(11, 5.4))
    ax = fig.add_axes([0.01, 0.12, 0.98, 0.78])
    cell_map(ax, hz.reset_index().assign(hc=hc.values), "hc", cmap, plt.Normalize(-0.5, 4.5), cells, "")
    fig.text(0.012, 0.965, "How far ahead vegetation drought can be forecast", fontsize=14, fontweight="semibold", color=INK, va="top")
    labels = ["not scorable", "no skill", "1 month", "3 months", "6 months"]
    counts = [int((hc == k).sum()) for k in range(5)]
    ax.legend([Patch(color=c) for c in cols[::-1]], [f"{l} ({n})" for l, n in zip(labels[::-1], counts[::-1])],
              loc="center", bbox_to_anchor=(0.42, 0.36), frameon=True, framealpha=0.92, edgecolor="none",
              fontsize=8.5, title="useful lead (cells)", title_fontsize=8.5)
    fig.text(0.012, 0.03, "Longest lead at which the forecast beats seasonal climatology by at least 10% (Brier skill "
             "score > 0.1) on 2019–2024. Not scorable: in drought (or out of it) almost every test month, as in most of "
             "Morocco and Algeria.", fontsize=8, color=MUTED, wrap=True)
    save_figure(fig, FIG / "skill_horizon_map.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for lead, c in ((1, "#0b3c5d"), (3, "#3f7ea6"), (6, "#8fb3c9")):
        q = val[(val.lead_months == lead) & (val.model == best)]
        ax.plot(q.cost_loss, q.value.clip(lower=-0.2), color=c, lw=2.4, label=f"{lead}-month forecast")
        q = val[(val.lead_months == lead) & (val.model == "persist")]
        ax.plot(q.cost_loss, q.value.clip(lower=-0.2), color=c, lw=1.1, ls=(0, (2, 2)))
    ax.axhline(0, color="#c9c3b8", lw=0.8); ax.set_ylim(-0.2, 1); ax.set_xlim(0, 1)
    ax.axvspan(0.15, 0.25, color="#f3f0ea", zorder=0)
    ax.text(0.2, 0.93, "action costs about\na fifth of the loss", ha="center", fontsize=8, color=MUTED)
    ax.set_xlabel("cost of acting early ÷ loss it avoids", color=INK)
    ax.set_ylabel("share of a perfect forecast's value", color=INK)
    ax.set_title("What a forecast is worth to someone deciding whether to act", loc="left", fontsize=13,
                 fontweight="semibold", pad=22)
    ax.text(0, 1.01, "Solid: the forecast. Dashed: persistence (values below −0.2 not shown). Test years 2019–2024.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#eeeae3", lw=0.6)
    save_figure(fig, FIG / "economic_value.png", dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)


def plot_only():
    skill = pd.read_csv(TAB / "forecast_skill.csv")
    hz = pd.read_csv(TAB / "skill_horizon.csv", index_col=0)
    val = pd.read_csv(TAB / "economic_value.csv")
    cells = pd.read_csv(DATA / "mena_cells.csv")
    cells = cells[cells.country.isin(indices.MENA)]
    figures(skill, hz, val, cells, "best")


if __name__ == "__main__":
    plot_only() if "--plot" in sys.argv else main()
