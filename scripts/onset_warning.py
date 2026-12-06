"""Seeing drought before it starts.

The monthly forecasts learn mostly from places already in drought, where tomorrow looks like today.
An onset warning asks a different question of a different sample: for a cell that is not in drought
now, will it enter drought at any point in the next 1, 3 or 6 months? The models here are trained
only on cells out of drought, with signs that usually come first (features.warning_signs).

Model choice: the mean Brier skill score over three rolling folds (trained to 2009, 2012, 2015;
scored on the three years after) decides the cell-level onset model; the years 2019-2024 are kept
for the final test. Country alerts: a country is in drought when 40% of its vegetated land is; it is
calm when it has been below that for three months. The alert index is the expected share of its
vegetated land that will be in drought within the window. For each window, the alert level and the
model behind the alert (the general forecast or the onset model) are set on 2016-2018 by maximising
the hit rate minus the false-alarm rate, then held fixed for the test years.

Outputs: onset_skill.csv, onset_model_choice.csv, onset_alerts.csv, onset_events.csv,
onset_seas5_check.csv, onset_outlook.csv, figures/onset_warning.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import insights as I  # noqa: E402
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew.grid_maps import INK, MUTED, style  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
TAB, FIG = R.TAB, R.FIG
WINDOWS = (1, 3, 6)
COUNTRY_SHARE = 0.4
FOLDS = {"rolling, scored 2010-12": (2009, 2010, 2012), "rolling, scored 2013-15": (2012, 2013, 2015),
         "validation 2016-18": (2015, 2016, 2018), "test 2019-24": (2018, 2019, 2024)}
SELECT = [k for k in FOLDS if not k.startswith("test")]
CORE = F.BASE + F.MEMORY + F.STORAGE
CLIMATE_MODES = ["nao", "nao_3", "ao_3", "nino34", "nino34_3", "dmi_3"]
SEAS5 = ["s5_rain3", "s5_rain6", "s5_temp3"]


def hgb(n=300, lr=0.05, leaves=31):
    return HistGradientBoostingClassifier(max_iter=n, learning_rate=lr, max_leaf_nodes=leaves,
                                          l2_regularization=1.0, early_stopping=False, random_state=0)


CANDIDATES = {  # name: (inputs, model); "general" is trained on all cells, the others on cells out of drought
    "general forecast model": (lambda h: CORE, lambda: hgb()),
    "onset model, current inputs": (lambda h: CORE, lambda: hgb()),
    "onset model, + warning signs": (lambda h: CORE + F.WARNING + [f"rain_ahead_{h}"], lambda: hgb()),
    "onset model, + warning signs, small trees": (lambda h: CORE + F.WARNING + [f"rain_ahead_{h}"], lambda: hgb(400, 0.03, 15)),
    "onset model, + warning signs + climate modes": (lambda h: CORE + F.WARNING + [f"rain_ahead_{h}"] + CLIMATE_MODES, lambda: hgb(400, 0.03, 15)),
}


def frame():
    d, cells, _ = I.prepare()
    d = F.warning_signs(d, R.THR, R.TRAIN_END, WINDOWS)
    ci = pd.read_csv(R.DATA / "climate_indices_noaa.csv").sort_values(["year", "month"])
    for k in ("nao", "ao", "nino34", "dmi"):
        ci[f"{k}_3"] = ci[k].rolling(3).mean()
    d = d.merge(ci[["year", "month"] + CLIMATE_MODES], on=["year", "month"], how="left")
    s5 = R.seas5()
    if s5 is not None:
        d = d.merge(s5, on=["year", "month", "cell_id"], how="left")
    return d.sort_values(["cell_id", "date"]).reset_index(drop=True), cells


def window_target(d, h):
    """1 if the cell is in drought in any of the next h months (at least h-1 of them observed)."""
    g = d.groupby("cell_id", sort=False)
    Y = pd.concat([(g.vci.shift(-k) < R.THR).astype(float).where(g.vci.shift(-k).notna())
                   .where(~g.ndvi_filled.shift(-k).fillna(True).astype(bool)) for k in range(1, h + 1)], axis=1)
    return Y.max(axis=1, skipna=True).where(Y.notna().sum(axis=1) >= max(1, h - 1))


def climatology(d, y, fit_end):
    tr = d.year.between(2002, fit_end) & y.notna()
    c = pd.DataFrame({"c": d.cell_id, "m": d.month, "y": y})[tr].groupby(["c", "m"]).y.mean()
    return pd.Series(pd.MultiIndex.from_arrays([d.cell_id, d.month]).map(c), index=d.index).fillna(y[tr].mean())


def fit_predict(d, y, name, h, train, out):
    cols, make = CANDIDATES[name]
    rows = train & y.notna() & (True if name.startswith("general") else out)
    return make().fit(d.loc[rows, cols(h)], y[rows]).predict_proba(d[cols(h)])[:, 1]


# ----------------------------------------------------------------------------- cell-level skill

def skill(d):
    out = d.vci.ge(R.THR) & d.vci.notna()
    rows, keep = [], []
    for h in WINDOWS:
        y = window_target(d, h)
        for fold, (fe, a, b) in FOLDS.items():
            # purge: train only on rows whose window ends inside the training years, and score only
            # rows whose window ends inside the scored years
            tr = d.year.between(2002, fe) & R.known_by(d, fe, h)
            te = d.year.between(a, b)
            clim = climatology(d, y.where(tr), fe)
            s = te & out & y.notna() & R.known_by(d, b, h)
            ref = brier_score_loss(y[s], clim[s])
            P = {name: fit_predict(d, y, name, h, tr, out) for name in CANDIDATES}
            for name, p in P.items():
                rows.append(dict(window_months=h, fold=fold, model=name, cases=int(s.sum()), onsets=int(y[s].sum()),
                                 auc=roc_auc_score(y[s], p[s]), bss=1 - brier_score_loss(y[s], p[s]) / ref))
            if fold in ("validation 2016-18", "test 2019-24"):
                keep.append(pd.DataFrame({"cell_id": d.cell_id, "date": d.date, "window": h, "fold": fold, "y": y,
                                          "out": out, "clim": clim, **P})[te])
        print(f"window {h} done", flush=True)
    S = pd.DataFrame(rows)
    S.round(4).to_csv(TAB / "onset_skill.csv", index=False)
    ch = (S[S.fold.isin(SELECT) & S.model.str.startswith("onset")].groupby(["window_months", "model"]).bss.mean()
          .rename("mean_bss_selection_folds").reset_index())
    ch["chosen"] = ch.groupby("window_months").mean_bss_selection_folds.transform("max").eq(ch.mean_bss_selection_folds)
    ch.round(4).to_csv(TAB / "onset_model_choice.csv", index=False)
    return pd.concat(keep), ch[ch.chosen].set_index("window_months").model.to_dict()


def seas5_check(d):
    """SEAS5 covers 2002-2020 only, so it is checked on the selection folds and 2019-2020."""
    if "s5_rain3" not in d:
        return
    CANDIDATES["onset model, + warning signs + SEAS5, small trees"] = (
        lambda h: CORE + F.WARNING + [f"rain_ahead_{h}"] + SEAS5, lambda: hgb(400, 0.03, 15))
    out = d.vci.ge(R.THR) & d.vci.notna()
    folds = {**{k: FOLDS[k] for k in SELECT}, "check 2019-20": (2018, 2019, 2020)}
    rows = []
    for h in WINDOWS:
        y = window_target(d, h)
        for fold, (fe, a, b) in folds.items():
            tr = d.year.between(2002, fe) & R.known_by(d, fe, h)
            clim = climatology(d, y.where(tr), fe)
            s = d.year.between(a, b) & out & y.notna() & R.known_by(d, b, h)
            ref = brier_score_loss(y[s], clim[s])
            for name in ("onset model, + warning signs, small trees", "onset model, + warning signs + SEAS5, small trees"):
                p = fit_predict(d, y, name, h, tr, out)
                rows.append(dict(window_months=h, fold=fold, model=name, bss=1 - brier_score_loss(y[s], p[s]) / ref,
                                 auc=roc_auc_score(y[s], p[s])))
    pd.DataFrame(rows).round(4).to_csv(TAB / "onset_seas5_check.csv", index=False)
    del CANDIDATES["onset model, + warning signs + SEAS5, small trees"]


# ----------------------------------------------------------------------------- country alerts

def country_share(d, cells):
    big = cells.groupby("country").size().loc[lambda s: s >= 5 * R.per_deg()].index
    ok = d.country.isin(big) & d.vci.notna() & ~d.ndvi_filled.astype(bool)
    return d[ok].assign(dry=lambda t: t.vci < R.THR).groupby(["country", "date"]).dry.mean().unstack(0).sort_index()


def alert_index(P, cells, model, h):
    q = P[P.window == h]
    p = np.where(q.out, q[model], q["general forecast model"])
    a = q.assign(p=p, country=q.cell_id.map(cells.set_index("cell_id").country)).groupby(["fold", "country", "date"]).p.mean()
    return a.reset_index()


def alerts(P, choice, share, cells):
    calm = (share < COUNTRY_SHARE) & (share.shift(1) < COUNTRY_SHARE) & (share.shift(2) < COUNTRY_SHARE)
    rows, flags = [], {}
    for h in WINDOWS:
        ahead = pd.concat([share.shift(-k) for k in range(1, h + 1)]).groupby(level=0).max()
        for model in ("general forecast model", choice[h]):
            a = alert_index(P, cells, model, h)
            a = a[a.country.isin(share.columns)]
            a["calm"] = [bool(calm.at[t, c]) for c, t in zip(a.country, a.date)]
            a["ahead"] = [ahead.at[t, c] for c, t in zip(a.country, a.date)]
            a = a[a.calm & a.ahead.notna()].assign(onset=lambda t: t.ahead >= COUNTRY_SHARE)
            # the alert level is set only on validation months whose window ends by December 2018
            V = a[a.fold.str.startswith("validation") & (a.date <= pd.Timestamp(2018, 12, 1) - pd.DateOffset(months=h))]
            T = a[a.fold.str.startswith("test")]
            grid = np.quantile(V.p, np.linspace(0.01, 0.99, 197))
            peirce = [(V[V.onset].p >= g).mean() - (V[~V.onset].p >= g).mean() for g in grid]
            level = float(grid[int(np.argmax(peirce))])
            hit, fa = (T[T.onset].p >= level).mean(), (T[~T.onset].p >= level).mean()
            rows.append(dict(window_months=h, model=model, alert_level=level, validation_peirce=float(max(peirce)),
                             test_calm_months=len(T),
                             test_months_with_onset_ahead=int(T.onset.sum()), hit_rate=hit, false_alarm_rate=fa,
                             peirce_skill=hit - fa, alerts_followed_by_onset=(T.onset & (T.p >= level)).sum() / max(1, (T.p >= level).sum()),
                             country_auc=roc_auc_score(T.onset, T.p)))
            flags[(model, h)] = a.assign(alert=a.p >= level)
    A = pd.DataFrame(rows)
    A["used_for_alerts"] = A.groupby("window_months").validation_peirce.transform("max").eq(A.validation_peirce)
    A.round(3).to_csv(TAB / "onset_alerts.csv", index=False)
    pd.concat([f.assign(window_months=h, model=m) for (m, h), f in flags.items()]).round(3).to_csv(
        TAB / "onset_alert_history.csv", index=False)
    alert_choice = A[A.used_for_alerts].drop_duplicates("window_months").set_index("window_months").model.to_dict()
    return A, flags, alert_choice


def lead_times(flags, choice, share):
    """For every onset in 2019-2024: for how many months before it the alert had been on without a
    break (an alert issued k months ahead comes from the shortest window that covers the onset)."""
    rows = []
    for c in share.columns:
        s = share[c]
        for i, t in enumerate(s.index):
            if t.year < 2019 or i < 3 or not (s.iloc[i] >= COUNTRY_SHARE and (s.iloc[i - 3:i] < COUNTRY_SHARE).all()):
                continue
            row = {"country": c, "onset": t.strftime("%Y-%m"), "share_at_onset": round(s.iloc[i], 2)}
            for tag in ("general", "system"):
                lead = 0
                for k in range(1, 7):
                    h = 1 if k == 1 else 3 if k <= 3 else 6
                    f = flags[(choice[h] if tag == "system" else "general forecast model", h)]
                    hit = f[(f.country == c) & (f.date == t - pd.DateOffset(months=k))]
                    if not (len(hit) and hit.alert.iloc[0]):
                        break
                    lead = k
                row[f"lead_months_{tag}"] = lead
            rows.append(row)
    E = pd.DataFrame(rows)
    E.to_csv(TAB / "onset_events.csv", index=False)
    # the same run length before calm months that stayed calm for six more months: the false-alarm side
    calm_rows = []
    for c in share.columns:
        s = share[c]
        for i, t in enumerate(s.index):
            # calm before and for the six months after: a month after which no drought began
            if t.year < 2019 or i < 3 or i + 6 >= len(s) or not (s.iloc[i - 3:i + 7] < COUNTRY_SHARE).all():
                continue
            row = {}
            for tag in ("general", "system"):
                lead = 0
                for k in range(1, 7):
                    h = 1 if k == 1 else 3 if k <= 3 else 6
                    f = flags[(choice[h] if tag == "system" else "general forecast model", h)]
                    hit = f[(f.country == c) & (f.date == t - pd.DateOffset(months=k))]
                    if not (len(hit) and hit.alert.iloc[0]):
                        break
                    lead = k
                row[tag] = lead
            calm_rows.append(row)
    C = pd.DataFrame(calm_rows)
    summ = pd.DataFrame([{"alert_on_for_at_least_months": k,
                          "onsets_general": (E.lead_months_general >= k).mean(), "calm_months_general": (C.general >= k).mean(),
                          "onsets_alert_system": (E.lead_months_system >= k).mean(), "calm_months_alert_system": (C.system >= k).mean()}
                         for k in range(1, 7)])
    summ.round(3).to_csv(TAB / "onset_lead_summary.csv", index=False)
    print(summ.round(2).to_string())
    return E


# ----------------------------------------------------------------------------- outlook

def outlook(d, choice, A, share, cells):
    """choice: the model behind the alert for each window."""
    """Alerts from the last month of data, models refitted on every year with a known outcome."""
    out = d.vci.ge(R.THR) & d.vci.notna()
    last = d.date.max()
    now = d.date.eq(last)
    rows = []
    for h in WINDOWS:
        y = window_target(d, h)
        tr = d.year.between(2002, 2024)
        p_gen = fit_predict(d, y, "general forecast model", h, tr, out)
        p_on = p_gen if choice[h].startswith("general") else fit_predict(d, y, choice[h], h, tr, out)
        p = pd.Series(np.where(out, p_on, p_gen), index=d.index)[now]
        level = A[(A.window_months == h) & (A.model == choice[h])].alert_level.iloc[0]
        g = pd.DataFrame({"country": d.loc[now, "country"], "p": p}).groupby("country").p.mean()
        for c in share.columns:
            if c in g:
                state = "in drought" if share[c].iloc[-1] >= COUNTRY_SHARE else ("alert" if g[c] >= level else "calm")
                rows.append(dict(country=c, issued=last.strftime("%Y-%m"), window_months=h, alert_index=g[c],
                                 alert_level=level, status=state))
    O = pd.DataFrame(rows)
    O.round(3).to_csv(TAB / "onset_outlook.csv", index=False)
    return O


# ----------------------------------------------------------------------------- figure

def plot(A, E, flags, choice):
    style()
    fig = plt.figure(figsize=(14, 5.6))
    ax1 = fig.add_axes([0.05, 0.14, 0.28, 0.7])
    ax2 = fig.add_axes([0.45, 0.14, 0.52, 0.7])
    cols = {1: "#1f6f8b", 3: "#e8a75d", 6: "#b8ad9e"}
    for h in WINDOWS:
        f = flags[(choice[h], h)]
        T = f[f.fold.str.startswith("test")]
        fpr, tpr, _ = roc_curve(T.onset, T.p)
        ax1.plot(fpr, tpr, color=cols[h], lw=2.2, label=f"within {h} month{'s' if h > 1 else ''}")
        r = A[(A.window_months == h) & (A.model == choice[h])].iloc[0]
        ax1.scatter(r.false_alarm_rate, r.hit_rate, s=70, color=cols[h], edgecolor="white", zorder=4)
    ax1.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1)
    ax1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="share of calm months with an alert", ylabel="share of onsets alerted")
    ax1.set_title("Hits against false alarms, 2019–2024", loc="left", pad=10)
    ax1.legend(frameon=False, loc="lower right", title="drought starts", title_fontsize=9)
    ax1.text(0.02, -0.2, "Dots: the alert level set on 2016–2018.", transform=ax1.transAxes, color=MUTED, fontsize=9)

    E = E.copy()
    E["t"] = pd.to_datetime(E.onset)
    order = E.groupby("country").size().sort_values().index
    pal = {0: "#d9d2c5", 1: "#9cc3d1", 2: "#1f6f8b", 3: "#1f6f8b", 4: "#0d3b4d", 5: "#0d3b4d", 6: "#0d3b4d"}
    for i, c in enumerate(order):
        q = E[E.country == c]
        ax2.axhline(i, color="#eeeae3", lw=1, zorder=0)
        ax2.scatter(q.t, [i] * len(q), s=90, c=[pal[k] for k in q.lead_months_system], edgecolor="white", zorder=3)
    ax2.set_yticks(range(len(order)), order)
    ax2.set_title("Every drought onset of 2019–2024: how long the alert had been on", loc="left", pad=10)
    for k, (c, t) in enumerate(((pal[4], "4–6 months"), (pal[2], "2–3 months"), (pal[1], "1 month"),
                                (pal[0], "no alert"))):
        ax2.scatter([], [], s=70, color=c, label=t)
    ax2.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    ax2.spines[["left", "top", "right"]].set_visible(False)
    fig.text(0.05, 0.95, "Seeing drought before it starts", fontsize=15, fontweight="semibold", color=INK)
    save_figure(fig, FIG / "onset_warning.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    d, cells = frame()
    P, choice = skill(d)
    print("chosen:", choice)
    share = country_share(d, cells)
    A, flags, alert_choice = alerts(P, choice, share, cells)
    print(A.round(3).to_string())
    print("alerts from:", alert_choice)
    E = lead_times(flags, alert_choice, share)
    print(E.drop(columns="share_at_onset").describe().round(2))
    O = outlook(d, alert_choice, A, share, cells)
    print(O[O.status != "calm"].to_string())
    plot(A, E, flags, alert_choice)
    seas5_check(d)


if __name__ == "__main__":
    main()
