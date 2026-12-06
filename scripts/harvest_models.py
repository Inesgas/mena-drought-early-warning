"""Which model predicts harvest losses best? A nested, leave-one-year-out comparison.

Targets: USDA wheat and barley production and yield estimates for the rain-fed producers,
2001-2023, at least 15% below trend (improvements.harvest_series). Trends are refitted in every
fold without the year being predicted.
Inputs: what is known about the season by the end of January, February, March or April
(improvements.season_features), each standardised within its country on the training years.

Outer loop: each harvest year is left out in turn and predicted by a model that never saw it.
Inner loop: on the remaining years, hyperparameters are tuned and, for the "selected" entry, the
model family itself is chosen, with five folds grouped by year. The selected entry is therefore the
fair estimate of what choosing the best model is worth; the per-family scores are reported beside
it and are slightly optimistic for whichever family happens to come out on top.

Writes outputs/tables/harvest_models.csv, harvest_models_selected.csv and
outputs/figures/harvest_models.png.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, ParameterGrid
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import improvements as M  # noqa: E402
import run_forecasts as R  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

warnings.filterwarnings("ignore")
TAB, FIG = R.TAB, R.FIG

CORE = ["rain_cum", "spei_6", "soil_z", "cvci_mean", "cz_now"]
FULL = CORE + ["spei_3", "spei_12", "tws", "tmax", "vpd", "vci_grid", "cz_peak"]
# expected direction of each input: +1 when a higher value means a better harvest
SIGN = {"rain_cum": 1, "spei_6": 1, "soil_z": 1, "cvci_mean": 1, "cz_now": 1, "spei_3": 1, "spei_12": 1,
        "tws": 1, "tmax": -1, "vpd": -1, "vci_grid": 1, "cz_peak": 1}


class Reg:
    """A regressor of the harvest departure used as a loss score (minus the predicted departure)."""
    def __init__(self, est):
        self.est = est

    def fit(self, X, anom, loss):
        self.est.fit(X, anom)
        return self

    def score(self, X):
        return -np.ravel(self.est.predict(X))


class Clf:
    """A classifier of loss years; the score is its probability or decision value."""
    def __init__(self, est):
        self.est = est

    def fit(self, X, anom, loss):
        self.est.fit(X, loss)
        return self

    def score(self, X):
        if hasattr(self.est, "predict_proba"):
            return self.est.predict_proba(X)[:, 1]
        return self.est.decision_function(X)


def families(cols):
    mono = [-SIGN[c] for c in cols]  # loss probability falls as conditions improve
    return {
        "Ridge regression": (lambda alpha: Reg(Ridge(alpha=alpha)), {"alpha": [0.3, 3, 30, 300]}),
        "Elastic net": (lambda alpha, l1: Reg(ElasticNet(alpha=alpha, l1_ratio=l1, max_iter=5000)),
                        {"alpha": [0.003, 0.01, 0.03, 0.1], "l1": [0.2, 0.8]}),
        "Partial least squares": (lambda k: Reg(PLSRegression(n_components=min(k, len(cols)), scale=False)), {"k": [1, 2, 3]}),
        "Logistic regression": (lambda C: Clf(LogisticRegression(C=C, class_weight="balanced", max_iter=2000)),
                                {"C": [0.03, 0.1, 0.3, 1, 3]}),
        "Support vector machine": (lambda C, g: Clf(SVC(C=C, gamma=g, class_weight="balanced")),
                                   {"C": [0.3, 1, 3], "g": [0.03, 0.1, 0.3]}),
        "k nearest neighbours": (lambda k: Clf(KNeighborsClassifier(n_neighbors=k, weights="distance")), {"k": [7, 15, 25]}),
        "Random forest": (lambda leaf: Clf(RandomForestClassifier(n_estimators=100, min_samples_leaf=leaf, max_features="sqrt",
                                                                  class_weight="balanced", random_state=0, n_jobs=1)),
                          {"leaf": [3, 8]}),
        "Extra trees": (lambda leaf: Clf(ExtraTreesClassifier(n_estimators=100, min_samples_leaf=leaf, max_features="sqrt",
                                                              class_weight="balanced", random_state=0, n_jobs=1)),
                        {"leaf": [3, 8]}),
        "Gradient boosting": (lambda lr, leaves: Clf(HistGradientBoostingClassifier(learning_rate=lr, max_iter=150, max_leaf_nodes=leaves,
                                                                                    min_samples_leaf=8, l2_regularization=1.0,
                                                                                    class_weight="balanced", random_state=0)),
                              {"lr": [0.03, 0.1], "leaves": [3, 7]}),
        "Gradient boosting, monotone": (lambda lr, leaves: Clf(HistGradientBoostingClassifier(learning_rate=lr, max_iter=150, max_leaf_nodes=leaves,
                                                                                              min_samples_leaf=8, l2_regularization=1.0,
                                                                                              monotonic_cst=mono, class_weight="balanced",
                                                                                              random_state=0)),
                                        {"lr": [0.03, 0.1], "leaves": [3, 7]}),
    }


def _auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def inner_best(make, grid, Z, anom, loss, years):
    """Best hyperparameters and their inner cross-validated AUC (folds grouped by year)."""
    folds = list(GroupKFold(n_splits=5).split(Z, groups=years))
    best = (-np.inf, None)
    for params in ParameterGrid(grid):
        s = np.full(len(Z), np.nan)
        for a, b in folds:
            s[b] = make(**params).fit(Z[a], anom[a], loss[a]).score(Z[b])
        auc = _auc(loss, s)
        if auc > best[0]:
            best = (auc, params)
    return best


def evaluate(X, L):
    """Outer leave-one-year-out loop over every family and both input sets.

    Within each outer fold the trend, the within-country scaling and the gap filling use the
    training years only. Returns the out-of-sample scores of every family-and-input-set pair, of the
    pair chosen on the inner folds, and of an equal-weight average of three families (ridge, support
    vector machine, random forest, each on the input set its inner folds preferred), plus the
    left-out years' own labels."""
    sets = {"core": CORE, "full": FULL}
    keys = [(f, k) for k in sets for f in families(sets[k])]
    n = len(X)
    scores = {k: np.full(n, np.nan) for k in keys + [("Selected on inner folds", "nested"), ("Average of three families", "nested")]}
    anom_out, loss_out = np.full(n, np.nan), np.full(n, np.nan)
    chosen = []
    years = X.year.to_numpy()
    for yr in np.sort(np.unique(years)):
        tr, te = years != yr, years == yr
        lab = M.fold_labels(L, X, yr)
        anom, loss = lab.anom.to_numpy(), lab.loss.to_numpy().astype(int)
        anom_out[te], loss_out[te] = anom[te], loss[te]
        inner = {}
        for k, cols in sets.items():
            Z = M._within_country(X, pd.Series(tr, index=X.index), cols).to_numpy()
            for name, (make, grid) in families(cols).items():
                auc, params = inner_best(make, grid, Z[tr], anom[tr], loss[tr], years[tr])
                m = make(**params).fit(Z[tr], anom[tr], loss[tr])
                scores[(name, k)][te] = m.score(Z[te])
                inner[(name, k)] = (auc, m, Z)
        pick = max(inner, key=lambda q: inner[q][0])
        chosen.append({"left_out": yr, "family": pick[0], "inputs": pick[1], "inner_auc": inner[pick][0]})
        scores[("Selected on inner folds", "nested")][te] = scores[pick][te]
        mix = []
        for name in ("Ridge regression", "Support vector machine", "Random forest"):
            k = max(sets, key=lambda kk: inner[(name, kk)][0])
            _, m, Z = inner[(name, k)]
            ref = np.sort(m.score(Z[tr]))
            mix.append(np.searchsorted(ref, m.score(Z[te])) / len(ref))
        scores[("Average of three families", "nested")][te] = np.mean(mix, axis=0)
    return scores, anom_out, loss_out.astype(bool), pd.DataFrame(chosen)


def audit(frames, L):
    """What goes into the comparison: official harvest figures kept and dropped, and the share of
    missing season inputs, by country."""
    fao = pd.read_csv(M.DATA / "validation" / "faostat_wheat_barley.csv").assign(country=lambda x: x.Area.replace(M.I.FAO_NAMES))
    fao = fao[fao.country.isin(M.I.RAINFED) & fao.Year.between(2001, 2023) & fao.Element.isin(["Yield", "Production"])]
    a = fao.groupby("country").agg(records=("Value", "size"), official=("Flag", lambda f: (f == "A").sum()),
                                   duplicates=("Year", lambda y: 0))
    a["duplicates"] = fao.duplicated(["country", "Item", "Element", "Year"]).groupby(fao.country).sum()
    used = L.groupby(["country", "target"]).year.nunique().unstack()
    a = a.join(used.add_prefix("years_used_"))
    F = frames["Apr"]
    G = F[F.country.isin(a.index) & F.year.between(2002, 2023)]
    miss = G[FULL].isna().groupby(G.country).mean().max(axis=1)
    a["max_missing_input_share_april"] = miss.round(3)
    return a.reset_index()


def main(frames: dict | None = None):
    if frames is None:
        import insights as I
        d, cells, _ = I.prepare()
        frames = M.harvest_season_frames(d, cells)
    L = M.harvest_series()
    audit(frames, L).to_csv(TAB / "harvest_audit.csv", index=False)
    rows, sel = [], []
    for mon, Fm in frames.items():
        for target, Lt in L.groupby("target"):
            X = M.harvest_frame(Lt, Fm)
            sc, anom, loss, ch = evaluate(X, Lt)
            for (name, k), s in sc.items():
                lo, hi = M._auc_ci(loss, s, X.year.to_numpy())
                rows.append({"target": target, "known_by_end_of": mon, "model": name, "inputs": k,
                             "country_years": len(X), "loss_years": int(loss.sum()),
                             "auc": roc_auc_score(loss, s), "auc_5": lo, "auc_95": hi})
            sel.append(ch.assign(target=target, known_by_end_of=mon))
            print(target, mon, {f"{n}|{k}": round(roc_auc_score(loss, v), 3) for (n, k), v in sc.items()}, flush=True)
    O = pd.DataFrame(rows)
    O.round(3).to_csv(TAB / "harvest_models.csv", index=False)
    pd.concat(sel).round(3).to_csv(TAB / "harvest_models_selected.csv", index=False)
    plot()
    return O


def plot():
    import matplotlib.pyplot as plt
    from mena_ew.grid_maps import INK, MUTED, style
    style()
    O = pd.read_csv(TAB / "harvest_models.csv")
    O["label"] = np.where(O.inputs == "nested", O.model, O.model + " (" + O.inputs + ")")
    fam = O[O.inputs != "nested"]
    # one row per family: the input set its own scores favour across months and targets
    pref = fam.groupby(["model", "inputs"]).auc.mean().reset_index().sort_values("auc").drop_duplicates("model", keep="last")
    keep = set(zip(pref.model, pref.inputs)) | {(m, "nested") for m in O[O.inputs == "nested"].model.unique()}
    O = O[[(m, i) in keep for m, i in zip(O.model, O.inputs)]]
    order = O[(O.target == "production") & (O.known_by_end_of == "Apr")].sort_values("auc").label.tolist()
    yy = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, target in zip(axes, ("production", "yield")):
        for mon, col, mk in (("Jan", "#b9b2a5", "o"), ("Apr", "#1f6f8b", "D")):
            q = O[(O.target == target) & (O.known_by_end_of == mon)].set_index("label").loc[order]
            ax.hlines(yy, q.auc_5, q.auc_95, color=col, lw=1.2, alpha=0.5)
            ax.scatter(q.auc, yy, color=col, marker=mk, s=46, zorder=3, label=f"end of {'January' if mon == 'Jan' else 'April'}")
        ax.axvline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(0.45, 1.0)
        ax.set_title(f"{target.capitalize()} losses ≥ 15%", loc="left", fontsize=12)
        ax.set_xlabel("ROC AUC, each year left out (lines: 90% interval)", color=INK)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#eeeae3", lw=0.6); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels(order)
    for t in axes[0].get_yticklabels():
        if t.get_text() in ("Selected on inner folds", "Average of three families"):
            t.set_fontweight("semibold")
    fig.suptitle("Ten model families for harvest losses, tuned without the year being predicted",
                 x=0.01, ha="left", y=1.02, fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.01, -0.06, "Wheat and barley, USDA estimates for eight rain-fed countries, harvests 2002–2023. Core inputs: rain "
             "so far, SPEI-6, soil moisture, cropland greenness. Full: plus heat, humidity deficit, storage and more.\n"
             "\"Selected on inner folds\" chooses the family, its settings and the input set on the training years only.",
             fontsize=8.5, color=MUTED)
    save_figure(fig, FIG / "harvest_models.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    elif len(sys.argv) > 1 and sys.argv[1].endswith(".pkl"):
        import pickle
        main(pickle.load(open(sys.argv[1], "rb")))
    else:
        main()
