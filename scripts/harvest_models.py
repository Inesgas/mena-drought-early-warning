"""Which model predicts harvest losses best? A nested, leave-one-year-out comparison.

Targets: official FAOSTAT wheat and barley production and yield in the rain-fed producers,
2001-2023, at least 15% below each country's trend (improvements.harvest_targets).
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

warnings.filterwarnings("ignore")
TAB, FIG = R.TAB, R.FIG

CORE = ["rain_cum", "spei_6", "soil_z", "cvci_mean", "cz_now"]
FULL = CORE + ["spei_3", "spei_12", "tws", "tmax", "vpd", "vci_1deg", "cz_peak"]
# expected direction of each input: +1 when a higher value means a better harvest
SIGN = {"rain_cum": 1, "spei_6": 1, "soil_z": 1, "cvci_mean": 1, "cz_now": 1, "spei_3": 1, "spei_12": 1,
        "tws": 1, "tmax": -1, "vpd": -1, "vci_1deg": 1, "cz_peak": 1}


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
        "Random forest": (lambda leaf: Clf(RandomForestClassifier(n_estimators=150, min_samples_leaf=leaf, max_features="sqrt",
                                                                  class_weight="balanced", random_state=0, n_jobs=-1)),
                          {"leaf": [3, 8]}),
        "Extra trees": (lambda leaf: Clf(ExtraTreesClassifier(n_estimators=150, min_samples_leaf=leaf, max_features="sqrt",
                                                              class_weight="balanced", random_state=0, n_jobs=-1)),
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


def evaluate(X, cols):
    """Outer leave-one-year-out loop. Returns out-of-sample scores for every family, for the
    family chosen on the inner folds, and for an equal-weight average of the ranked scores of the
    linear, kernel and tree families (also built only from training data)."""
    fam = families(cols)
    anom, loss, years = X.anom.to_numpy(), X.loss.to_numpy().astype(int), X.year.to_numpy()
    scores = {k: np.full(len(X), np.nan) for k in list(fam) + ["Selected on inner folds", "Average of three families"]}
    chosen = []
    for yr in np.unique(years):
        tr, te = years != yr, years == yr
        Z = M._within_country(X, pd.Series(tr, index=X.index), cols).to_numpy()
        inner = {}
        for name, (make, grid) in fam.items():
            auc, params = inner_best(make, grid, Z[tr], anom[tr], loss[tr], years[tr])
            m = make(**params).fit(Z[tr], anom[tr], loss[tr])
            scores[name][te] = m.score(Z[te])
            inner[name] = (auc, m)
        pick = max(inner, key=lambda k: inner[k][0])
        chosen.append({"left_out": yr, "chosen": pick, "inner_auc": inner[pick][0]})
        scores["Selected on inner folds"][te] = scores[pick][te]
        # average of ranks against the training-year distribution, so each family counts equally
        mix = []
        for name in ("Ridge regression", "Support vector machine", "Random forest"):
            m = inner[name][1]
            ref = m.score(Z[tr])
            mix.append(np.searchsorted(np.sort(ref), m.score(Z[te])) / len(ref))
        scores["Average of three families"][te] = np.mean(mix, axis=0)
    return scores, pd.DataFrame(chosen)


def _ci(y, s, years, n=1000, seed=0):
    return M._auc_ci(np.asarray(y), np.asarray(s), np.asarray(years), n=n, seed=seed)


def main(features: pd.DataFrame | None = None):
    if features is None:
        import insights as I
        d, cells, _ = I.prepare()
        cn = M.crop_ndvi_16day()
        st = cn[cn.date.dt.year <= R.TRAIN_END].groupby(["cell_id", "doy"]).ndvi.agg(["mean", "std"])
        cn = cn.join(st, on=["cell_id", "doy"])
        cn["cz"] = (cn.ndvi - cn["mean"]) / cn["std"].replace(0, np.nan)
        features = pd.concat([M.season_features(d, cells, cn, mo).assign(month=mon) for mon, mo in M.ISSUE.items()])
    T = M.harvest_targets()
    rows, sel = [], []
    for mon in M.ISSUE:
        Fm = features[features.month == mon].drop(columns="month")
        for target, Tt in T.groupby("target"):
            X = Tt.merge(Fm, on=["country", "year"]).dropna(subset=["cvci_now"]).reset_index(drop=True)
            X = X.fillna(X.median(numeric_only=True))
            for fs, cols in (("core", CORE), ("full", FULL)):
                sc, ch = evaluate(X, cols)
                for name, s in sc.items():
                    lo, hi = _ci(X.loss, s, X.year)
                    rows.append({"target": target, "known_by_end_of": mon, "inputs": fs, "model": name,
                                 "country_years": len(X), "loss_years": int(X.loss.sum()),
                                 "auc": roc_auc_score(X.loss, s), "auc_5": lo, "auc_95": hi})
                sel.append(ch.assign(target=target, known_by_end_of=mon, inputs=fs))
                print(target, mon, fs, {k: round(roc_auc_score(X.loss, v), 3) for k, v in sc.items()}, flush=True)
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
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True, gridspec_kw={"wspace": 0.06})
    order = (O[(O.target == "production") & (O.known_by_end_of == "Apr")].groupby("model").auc.max().sort_values().index)
    yy = np.arange(len(order))
    for ax, target in zip(axes, ("production", "yield")):
        for mon, col, mk in (("Jan", "#b9b2a5", "o"), ("Apr", "#1f6f8b", "D")):
            q = O[(O.target == target) & (O.known_by_end_of == mon)]
            best_fs = q.groupby("inputs").auc.median().idxmax()
            q = q[q.inputs == best_fs].set_index("model").loc[order]
            ax.hlines(yy, q.auc_5, q.auc_95, color=col, lw=1.2, alpha=0.5)
            ax.scatter(q.auc, yy, color=col, marker=mk, s=46, zorder=3,
                       label=f"end of {'January' if mon == 'Jan' else 'April'} ({best_fs} inputs)")
        ax.axvline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
        ax.set_xlim(0.45, 1.0)
        ax.set_title(f"{target.capitalize()} losses ≥ 15%", loc="left", fontsize=12)
        ax.set_xlabel("ROC AUC, each year left out (lines: 90% interval)", color=INK)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#eeeae3", lw=0.6); ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[0].set_yticks(yy)
    axes[0].set_yticklabels([("▸ " if m == "Selected on inner folds" else "") + m for m in order])
    fig.suptitle("Ten model families for harvest losses, tuned and chosen without the year being predicted",
                 x=0.01, ha="left", y=1.02, fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.01, -0.06, "Wheat and barley, official FAOSTAT figures for six rain-fed countries, 2001–2023. "
             "\"Selected on inner folds\" picks the family and its settings on the training years only.",
             fontsize=8.5, color=MUTED)
    fig.savefig(FIG / "harvest_models.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    elif len(sys.argv) > 1 and sys.argv[1].endswith(".parquet"):
        main(pd.read_parquet(sys.argv[1]))
    else:
        main()
