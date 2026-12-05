"""Is the boosted-tree forecast the right model, with the right settings?

For each lead time, several model families and a grid of boosted-tree settings are fitted on
2002-2015 and compared on the validation years 2016-2018 (Brier score). The configuration with the
best validation score is then refitted on 2002-2018 and scored once on the test years 2019-2024,
next to the settings used in run_forecasts.py. Skill is against the 2002-2015 climatology, as in
forecast_skill.csv. Test years play no part in the choice.

Writes outputs/tables/model_check.csv.
"""
from __future__ import annotations

import sys
import warnings
from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import insights as I  # noqa: E402
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402

warnings.filterwarnings("ignore")


def candidates():
    c = {"boosted trees, as used": lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                                                          l2_regularization=1.0, random_state=0)}
    for lr, leaves, msl, l2 in product((0.03, 0.1), (15, 63), (20, 200), (0.0, 10.0)):
        c[f"boosted trees, lr {lr}, {leaves} leaves, min leaf {msl}, l2 {l2}"] = (
            lambda lr=lr, leaves=leaves, msl=msl, l2=l2: HistGradientBoostingClassifier(
                max_iter=1000, learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2,
                early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=0))
    c["random forest"] = lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.4, max_samples=0.15, n_jobs=-1, random_state=0)
    c["extra trees"] = lambda: ExtraTreesClassifier(n_estimators=200, min_samples_leaf=20, max_features=0.5, bootstrap=True, max_samples=0.15, n_jobs=-1, random_state=0)
    c["logistic regression, splines"] = lambda: make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3),
                                                              LogisticRegression(C=0.3, max_iter=3000))
    return c


def main():
    d, cells, _ = I.prepare()
    cols = F.BASE + F.MEMORY + F.STORAGE
    tr, va, te = d.year.between(2002, R.TRAIN_END), d.year.between(R.TRAIN_END + 1, R.VALID_END), d.year.between(R.VALID_END + 1, 2024)
    rows = []
    for h in R.LEADS:
        y = I.target(d, h)
        m = y.notna()
        tm = ((d.month - 1 + h) % 12) + 1
        clim = pd.DataFrame({"c": d.cell_id, "tm": tm, "y": y})[tr & m].groupby(["c", "tm"]).y.mean()
        cl = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(clim), index=d.index).fillna(y[tr & m].mean())
        X = d[cols]
        Xf = X.fillna(X[tr].median())  # for the families that cannot take gaps; medians from training years
        for name, make in candidates().items():
            Xu = X if name.startswith("boosted") else Xf
            p = make().fit(Xu[tr & m], y[tr & m]).predict_proba(Xu[va & m])[:, 1]
            rows.append({"lead_months": h, "model": name,
                         "bss_validation": 1 - brier_score_loss(y[va & m], p) / brier_score_loss(y[va & m], cl[va & m]),
                         "auc_validation": roc_auc_score(y[va & m], p)})
            print(rows[-1], flush=True)
        R_ = pd.DataFrame([r for r in rows if r["lead_months"] == h])
        best = R_.loc[R_.bss_validation.idxmax(), "model"]
        for name in dict.fromkeys(["boosted trees, as used", best]):
            Xu = X if name.startswith("boosted") else Xf.fillna(X[tr | va].median())
            p = candidates()[name]().fit(Xu[(tr | va) & m], y[(tr | va) & m]).predict_proba(Xu[te & m])[:, 1]
            for r in rows:
                if r["lead_months"] == h and r["model"] == name:
                    r["bss_test"] = 1 - brier_score_loss(y[te & m], p) / brier_score_loss(y[te & m], cl[te & m])
                    r["auc_test"] = roc_auc_score(y[te & m], p)
                    r["chosen_on_validation"] = name == best
    out = pd.DataFrame(rows)
    out.round(4).to_csv(R.TAB / "model_check.csv", index=False)
    print(out.sort_values(["lead_months", "bss_validation"], ascending=[True, False]).groupby("lead_months").head(4).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
