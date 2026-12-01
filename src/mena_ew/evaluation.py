"""Skill, decision value and trigger performance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def skill_table(y, preds: dict, reference: str = "clim") -> pd.DataFrame:
    bs_ref = brier_score_loss(y, preds[reference])
    rows = []
    for name, p in preds.items():
        rows.append({"model": name, "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                     "brier": brier_score_loss(y, p), "bss_vs_clim": 1 - brier_score_loss(y, p) / bs_ref})
    return pd.DataFrame(rows)


def relative_economic_value(y: np.ndarray, p: np.ndarray, cost_loss: float,
                            thresholds=np.linspace(0.05, 0.95, 19)) -> float:
    """Richardson (2000) value of a probabilistic forecast for a user with the given cost/loss ratio.

    1 = as good as a perfect forecast, 0 = no better than always or never acting on climatology.
    The best probability threshold is chosen for each user, as a rational user would.
    """
    s = y.mean()
    e_clim, e_perfect = min(cost_loss, s), cost_loss * s
    best = -np.inf
    for t in thresholds:
        act = p >= t
        hit = (act & (y == 1)).sum() / max((y == 1).sum(), 1)
        fa = (act & (y == 0)).sum() / max((y == 0).sum(), 1)
        e_fc = fa * cost_loss * (1 - s) - hit * s * (1 - cost_loss) + s
        best = max(best, (e_clim - e_fc) / (e_clim - e_perfect))
    return best


def trigger_scores(event: pd.Series, prob: pd.Series, threshold: float) -> dict:
    act = prob >= threshold
    n_ev = int(event.sum())
    return {"events": n_ev, "triggers": int(act.sum()),
            "hit_rate": (act & event).sum() / n_ev if n_ev else np.nan,
            "false_alarm_ratio": (act & ~event).sum() / act.sum() if act.sum() else np.nan}
