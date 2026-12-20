"""Skill, decision value and trigger performance."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def skill_table(y, preds: dict, reference: str = "clim", recent: str = "recent") -> pd.DataFrame:
    """Brier skill against the training-period climatology and, where given, against each cell's recent
    record (the same calendar month over the three previous years), a reference an operator has at
    issue time and one that follows a shift in the climate."""
    bs_ref = brier_score_loss(y, preds[reference])
    bs_rec = brier_score_loss(y, preds[recent]) if recent in preds else np.nan
    rows = []
    for name, p in preds.items():
        b = brier_score_loss(y, p)
        rows.append({"model": name, "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
                     "brier": b, "bss_vs_clim": 1 - b / bs_ref, "bss_vs_recent": 1 - b / bs_rec})
    return pd.DataFrame(rows)


def recent_frequency(cell_id, target_year, target_month, y, years: int = 3) -> np.ndarray:
    """For each row, the share of the previous `years` target years in which the same cell was in
    drought in the same calendar month. Every one of those outcomes is known when a forecast with a
    lead of up to twelve months is issued. NaN where no earlier year is available."""
    t = pd.DataFrame({"c": np.asarray(cell_id), "ty": np.asarray(target_year), "tm": np.asarray(target_month),
                      "y": np.asarray(y, dtype=float)})
    k = t.dropna(subset=["y"]).groupby(["c", "tm", "ty"]).y.mean().reset_index().sort_values(["c", "tm", "ty"])
    full = []
    for (c, tm), g in k.groupby(["c", "tm"], sort=False):
        g = g.set_index("ty").y.reindex(range(int(g.ty.min()), int(g.ty.max()) + 2))
        r = g.shift(1).rolling(years, min_periods=1).mean()
        full.append(pd.DataFrame({"c": c, "tm": tm, "ty": r.index, "recent": r.values}))
    ref = pd.concat(full)
    return t.merge(ref, on=["c", "tm", "ty"], how="left").recent.to_numpy()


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
