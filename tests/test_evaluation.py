import numpy as np
import pandas as pd

from mena_ew.evaluation import relative_economic_value, skill_table, trigger_scores


def test_perfect_forecast_has_full_value_and_climatology_none():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.3).astype(int)
    assert relative_economic_value(y, y.astype(float), 0.2) > 0.99
    assert abs(relative_economic_value(y, np.full(len(y), y.mean()), 0.2)) < 0.05


def test_skill_table_reference_scores_zero():
    y = pd.Series([0, 1, 0, 1, 1, 0, 0, 1])
    t = skill_table(y, {"clim": pd.Series([.5] * 8), "good": y * .8 + .1})
    assert t.set_index("model").loc["clim", "bss_vs_clim"] == 0
    assert t.set_index("model").loc["good", "bss_vs_clim"] > 0.5


def test_trigger_scores():
    ev = pd.Series([True, True, False, False, True])
    p = pd.Series([.6, .2, .7, .1, .9])
    s = trigger_scores(ev, p, .5)
    assert s["hit_rate"] == 2 / 3 and s["false_alarm_ratio"] == 1 / 3
