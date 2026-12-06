"""A false-alarm budget that holds when the climate shifts.

An alert level chosen on past years promises a false-alarm rate only if the future looks like the
past. 2019-2024 did not: it was drier than anything in training, and an alert level set on 2016-2018
to give 10% false alarms gave far more. This script lets the user fix the false-alarm rate they can
afford and keeps it there, with adaptive conformal inference (Gibbs and Candès, 2021): after every
month whose outcome is known, the alert level moves up if the recent false alarms exceeded the
budget and down if they fell short. The long-run false-alarm rate then converges to the budget for
any sequence of forecasts and outcomes, with no assumption that the climate is stationary; the gap
shrinks as one over the number of months. Outcomes arrive late (an alert issued for the next three
months can only be judged three months on), so each update waits until its outcome is known.

The step size is fixed in advance at 1/sqrt(T), with T the number of test months, the usual choice
for online updates of this kind; it was not tuned on the test years.

Two applications, both on 2019-2024:
* national onset alerts (onset_alert_history.csv): one alert level shared by all countries;
* the cell-level drought forecasts (test_predictions.parquet): one alert level per country,
  started from 2019 and adapted over 2020-2024, so that each country gets its own budget.

Outputs: outputs/tables/false_alarm_control_onset.csv, false_alarm_control_cells.csv,
outputs/figures/false_alarm_control.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mena_ew.credit import save_figure  # noqa: E402

TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
ONSET_MODEL = {1: "onset model, + warning signs, small trees", 3: "onset model, + warning signs + climate modes",
               6: "onset model, + warning signs, small trees"}
BUDGETS = (0.05, 0.10, 0.20)
INK, MUTED, TEAL, RED = "#1d2b36", "#5f6b73", "#2b7a6f", "#a3392a"


def adaptive(frame: pd.DataFrame, score: str, negative: str, start: float, budget: float, delay: int, eta: float):
    """Alerts with an alert level that tracks the false-alarm budget. Returns alerts and the level path."""
    level, pending, alerts, path = start, [], np.zeros(len(frame), bool), []
    pos = 0
    for date, month in frame.groupby("date", sort=True):
        due = [x for x in pending if x[0] <= date]
        pending = [x for x in pending if x[0] > date]
        for _, err in due:
            level += eta * (err - budget)
        a = (month[score] >= level).to_numpy()
        alerts[pos:pos + len(month)] = a
        pos += len(month)
        path.append((date, level))
        neg = month[negative].to_numpy()
        if neg.any():
            pending.append((date + pd.DateOffset(months=delay), a[neg].mean()))
    return alerts, path


def onset() -> tuple[pd.DataFrame, dict]:
    h = pd.read_csv(TAB / "onset_alert_history.csv", parse_dates=["date"])
    rows, paths = [], {}
    for w, name in ONSET_MODEL.items():
        H = h[(h.model == name) & (h.window_months == w)]
        val = H[H.fold.str.startswith("validation")]
        test = H[H.fold.str.startswith("test")].sort_values(["date", "country"]).assign(calm=lambda t: ~t.onset)
        eta = 1 / np.sqrt(test.date.nunique())
        for b in BUDGETS:
            start = np.quantile(val.loc[~val.onset, "p"], 1 - b)       # split conformal on the validation years
            fixed = test.p >= start
            alerts, path = adaptive(test, "p", "calm", start, b, w, eta)
            paths[(w, b)] = path
            rows.append({"window_months": w, "budget": b, "calm_months": int(test.calm.sum()), "onsets": int(test.onset.sum()),
                         "fixed_false_alarm_rate": fixed[test.calm].mean(), "fixed_onsets_caught": fixed[test.onset].mean(),
                         "adaptive_false_alarm_rate": alerts[test.calm.to_numpy()].mean(),
                         "adaptive_onsets_caught": alerts[test.onset.to_numpy()].mean()})
    return pd.DataFrame(rows), paths


def cells() -> pd.DataFrame:
    t = pd.read_parquet(TAB / "test_predictions.parquet", columns=["lead", "cell_id", "date", "country", "y", "blend_calibrated"])
    t["date"] = pd.to_datetime(t.date)
    t = t.dropna(subset=["y", "blend_calibrated"]).assign(calm=lambda d: d.y == 0)
    rows = []
    for lead in (1, 3, 6):
        T = t[t.lead == lead]
        cal, ev = T[T.date.dt.year == 2019], T[T.date.dt.year >= 2020].sort_values(["date", "cell_id"])
        eta = 1 / np.sqrt(ev.date.nunique())
        for b in (0.10, 0.20):
            for c, G in ev.groupby("country"):
                C = cal[(cal.country == c) & cal.calm]
                if len(C) < 200 or G.cell_id.nunique() < 20:
                    continue
                start = np.quantile(C.blend_calibrated, 1 - b)
                fixed = (G.blend_calibrated >= start).to_numpy()
                alerts, _ = adaptive(G, "blend_calibrated", "calm", start, b, lead, eta)
                calm, wet = G.calm.to_numpy(), ~G.calm.to_numpy()
                rows.append({"lead_months": lead, "budget": b, "country": c, "fixed_false_alarm_rate": fixed[calm].mean(),
                             "adaptive_false_alarm_rate": alerts[calm].mean(), "fixed_hit_rate": fixed[wet].mean(),
                             "adaptive_hit_rate": alerts[wet].mean()})
    return pd.DataFrame(rows)


def figure(on: pd.DataFrame, ce: pd.DataFrame):
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for w, mk in zip((1, 3, 6), ("o", "s", "^")):
        q = on[on.window_months == w]
        ax[0].plot(q.budget * 100, q.fixed_false_alarm_rate * 100, mk, color=RED, ms=7, mfc="white", label=f"fixed level, {w}-month window")
        ax[0].plot(q.budget * 100, q.adaptive_false_alarm_rate * 100, mk, color=TEAL, ms=7, label=f"adaptive level, {w}-month window")
    ax[0].plot([0, 25], [0, 25], "--", color=MUTED, lw=1)
    ax[0].set(xlim=(0, 25), ylim=(0, 50), xlabel="false-alarm budget set by the user, %", ylabel="false alarms in 2019–2024, %")
    ax[0].set_title("National onset alerts", loc="left", color=INK)
    ax[0].legend(fontsize=7.5, frameon=False, loc="upper left")
    s = ce[ce.budget == 0.10].groupby("lead_months").agg(fixed_mean=("fixed_false_alarm_rate", "mean"), fixed_worst=("fixed_false_alarm_rate", "max"),
                                                         adaptive_mean=("adaptive_false_alarm_rate", "mean"), adaptive_worst=("adaptive_false_alarm_rate", "max"))
    x = np.arange(len(s))
    ax[1].bar(x - 0.2, s.fixed_worst * 100, 0.38, color=RED, alpha=0.35, label="fixed level, worst country")
    ax[1].bar(x + 0.2, s.adaptive_worst * 100, 0.38, color=TEAL, alpha=0.35, label="adaptive level, worst country")
    ax[1].plot(x - 0.2, s.fixed_mean * 100, "o", color=RED, label="fixed level, average")
    ax[1].plot(x + 0.2, s.adaptive_mean * 100, "o", color=TEAL, label="adaptive level, average")
    ax[1].axhline(10, ls="--", color=MUTED, lw=1)
    ax[1].set_xticks(x, [f"{i} month{'s' if i > 1 else ''} ahead" for i in s.index])
    ax[1].set(ylabel="false alarms in 2020–2024, %", ylim=(0, 60))
    ax[1].set_title("Cell forecasts, one budget per country (budget 10%)", loc="left", color=INK)
    ax[1].legend(fontsize=7.5, frameon=False)
    fig.text(0.0, -0.04, "Fixed level: set once on earlier years (split conformal). Adaptive level: updated each month once outcomes are known "
             "(adaptive conformal inference, step 1/√T). Dashed lines: the budget.", fontsize=8, color=MUTED)
    fig.tight_layout()
    save_figure(fig, FIG / "false_alarm_control.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    on, _ = onset()
    ce = cells()
    on.round(4).to_csv(TAB / "false_alarm_control_onset.csv", index=False)
    ce.round(4).to_csv(TAB / "false_alarm_control_cells.csv", index=False)
    figure(on, ce)
    print(on.round(3).to_string(index=False))
    print(ce.groupby(["lead_months", "budget"])[["fixed_false_alarm_rate", "adaptive_false_alarm_rate", "fixed_hit_rate", "adaptive_hit_rate"]]
          .agg(["mean", "max"]).round(3).to_string())


if __name__ == "__main__":
    main()
