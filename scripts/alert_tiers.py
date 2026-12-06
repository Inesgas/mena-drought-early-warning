"""Fewer false alarms: confirming an alert before acting on it.

A single month above the alert level is often noise: one-month alerts were followed by drought
only about one time in three. Operational early-warning systems therefore separate a first signal
from a confirmed one (the IPC early-warning ladder, the Kenyan NDMA's alert-alarm-emergency phases,
the trigger designs of anticipatory-action programmes all require persistence or several sources
to agree). The rule tested here is the simplest of these: a *warning* is an alert that has been on
for two issue months running. Nothing is refitted; the rule is applied to the alerts already
produced by onset_warning.py, on the validation years 2016-2018 and on the test years 2019-2024.

Outputs: outputs/tables/alert_tiers.csv, alert_tiers_lead.csv
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"


def confirmed(h: pd.DataFrame, months: int = 2) -> pd.DataFrame:
    """Add `warning`: the alert was on in this month and in the (months - 1) before it."""
    h = h.sort_values(["model", "window_months", "fold", "country", "date"]).copy()
    h["date"] = pd.to_datetime(h.date)
    g = h.groupby(["model", "window_months", "fold", "country"])
    ok = h.alert.astype(bool)
    for k in range(1, months):
        prev = g.alert.shift(k).fillna(False).astype(bool)
        gap = (h.date - g.date.shift(k)).dt.days.fillna(999) <= 31 * k + 3   # the months must be consecutive
        ok &= prev & gap
    h["warning"] = ok
    return h


def scores(q: pd.DataFrame, col: str) -> dict:
    on, ev = q[col].astype(bool), q.onset.astype(bool)
    return {"hit_rate": on[ev].mean(), "false_alarm_rate": on[~ev].mean(),
            "share_of_signals_followed_by_drought": (on & ev).sum() / max(on.sum(), 1),
            "signals": int(on.sum()), "months": len(q), "calm_months": int((~ev).sum()), "months_with_onset_ahead": int(ev.sum())}


def main():
    A = pd.read_csv(TAB / "onset_alerts.csv")
    choice = A[A.used_for_alerts].drop_duplicates("window_months").set_index("window_months").model.to_dict()
    H = confirmed(pd.read_csv(TAB / "onset_alert_history.csv"))
    H = H[[choice.get(w) == m for w, m in zip(H.window_months, H.model)]]
    rows = []
    for (w, fold), q in H.groupby(["window_months", "fold"]):
        for col, name in (("alert", "alert (one month)"), ("warning", "warning (two months running)")):
            rows.append({"window_months": w, "period": fold, "signal": name, **scores(q, col)})
    T = pd.DataFrame(rows)
    T.round(3).to_csv(TAB / "alert_tiers.csv", index=False)
    print(T.round(2).to_string(index=False))

    # how long a warning had been on before each onset, against months that stayed calm
    E = pd.read_csv(TAB / "onset_events.csv")
    # alerts from the validation years count for the first months of 2019, as in onset_warning.py
    test = H.set_index(["window_months", "country", "date"])

    def run(c, t):
        out = {}
        for col in ("alert", "warning"):
            lead = 0
            for k in range(1, 7):
                w = 1 if k == 1 else 3 if k <= 3 else 6
                key = (w, c, t - pd.DateOffset(months=k))
                if key not in test.index or not bool(test.loc[key, col]):
                    break
                lead = k
            out[col] = lead
        return out

    ev = pd.DataFrame([run(r.country, pd.Timestamp(r.onset + "-01")) for r in E.itertuples()])
    calm = H[H.fold.str.startswith("test") & (H.window_months == 6) & ~H.onset.astype(bool)]
    cm = pd.DataFrame([run(r.country, r.date) for r in calm.itertuples()])
    L = pd.DataFrame([{"on_for_at_least_months": k,
                       "onsets_alert": (ev.alert >= k).mean(), "calm_months_alert": (cm.alert >= k).mean(),
                       "onsets_warning": (ev.warning >= k).mean(), "calm_months_warning": (cm.warning >= k).mean()}
                      for k in range(1, 7)])
    L.round(3).to_csv(TAB / "alert_tiers_lead.csv", index=False)
    print(L.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
