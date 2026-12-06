"""What the forecasts are good for, and how far to trust them.

    outlook       forecast issued from the last month in the data (December 2024)
    cases         how the 2019-2024 droughts looked from 1, 3 and 6 months ahead
    calibration   are 70% forecasts right 70% of the time?
    importance    which inputs carry the skill, by lead and for rain-fed and irrigated land
    season        forecasts for the March-April crop window issued from October to February,
                  turned into country triggers and checked against harvests
    transfer      skill in a country the model never trained on

Tables go to outputs/tables, figures to outputs/figures.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_forecasts as R  # noqa: E402
from mena_ew import features as F  # noqa: E402
from mena_ew import indices  # noqa: E402
from mena_ew.grid_maps import INK, MUTED, cell_map, style  # noqa: E402
from mena_ew.credit import save_figure  # noqa: E402

TAB, FIG, DATA = R.TAB, R.FIG, R.DATA
COLS = F.BASE + F.MEMORY + F.STORAGE
GROUPS = {
    "current vegetation": ["vci", "vci_l1", "vci_l2", "vci_d1"],
    "recent climate (1–3 months)": ["spei_1", "spei_3", "spi_3"],
    "longer climate (6–12 months)": ["spei_6", "spei_12", "pdsi"],
    "soil, heat and air dryness": ["soil_z", "tmax_z", "vpd_z"],
    "drought memory of the place": F.MEMORY,
    "water storage (GRACE)": F.STORAGE,
    "time of year": ["m_sin", "m_cos"],
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def model(lead=None, n=300):
    """The operational model for a lead time: the family chosen on the validation years in
    run_forecasts.py (boosted trees or a random forest)."""
    if lead is not None and R.operational(lead).startswith("rf"):
        return R.forest()
    if lead is not None and R.operational(lead).startswith("blend"):
        return R.Blend(R.blend_weight(lead))
    return HistGradientBoostingClassifier(max_iter=n, learning_rate=0.05, max_leaf_nodes=31,
                                          l2_regularization=1.0, random_state=0)


def bss(y, p, c):
    return 1 - brier_score_loss(y, p) / brier_score_loss(y, c)


def prepare():
    """The same feature table run_forecasts.py builds, with the cell table alongside."""
    df = indices.prepare(R.load_inputs(), pd.read_csv(DATA / "mena_cells.csv"))
    df = indices.add_detrended_vci(indices.add_indices(df, (2001, R.TRAIN_END)), (2001, R.TRAIN_END))
    cells = df.groupby("cell_id")[["lon", "lat", "country", "veg_frac", "crop_frac"]].first().reset_index()
    veg = set(cells.loc[cells.cell_id.map(df.groupby("cell_id").vci_dt.count()).ge(200) & cells.veg_frac.ge(0.1), "cell_id"])
    df = df[df.cell_id.isin(veg)]
    storage = F.storage_features(R.grace_input(R.GRACE_OPTION), R.TRAIN_END)
    d = F.build(df, F.cell_traits(df, R.TRAIN_END), storage)
    allcells = pd.read_csv(DATA / "mena_cells.csv")
    return d, cells[cells.cell_id.isin(veg)], allcells[allcells.country.isin(indices.MENA)]


def target(d, h):
    g = d.groupby("cell_id", sort=False)
    y = (g.vci.shift(-h) < R.THR).astype(float).where(g.vci.shift(-h).notna())
    y = y.where(~g.ndvi_filled.shift(-h).fillna(True).astype(bool))
    return y.where(~R.crosses(d, h))   # no training row whose outcome lies in the next period


# ----------------------------------------------------------------------------- outlook

def outlook(d, cells, backdrop):
    last = d.date.max()
    rows = []
    for h in R.LEADS:
        y = target(d, h)
        m = y.notna()
        mod = model(h).fit(d.loc[m, COLS], y[m])
        now = d[d.date == last]
        rows.append(pd.DataFrame({"cell_id": now.cell_id.values, "lead_months": h,
                                  "target_month": (last + pd.DateOffset(months=h)).strftime("%Y-%m"),
                                  "p_drought": R.calibrate(h, mod.predict_proba(now[COLS])[:, 1])}))
    o = pd.concat(rows).merge(cells[["cell_id", "lon", "lat", "country"]], on="cell_id")
    o.round(3).to_csv(TAB / "outlook_cells.csv", index=False)
    by = (o.groupby(["country", "lead_months"]).agg(cells=("p_drought", "size"), mean_p=("p_drought", "mean"),
                                                    share_likely=("p_drought", lambda s: (s >= 0.5).mean()))
          .reset_index())
    by = by[by.cells >= 3 * R.per_deg()]
    by.round(2).to_csv(TAB / "outlook_by_country.csv", index=False)
    plot_outlook(backdrop, last)


def plot_outlook(backdrop, last=None):
    o = pd.read_csv(TAB / "outlook_cells.csv")
    by = pd.read_csv(TAB / "outlook_by_country.csv")
    if last is None:
        last = pd.Timestamp(o.target_month.min()) - pd.DateOffset(months=int(o.lead_months.min()))
    style()
    fig = plt.figure(figsize=(13, 9.6))
    cmap = plt.get_cmap("YlOrBr")
    norm = plt.Normalize(0, 1)
    for i, h in enumerate((3, 6)):
        ax = fig.add_axes([0.01, 0.53 - i * 0.43, 0.68, 0.40])
        q = o[o.lead_months == h]
        cell_map(ax, q, "p_drought", cmap, norm, backdrop, "")
        ax.set_title(f"{q.target_month.iloc[0]} ({h} months ahead)", loc="left", fontsize=12)
    cax = fig.add_axes([0.12, 0.06, 0.46, 0.018])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.outline.set_visible(False); cb.ax.tick_params(length=0)
    cb.set_label("probability of vegetation drought (detrended VCI < 0.35)")
    bx = fig.add_axes([0.76, 0.12, 0.22, 0.76])
    q = by[by.lead_months == 3].sort_values("mean_p")
    bx.barh(q.country, q.mean_p, color=[cmap(norm(v)) for v in q.mean_p], edgecolor="#c9c3b8", lw=0.4)
    for yy, v in enumerate(q.mean_p):
        bx.text(v + 0.02, yy, f"{v:.0%}", va="center", fontsize=8.5, color=INK)
    bx.set_xlim(0, 1.1); bx.set_title("Mean probability, 3 months ahead", loc="left", fontsize=11)
    bx.spines[["top", "right"]].set_visible(False); bx.tick_params(axis="y", length=0)
    bx.set_xticks([0, 0.5, 1]); bx.set_xticklabels(["0", "50%", "100%"])
    fig.text(0.01, 0.995, f"Drought outlook issued from {last:%B %Y} data", fontsize=15, fontweight="semibold", color=INK)
    fig.text(0.01, 0.972, "Model trained on 2002–2024 with the same inputs and settings as the tested forecasts.",
             fontsize=9, color=MUTED)
    save_figure(fig, FIG / "outlook.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(by[by.lead_months == 3].sort_values("mean_p", ascending=False).round(2).to_string(index=False))


# ----------------------------------------------------------------------------- case studies

CASES = ["Morocco", "Tunisia", "Syria", "Iraq"]


def cases():
    P = pd.read_parquet(TAB / "test_predictions.parquet")
    P["target"] = [d + pd.DateOffset(months=int(h)) for d, h in zip(P.date, P.lead)]
    obs = P[P.lead == 1].groupby(["country", "target"]).y.mean().rename("observed")
    fc = P.groupby(["country", "target", "lead"]).best.mean().unstack("lead")
    t = fc.join(obs).reset_index()
    t.round(3).to_csv(TAB / "case_studies.csv", index=False)

    # warning time: for each onset (share >= 0.4 after three quieter months), the longest lead whose
    # forecast for that month was already >= 0.5
    rows = []
    for c, q in t.groupby("country"):
        q = q.set_index("target").sort_index()
        s = q.observed
        for i in range(3, len(s)):
            if s.iloc[i] >= 0.4 and (s.iloc[i - 3:i] < 0.4).all():
                leads = [h for h in (6, 3, 1) if h in q and q[h].iloc[i] >= 0.5]
                rows.append({"country": c, "onset": s.index[i].strftime("%Y-%m"),
                             "warned_months_ahead": max(leads) if leads else 0})
    w = pd.DataFrame(rows)
    w.to_csv(TAB / "case_studies_onsets.csv", index=False)

    style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.35, wspace=0.08)
    colors = {1: "#0b3c5d", 3: "#3f7ea6", 6: "#9cc3da"}
    for ax, c in zip(axes.ravel(), CASES):
        q = t[t.country == c].sort_values("target")
        ax.fill_between(q.target, 0, q.observed, color="#f0b37e", alpha=0.55, lw=0, label="observed share in drought")
        for h in (6, 3, 1):
            ax.plot(q.target, q[h], color=colors[h], lw=1.8 if h == 3 else 1.2, label=f"forecast {h} month{'s' if h > 1 else ''} ahead")
        ax.axhline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
        ax.set_title(c, loc="left", fontsize=12)
        ax.set_ylim(0, 1.02)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeae3", lw=0.6)
    h_, l_ = axes[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, frameon=False, fontsize=9, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.03))
    for ax in axes[:, 0]:
        ax.set_ylabel("share of vegetated land / probability", color=INK)
    fig.suptitle("Did the forecasts see the 2019–2024 droughts coming?", x=0.07, ha="left", y=1.0, fontsize=15,
                 fontweight="semibold", color=INK)
    fig.text(0.07, 0.935, "Test years only; each line is the forecast made 1, 3 or 6 months before the month on the axis.",
             fontsize=9, color=MUTED)
    save_figure(fig, FIG / "case_studies.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(w.to_string(index=False))


# ----------------------------------------------------------------------------- calibration

def calibration():
    P = pd.read_parquet(TAB / "test_predictions.parquet")
    bins = np.linspace(0, 1, 11)
    rows = []
    for h, q in P.groupby("lead"):
        for name in [n for n in ("best", "blend", "persist") if n in q]:
            b = np.clip(np.digitize(q[name], bins) - 1, 0, 9)
            for k in range(10):
                s = q[b == k]
                if len(s) >= 30:
                    rows.append({"lead_months": h, "model": name, "bin": k, "forecast": s[name].mean(),
                                 "observed": s.y.mean(), "n": len(s)})
    r = pd.DataFrame(rows)
    ece = (r.assign(w=r.n / r.groupby(["lead_months", "model"]).n.transform("sum"),
                    e=(r.forecast - r.observed).abs())
           .assign(we=lambda x: x.w * x.e).groupby(["lead_months", "model"]).we.sum().rename("calibration_error"))
    r.round(3).to_csv(TAB / "calibration.csv", index=False)
    ece.round(3).to_csv(TAB / "calibration_error.csv")

    style()
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, h in zip(axes, (1, 3, 6)):
        ax.plot([0, 1], [0, 1], color="#c9c3b8", lw=1, ls=(0, (3, 3)))
        raw = r[(r.lead_months == h) & (r.model == "blend")]
        if len(raw):
            ax.plot(raw.forecast, raw.observed, "-o", color="#b8ad9e", lw=1.4, ms=3.5, label="before recalibration")
        q = r[(r.lead_months == h) & (r.model == "best")]
        ax.plot(q.forecast, q.observed, "-o", color="#1f6f8b", lw=2.2, ms=5, label="recalibrated")
        ax.scatter(q.forecast, q.observed, s=q.n / q.n.max() * 220, color="#1f6f8b", alpha=0.18, lw=0)
        ax.set_title(f"{h} month{'s' if h > 1 else ''} ahead", loc="left", fontsize=12)
        txt = f"calibration error {ece.loc[(h, 'best')]:.3f}"
        if (h, "blend") in ece.index:
            txt += f" (before: {ece.loc[(h, 'blend')]:.3f})"
        ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xlabel("forecast probability", color=INK)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#eeeae3", lw=0.6)
    axes[0].set_ylabel("observed frequency of drought", color=INK)
    axes[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.suptitle("When the forecast says 70%, drought follows about 70% of the time", x=0.06, ha="left", y=1.03,
                 fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.06, -0.06, "Reliability on the test years 2019–2024. Points on the dashed line are perfectly calibrated; "
             "bubble size shows how many forecasts fall in each band. Recalibrated on the model's own forecasts of the "
             "previous three years, from 2020 on.", fontsize=8.5, color=MUTED)
    save_figure(fig, FIG / "calibration.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(ece.round(3))


# ----------------------------------------------------------------------------- importance

def importance(d, repeats=3, sample=25000, seed=0):
    rng = np.random.default_rng(seed)
    tr = d.year.between(2002, R.VALID_END)
    te = d.year.between(R.VALID_END + 1, 2024)
    buff = pd.qcut(d.green_share, 3, labels=["mostly rain-fed", "mixed", "mostly irrigated"])
    rows = []
    for h in R.LEADS:
        y = target(d, h)
        m = y.notna()
        mod = model(h).fit(d.loc[tr & m, COLS], y[tr & m])
        for part in ("all", "mostly rain-fed", "mostly irrigated"):
            sel = te & m & ((buff == part) if part != "all" else True)
            idx = d.index[sel]
            if len(idx) > sample:
                idx = rng.choice(idx, sample, replace=False)
            X, yy = d.loc[idx, COLS].copy(), y[idx]
            base = brier_score_loss(yy, mod.predict_proba(X)[:, 1])
            for gname, cols in GROUPS.items():
                losses = []
                for _ in range(repeats):
                    Xp = X.copy()
                    perm = rng.permutation(len(Xp))
                    Xp[cols] = Xp[cols].to_numpy()[perm]  # permute the whole group together
                    losses.append(brier_score_loss(yy, mod.predict_proba(Xp)[:, 1]) - base)
                rows.append({"lead_months": h, "land": part, "inputs": gname, "brier_increase": np.mean(losses)})
    imp = pd.DataFrame(rows)
    imp["share"] = imp.brier_increase.clip(lower=0) / imp.groupby(["lead_months", "land"]).brier_increase.transform(lambda s: s.clip(lower=0).sum())
    imp.round(4).to_csv(TAB / "importance.csv", index=False)

    style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, gridspec_kw={"wspace": 0.06})
    order = list(GROUPS)
    cols = {1: "#0b3c5d", 3: "#3f7ea6", 6: "#9cc3da"}
    for ax, part in zip(axes, ("all", "mostly rain-fed", "mostly irrigated")):
        for k, h in enumerate(R.LEADS):
            q = imp[(imp.land == part) & (imp.lead_months == h)].set_index("inputs").reindex(order)
            ax.barh(np.arange(len(order)) + (k - 1) * 0.26, q.share, height=0.26, color=cols[h],
                    label=f"{h} month{'s' if h > 1 else ''} ahead")
        ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_title({"all": "All vegetated land"}.get(part, part.capitalize()), loc="left", fontsize=12)
        ax.set_xlabel("share of the skill lost when the inputs are scrambled", color=INK)
        ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#eeeae3", lw=0.6); ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("What the forecast relies on", x=0.13, ha="left", y=1.03, fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.13, -0.07, "Permutation importance on the test years: each group of inputs is scrambled in turn and the "
             "loss of accuracy (Brier score) is shared out between groups. Rain-fed and irrigated: thirds of cells by "
             "how often they stayed green through drought in 2002–2015.", fontsize=8.5, color=MUTED, wrap=True)
    save_figure(fig, FIG / "importance.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(imp[imp.land == "all"].pivot(index="inputs", columns="lead_months", values="share").round(2))


# ----------------------------------------------------------------------------- crop season

ISSUE = [(10, -1), (11, -1), (12, -1), (1, 0), (2, 0)]  # (month, year offset from the harvest year)
FAO_NAMES = {"Iran (Islamic Republic of)": "Iran", "Syrian Arab Republic": "Syria"}
RAINFED = ["Morocco", "Algeria", "Tunisia", "Libya", "Syria", "Iraq", "Iran", "Jordan"]


def season(d, cells):
    """March-April condition of cropland, forecast from October to February, tested year by year.

    Each harvest year is left out in turn: the model is trained on the other years and asked
    about the missing one, which gives 22 seasons per country instead of the 6 test years.
    """
    crop = set(cells.loc[cells.crop_frac >= 0.05, "cell_id"])
    q = d[d.cell_id.isin(crop)]
    ma = q[q.month.isin([3, 4])].groupby(["cell_id", "year"]).vci.agg(["mean", "count"])
    ma = ma[ma["count"] == 2]["mean"].lt(R.THR).astype(float).rename("y").reset_index()
    ctry = cells.set_index("cell_id").country
    rows = []
    for mon, off in ISSUE:
        x = q[q.month == mon].assign(year=lambda t: t.year - off)
        t = x.merge(ma, on=["cell_id", "year"]).dropna(subset=["y"])
        t = t[t.year.between(2003, 2024)]
        for yr in sorted(t.year.unique()):
            trn, tst = t[t.year != yr], t[t.year == yr]
            mod = model(n=200).fit(trn[COLS], trn.y)
            cl = trn.groupby("cell_id").y.mean()
            rows.append(pd.DataFrame({"issue": MONTHS[mon - 1], "year": yr, "cell_id": tst.cell_id.values,
                                      "y": tst.y.values, "p": mod.predict_proba(tst[COLS])[:, 1],
                                      "clim": tst.cell_id.map(cl).fillna(trn.y.mean()).values,
                                      "persist": (tst.vci < R.THR).astype(float).values}))
    S = pd.concat(rows)
    S["country"] = S.cell_id.map(ctry)
    S.round(3).to_parquet(TAB / "season_predictions.parquet")
    sk = S.groupby("issue", sort=False).apply(lambda g: pd.Series({
        "bss": bss(g.y, g.p, g.clim), "bss_persistence": bss(g.y, g.persist, g.clim), "auc": roc_auc_score(g.y, g.p)}))
    sk.round(3).to_csv(TAB / "season_skill.csv")

    # country triggers: drought season if >= 40% of a country's cropland cells are in drought in Mar-Apr
    C = S.groupby(["issue", "country", "year"], sort=False).agg(p=("p", "mean"), share=("y", "mean"),
                                                                 pers=("persist", "mean"), n=("y", "size")).reset_index()
    C = C[C.n >= 3 * R.per_deg()]
    C["event"], C["fire"], C["fire_persist"] = C.share >= 0.4, C.p >= 0.5, C.pers >= 0.4
    trig = []
    for (iss, c), g in C.groupby(["issue", "country"], sort=False):
        if g.event.sum() >= 2:
            trig.append({"issue": iss, "country": c, "seasons": len(g), "drought_seasons": int(g.event.sum()),
                         "hit_rate": (g.fire & g.event).sum() / g.event.sum(),
                         "false_alarm_ratio": (g.fire & ~g.event).sum() / max(g.fire.sum(), 1),
                         "hit_rate_persistence": (g.fire_persist & g.event).sum() / g.event.sum(),
                         "false_alarm_ratio_persistence": (g.fire_persist & ~g.event).sum() / max(g.fire_persist.sum(), 1)})
    T = pd.DataFrame(trig)
    T.round(2).to_csv(TAB / "season_triggers.csv", index=False)

    # against harvests: official FAOSTAT wheat and barley yields, departure from each country's trend
    fao = pd.read_csv(DATA / "validation" / "faostat_wheat_barley.csv")
    fao = fao[(fao.Element == "Yield") & (fao.Flag == "A")].assign(country=lambda x: x.Area.replace(FAO_NAMES))
    ya = []
    for (c, item), g in fao.groupby(["country", "Item"]):
        g = g.set_index("Year").Value.sort_index().loc[2001:2023]
        if len(g) >= 15 and c in RAINFED:
            b = np.polyfit(g.index, np.log(g.values), 1)
            ya.append(pd.DataFrame({"country": c, "year": g.index, "yield_anom": np.log(g.values) - np.polyval(b, g.index)}))
    ya = pd.concat(ya).groupby(["country", "year"]).yield_anom.mean().reset_index()
    H = C.merge(ya, on=["country", "year"])
    H["loss"] = H.yield_anom <= np.log(0.85)
    harv = []
    for iss, g in H.groupby("issue", sort=False):
        harv.append({"issue": iss, "country_years": len(g), "loss_years": int(g.loss.sum()),
                     "auc_forecast": roc_auc_score(g.loss, g.p), "auc_persistence": roc_auc_score(g.loss, g.pers),
                     "loss_years_warned": (g.fire & g.loss).sum() / g.loss.sum(),
                     "warnings_followed_by_loss": (g.fire & g.loss).sum() / max(g.fire.sum(), 1),
                     "persistence_warned": (g.fire_persist & g.loss).sum() / g.loss.sum(),
                     "persistence_followed_by_loss": (g.fire_persist & g.loss).sum() / max(g.fire_persist.sum(), 1)})
    Hh = pd.DataFrame(harv)
    Hh.round(2).to_csv(TAB / "season_vs_harvest.csv", index=False)
    H.round(3).to_csv(TAB / "season_vs_harvest_detail.csv", index=False)

    plot_season()
    print(sk.round(3)); print(T[T.issue == "Jan"].round(2).to_string(index=False)); print(Hh.round(2).to_string(index=False))


def plot_season():
    sk = pd.read_csv(TAB / "season_skill.csv", index_col=0)
    Hh = pd.read_csv(TAB / "season_vs_harvest.csv")
    T = pd.read_csv(TAB / "season_triggers.csv")
    style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1, 1.25]})
    ax = axes[0]
    xs = np.arange(len(sk))
    ax.bar(xs - 0.2, sk.bss, 0.4, color="#1f6f8b", label="forecast")
    ax.bar(xs + 0.2, sk.bss_persistence, 0.4, color="#c9c3b8", label="persistence")
    ax.axhline(0, color="#8c8478", lw=0.8)
    ax.set_xticks(xs); ax.set_xticklabels(sk.index)
    ax.set_title("Skill for the March–April window", loc="left", fontsize=12)
    ax.set_xlabel("month the forecast is issued", color=INK); ax.set_ylabel("Brier skill score", color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[1]
    ax.plot(Hh.issue, Hh.auc_forecast, "-o", color="#1f6f8b", lw=2.2, label="forecast")
    ax.plot(Hh.issue, Hh.auc_persistence, "-o", color="#b9b2a5", lw=1.4, label="persistence")
    ax.axhline(0.5, color="#c9c3b8", lw=0.8, ls=(0, (3, 3)))
    ax.set_ylim(0.4, 1)
    ax.set_title("Telling harvest-loss years apart", loc="left", fontsize=12)
    ax.set_xlabel("month the forecast is issued", color=INK); ax.set_ylabel("ROC AUC, yield loss ≥ 15%", color=INK)
    ax.legend(frameon=False, fontsize=8.5)
    ax = axes[2]
    j = T[T.issue == "Feb"].sort_values("hit_rate")
    y0 = np.arange(len(j))
    ax.barh(y0, j.hit_rate, color="#1f6f8b", height=0.4, label="drought seasons caught")
    ax.barh(y0 - 0.4, j.false_alarm_ratio, color="#e3a46f", height=0.4, label="share of alarms that were false")
    ax.scatter(j.hit_rate_persistence, y0, marker="|", s=160, color=INK, lw=2, zorder=4, label="persistence")
    ax.scatter(j.false_alarm_ratio_persistence, y0 - 0.4, marker="|", s=160, color=INK, lw=2, zorder=4)
    ax.set_yticks(np.arange(len(j)) - 0.2)
    ax.set_yticklabels([f"{c} ({n})" for c, n in zip(j.country, j.drought_seasons)])
    ax.set_xlim(0, 1.05); ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "50%", "100%"])
    ax.set_title("February triggers (drought seasons)", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y" if a is not axes[2] else "x", color="#eeeae3", lw=0.6); a.set_axisbelow(True)
    axes[2].tick_params(axis="y", length=0)
    fig.suptitle("A season ahead: forecasts for the spring crop window", x=0.06, ha="left", y=1.04, fontsize=14,
                 fontweight="semibold", color=INK)
    fig.text(0.06, -0.07, "Each harvest year 2003–2024 left out in turn. Drought season: at least 40% of a country's "
             "cropland in vegetation drought in March–April. Trigger: mean forecast probability ≥ 0.5. Yields: official "
             "FAOSTAT wheat and barley, rain-fed countries.", fontsize=8.5, color=MUTED, wrap=True)
    save_figure(fig, FIG / "crop_season.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ----------------------------------------------------------------------------- transferability

def transfer(d, cells, min_cells=8, lead=3):
    ctry = cells.set_index("cell_id").country
    d = d.assign(country=d.cell_id.map(ctry))
    y = target(d, lead)
    m = y.notna()
    tr = d.year.between(2002, R.VALID_END)
    te = d.year.between(R.VALID_END + 1, 2024)
    tm = ((d.month - 1 + lead) % 12) + 1
    clim = pd.Series(pd.MultiIndex.from_arrays([d.cell_id, tm]).map(y[tr & m].groupby([d.cell_id, tm]).mean()),
                     index=d.index).fillna(y[tr & m].mean())
    full = model(lead).fit(d.loc[tr & m, COLS], y[tr & m])
    rows = []
    counts = cells.country.value_counts()
    for c in counts[counts >= min_cells * R.per_deg()].index:
        inside = d.country == c
        out = model(lead).fit(d.loc[tr & m & ~inside, COLS], y[tr & m & ~inside])
        s = te & m & inside
        if y[s].nunique() < 2:
            continue
        rows.append({"country": c, "cells": int(counts[c]),
                     "bss_trained_with_country": bss(y[s], full.predict_proba(d.loc[s, COLS])[:, 1], clim[s]),
                     "bss_country_left_out": bss(y[s], out.predict_proba(d.loc[s, COLS])[:, 1], clim[s]),
                     "bss_persistence": bss(y[s], (d.loc[s, "vci"] < R.THR).astype(float), clim[s])})
    T = pd.DataFrame(rows).sort_values("bss_trained_with_country")
    T.round(3).to_csv(TAB / "transferability.csv", index=False)

    plot_transfer()


def plot_transfer():
    T = pd.read_csv(TAB / "transferability.csv").sort_values("bss_trained_with_country")
    style()
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    yy = np.arange(len(T))
    ax.hlines(yy, T.bss_country_left_out, T.bss_trained_with_country, color="#c9c3b8", lw=2)
    ax.scatter(T.bss_trained_with_country, yy, s=60, color="#1f6f8b", zorder=3, label="trained with the country")
    ax.scatter(T.bss_country_left_out, yy, s=60, color="#e3a46f", zorder=3, label="country left out of training")
    ax.scatter(T.bss_persistence, yy, s=26, marker="|", color="#5f6b73", zorder=3, label="persistence")
    ax.axvline(0, color="#8c8478", lw=0.8)
    ax.set_yticks(yy); ax.set_yticklabels(T.country)
    ax.set_xlabel("Brier skill score, 3 months ahead, test years 2019–2024", color=INK)
    ax.set_title("Does the forecast work in a country it has never seen?", loc="left", fontsize=13, fontweight="semibold", pad=20)
    ax.text(0, 1.02, "Countries with at least eight square degrees of vegetated land; each is removed from training in turn.",
            transform=ax.transAxes, fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#eeeae3", lw=0.6); ax.set_axisbelow(True)
    save_figure(fig, FIG / "transferability.png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(T.round(3).to_string(index=False))


def main(which):
    need_data = {"outlook", "importance", "season", "transfer"} & set(which)
    if need_data:
        d, cells, backdrop = prepare()
    if "outlook" in which:
        outlook(d, cells, backdrop)
    if "cases" in which:
        cases()
    if "calibration" in which:
        calibration()
    if "importance" in which:
        importance(d)
    if "season" in which:
        season(d, cells)
    if "transfer" in which:
        transfer(d, cells)
    if "plot_transfer" in which:
        plot_transfer()
    if "plot_outlook" in which:
        allcells = pd.read_csv(DATA / "mena_cells.csv")
        plot_outlook(allcells[allcells.country.isin(indices.MENA)])
    if "plot_season" in which:
        plot_season()


if __name__ == "__main__":
    main(sys.argv[1:] or ["outlook", "cases", "calibration", "importance", "season", "transfer"])
