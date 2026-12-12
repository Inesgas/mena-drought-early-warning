"""Filling missing months, and choosing how.

Two variables have gaps worth treating:

* NDVI, after quality screening: 0.24% of vegetated cell-months, almost all single or double months
  in January and February (snow and winter cloud).
* GRACE/GRACE-FO storage: 43 of 270 months, including the 11-month gap between the two missions
  (July 2017 to May 2018) and scattered months lost to battery management late in GRACE's life.

No method is assumed to be best. Each candidate fills values that were actually observed and then
hidden, and is scored on how well it gives them back. Gaps are hidden in the shapes they really
take: one or two winter months for NDVI, whole months across the region (and 11-month blocks) for
GRACE, because a GRACE month is missing everywhere at once.

Every filled value carries a flag, so any result can be recomputed without it.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

# ----------------------------------------------------------------------------- helpers


def _neighbours(cells: pd.DataFrame) -> dict[int, list[int]]:
    """The up-to-eight cells around each cell (grid spacing taken from the cell table)."""
    step = float(np.median(np.diff(np.unique(np.round(cells.lon.to_numpy(), 3))))) if len(cells) > 1 else 1.0
    key = {(round(r.lon, 3), round(r.lat, 3)): r.cell_id for r in cells.itertuples()}
    out = {}
    for r in cells.itertuples():
        out[r.cell_id] = [key[k] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                          if (dx or dy) and (k := (round(r.lon + dx * step, 3), round(r.lat + dy * step, 3))) in key]
    return out


def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    return df.pivot(index="date", columns="cell_id", values=col).sort_index()


def _anomaly(w: pd.DataFrame, train: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Departure from each cell's calendar-month mean (mean taken over `train`, default w itself)."""
    t = w if train is None else train
    clim = t.groupby(t.index.month).mean()
    c = clim.reindex(w.index.month).set_axis(w.index)
    return w - c, c


def _neighbour_mean(a: pd.DataFrame, nb: dict[int, list[int]]) -> pd.DataFrame:
    out = pd.DataFrame(np.nan, index=a.index, columns=a.columns)
    for cid in a.columns:
        cols = [n for n in nb.get(cid, []) if n in a.columns]
        if cols:
            out[cid] = a[cols].mean(axis=1)
    return out


# ----------------------------------------------------------------------------- NDVI

NDVI_METHODS = ["linear", "climatology", "anomaly_interp", "neighbours", "whittaker", "knn", "mice",
                "missforest", "dineof", "boosted", "stacked"]
# Methods that use only the same month or earlier months; the forecasting repository may use only these.
CAUSAL = {"climatology", "neighbours"}


def fill_ndvi_wide(w: pd.DataFrame, method: str, nb: dict, drivers: dict[str, pd.DataFrame] | None = None,
                   model=None, clim_until: int | None = None) -> pd.DataFrame:
    """Return a full copy of w (date x cell NDVI) with gaps filled by `method`.

    clim_until: take the seasonal climatology from years up to this one only (for forecasting).
    """
    anom, clim = _anomaly(w, None if clim_until is None else w[w.index.year <= clim_until])
    if method == "linear":
        f = w.interpolate(limit_direction="both")
    elif method == "climatology":
        f = clim
    elif method == "anomaly_interp":
        f = clim + anom.interpolate(limit=3, limit_direction="both").fillna(0)
    elif method == "neighbours":
        f = clim + _neighbour_mean(anom, nb).fillna(0)
    elif method in ("whittaker", "knn", "mice", "missforest", "dineof"):
        from . import imputers
        est = getattr(imputers, method)(anom.to_numpy())
        f = clim + pd.DataFrame(est, index=w.index, columns=w.columns)
    elif method == "stacked":
        f = clim + _stacked(anom, nb, drivers)
    elif method == "boosted":
        X = _ndvi_features(anom, nb, drivers)
        pred = model.predict(X.to_numpy()) if model is not None else 0
        f = clim + pd.Series(pred, index=X.index).unstack("cell_id").reindex(index=w.index, columns=w.columns)
    else:
        raise ValueError(method)
    return w.where(w.notna(), f)


def _stacked(anom: pd.DataFrame, nb: dict, drivers: dict | None, seed: int = 7) -> pd.DataFrame:
    """Stacked ensemble: DINEOF, Whittaker and KNN estimates, plus the boosted model's own inputs,
    combined by a boosted model trained on observed values hidden for the purpose (so that no
    estimate has seen the value it is asked to predict)."""
    from . import imputers
    rng = np.random.default_rng(seed)
    extra = _hide_ndvi(anom, rng, share=0.05).to_numpy()
    A = anom.to_numpy()
    Ah = np.where(extra, np.nan, A)
    base = {"dineof": imputers.dineof(Ah), "whittaker": imputers.whittaker(Ah), "knn": imputers.knn(Ah)}
    ah = pd.DataFrame(Ah, index=anom.index, columns=anom.columns)
    X = _ndvi_features(ah, nb, {**(drivers or {}), **{k: pd.DataFrame(v, index=anom.index, columns=anom.columns)
                                                     for k, v in base.items()}})
    Xa = X.to_numpy()
    y = A.ravel()
    train = extra.ravel()
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(Xa[train], y[train])
    pred = m.predict(Xa).reshape(A.shape)
    return pd.DataFrame(pred, index=anom.index, columns=anom.columns)


def _ndvi_features(anom: pd.DataFrame, nb: dict, drivers: dict | None) -> pd.DataFrame:
    feats = {
        "prev": anom.ffill(limit=3).shift(1),
        "next": anom.bfill(limit=3).shift(-1),
        "nbr": _neighbour_mean(anom, nb),
        "month": pd.DataFrame(np.repeat(anom.index.month.to_numpy()[:, None], anom.shape[1], 1),
                              index=anom.index, columns=anom.columns),
    }
    for k, d in (drivers or {}).items():
        feats[k] = d.reindex(index=anom.index, columns=anom.columns)
    return pd.concat({k: v.stack(future_stack=True) for k, v in feats.items()}, axis=1)


def _ndvi_drivers(grid: pd.DataFrame, ids) -> dict[str, pd.DataFrame]:
    g = grid[grid.cell_id.isin(ids)]
    soil, _ = _anomaly(_wide(g, "soil"))
    rain3 = _wide(g, "rainfall").rolling(3, min_periods=1).sum()
    rain3, _ = _anomaly(rain3)
    return {"soil": soil, "rain3": rain3}


def _hide_ndvi(w: pd.DataFrame, rng, share=0.03) -> pd.DataFrame:
    """Hide observed values in the shapes real gaps take: mostly winter, singles and pairs."""
    obs = w.notna().to_numpy()
    winter = np.isin(w.index.month, [12, 1, 2, 3])[:, None]
    p = np.where(winter, 3.0, 1.0) * obs
    p = p / p.sum()
    n = int(share * obs.sum())
    flat = rng.choice(p.size, size=n, replace=False, p=p.ravel())
    mask = np.zeros(p.size, bool)
    mask[flat] = True
    mask = mask.reshape(p.shape)
    pair = np.zeros_like(mask)
    pair[1:] = mask[:-1] & (rng.random(mask[:-1].shape) < 0.25)  # a quarter extend into the next month
    mask = (mask | pair) & obs
    return pd.DataFrame(mask, index=w.index, columns=w.columns)


def ndvi_benchmark(grid: pd.DataFrame, cells: pd.DataFrame, veg_ids, repeats=5, seed=1, methods=None) -> pd.DataFrame:
    w = _wide(grid[grid.cell_id.isin(veg_ids)], "ndvi")
    nb = _neighbours(cells[cells.cell_id.isin(veg_ids)])
    drivers = _ndvi_drivers(grid, veg_ids)
    rng = np.random.default_rng(seed)
    truth_anom, _ = _anomaly(w)
    q25 = truth_anom.groupby(truth_anom.index.month).quantile(0.25).reindex(w.index.month).set_axis(w.index)
    rows = []
    for r in range(repeats):
        hide = _hide_ndvi(w, rng)
        wh = w.mask(hide)
        model = _train_ndvi_model(wh, nb, drivers)
        for m in (methods or NDVI_METHODS):
            f = fill_ndvi_wide(wh, m, nb, drivers, model if m == "boosted" else None)
            hm = hide.to_numpy()
            t, p = w.to_numpy()[hm], f.to_numpy()[hm]
            ok = ~np.isnan(p)
            e = p[ok] - t[ok]
            base = (w - truth_anom).to_numpy()[hm][ok]
            q = q25.to_numpy()[hm][ok]
            dry_t, dry_p = (t[ok] - base) < q, (p[ok] - base) < q
            rows.append(dict(repeat=r, method=m, n=int(hm.sum()), filled=float(ok.mean()),
                             rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                             bias=float(e.mean()), r=float(np.corrcoef(t[ok], p[ok])[0, 1]),
                             dry_month_agreement=float((dry_t == dry_p).mean())))
    return pd.DataFrame(rows)


def _train_ndvi_model(w: pd.DataFrame, nb, drivers):
    anom, _ = _anomaly(w)
    X = _ndvi_features(anom, nb, drivers)
    y = anom.stack(future_stack=True).reindex(X.index)
    ok = y.notna().to_numpy()
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)
    return m.fit(X.to_numpy()[ok], y.to_numpy()[ok])


def fill_ndvi(grid: pd.DataFrame, cells: pd.DataFrame, veg_ids, method: str, clim_until: int | None = None) -> pd.DataFrame:
    """Fill NDVI gaps in vegetated cells; adds ndvi_filled (bool). Other cells are left as they are."""
    w = _wide(grid[grid.cell_id.isin(veg_ids)], "ndvi")
    nb = _neighbours(cells[cells.cell_id.isin(veg_ids)])
    drivers = _ndvi_drivers(grid, veg_ids) if method == "boosted" else None
    model = _train_ndvi_model(w, nb, drivers) if method == "boosted" else None
    f = fill_ndvi_wide(w, method, nb, drivers, model, clim_until)
    long = f.stack().rename("ndvi_f").reset_index()
    g = grid.merge(long, on=["cell_id", "date"], how="left")
    g["ndvi_filled"] = g.ndvi.isna() & g.ndvi_f.notna()
    g["ndvi"] = g.ndvi.fillna(g.ndvi_f)
    return g.drop(columns="ndvi_f")


# ----------------------------------------------------------------------------- GRACE

GRACE_METHODS = ["linear", "harmonic", "harmonic_climate", "boosted", "mice", "ssa", "eof_climate", "ssa_climate", "ar",
                 "wb_bridge", "wb_ssa_mean"]
N_EOF = 30  # leading EOFs of the storage field; they hold over 99% of its variance in MENA
SHORT_GAP = 2  # months; the hybrid interpolates gaps up to this length and models longer ones
MISSION_GAP = (pd.Timestamp("2017-07-01"), pd.Timestamp("2018-05-01"))


def grace_monthly(grace: pd.DataFrame) -> pd.DataFrame:
    g = grace.dropna(subset=["tws_cm"]).copy()
    g["date"] = pd.to_datetime(g.date).dt.to_period("M").dt.to_timestamp()
    w = g.groupby(["date", "cell_id"]).tws_cm.mean().unstack()
    # the record ends in September 2024 in the published run; the monthly update extends it (MENA_GRACE_END)
    full = pd.date_range("2002-04-01", os.environ.get("MENA_GRACE_END", "2024-09-01"), freq="MS")
    return w.reindex(full)


def _design(index: pd.DatetimeIndex, quadratic: bool = True) -> np.ndarray:
    t = (index.year + (index.month - 0.5) / 12 - 2013).to_numpy()
    w = 2 * np.pi * t
    cols = [np.ones_like(t), t] + ([t ** 2] if quadratic else []) + [np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]
    return np.column_stack(cols)


def _harmonic(w: pd.DataFrame, fit_rows: np.ndarray) -> pd.DataFrame:
    """Per-cell trend plus annual and semi-annual cycles, fitted on observed months only.

    The trend is quadratic when fitted on the whole record. When the fit stops early (fit_rows ends
    before the record does) it is linear, because a quadratic extrapolated for years runs away.
    """
    X = _design(w.index, quadratic=bool(fit_rows[-1]))
    out = np.full(w.shape, np.nan)
    Y = w.to_numpy()
    obs = ~np.isnan(Y) & fit_rows[:, None]
    # cells share the same missing months, so one least-squares solve covers all of them
    rows = obs.all(axis=1)
    beta, *_ = np.linalg.lstsq(X[rows], Y[rows], rcond=None)
    out = X @ beta
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def _climate_drivers(grid: pd.DataFrame, w: pd.DataFrame) -> dict[str, pd.DataFrame]:
    g = grid[grid.cell_id.isin(w.columns)].copy()
    g["date"] = pd.to_datetime(g.date)
    bal = _wide(g, "rainfall") - _wide(g, "aet").fillna(0)
    bal_a, _ = _anomaly(bal)
    soil_a, _ = _anomaly(_wide(g, "soil"))
    d = {"soil": soil_a}
    for k in (3, 6, 12, 24):
        d[f"bal{k}"] = bal_a.rolling(k, min_periods=1).sum()
    # monthly water input at the surface, rainfall minus actual evapotranspiration, in cm; kept
    # apart (leading underscore) because only the water-balance bridge uses it
    d["_flux"] = bal / 10.0
    return {k: v.reindex(index=w.index, columns=w.columns) for k, v in d.items()}


def _predictors(drivers: dict) -> dict:
    return {k: v for k, v in drivers.items() if not k.startswith("_")}


def water_balance_bridge(w: pd.DataFrame, flux: pd.DataFrame, fit_rows: np.ndarray, causal: bool = False) -> pd.DataFrame:
    """Fill storage gaps by integrating the month-to-month water balance across the gap.

    For each cell, the observed monthly change in storage is regressed on rainfall minus actual
    evapotranspiration in the same and the previous month, plus a constant (net drainage and
    pumping) and a seasonal cycle (what the flux data miss, such as irrigation return flows and snow).
    Across a gap, the predicted changes are added up forward from the last month observed before
    it and backward from the first month observed after it, and the two paths are blended with
    weights that fall linearly with distance. The fill therefore starts and ends on the observed
    values and follows the water balance in between. With causal=True only the forward path is
    used, as a forecaster would have to."""
    S = w.to_numpy()
    Fx = np.nan_to_num(flux.reindex(index=w.index, columns=w.columns).to_numpy())
    T = len(w)
    t = np.arange(T) / 12.0
    seas = np.column_stack([np.sin(2 * np.pi * t), np.cos(2 * np.pi * t), np.sin(4 * np.pi * t), np.cos(4 * np.pi * t)])
    out = S.copy()
    for j in range(S.shape[1]):
        s = S[:, j]
        f_lag = np.r_[0.0, Fx[:-1, j]]
        X = np.column_stack([np.ones(T), Fx[:, j], f_lag, seas])
        d = np.r_[np.nan, np.diff(s)]
        ok = ~np.isnan(d) & fit_rows & np.r_[False, fit_rows[:-1]]
        if ok.sum() < 36:
            continue
        lam = 1e-3 * np.eye(X.shape[1])
        b = np.linalg.solve(X[ok].T @ X[ok] + lam, X[ok].T @ d[ok])
        dh = X @ b
        miss = np.isnan(s)
        i = 0
        while i < T:
            if not miss[i]:
                i += 1
                continue
            k = i
            while k + 1 < T and miss[k + 1]:
                k += 1
            n = k - i + 1
            fwd = s[i - 1] + np.cumsum(dh[i:k + 1]) if i > 0 else None
            bwd = (s[k + 1] - np.cumsum(dh[i + 1:k + 2][::-1])[::-1]) if (k + 1 < T and not causal) else None
            if fwd is not None and bwd is not None:
                wf = (n - np.arange(n)) / (n + 1)
                out[i:k + 1, j] = wf * fwd + (1 - wf) * bwd
            elif fwd is not None:
                out[i:k + 1, j] = fwd
            elif bwd is not None:
                out[i:k + 1, j] = bwd
            i = k + 1
    return pd.DataFrame(out, index=w.index, columns=w.columns)


def fill_grace_wide(w: pd.DataFrame, method: str, drivers: dict | None, fit_rows: np.ndarray | None = None,
                    cells: pd.DataFrame | None = None) -> pd.DataFrame:
    fit_rows = np.ones(len(w), bool) if fit_rows is None else fit_rows
    if method == "linear":
        f = w.interpolate(limit_direction="both")
    elif method == "harmonic":
        f = _harmonic(w, fit_rows)
    elif method == "harmonic_climate":
        h = _harmonic(w, fit_rows)
        res = (w - h)
        f = h.copy()
        X = np.stack([v.to_numpy() for _, v in sorted(_predictors(drivers).items())], axis=-1)  # time x cell x k
        R = res.to_numpy()
        for j in range(w.shape[1]):
            ok = ~np.isnan(R[:, j]) & fit_rows & ~np.isnan(X[:, j]).any(axis=1)
            if ok.sum() < 24:
                continue
            A = np.column_stack([np.ones(ok.sum()), X[ok, j]])
            b, *_ = np.linalg.lstsq(A, R[ok, j], rcond=None)
            full = np.column_stack([np.ones(len(w)), np.nan_to_num(X[:, j])]) @ b
            f.iloc[:, j] = h.iloc[:, j] + full
    elif method in ("ssa", "eof_climate", "ssa_climate"):
        from . import imputers
        Y = w.to_numpy()
        full_rows = ~np.isnan(Y).any(axis=1)
        mu, P, _, _ = imputers.eof(Y, full_rows & fit_rows, N_EOF)
        pcs = np.full((len(w), P.shape[0]), np.nan)
        pcs[full_rows] = (Y[full_rows] - mu) @ P.T
        how = {"ssa": "ssa", "eof_climate": "climate", "ssa_climate": "ssa_climate"}[method]
        pcs = imputers.pcs_fill(pcs, how, _predictors(drivers) if drivers else drivers, fit_rows)
        f = pd.DataFrame(mu + pcs @ P, index=w.index, columns=w.columns)
    elif method in ("ar", "ar_causal"):
        # autoregressive prediction of the leading EOF components of what the seasonal fit leaves;
        # "ar_causal" predicts forward only, from months already observed, as a forecaster must
        from . import imputers
        h = _harmonic(w, fit_rows)
        R = (w - h).to_numpy()
        full_rows = ~np.isnan(R).any(axis=1)
        mu, P, _, _ = imputers.eof(R, full_rows & fit_rows, N_EOF)
        pcs = np.full((len(w), P.shape[0]), np.nan)
        pcs[full_rows] = (R[full_rows] - mu) @ P.T
        for k in range(pcs.shape[1]):
            pcs[:, k] = imputers.ar_fill(pcs[:, k], causal=method == "ar_causal")
        f = h + pd.DataFrame(mu + pcs @ P, index=w.index, columns=w.columns)
    elif method in ("wb_bridge", "wb_bridge_causal"):
        f = water_balance_bridge(w, drivers["_flux"], fit_rows, causal=method.endswith("causal"))
        f = f.fillna(_harmonic(w, fit_rows))  # cells too short to fit
    elif method == "wb_ssa_mean":
        # equal-weight average of the water-balance bridge and the EOF-climate-SSA reconstruction
        a = fill_grace_wide(w, "wb_bridge", drivers, fit_rows, cells)
        b = fill_grace_wide(w, "ssa_climate", drivers, fit_rows, cells)
        f = (a + b) / 2
    elif method == "mice":
        from . import imputers
        f = pd.DataFrame(imputers.mice_grace(np.where(fit_rows[:, None], w.to_numpy(), np.nan), _predictors(drivers)),
                         index=w.index, columns=w.columns)
    elif method.startswith("hybrid"):
        # "hybrid:<short>+<long>": one method for gaps of up to SHORT_GAP months, another for longer
        short_m, long_m = (method.split(":")[1].split("+") if ":" in method else ("linear", "boosted"))
        lin = fill_grace_wide(w, short_m, drivers, fit_rows, cells)
        mod = fill_grace_wide(w, long_m, drivers, fit_rows, cells)
        gap = w.isna().all(axis=1).to_numpy()
        run = np.zeros(len(w), int)
        i = 0
        while i < len(w):
            if gap[i]:
                j = i
                while j + 1 < len(w) and gap[j + 1]:
                    j += 1
                run[i:j + 1] = j - i + 1
                i = j + 1
            else:
                i += 1
        f = mod.copy()
        short = (run > 0) & (run <= SHORT_GAP)
        f.iloc[short] = lin.iloc[short]
    elif method == "boosted":
        h = _harmonic(w, fit_rows)
        res = w - h
        feats = {k: v for k, v in drivers.items()}
        feats["harm"] = h
        feats["month"] = pd.DataFrame(np.repeat(w.index.month.to_numpy()[:, None], w.shape[1], 1), index=w.index, columns=w.columns)
        if cells is not None:
            c = cells.set_index("cell_id").reindex(w.columns)
            feats["lat"] = pd.DataFrame(np.tile(c.lat.to_numpy(), (len(w), 1)), index=w.index, columns=w.columns)
            feats["lon"] = pd.DataFrame(np.tile(c.lon.to_numpy(), (len(w), 1)), index=w.index, columns=w.columns)
        X = np.stack([feats[k].to_numpy() for k in sorted(feats)], axis=-1)
        R = res.to_numpy()
        train = ~np.isnan(R) & fit_rows[:, None]
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=0)
        rng = np.random.default_rng(0)
        idx = np.flatnonzero(train.ravel())
        idx = rng.choice(idx, size=min(len(idx), 150_000), replace=False)
        m.fit(X.reshape(-1, X.shape[-1])[idx], R.ravel()[idx])
        pred = m.predict(X.reshape(-1, X.shape[-1])).reshape(R.shape)
        f = h + pred
    else:
        raise ValueError(method)
    return w.where(w.notna(), f)


def grace_benchmark(grace: pd.DataFrame, grid: pd.DataFrame, cells: pd.DataFrame, methods=None):
    """Hide whole months across the region, as real GRACE gaps are, and score each method.

    Two kinds of test: an 11-month block (the size of the mission gap) moved across the record, and
    scattered single months. Scores are per cell-month, and also for country totals in km3, which is
    what the storage ledger uses.
    """
    from .grid import area_km2, step
    MIN_SQ_DEG = 10  # as in ledger.py
    w = grace_monthly(grace)
    w = w[[c for c in w.columns if c in set(cells.cell_id)]]
    drivers = _climate_drivers(grid, w)
    c = cells.set_index("cell_id").reindex(w.columns)
    area = area_km2(c)
    big = c.country.value_counts() * step(c) ** 2
    big = big[big >= MIN_SQ_DEG].index
    observed = w.notna().all(axis=1).to_numpy()
    tests = []
    for start in ["2004-03", "2007-01", "2009-06", "2019-03", "2021-06"]:
        rows = (w.index >= start) & (w.index < pd.Timestamp(start) + pd.DateOffset(months=11))
        tests.append(("11-month block", start, rows & observed))
    rng = np.random.default_rng(3)
    for k in range(5):
        rows = np.zeros(len(w), bool)
        rows[rng.choice(np.flatnonzero(observed), 12, replace=False)] = True
        tests.append(("single months", f"draw {k}", rows))
    out, by_country = [], []
    for kind, label, rows in tests:
        wh = w.copy()
        wh.iloc[rows] = np.nan
        for m in (methods or GRACE_METHODS):
            f = fill_grace_wide(wh, m, drivers, fit_rows=~rows, cells=cells)
            e = (f - w).iloc[rows]
            # country totals, km3
            vol_e = (e / 1e5 * area).T.groupby(c.country).sum().T[big]
            out.append(dict(test=kind, label=label, method=m,
                            rmse_cm=float(np.sqrt(np.nanmean(e.to_numpy() ** 2))),
                            bias_cm=float(np.nanmean(e.to_numpy())),
                            r=float(pd.Series(f.iloc[rows].to_numpy().ravel()).corr(pd.Series(w.iloc[rows].to_numpy().ravel()))),
                            country_rmse_km3=float(np.sqrt(np.nanmean(vol_e.to_numpy() ** 2)))))
            for ctry in vol_e.columns:
                by_country.append(dict(test=kind, label=label, method=m, country=ctry,
                                       sq_err=float((vol_e[ctry] ** 2).mean())))
    bc = pd.DataFrame(by_country).groupby(["test", "method", "country"]).sq_err.mean().pow(0.5)
    return pd.DataFrame(out), bc.rename("rmse_km3").round(2).reset_index()


def fill_grace(grace: pd.DataFrame, grid: pd.DataFrame, cells: pd.DataFrame, method: str,
               fit_until: int | None = None) -> pd.DataFrame:
    """Monthly GRACE with gaps filled; columns cell_id, date, tws_cm, tws_filled.

    fit_until restricts the fit to years up to that year, so that a forecast trained on those years
    never sees later storage through the filled values.
    """
    w = grace_monthly(grace)
    w = w[[c for c in w.columns if c in set(cells.cell_id)]]
    drivers = _climate_drivers(grid, w) if method not in ("linear", "harmonic", "ssa", "ar", "ar_causal") else None
    fit_rows = np.ones(len(w), bool) if fit_until is None else (w.index.year <= fit_until)
    f = fill_grace_wide(w, method, drivers, fit_rows=fit_rows, cells=cells)
    out = f.stack().rename("tws_cm").reset_index().rename(columns={"level_0": "date"})
    flag = w.isna().stack().rename("tws_filled").reset_index().rename(columns={"level_0": "date"})
    return out.merge(flag, on=["date", "cell_id"])[["cell_id", "date", "tws_cm", "tws_filled"]]


# ----------------------------------------------------------------------------- choices used downstream

DEFAULT_CHOICE = {"ndvi": "boosted", "ndvi_causal": "neighbours", "grace": "hybrid"}


def vegetated_ids(cells: pd.DataFrame, min_veg=0.1):
    return cells.loc[cells.veg_frac >= min_veg, "cell_id"]


def choice(tab_dir) -> dict:
    """Methods picked by scripts/gapfill_benchmark.py, or the defaults if it has not been run."""
    from pathlib import Path
    p = Path(tab_dir) / "gapfill_choice.csv"
    if not p.exists():
        return dict(DEFAULT_CHOICE)
    c = pd.read_csv(p)
    get = lambda v, u: c[(c.variable == v) & c.use.str.startswith(u)].method.iloc[0]
    return {"ndvi": get("ndvi", "monitoring"), "ndvi_causal": get("ndvi", "forecasting"), "grace": get("grace", "all")}


def load_filled_grid(data_dir, tab_dir, causal: bool = False):
    """Quality-screened grid with NDVI gaps filled in vegetated cells by the benchmark's choice."""
    from pathlib import Path
    from . import indices, quality
    grid, log = quality.load_grid(data_dir)
    grid["date"] = pd.to_datetime(grid.date)
    cells = pd.read_csv(Path(data_dir) / "mena_cells.csv")
    cells = cells[cells.country.isin(indices.MENA)]
    method = choice(tab_dir)["ndvi_causal" if causal else "ndvi"]
    grid = fill_ndvi(grid, cells, vegetated_ids(cells), method)
    log["ndvi_filled"] = int(grid.ndvi_filled.sum())
    log["ndvi_fill_method"] = method
    return grid, log


def load_filled_grace(data_dir, tab_dir, grid, cells, fit_until=None):
    from pathlib import Path
    raw = pd.read_parquet(Path(data_dir) / "mena_grace_2002_2024.parquet")
    return fill_grace(raw, grid, cells, choice(tab_dir)["grace"], fit_until=fit_until)
