"""Gap-filling algorithms used by gapfill.py.

All work on a wide matrix (rows = months, columns = cells) of anomalies with NaN where data are
missing, and return the same matrix with every value estimated (gapfill.py keeps the observed ones).

NDVI: KNN imputation, MICE (chained Bayesian ridge regressions), missForest-style MICE with
extremely randomised trees, DINEOF (iterative truncated-SVD reconstruction; Beckers and Rixen,
2003) and a Whittaker smoother (Eilers, 2003).

GRACE: a missing month is missing in every cell, so methods that borrow from other cells in the
same month have nothing to borrow. The field is reduced to its leading EOFs, and the principal
components are filled through the gaps with iterative singular spectrum analysis (Kondrashov and
Ghil, 2006), with a regression on climate drivers, or with both: regression first, SSA on what
the regression leaves. Autoregressive prediction, forward from before a gap and backward from
after it (the best-scoring technique for the GRACE mission gap in Lecomte et al., 2024), works on
the same components after the seasonal cycle is removed. MICE on a cell-month table with lagged
storage and climate drivers is the last option.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge, RidgeCV

# ----------------------------------------------------------------------------- NDVI


def knn(A: np.ndarray, k: int = 10) -> np.ndarray:
    """Each cell's missing month from the k cells whose anomaly series are most alike."""
    return KNNImputer(n_neighbors=k, weights="distance").fit_transform(A.T).T


def mice(A: np.ndarray, seed: int = 0) -> np.ndarray:
    """Chained equations: each cell regressed on its 20 most correlated cells, ten rounds."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = IterativeImputer(estimator=BayesianRidge(), n_nearest_features=20, max_iter=10,
                               initial_strategy="mean", random_state=seed)
        return imp.fit_transform(A)


def missforest(A: np.ndarray, seed: int = 0) -> np.ndarray:
    """MICE with extremely randomised trees in place of the linear model (missForest-like)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est = ExtraTreesRegressor(n_estimators=40, max_depth=8, min_samples_leaf=3, n_jobs=-1, random_state=seed)
        imp = IterativeImputer(estimator=est, n_nearest_features=15, max_iter=4,
                               initial_strategy="mean", random_state=seed)
        return imp.fit_transform(A)


def _svd_fill(X: np.ndarray, miss: np.ndarray, k: int, iters: int = 300, tol: float = 1e-6) -> np.ndarray:
    X = X.copy()
    for _ in range(iters):
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        R = (U[:, :k] * s[:k]) @ Vt[:k]
        change = np.sqrt(np.mean((X[miss] - R[miss]) ** 2)) if miss.any() else 0
        X[miss] = R[miss]
        if change < tol:
            break
    return X


def dineof(A: np.ndarray, max_rank: int = 25, seed: int = 0) -> np.ndarray:
    """DINEOF: fill with zero anomaly, then iterate a rank-k SVD reconstruction.

    The rank is chosen by hiding 2% of the observed values and keeping the k that recovers them
    best, as in the original method.
    """
    rng = np.random.default_rng(seed)
    miss = np.isnan(A)
    obs = np.flatnonzero(~miss.ravel())
    cv = np.zeros(A.size, bool)
    cv[rng.choice(obs, size=max(1, len(obs) // 50), replace=False)] = True
    cv = cv.reshape(A.shape)
    X = np.where(miss | cv, 0.0, A)
    errs = []
    for k in range(1, max_rank + 1):  # modes are added one at a time, each warm-started from the last
        X = _svd_fill(X, miss | cv, k, iters=200)
        errs.append(np.sqrt(np.mean((X[cv] - A[cv]) ** 2)))
        if k > 3 and errs[-1] > min(errs) * 1.05:
            break
    best_k = next(k for k, e in enumerate(errs, 1) if e <= min(errs) * 1.01)  # fewest modes within 1% of the best
    X = np.where(miss, 0.0, A)
    for k in range(1, best_k + 1):
        X = _svd_fill(X, miss, k, iters=200)
    return X


def whittaker(A: np.ndarray, lam: float = 2.0) -> np.ndarray:
    """Whittaker smoother per cell (second differences), zero weight on missing months."""
    n = A.shape[0]
    D = sparse.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n))
    P = lam * (D.T @ D)
    out = np.empty_like(A)
    for j in range(A.shape[1]):
        y = A[:, j]
        w = (~np.isnan(y)).astype(float)
        W = sparse.diags(w)
        out[:, j] = spsolve((W + P).tocsc(), w * np.nan_to_num(y))
    return out


# ----------------------------------------------------------------------------- GRACE


def eof(Y: np.ndarray, rows: np.ndarray, n: int):
    """EOFs of the fully observed rows. Returns mean, patterns (n x cells) and PCs (NaN elsewhere)."""
    mu = Y[rows].mean(axis=0)
    U, s, Vt = np.linalg.svd(Y[rows] - mu, full_matrices=False)
    n = min(n, len(s))
    pcs = np.full((Y.shape[0], n), np.nan)
    pcs[rows] = U[:, :n] * s[:n]
    return mu, Vt[:n], pcs, (s[:n] ** 2).sum() / (s ** 2).sum()


def _ssa_reconstruct(x: np.ndarray, L: int, k: int) -> np.ndarray:
    N = len(x)
    K = N - L + 1
    T = np.lib.stride_tricks.sliding_window_view(x, L)  # K x L trajectory matrix
    U, s, Vt = np.linalg.svd(T, full_matrices=False)
    R = (U[:, :k] * s[:k]) @ Vt[:k]
    idx = (np.arange(K)[:, None] + np.arange(L)[None, :]).ravel()  # diagonal averaging
    return np.bincount(idx, weights=R.ravel(), minlength=N) / np.bincount(idx, minlength=N)


def ssa_fill(x: np.ndarray, L: int = 36, max_k: int = 12, seed: int = 0) -> np.ndarray:
    """Iterative SSA gap filling (Kondrashov and Ghil, 2006) with cross-validated number of modes.

    Modes are added one at a time; at each step the missing values are replaced by the
    reconstruction until it stops changing. The number of modes is chosen on 3-month blocks of
    observed values hidden for the purpose.
    """
    miss = np.isnan(x)
    if not miss.any():
        return x.copy()
    rng = np.random.default_rng(seed)
    obs = np.flatnonzero(~miss)
    cv = np.zeros(len(x), bool)
    for s in rng.choice(obs[:-3], size=max(2, len(obs) // 40), replace=False):
        cv[s:s + 3] = True
    cv &= ~miss

    def run(hide: np.ndarray, kmax: int, track=None):
        mu = np.nanmean(np.where(hide, np.nan, x))
        z = np.where(hide, 0.0, x - mu)
        errs = []
        for k in range(1, kmax + 1):
            for _ in range(50):
                r = _ssa_reconstruct(z, L, k)
                d = np.sqrt(np.mean((z[hide] - r[hide]) ** 2))
                z[hide] = r[hide]
                if d < 1e-4:
                    break
            if track is not None:
                errs.append(np.sqrt(np.mean((z[track] + mu - x[track]) ** 2)))
        return z + mu, errs

    _, errs = run(miss | cv, max_k, track=cv)
    k = int(np.argmin(errs)) + 1
    filled, _ = run(miss, k)
    return filled


def _ar_fit(x: np.ndarray, max_p: int = 12):
    """Least-squares AR(p) fit with the order chosen by AIC. Returns (mean, coefficients)."""
    mu = x.mean()
    z = x - mu
    best = (np.inf, mu, np.zeros(0))
    for p in range(1, min(max_p, len(z) // 4) + 1):
        X = np.column_stack([z[p - k - 1:len(z) - k - 1] for k in range(p)])
        y = z[p:]
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        sig2 = np.mean((y - X @ b) ** 2)
        aic = len(y) * np.log(sig2) + 2 * p
        if aic < best[0]:
            best = (aic, mu, b)
    return best[1], best[2]


def _ar_predict(hist: np.ndarray, n: int, max_p: int = 12) -> np.ndarray:
    hist = hist[np.isfinite(hist)]
    mu, b = _ar_fit(hist, max_p)
    # keep the model stationary: drop the highest lags until every root of the AR polynomial lies
    # outside the unit circle, so that predictions decay to the mean instead of growing
    while len(b) and np.abs(np.roots(np.r_[1, -b])).max() >= 0.999:
        b = b[:-1]
    z = list(hist - mu)
    for _ in range(n):
        z.append(sum(b[k] * z[-k - 1] for k in range(len(b))))
    return np.asarray(z[-n:]) + mu


def ar_fill(x: np.ndarray, max_p: int = 12, causal: bool = False) -> np.ndarray:
    """Fill gaps in a series by autoregressive prediction.

    Each gap is predicted forward from everything before it (earlier gaps already filled) and, when
    the stretch after it is long enough, backward from that stretch; the two are blended with
    weights that fall linearly with distance from each side. With causal=True only the forward
    prediction is used, as a forecaster would have to."""
    out = x.astype(float).copy()
    miss = np.isnan(out)
    i = 0
    while i < len(out):
        if not miss[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(out) and miss[j + 1]:
            j += 1
        n = j - i + 1
        before = out[:i]
        after_end = j + 1
        while after_end < len(out) and not miss[after_end]:
            after_end += 1
        after = out[j + 1:after_end]
        fwd = _ar_predict(before, n, max_p) if len(before) >= 24 else None
        bwd = _ar_predict(after[::-1], n, max_p)[::-1] if (len(after) >= 24 and not causal) else None
        if fwd is not None and bwd is not None:
            wf = (n - np.arange(n)) / (n + 1)
            out[i:j + 1] = wf * fwd + (1 - wf) * bwd
        elif fwd is not None:
            out[i:j + 1] = fwd
        elif bwd is not None:
            out[i:j + 1] = bwd
        i = j + 1
    return out


def _driver_matrix(drivers: dict, rows_fit: np.ndarray, n_pc: int = 6) -> np.ndarray:
    """Regional climate drivers reduced to a few PCs each, plus seasonal harmonics and a trend."""
    cols = []
    for k in sorted(drivers):
        D = np.nan_to_num(drivers[k].to_numpy())
        mu = D[rows_fit].mean(axis=0)
        U, s, Vt = np.linalg.svd(D[rows_fit] - mu, full_matrices=False)
        cols.append((D - mu) @ Vt[:n_pc].T)
    t = np.arange(len(cols[0])) / 12.0
    w = 2 * np.pi * t
    cols.append(np.column_stack([t, np.sin(w), np.cos(w), np.sin(2 * w), np.cos(2 * w)]))
    X = np.hstack(cols)
    return (X - X[rows_fit].mean(axis=0)) / (X[rows_fit].std(axis=0) + 1e-9)


def pcs_fill(pcs: np.ndarray, how: str, drivers: dict | None, fit_rows: np.ndarray) -> np.ndarray:
    """Fill the principal-component series through the gaps."""
    out = pcs.copy()
    obs = ~np.isnan(pcs[:, 0])
    if how in ("climate", "ssa_climate"):
        X = _driver_matrix(drivers, obs & fit_rows)
        m = RidgeCV(alphas=np.logspace(-2, 3, 12)).fit(X[obs & fit_rows], pcs[obs & fit_rows])
        pred = m.predict(X)
        if how == "climate":
            out[~obs] = pred[~obs]
            return out
        res = pcs - pred
        for j in range(pcs.shape[1]):
            out[:, j] = pred[:, j] + ssa_fill(res[:, j])
        return out
    if how == "ssa":
        for j in range(pcs.shape[1]):
            out[:, j] = ssa_fill(pcs[:, j])
        return out
    raise ValueError(how)


def mice_grace(W: np.ndarray, drivers: dict, seed: int = 0, sample_cells: int = 400) -> np.ndarray:
    """MICE on a cell-month table: storage with lags and leads of 1 and 12 months, climate drivers,
    harmonics. Fitted on a sample of cells, then applied to all."""
    T, C = W.shape
    t = np.arange(T) / 12.0

    def table(cols):
        Wc = W[:, cols]
        sh = lambda A, k: np.vstack([np.full((k, A.shape[1]), np.nan), A[:-k]]) if k > 0 else np.vstack([A[-k:], np.full((-k, A.shape[1]), np.nan)])
        feats = [Wc, sh(Wc, 1), sh(Wc, -1), sh(Wc, 12), sh(Wc, -12)]
        feats += [drivers[k].to_numpy()[:, cols] for k in sorted(drivers)]
        for f in (t, np.sin(2 * np.pi * t), np.cos(2 * np.pi * t)):
            feats.append(np.repeat(f[:, None], len(cols), 1))
        return np.stack([f.ravel() for f in feats], axis=1)

    rng = np.random.default_rng(seed)
    fit_cols = rng.choice(C, size=min(C, sample_cells), replace=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        imp = IterativeImputer(estimator=BayesianRidge(), max_iter=15, random_state=seed).fit(table(fit_cols))
        out = np.empty_like(W)
        for chunk in np.array_split(np.arange(C), max(1, C // 400)):
            out[:, chunk] = imp.transform(table(chunk))[:, 0].reshape(T, len(chunk))
    return out
