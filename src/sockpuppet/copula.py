"""Gaussian copula for the "joint" fidelity level.

Each column's uniform scores are mapped to normal scores, their correlation is
estimated, and new correlated normals are drawn and mapped back to uniforms,
which the column models turn into values. This keeps every marginal and the
pairwise (monotone) dependence between columns.

With many columns a full correlation matrix is too big (20k genes -> 3.2 GB)
and too noisy to estimate, so past `full_max` columns the correlation is
approximated by a factor model: R ~ W W^T + diag(psi), with W from a
(randomized) SVD of the normal scores, rank `rank`.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr, ndtri


def _randomized_svd(z: np.ndarray, rank: int, rng: np.random.Generator, n_iter: int = 4, oversample: int = 10):
    g = rng.standard_normal((z.shape[1], rank + oversample))
    y = z @ g
    for _ in range(n_iter):
        y, _ = np.linalg.qr(y)
        y = z @ (z.T @ y)
    q, _ = np.linalg.qr(y)
    ub, s, vt = np.linalg.svd(q.T @ z, full_matrices=False)
    return (q @ ub)[:, :rank], s[:rank], vt[:rank]


class GaussianCopula:
    def __init__(self, k: int, chol: np.ndarray | None = None,
                 loadings: np.ndarray | None = None, psi: np.ndarray | None = None):
        self.k = k
        self.chol = chol
        self.loadings = loadings
        self.psi = psi

    @property
    def kind(self) -> str:
        return "full" if self.chol is not None else "low-rank"

    @classmethod
    def fit(cls, u: np.ndarray, rng: np.random.Generator, rank: int = 50, full_max: int = 500,
            attenuation: np.ndarray | None = None) -> GaussianCopula:
        """`u`: (rows x columns) uniform scores of the real data, NaN where missing.

        Correlations are estimated from pairwise-complete rows (full mode);
        the low-rank mode treats missing scores as the mean. `attenuation`
        (per column, <= 1) is how much a column's scores shrink its correlations
        with the latent normal, as for categories scored at their conditional
        means; the full-mode estimate is divided by it.
        """
        z = ndtri(np.clip(u, 1e-9, 1 - 1e-9))
        observed = ~np.isnan(z)
        sd = np.nanstd(z, axis=0)
        z = (z - np.nanmean(z, axis=0)) / np.where(sd > 0, sd, 1.0)
        z = np.where(observed, z, 0.0)
        m, k = z.shape
        if k <= full_max:
            obs = observed.astype(float)
            corr = (z.T @ z) / np.maximum(obs.T @ obs, 1.0)
            if attenuation is not None:
                f = np.clip(attenuation, 0.05, 1.0)
                corr = np.clip(corr / np.outer(f, f), -0.99, 0.99)
            np.fill_diagonal(corr, 1.0)
            w, v = np.linalg.eigh(corr)
            chol = v * np.sqrt(np.clip(w, 1e-8, None))
            chol /= np.sqrt((chol ** 2).sum(axis=1, keepdims=True))  # unit variances
            return cls(k, chol=chol)
        # A factor per ~10 rows at most: with rank near the row count the factors
        # span the individual training rows, and puppets become identifiable as
        # mixtures of them (measured with the report's holdout test).
        r = max(1, min(rank, m // 10, k))
        if min(m, k) <= 2000:
            _, s, vt = np.linalg.svd(z, full_matrices=False)
            s, vt = s[:r], vt[:r]
        else:
            _, s, vt = _randomized_svd(z, r, rng)
        loadings = vt.T * (s / np.sqrt(m))
        common = (loadings ** 2).sum(axis=1)
        shrink = np.sqrt(np.minimum(1.0, 0.999 / np.maximum(common, 1e-12)))
        loadings *= shrink[:, None]
        psi = 1.0 - (loadings ** 2).sum(axis=1)
        return cls(k, loadings=loadings, psi=psi)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """n rows of correlated uniforms."""
        if self.chol is not None:
            z = rng.standard_normal((n, self.k)) @ self.chol.T
        else:
            z = rng.standard_normal((n, self.loadings.shape[1])) @ self.loadings.T
            z += rng.standard_normal((n, self.k)) * np.sqrt(self.psi)
        return ndtr(z)
