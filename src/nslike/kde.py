"""Two-dimensional weighted Gaussian KDE for large posterior sample sets.

Samples are whitened with their weighted covariance (Cholesky factor L), linearly binned onto a regular grid,
and smoothed with an isotropic Gaussian of Scott bandwidth h = scale * n_eff^(-1/6). This is the standard
binned KDE; it equals the full-covariance Gaussian KDE up to binning error, which is controlled by keeping
the grid spacing well below h (checked in tests). Log density is returned by bilinear interpolation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter
from scipy.special import logsumexp

LOG_FLOOR = -700.0


@dataclass
class GridKDE2D:
    samples: np.ndarray
    weights: np.ndarray | None = None
    bw_scale: float = 1.0
    n_grid: int = 512
    pad_bw: float = 6.0
    reference: np.ndarray | None = None  # samples defining whitening and bandwidth (e.g. before boundary reflection)
    _interp: RegularGridInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        x = np.asarray(self.samples, float)
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError("samples must have shape (n, 2)")
        w = np.ones(len(x)) if self.weights is None else np.asarray(self.weights, float)
        if np.any(w < 0) or not np.isfinite(w).all():
            raise ValueError("weights must be finite and non-negative")
        keep = w > 0
        x, w = x[keep], w[keep] / w[keep].sum()
        ref = x if self.reference is None else np.asarray(self.reference, float)
        self.n_eff = float(1.0 / np.sum(w * w)) if self.reference is None else float(len(ref))
        self.mean = ref.mean(axis=0) if self.reference is not None else w @ x
        cov = (np.cov(ref.T) if self.reference is not None
               else (x - self.mean).T @ ((x - self.mean) * w[:, None]))
        self.chol = np.linalg.cholesky(cov)
        self.log_det = float(np.log(np.prod(np.diag(self.chol))))
        z = np.linalg.solve(self.chol, (x - self.mean).T).T
        self.h = self.bw_scale * self.n_eff ** (-1.0 / 6.0)
        lo = z.min(axis=0) - self.pad_bw * self.h
        hi = z.max(axis=0) + self.pad_bw * self.h
        # keep spacing <= h/5 so linear-binning error stays well below smoothing bias (capped for memory)
        self.n_grid = int(min(4096, max(self.n_grid, np.ceil(np.max(hi - lo) / (0.2 * self.h)) + 1)))
        self.axes = [np.linspace(lo[i], hi[i], self.n_grid) for i in range(2)]
        dz = np.array([a[1] - a[0] for a in self.axes])
        if np.any(dz > 0.25 * self.h):
            raise ValueError("grid too coarse for bandwidth even at the 4096 cap")
        grid = np.zeros((self.n_grid, self.n_grid))
        f = (z - lo) / dz
        i0 = np.floor(f).astype(int)
        t = f - i0
        for di in (0, 1):
            for dj in (0, 1):
                wt = w * (t[:, 0] if di else 1 - t[:, 0]) * (t[:, 1] if dj else 1 - t[:, 1])
                np.add.at(grid, (i0[:, 0] + di, i0[:, 1] + dj), wt)
        dens = gaussian_filter(grid, sigma=(self.h / dz[0], self.h / dz[1]), mode="constant", truncate=6.0)
        dens /= dz[0] * dz[1]
        self.grid_mass = float(dens.sum() * dz[0] * dz[1])
        logd = np.log(np.maximum(dens, np.exp(LOG_FLOOR)))
        self.log_peak = float(logd.max() - self.log_det)  # log density at the KDE maximum (original coordinates)
        self._interp = RegularGridInterpolator(self.axes, logd, bounds_error=False, fill_value=LOG_FLOOR)
        self._z, self._w = z, w

    def whiten(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        return np.linalg.solve(self.chol, (pts - self.mean).T).T

    def logpdf(self, pts: np.ndarray) -> np.ndarray:
        """log density in the original coordinates (binned estimate)."""
        return self._interp(self.whiten(pts)) - self.log_det

    def log_density_envelope(self, pts: np.ndarray, cl: float = 0.999) -> np.ndarray:
        """Upper bound on the true log density at points with few or no nearby samples (v0.3, assumption A-ENV).

        Around each point take the whitened disk of radius rho = max(h, distance to the nearest sample). Its
        posterior mass is below the Poisson upper limit (at confidence ``cl``) of the effective sample count inside,
        divided by n_eff. If the density is convex inside the disk (true beyond the inflection contour of unimodal,
        log-concave posteriors), the value at the center is at most the disk average: mass / (pi rho^2).
        Returned in the original coordinates (Jacobian of the whitening included). This is a declared assumption,
        checked on synthetic shapes (2026-11-01; that script is not in this package), not a theorem for real posteriors.
        """
        from scipy.spatial import cKDTree
        from scipy.stats import chi2 as _chi2
        if getattr(self, "_tree", None) is None:
            self._tree = cKDTree(self._z)
        q = self.whiten(pts)
        dist, _ = self._tree.query(q, k=1)
        rho = np.maximum(dist, self.h)
        out = np.empty(len(q))
        n_eff = float(1.0 / np.sum(self._w ** 2))
        for i, (pt, rr) in enumerate(zip(q, rho)):
            idx = self._tree.query_ball_point(pt, rr * (1 + 1e-12))
            k_eff = float(np.sum(self._w[idx])) * n_eff if idx else 0.0
            k_up = 0.5 * _chi2.ppf(cl, 2 * (k_eff + 1))
            out[i] = np.log(k_up / n_eff) - np.log(np.pi * rr * rr)
        return out - self.log_det

    def logpdf_direct(self, pts: np.ndarray, max_samples: int = 20000, seed: int = 0) -> np.ndarray:
        """Unbinned weighted Gaussian mixture; for validation only.

        Use original weights when all samples fit the budget, otherwise draw
        IID with replacement from those weights and use equal replicate weights.
        That subsample density (not its logarithm) is unbiased for this finite
        mixture. Monte Carlo/binning agreement cannot bound KDE smoothing bias
        or certify the unknown true posterior density.
        """
        if isinstance(max_samples, bool) or not isinstance(max_samples,(int,np.integer)) or max_samples < 1:
            raise ValueError("max_samples must be a positive integer")
        rng = np.random.default_rng(seed)
        if max_samples >= len(self._z):
            idx = np.arange(len(self._z))
            log_weights = np.log(self._w)
        else:
            idx = rng.choice(len(self._z), size=max_samples, replace=True, p=self._w)
            log_weights = -np.log(max_samples)
        zs = self._z[idx]
        q = self.whiten(pts)
        d2 = ((q[:, None, :] - zs[None, :, :]) ** 2).sum(-1) / self.h**2
        return (logsumexp(-0.5 * d2 + log_weights, axis=1) - np.log(2 * np.pi * self.h**2)
                - self.log_det)

# Curated distribution API; generated without modifying kernels.
__all__ = ['GridKDE2D']
__api_stability__ = {'GridKDE2D': 'experimental'}
