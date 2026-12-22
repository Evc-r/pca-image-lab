"""PCA fits rows of observations. Image SVD fits each spatial plane independently."""

from dataclasses import dataclass

import numpy as np
from numpy import ndarray as Array
from scipy import linalg as la


def covariance(centered: Array) -> Array:
    """Sample covariance of already centered rows."""
    if len(centered) < 2:
        raise ValueError("PCA needs at least two samples")
    c = centered.T @ centered / (len(centered) - 1)
    return (c + c.T) / 2


def ratios(values: Array) -> Array:
    total = values.sum()
    return values / total if total else np.zeros_like(values)


@dataclass
class PCA:
    mean: Array
    W: Array
    s: Array
    n: int
    solver: str

    @classmethod
    def fit(cls, X: Array, solver: str = "Thin SVD") -> "PCA":
        """For wide matrices solve the dual problem, v = Xc.T u / sigma."""
        X = np.asarray(X, float)
        if X.ndim != 2 or len(X) < 2 or not X.shape[1] or not np.isfinite(X).all():
            raise ValueError("Choose at least two finite, equally sized data rows")
        mean = X[0] + (X - X[0]).mean(0)
        D = X - mean
        n, d = D.shape
        if solver == "Thin SVD":
            _, s, Vt = la.svd(D, full_matrices=False)
            W = Vt.T
        elif solver == "Covariance":
            wide = d > n
            if min(n, d) > 5000:
                raise ValueError(
                    "Use thin SVD or a smaller dataset for this covariance size"
                )
            C = D @ D.T / (n - 1) if wide else covariance(D)
            vals, V = la.eigh((C + C.T) * 0.5)
            # The Gram matrix squares conditioning. Ignore roundoff at the spectral floor.
            keep = vals > max(vals[-1], 0) * np.finfo(float).eps * max(n, d)
            V = V[:, keep][:, ::-1]
            s = np.sqrt(vals[keep][::-1] * (n - 1))
            W = (D.T @ V) / s if wide else V
            if wide and len(s):
                W = la.qr(W, mode="economic")[0]
        else:
            raise ValueError(solver)
        tol = np.finfo(float).eps * max(n, d) * s.max(initial=0)
        r = min(n - 1, int(np.sum(s > tol)))
        W = W[:, :r].copy()
        if r:
            W *= np.sign(W[np.argmax(abs(W), axis=0), np.arange(r)])
        return cls(mean, W, s[:r].copy(), n, solver)

    @property
    def eigenvalues(self) -> Array:
        return self.s**2 / (self.n - 1)

    def encode(self, X: Array, k: int) -> Array:
        return (X - self.mean) @ self.W[:, :k]

    def decode(self, Z: Array) -> Array:
        return Z @ self.W[:, : Z.shape[-1]].T + self.mean

    def reconstruct(self, X: Array, k: int) -> Array:
        return self.decode(self.encode(X, k))

    def factors(self, X: Array, k: int) -> dict:
        return {"mean": self.mean, "W": self.W[:, :k], "Z": self.encode(X, k)}

    def inspect(self, X: Array, k: int) -> dict:
        """Only form a small leading block of the feature covariance."""
        n, d = X.shape
        D = X[:10] - self.mean
        Z = D @ self.W
        Y = Z[:, :k] @ self.W[:10, :k].T + self.mean[:10]
        full = X[:, :10] - self.mean[:10]
        k = min(k, len(self.s))
        return {
            "X": X,
            "μ": self.mean,
            "Xc": (D, (n, d)),
            "C": (covariance(full), (d, d)),
            "λ": self.eigenvalues,
            "Eigenvectors": self.W,
            "U": (Z / self.s, (n, len(self.s))),
            "Σ": (np.diag(self.s[:10]), (len(self.s),) * 2),
            "Vᵀ": self.W.T,
            "Wk": self.W[:, :k],
            "Z": (Z[:, :k], (n, k)),
            "X̂": (Y, (n, d)),
            "Residual": (X[:10, :10] - Y, (n, d)),
            "Variance ratio": ratios(self.eigenvalues),
            "Numerical rank": np.array([len(self.s)]),
        }


def randomized(A: Array, k: int, rng: np.random.Generator) -> tuple:
    """Gaussian range finder, eight extra vectors and two stabilized power passes."""
    width = min(min(A.shape), k + 8)
    Q = la.qr(A @ rng.standard_normal((A.shape[1], width)), mode="economic")[0]
    for _ in range(2):
        right = la.qr(A.T @ Q, mode="economic")[0]
        Q = la.qr(A @ right, mode="economic")[0]
    U, s, Vt = la.svd(Q.T @ A, full_matrices=False)
    return Q @ U[:, :k], s[:k], Vt[:k]


class ImageSVD:
    """Channel-first factors with channel-last output, including grayscale."""

    def __init__(self, A: Array, k: int | None = None, seed: int = 42):
        self.A = np.asarray(A, float)
        planes = self.A[None] if self.A.ndim == 2 else self.A.transpose(2, 0, 1)
        rng = np.random.default_rng(seed)
        parts = [
            la.svd(p, full_matrices=False) if k is None else randomized(p, k, rng)
            for p in planes
        ]
        self.U, self.s, self.Vt = map(np.stack, zip(*parts))
        self.energy = (self.s**2).sum(0)
        self.total = float(np.sum(self.A**2))

    def factors(self, k: int) -> dict:
        return {"U": self.U[:, :, :k], "s": self.s[:, :k], "Vt": self.Vt[:, :k]}

    def reconstruct(self, k: int, start: int = 0) -> Array:
        """Sum terms start through k-1. A single term is σᵢ uᵢ vᵢᵀ."""
        B = (self.U[:, :, start:k] * self.s[:, None, start:k]) @ self.Vt[:, start:k]
        return B[0] if self.A.ndim == 2 else B.transpose(1, 2, 0)

    def inspect(self, k: int, channel: int = 0) -> dict:
        A = self.A if self.A.ndim == 2 else self.A[:, :, channel]
        Y = (self.U[channel, :10, :k] * self.s[channel, :k]) @ self.Vt[channel, :k, :10]
        s = self.s[channel]
        return {
            "A": A,
            "U": self.U[channel],
            "Σ": (np.diag(s[:10]), (len(s),) * 2),
            "Vᵀ": self.Vt[channel],
            "Aₖ": (Y, A.shape),
            "Residual": (A[:10, :10] - Y, A.shape),
            "Singular values": s,
            "Energy ratio": ratios(s * s),
            "Numerical rank": np.array(
                [sum(s > s[0] * max(A.shape) * np.finfo(float).eps)]
            ),
        }


def cloud(
    seed: int, angle: float, major: float, minor: float, kind: str, count: int
) -> Array:
    """Rotate an anisotropic 2D distribution and offset its centroid."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(count, 2))
    if kind == "Uniform":
        X = rng.uniform(-np.sqrt(3), np.sqrt(3), X.shape)
    if kind == "Two clusters":
        X[:, 0] += rng.choice([-1.5, 1.5], count)
    a = np.deg2rad(angle)
    return (X * [major, minor]) @ np.array(
        [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    ) + [2, 1]


def project(points: Array, axis: Array) -> Array:
    unit = axis / la.norm(axis)
    return np.outer(points @ unit, unit)
