"""Numerical invariants and deterministic experiment checks."""

import numpy as np
import pytest
from numpy.testing import assert_allclose as close
from PIL import Image

from algebra import PCA, ImageSVD, cloud, covariance, project, ratios
from experiments import (
    benchmark,
    corrupt,
    load_folder,
    pixels,
    quality,
    storage,
    write_csv,
)


@pytest.mark.parametrize("shape", [(23, 5), (6, 90), (15, 15)])
def test_principal_subspaces(shape):
    X = np.random.default_rng(1).normal(size=shape)
    p, q = [PCA.fit(X, m) for m in ("Covariance", "Thin SVD")]
    D = X - p.mean
    close(D.mean(0), 0, atol=1e-14)
    C = covariance(D)
    close(C, np.cov(X, rowvar=False), atol=1e-13)
    close(C, C.T)
    close(p.eigenvalues, q.s**2 / (len(X) - 1))
    close(ratios(p.eigenvalues).sum(), 1)
    for model in (p, q):
        W = model.W
        close(W.T @ W, np.eye(len(model.s)), atol=1e-10)
        close(C @ W, W * model.eigenvalues, atol=1e-10)
        close(model.reconstruct(X, len(model.s)), X, atol=1e-10)
        errors = []
        for k in range(len(model.s) + 1):
            Y = model.reconstruct(X, k)
            close(Y, q.reconstruct(X, k), atol=1e-9)
            errors.append(np.sum((Y - X) ** 2))
            close(errors[-1], np.sum(model.s[k:] ** 2), atol=1e-9)
        assert np.all(np.diff(errors) <= 1e-10)


@pytest.mark.parametrize("method", ["Thin SVD", "Covariance"])
def test_deficient(method):
    x = np.arange(12, dtype=float)
    X = np.column_stack([x, 3 * x, 2 * x + 5, x * 0 + 1])
    p = PCA.fit(X, method)
    assert len(p.s) == 1
    close(p.reconstruct(X, 1), X, atol=1e-12)
    for case in (X.T, np.ones((4, 80)) * 0.3, np.zeros((8, 2))):
        p = PCA.fit(case, method)
        close(p.reconstruct(case, len(p.s)), case, atol=1e-10)
        if np.ptp(case) == 0:
            assert len(p.s) == 0
    with pytest.raises(ValueError):
        PCA.fit(np.zeros((1, 12)), method)


@pytest.mark.parametrize("rgb", [False, True])
def test_image(rgb):
    rng = np.random.default_rng(10)
    A = rng.normal(size=(20, 3)) @ rng.normal(size=(3, 18))
    if rgb:
        A = np.stack((A, A * 0.7, -A), -1)
    m = ImageSVD(A)
    close(m.reconstruct(3), A, atol=1e-10)
    close(sum(m.reconstruct(i + 1, i) for i in range(3)), A, atol=1e-10)
    close(ImageSVD(A, 3, 42).reconstruct(3), A, atol=1e-10)
    close(m.energy.sum(), np.sum(A**2))
    assert np.all(
        np.diff([np.sum((m.reconstruct(k) - A) ** 2) for k in range(19)]) < 1e-12
    )
    assert m.reconstruct(3).min() < 0
    assert pixels(m.reconstruct(3)).dtype == np.uint8


def test_known_variance_and_geometry():
    X = np.array([[-2, 0], [2, 0], [0, -1], [0, 1]], float)
    close(ratios(PCA.fit(X).eigenvalues), [0.8, 0.2])
    X = cloud(42, 28, 3, 1, "Gaussian", 200)
    P = PCA.fit(X)
    D = X - P.mean
    axis = P.W[:, 0]
    Y = project(D, axis)
    close((D - Y) @ axis, 0, atol=1e-13)
    close(((D - Y) ** 2).sum(), P.s[1] ** 2)
    for a in np.eye(2):
        assert np.sum((D - project(D, a)) ** 2) >= P.s[1] ** 2 - 1e-10


@pytest.mark.parametrize("shape", [(30, 25), (30, 25, 3)])
def test_noise(shape):
    A = np.ones(shape) * 0.4
    for kind in ("Gaussian", "Salt and pepper"):
        B = corrupt(A, kind, 0.1, 42)
        close(B, corrupt(A, kind, 0.1, 42))
        assert quality(A, ImageSVD(B).reconstruct(1))["MSE"] < quality(A, B)["MSE"]
    assert np.isinf(quality(A, A)["PSNR"])
    close(quality(A, A)["SSIM"], 1)
    close(quality(A, A + 0.1)["PSNR"], 20)
    close(ratios(np.zeros(5)), 0)


def test_files_metrics(tmp_path):
    for i in range(6):
        d = tmp_path / str(i % 2)
        d.mkdir(exist_ok=True)
        Image.fromarray(
            np.random.default_rng(i).integers(0, 256, (16, 12, 3), dtype=np.uint8)
        ).save(d / f"{i}.png")
    A, _names, labels = load_folder(tmp_path, False)
    assert A.shape == (6, 16, 12, 3) and len(set(labels)) == 2
    assert load_folder(tmp_path, True)[0].shape == (6, 16, 12)
    rows = benchmark(A, 0, 42, "float32")
    assert len({r["method"] for r in rows}) == 4
    write_csv(tmp_path / "out.csv", rows)
    assert len((tmp_path / "out.csv").read_text().splitlines()) == len(rows) + 1
    factors = ImageSVD(A[0]).factors(3)
    assert (
        storage(factors, A.shape, "float32")["bytes"]
        < storage(factors, A.shape, "float64")["bytes"]
    )
    Image.new("L", (15, 15)).save(tmp_path / "bad.png")
    with pytest.raises(ValueError):
        load_folder(tmp_path, True)
