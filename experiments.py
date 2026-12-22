"""I/O, corruption, full-precision quality metrics and matched benchmarking."""

import csv
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy import ndarray as Array
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter

from algebra import PCA, ImageSVD, ratios

ROOT = Path(__file__).parent


def load_image(path: Path, gray: bool) -> Array:
    with Image.open(path) as im:
        if im.width * im.height > 16_000_000:
            raise ValueError("Image exceeds 16 megapixels. Resize before loading.")
        return (
            np.asarray(
                ImageOps.exif_transpose(im).convert("L" if gray else "RGB"), float
            )
            / 255
        )


def load_folder(root: Path, gray: bool) -> tuple:
    paths = sorted(
        p
        for p in root.rglob("*")
        if p.suffix.lower()
        in {".jpg", ".png", ".bmp", ".jpeg", ".webp", ".tif", ".tiff", ".pgm"}
    )
    if len(paths) < 2:
        raise ValueError("Select a folder with two or more images")
    first = load_image(paths[0], gray)
    if first.nbytes * len(paths) > 512 * 1024**2:
        raise ValueError(
            "Dataset exceeds 512 MiB decoded. Use smaller images or a subset."
        )
    data = np.empty((len(paths), *first.shape))
    for i, p in enumerate(paths):
        a = load_image(p, gray)
        if a.shape != first.shape:
            raise ValueError(f"{p.name} has shape {a.shape}. Expected {first.shape}.")
        data[i] = a
    return (
        data,
        [str(p.relative_to(root)) for p in paths],
        [
            p.relative_to(root).parts[0] if p.parent != root else "Samples"
            for p in paths
        ],
    )


def pixels(A: Array) -> Array:
    return np.ascontiguousarray(np.rint(np.clip(A, 0, 1) * 255).astype("uint8"))


def corrupt(A: Array, kind: str, amount: float, seed: int) -> Array:
    rng = np.random.default_rng(seed)
    if kind == "Gaussian":
        return A + rng.normal(0, amount, A.shape)
    mask = rng.random(A.shape[:2])
    noisy = A.copy()
    noisy[mask < amount / 2] = 0
    noisy[(mask >= amount / 2) & (mask < amount)] = 1
    return noisy


def quality(A: Array, B: Array) -> dict:
    """Local Gaussian-window SSIM with unit dynamic range and channel averaging."""
    mse = float(np.mean((A - B) ** 2))

    def blur(x):
        return gaussian_filter(x, 1.5, axes=(0, 1), radius=5)

    a, b = blur(A), blur(B)
    luminance = (2 * a * b + 0.01**2) / (a * a + b * b + 0.01**2)
    structure = (2 * (blur(A * B) - a * b) + 0.03**2) / (
        blur(A * A) - a * a + blur(B * B) - b * b + 0.03**2
    )
    return {
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "PSNR": -10 * np.log10(mse) if mse else np.inf,
        "SSIM": float(np.mean(luminance * structure)),
    }


def storage(factors: dict, shape: tuple, precision: str) -> dict:
    """Measure a real uncompressed NPZ, including headers and shape metadata."""
    stream = BytesIO()
    count = sum(x.size for x in factors.values())
    np.savez(
        stream,
        shape=np.asarray(shape, dtype="int64"),
        **{k: x.astype(precision) for k, x in factors.items()},
    )
    size = stream.tell()
    return {
        "scalars": count,
        "bytes": size,
        "ratio": np.prod(shape) / size,
        "ideal": np.prod(shape) / count if count else np.inf,
    }


def png_size(A: Array) -> int:
    stream = BytesIO()
    Image.fromarray(pixels(A)).save(stream, format="PNG")
    return stream.tell()


@dataclass
class Study:
    data: Array
    names: list
    labels: list
    pca: PCA | None
    image: ImageSVD | None
    noisy: Array | None
    elapsed: float

    @property
    def X(self):
        return self.data.reshape(len(self.data), -1)

    @property
    def spectrum(self):
        return self.image.energy if self.image else self.pca.eigenvalues


def prepare(
    mode: int,
    path: Path,
    gray: bool,
    solver: str,
    kind: str,
    amount: float,
    seed: int,
    index: int,
) -> Study:
    """Load and factor once per experiment configuration."""
    if path.is_dir():
        data, names, labels = load_folder(path, gray)
    else:
        data, names, labels = load_image(path, gray)[None], [path.name], ["Samples"]
    index = min(index, len(data) - 1)
    noisy = corrupt(data[index], kind, amount, seed) if mode == 3 else None
    start = perf_counter()
    image = pca = None
    if mode == 0 or (mode == 3 and solver == "Image SVD"):
        image = ImageSVD(noisy if mode == 3 else data[index])
    else:
        pca = PCA.fit(data.reshape(len(data), -1), solver)
    return Study(
        data, names, labels, pca, image, noisy, (perf_counter() - start) * 1000
    )


def evaluate(
    study: Study, index: int, k: int, j: int, edits: dict, precision: str
) -> dict:
    """Reconstruct the selected sample and report quality against the clean original."""
    A = study.data[index]
    P = study.pca
    svd = study.image
    source = A if study.noisy is None else study.noisy
    if svd:
        B = svd.reconstruct(k)
        term = svd.reconstruct(j + 1, j)
        factors = svd.factors(k)
        shape = A.shape
        direction = term
    else:
        scores = P.encode(source.ravel(), len(P.s))
        for i, v in edits.items():
            scores[i] = v * np.sqrt(P.eigenvalues[i])
        B = P.decode(scores[:k]).reshape(A.shape)
        direction = P.W[:, j].reshape(A.shape) if len(P.s) else np.zeros_like(A)
        term = direction * scores[j] if len(scores) else direction
        factors = P.factors(study.X, k)
        factors["Z"][index] = scores[:k]
        shape = study.data.shape
    residual = abs(A - B)
    if residual.ndim == 3:
        residual = residual.mean(2)
    score = quality(A, B)
    if study.noisy is not None:
        score["Noisy MSE"] = quality(A, study.noisy)["MSE"]
    return {
        "scores": scores[:k] if P else None,
        "B": B,
        "partial": svd.reconstruct(j + 1) if svd else None,
        "term": term,
        "direction": direction,
        "error": residual,
        "score": score,
        "retained": ratios(study.spectrum)[:k].sum(),
        "storage": storage(factors, shape, precision),
        "png": png_size(B),
    }


def benchmark(data: Array, index: int, seed: int, precision: str) -> list:
    """Use identical clean inputs and k schedules within each method family."""
    rows = []
    A = data[index]
    X = data.reshape(len(data), -1)

    def schedule(n):
        return (
            sorted({1, min(n, 2), min(n, 4), min(n, 8), min(n, 16), max(1, n // 2), n})
            if n
            else [0]
        )

    for method in ["Image SVD", "Randomized SVD", "Thin SVD", "Covariance"]:
        single = method == "Image SVD" or method == "Randomized SVD"
        if not single and len(data) < 2:
            continue
        bound = min(A.shape[:2]) if single else min(len(data) - 1, X.shape[1])
        for k in schedule(bound):
            start = perf_counter()
            if single:
                model = ImageSVD(A, k if method == "Randomized SVD" else None, seed)
                B = model.reconstruct(k)
                factors = model.factors(k)
                shape = A.shape
                kept = model.energy[:k].sum() / model.total if model.total else 0
                samples = [(A, B)]
            else:
                model = PCA.fit(X, method)
                B = model.reconstruct(X, k).reshape(data.shape)
                factors = model.factors(X, k)
                shape = data.shape
                kept = ratios(model.eigenvalues)[:k].sum()
                samples = zip(data, B)
            elapsed = (perf_counter() - start) * 1000
            memory = sum(
                x.nbytes
                for x in vars(model).values()
                if isinstance(x, np.ndarray) and x is not A
            )
            scores = []
            encoded = 0
            for original, output in samples:
                scores.append(quality(original, output))
                encoded += png_size(output)
            mse = np.mean([v["MSE"] for v in scores])
            rows.append(
                dict(
                    method=method,
                    k=k,
                    MSE=mse,
                    RMSE=np.sqrt(mse),
                    PSNR=-10 * np.log10(mse) if mse else np.inf,
                    SSIM=np.mean([v["SSIM"] for v in scores]),
                    retained=kept,
                    ms=elapsed,
                    model_bytes=memory,
                    PNG=encoded,
                    precision=precision,
                    seed=seed,
                    **storage(factors, shape, precision),
                )
            )
    return rows


def write_csv(path: str, rows: list) -> None:
    with open(path, "w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
