# PCA and Image Reconstruction Laboratory

A native Python desktop lab for exploring orthogonal projection, low-rank approximation and computer vision. Drag the rank slider, inspect the factors, and compare what happens to the image, residuals and storage cost. The bundled images work offline.

![Channel-wise SVD of the DSCOVR launch with error map and spectral energy](docs/compression.png)

## Run

Use 64-bit Python 3.11–3.14. From the repository root, create a virtual environment.

~~~sh
python -m venv .venv
~~~

On Windows, run the following commands in PowerShell.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
~~~

On Linux or macOS, use the environment's Python executable.

~~~sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py
~~~

PySide6 Essentials provides Qt Widgets, Qt Core and Qt GUI. PyQtGraph draws graphs directly in Qt. No server, account, graphics driver for 3D acceleration or runtime network connection is required.

## Five experiments

1. **Image compression.** Open an image or start with the RGB launch photograph. Set rank to zero and press Animate. The Rank-one terms tab lets you inspect an individual signed term and the partial sum through it. Gray represents zero in signed previews. Heatmaps use absolute differences averaged across channels, scaled to the displayed peak.
2. **Dataset PCA.** Open a folder of equal-size images. Subfolders supply class labels. Switch between covariance and thin SVD. The score plot supports a 2D view and an orthographic view of three PCA coordinates with yaw and pitch controls. The outlined point marks the selected sample. Missing dimensions are padded with zeros. The covariance heatmap samples up to 96 evenly spaced feature indices.
3. **Eigenfaces.** The example contains 24 grayscale portrait crops. Start with zero components to see the mean face. Select a component, adjust its coefficient in units of its training standard deviation, and inspect the change in the reconstruction. Restore coefficients returns to the selected sample. Loading a different sample clears edits.
4. **Denoising.** Set Gaussian standard deviation or salt-and-pepper replacement probability as a percentage of the unit intensity range or pixel count, respectively. Select a seed and compare noisy and reconstructed MSE against the clean reference. An individual image uses spatial SVD. A folder also enables projection onto the PCA basis learned from its clean rows. The selected clean row participates in fitting, so this measures in-sample recovery.
5. **Geometry.** Center a point cloud, project it, and rotate the candidate axis relative to PC 1. The gray segments are perpendicular errors. Align to PC 1 minimizes their squared lengths. The ellipse has semi-axes of two sample standard deviations.

![Mean, principal direction and edited face](docs/faces.png)

![3D score space with an adjustable orthographic camera](docs/scores.png)

![Seeded reconstruction against a clean reference](docs/noise.png)

![Projection onto a deliberately rotated candidate axis](docs/geometry.png)

## The linear algebra

### One image, spatial SVD

For an intensity matrix $A\in\mathbb R^{h\times w}$, write

$$A=U\Sigma V^T,\qquad A_k=\sum_{j=1}^k \sigma_j u_jv_j^T.$$

The outer products form an orthonormal family under the Frobenius inner product. The Eckart–Young theorem gives the best rank-$k$ approximation and the exact tail error

$$\|A-A_k\|_F^2=\sum_{j>k}\sigma_j^2.$$

RGB planes have independent factors and a common rank limit. Retained energy is the retained sum of squared singular values across channels divided by total squared intensity. No centering occurs here. The randomized variant estimates a range using a seeded Gaussian sketch of width $k+8$, capped at the smaller dimension. Two QR-stabilized power passes improve separation. An SVD of $Q^TA$ supplies the small factors, with the left vectors lifted by $Q$.

### Many images, feature PCA

Stack the flattened images as $n$ rows of $X$ with $d=hwc$ columns. For RGB the last feature index varies fastest. Let $\mu$ be the mean row and $D=X-\mathbf 1\mu$. Then

$$C=\frac{D^TD}{n-1},\qquad D=U\Sigma V^T,\qquad C=V\frac{\Sigma^2}{n-1}V^T.$$

The right singular vectors are the principal directions and $\lambda_i=\sigma_i^2/(n-1)$. For $d>n$ the covariance solver diagonalizes $DD^T/(n-1)$ and lifts each positive mode by $v_i=D^Tu_i/\sigma_i$. This avoids a dense feature covariance. The thin SVD solver works directly on $D$. Both order directions by decreasing variance and discard numerical null modes. Near repeated eigenvalues, the subspace is identifiable even when an individual basis vector is ambiguous.

With $W_k=V_{:,1:k}$, the scores and reconstruction are

$$Z=DW_k,\qquad \hat X=ZW_k^T+\mathbf 1\mu.$$

The projector $W_kW_k^T$ is symmetric and idempotent. The retained fraction is $\sum_{i\le k}\lambda_i/\sum_i\lambda_i$. At zero total variation the interface reports zero. At $k=0$ PCA reconstructs the mean, while image SVD reconstructs a zero matrix.

### Why projection works

For a unit direction $w$, the projected sample variance is $w^TCw$. Orthogonality gives

$$\|D-Dww^T\|_F^2=\|D\|_F^2-(n-1)w^TCw.$$

Maximizing the Rayleigh quotient selects the leading eigenvector, simultaneously minimizing reconstruction loss. The same argument over $k$ orthonormal columns gives the principal subspace. For a face, changing a coefficient by one standard deviation adds $\sqrt{\lambda_j}v_j$ to the reconstruction.

The Matrices dialog shows dimensions and leading blocks of up to 10 rows and columns, including the separate RGB factors. Dataset matrices describe the training fit. The active scores and output include any edits or denoising.

## Benchmarks and storage

Choose Benchmark, a method family, then a metric. Pan and zoom the plot, inspect the table or export all trials. CSV in the main toolbar saves the current settings and measurements. Export PNG writes an 8-bit reconstruction. Internal arrays and errors use float64. The precision selector changes the factor storage estimate only.

The following are single runs on Windows with Python 3.14, NumPy 2.5.5, SciPy 1.18.1, seed 42, float32 storage and one OpenBLAS thread. The first pair uses the 640 × 427 RGB launch photograph. The second pair uses all 24 portraits at 112 × 128. Compare algorithms within each pair. Runtime includes decomposition and reconstruction and excludes quality scoring, file encoding and display.

| Method | k | Retained | RMSE | PSNR dB | SSIM | Time ms | Factor ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact image SVD | 16 | 98.28% | 0.03806 | 28.390 | 0.8244 | 139.73 | 3.98× |
| Randomized image SVD | 16 | 98.27% | 0.03820 | 28.360 | 0.8220 | 25.27 | 3.98× |
| Thin SVD PCA | 16 | 93.16% | 0.04309 | 27.313 | 0.8467 | 21.82 | 0.35× |
| Dual covariance PCA | 16 | 93.16% | 0.04309 | 27.313 | 0.8467 | 16.78 | 0.35× |

[Launch experiment CSV](docs/rocket.csv) · [Portrait experiment CSV](docs/portraits.csv)

- MSE averages squared residuals over all scalar intensities. RMSE is its square root. PSNR is $-10\log_{10}(\mathrm{MSE})$ in dB for unit range. Infinite PSNR is omitted from finite plots.
- SSIM multiplies local luminance and contrast-structure terms using an 11 × 11 Gaussian window, standard deviation 1.5, reflected boundaries, population moments and stabilizers $0.01^2$ and $0.03^2$. It is averaged over pixels, channels and samples.
- The ideal ratio counts scalars. Spatial SVD stores $ck(h+w+1)$ values. Dataset PCA stores $d+dk+nk$ values for the mean, basis and scores, using effective rank.
- The byte ratio divides the raw 8-bit input size by a measured uncompressed NPZ containing the factors, their array headers and original shape. A ratio below one indicates expansion. For rank 16 the launch input contains 819,840 raw bytes, the factors use 206,048 bytes, and the separately encoded PNG uses 304,919 bytes. File formats and numeric precision matter.
- Model bytes count retained decomposition arrays, excluding input pixels and temporary solver allocations. PNG counts bytes after clipping and rounding. In the main view dataset storage covers the entire model while PNG refers to the selected output. A dataset benchmark sums all output PNG sizes.

## Code and tests

| File | Responsibility |
|---|---|
| main.py | Entry point, Qt events, worker queue and cached study |
| algebra.py | PCA, exact and randomized SVD, covariance, projection |
| experiments.py | Dataset I/O, synthetic noise, metrics, accounting and benchmarking |
| geometry.py | Cartesian laboratory and rotatable score space |
| widgets.py | Native image panels, graphs, matrices and comparison dialog |
| test_math.py | Analytical examples, reconstruction, monotonicity, degeneracy and metrics |
| test_desktop.py | Qt event loop, imports, sliders, animation, edits, charts, dialogs and exports |

With the virtual environment activated, run the test suite from the repository root.

~~~sh
python -m pytest -q
~~~

Qt tests use the offscreen platform. Expensive fits, reconstruction metrics and benchmark trials use a background executor. Slider updates reuse the fitted decomposition and pending superseded jobs are canceled. A running numerical kernel finishes before its replacement starts.

## Boundaries and applications

The application decodes images into 8-bit grayscale or RGB before normalization. Alpha and original bit depth are discarded. The loader rejects mismatched dataset shapes, images above 16 megapixels and decoded datasets above 512 MiB. Dense factors and workspace require additional memory. Covariance mode limits the smaller matrix dimension to 5,000. Forming a Gram matrix squares the condition number, so thin SVD is preferable when tiny modes matter. The bundled portraits have different lighting and alignment. Their components can encode background and pose as well as appearance.

In robotic perception, a learned basis can compress camera observations before downstream estimation. Residual energy can help flag unusual views or damaged parts. A low-variance feature can still carry important task information, so check performance on held-out scenes before choosing a deployment rank.

## Example data and attribution

- The launch photograph is SpaceX’s [DSCOVR launch](https://www.flickr.com/photos/spacexphotos/16511594820/), distributed as [rocket.jpg](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/rocket.jpg). The [source notes](https://github.com/scikit-image/scikit-image/blob/v0.24.0/skimage/data/_fetchers.py) identify the public-domain release.
- The 24 examples in portraits are derived from [unitedstates/images](https://github.com/unitedstates/images), a public-domain collection with a CC0 dedication. Each filename preserves its Bioguide ID. The source path is congress/225x275/ID.jpg. Crops use the rectangle (29, 4, 197, 196) and Lanczos downsampling to 112 × 128. No remote downloads occur when the lab runs.
