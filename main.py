"""Launch the native PCA and image reconstruction laboratory."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PIL import Image
from PySide6 import QtCore as C
from PySide6 import QtWidgets as W

from algebra import ratios
from experiments import ROOT, benchmark, evaluate, pixels, prepare, write_csv
from geometry import Geometry, Scores
from widgets import (
    BLUE,
    ORANGE,
    STYLE,
    TEAL,
    Benchmarks,
    Inspector,
    Picture,
    button,
    card,
    combo,
    graph,
    heat,
    label,
    row,
    signed,
    slider,
)

MODES = ["Image compression", "Dataset PCA", "Eigenfaces", "Denoising", "Geometry"]


class Lab(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PCA and Image Reconstruction Laboratory")
        self.resize(1360, 890)
        self.setMinimumSize(1024, 670)
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.study = None
        self.result = None
        self.edits = {}
        self.mode = 0
        self.paths = [
            ROOT / "rocket.jpg",
            ROOT / "portraits",
            ROOT / "portraits",
            ROOT / "portraits",
        ]
        self.gray_modes = [False, True, True, True]
        central = W.QWidget()
        self.setCentralWidget(central)
        v = W.QVBoxLayout(central)
        v.setContentsMargins(22, 14, 22, 16)
        v.setSpacing(10)
        self.nav = W.QTabBar()
        self.nav.setExpanding(False)
        for name in MODES:
            self.nav.addTab(name)
        v.addWidget(row(label("PCA laboratory", "title"), None, self.nav))
        self.stack = W.QStackedWidget()
        v.addWidget(self.stack, 1)
        self.lab = W.QWidget()
        self.stack.addWidget(self.lab)
        self.geo = Geometry()
        self.stack.addWidget(self.geo)
        page = W.QVBoxLayout(self.lab)
        page.setContentsMargins(0, 0, 0, 0)
        page.setSpacing(10)
        self.open_file = button("Open image", self.choose_file)
        self.open_dir = button("Open folder", self.choose_folder)
        self.reset = button("Sample", self.sample)
        self.gray = W.QCheckBox("Grayscale")
        self.solver = combo([])
        self.sample_id = combo([])
        self.sample_id.setFixedWidth(174)
        self.precision = combo(["float32", "float64"])
        self.precision.setToolTip("Storage precision only. Calculations use float64.")
        self.inspect = button("Matrices", self.inspect_data)
        self.compare = button("Benchmark", self.run_trials)
        self.csv = button("CSV", self.export_row)
        self.csv.setToolTip("Export current experiment and quality measurements")
        self.export = button("Export PNG", self.export_image, True)
        self.tools = row(
            self.open_file,
            self.open_dir,
            self.reset,
            self.sample_id,
            self.gray,
            self.solver,
            None,
            self.precision,
            self.inspect,
            self.compare,
            self.csv,
            self.export,
        )
        page.addWidget(self.tools)
        self.noise = combo(["Gaussian", "Salt and pepper"])
        self.amount = slider(0, 60, 14)
        self.seed = W.QSpinBox()
        self.seed.setRange(0, 999999)
        self.seed.setValue(42)
        self.intensity = label()
        self.noisebar = row(
            self.noise, "Noise", self.amount, self.intensity, "Random seed", self.seed
        )
        page.addWidget(self.noisebar)
        self.photos = [Picture() for _ in range(4)]
        grid = W.QHBoxLayout()
        for pic in self.photos:
            grid.addWidget(pic, 1)
        page.addLayout(grid, 5)
        controls, box = card()
        page.addWidget(controls)
        self.k = slider(0, 1, 1)
        self.kbox = W.QSpinBox()
        self.kbox.setFixedWidth(85)
        self.kbox.setKeyboardTracking(False)
        self.dimension = label("", "caption")
        self.play = button("Animate", self.animate)
        self.rank = label()
        box.addWidget(row(self.dimension, self.k, self.kbox, self.rank, self.play))
        self.status = label("Loading…", "caption")
        self.details = label()
        box.addWidget(row(self.status, None, self.details))
        self.tabs = W.QTabWidget()
        page.addWidget(self.tabs, 4)
        charts = W.QWidget()
        h = W.QHBoxLayout(charts)
        self.spectrum = graph("Index", "Singular value")
        self.cumulative = graph("Retained k", "Energy (%)")
        h.addWidget(self.spectrum)
        h.addWidget(self.cumulative)
        self.tabs.addTab(charts, "Spectrum")
        components = W.QWidget()
        col = W.QVBoxLayout(components)
        self.component = W.QSpinBox()
        self.component.setMinimum(1)
        self.coefficient = W.QDoubleSpinBox()
        self.coefficient.setRange(-1000, 1000)
        self.coefficient.setSingleStep(0.2)
        self.editbar = row(
            "Coefficient (σ)",
            self.coefficient,
            button("Restore coefficients", self.restore),
        )
        self.explain = label()
        col.addWidget(
            row("Component", self.component, self.editbar, None, self.explain)
        )
        self.basis = [Picture() for _ in range(3)]
        pictures = W.QHBoxLayout()
        for pic in self.basis:
            pictures.addWidget(pic, 1)
        col.addLayout(pictures, 1)
        self.tabs.addTab(components, "Components")
        self.scores = Scores()
        self.tabs.addTab(self.scores, "Score space")
        self.cov = graph("Feature column", "Feature row")
        self.tabs.addTab(self.cov, "Covariance")
        self.foot = label()
        self.foot.setWordWrap(True)
        page.addWidget(self.foot)
        self.poll = C.QTimer(self)
        self.poll.timeout.connect(self.finish)
        self.poll.start(15)
        self.clock = C.QTimer(self)
        self.clock.timeout.connect(self.next_rank)
        self.debounce = C.QTimer(self)
        self.debounce.setSingleShot(True)
        self.debounce.timeout.connect(self.reload)
        self.nav.currentChanged.connect(self.switch)
        self.gray.toggled.connect(self.reload)
        self.solver.currentTextChanged.connect(self.solver_changed)
        self.sample_id.currentIndexChanged.connect(self.select_sample)
        self.k.valueChanged.connect(self.kbox.setValue)
        self.kbox.valueChanged.connect(self.k.setValue)
        self.k.valueChanged.connect(self.refresh)
        self.component.valueChanged.connect(self.select_component)
        self.coefficient.valueChanged.connect(self.edit)
        self.precision.currentIndexChanged.connect(self.refresh)
        self.amount.valueChanged.connect(self.queue_noise)
        self.noise.currentIndexChanged.connect(self.queue_noise)
        self.seed.valueChanged.connect(self.queue_noise)
        self.switch(0)

    def submit(self, work, callback):
        """Coalesce slider requests. Only the newest future may update Qt widgets."""
        if self.job:
            self.job[0].cancel()
        self.job = (self.pool.submit(work), callback)

    def finish(self):
        if not self.job or not self.job[0].done():
            return
        future, callback = self.job
        self.job = None
        try:
            callback(future.result())
        except (
            ValueError,
            OSError,
            RuntimeError,
            ArithmeticError,
            MemoryError,
            np.linalg.LinAlgError,
        ) as exc:
            self.stop()
            self.lock(False)
            self.status.setText("Could not complete this calculation")
            self.foot.setText(str(exc))
            self.set_ready(False)
            for photo in self.photos:
                photo.pm = None
                photo.photo.clear()
                photo.title.clear()
            self.sample_id.setEnabled(False)

    def set_ready(self, value):
        for w in (
            self.inspect,
            self.export,
            self.csv,
            self.compare,
            self.play,
            self.k,
            self.kbox,
            self.tabs,
        ):
            w.setEnabled(value)

    def lock(self, value):
        for w in (self.nav, self.tools, self.noisebar):
            w.setEnabled(not value)
        self.set_ready(not value)

    def switch(self, i):
        self.stop()
        self.debounce.stop()
        self.stack.setCurrentIndex(int(i == 4))
        if i == 4:
            return
        self.mode = i
        self.gray.blockSignals(True)
        self.gray.setChecked(self.gray_modes[i])
        self.gray.blockSignals(False)
        self.solver.blockSignals(True)
        self.solver.clear()
        self.solver.addItems(
            (["Image SVD"] if i == 3 else []) + ["Thin SVD", "Covariance"]
        )
        self.solver.blockSignals(False)
        self.solver.setVisible(i != 0)
        self.open_file.setVisible(i in [0, 3])
        self.open_dir.setVisible(i != 0)
        self.noisebar.setVisible(i == 3)
        self.tabs.setCurrentIndex(1 if i == 2 else 0)
        self.photos[3].setVisible(i == 3)
        self.sample_id.setVisible(i != 0)
        self.sample_id.clear()
        self.reload()

    def sample(self):
        self.paths[self.mode] = ROOT / ("rocket.jpg" if self.mode == 0 else "portraits")
        self.reload()

    def choose_file(self):
        p = W.QFileDialog.getOpenFileName(
            self,
            "Choose image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pgm);;All files (*)",
        )[0]
        if p:
            self.paths[self.mode] = Path(p)
            if self.mode == 3:
                self.solver.blockSignals(True)
                self.solver.setCurrentIndex(0)
                self.solver.blockSignals(False)
            self.reload()

    def choose_folder(self):
        p = W.QFileDialog.getExistingDirectory(
            self, "Choose a dataset · subfolders define labels"
        )
        if p:
            self.paths[self.mode] = Path(p)
            self.reload()

    def solver_changed(self):
        if (
            self.mode == 3
            and self.solver.currentIndex() != 0
            and self.paths[3].is_file()
        ):
            self.solver.blockSignals(True)
            self.solver.setCurrentIndex(0)
            self.solver.blockSignals(False)
            self.foot.setText("Open a folder before selecting dataset PCA.")
            return
        self.reload()

    def queue_noise(self):
        self.stop()
        self.intensity.setText(f"{self.amount.value()}%")
        self.debounce.start(200)

    def reload(self):
        self.stop()
        self.debounce.stop()
        self.lock(True)
        self.status.setText("Computing decomposition…")
        self.details.clear()
        self.foot.clear()
        self.edits.clear()
        self.result = None
        self.study = None
        gray = self.gray.isChecked()
        self.gray_modes[self.mode] = gray
        idx = max(0, self.sample_id.currentIndex())
        args = (
            self.mode,
            self.paths[self.mode],
            gray,
            self.solver.currentText(),
            self.noise.currentText(),
            self.amount.value() / 100,
            self.seed.value(),
            idx,
        )
        self.intensity.setText(f"{self.amount.value()}%")
        self.submit(lambda: prepare(*args), lambda s: self.loaded(s, idx))

    def loaded(self, s, index):
        self.study = s
        self.lock(False)
        self.sample_id.setEnabled(True)
        self.sample_id.blockSignals(True)
        self.sample_id.clear()
        self.sample_id.addItems(s.names)
        self.sample_id.setCurrentIndex(min(index, len(s.names) - 1))
        self.sample_id.blockSignals(False)
        n = len(s.spectrum)
        self.dimension.setText(
            "Rank per channel" if s.image else "Principal components"
        )
        self.rank.setText(f"of {n}")
        self.k.blockSignals(True)
        self.kbox.blockSignals(True)
        for widget in (self.k, self.kbox):
            widget.setRange(0, n)
            widget.setValue(min(n, 28 if self.mode == 0 else 6))
        self.k.blockSignals(False)
        self.kbox.blockSignals(False)
        self.component.blockSignals(True)
        self.component.setRange(1, max(1, n))
        self.component.setValue(1)
        self.component.blockSignals(False)
        self.editbar.setVisible(self.mode == 2)
        self.editbar.setEnabled(n > 0)
        self.play.setEnabled(n > 0)
        self.tabs.setTabVisible(2, s.pca is not None)
        self.tabs.setTabVisible(3, s.pca is not None)
        self.tabs.setTabText(
            1,
            "Rank-one terms"
            if s.image
            else "Eigenfaces"
            if self.mode == 2
            else "Principal directions",
        )
        self.explain.setText(
            "Signed values · gray represents zero"
            if s.image
            else "Mean plus the selected weighted direction"
        )
        if s.pca:
            self.cov.clear()
            count = min(96, s.X.shape[1])
            ids = np.linspace(0, s.X.shape[1] - 1, count, dtype=int)
            X = s.X[:, ids] - s.pca.mean[ids]
            Cxx = X.T @ X / (len(X) - 1)
            scale = abs(Cxx).max() or 1
            item = pg.ImageItem(Cxx, levels=(-scale, scale))
            item.setLookupTable(
                pg.ColorMap(
                    [0, 0.5, 1], ["#b65323", "#f8f9fa", "#1563b5"]
                ).getLookupTable()
            )
            self.cov.addItem(item)
            self.cov.setTitle(
                f"{count} evenly sampled features · orange negative / blue positive · ±{scale:.3g}",
                color="#495a70",
            )
            self.cov.autoRange()
        self.select_sample(initial=True)

    def select_sample(self, *args, initial=False):
        if not self.study or self.sample_id.currentIndex() < 0:
            return
        if not initial and self.mode == 3:
            self.reload()
            return
        self.edits.clear()
        if self.study.pca:
            self.scores.set_data(self.study, self.sample_id.currentIndex())
        self.select_component()

    def select_component(self):
        if not self.study:
            return
        p = self.study.pca
        j = self.component.value() - 1
        if p and len(p.s):
            z = p.encode(self.study.X[self.sample_id.currentIndex()], j + 1)[
                j
            ] / np.sqrt(p.eigenvalues[j])
            self.coefficient.blockSignals(True)
            self.coefficient.setValue(self.edits.get(j, z))
            self.coefficient.blockSignals(False)
        self.refresh()

    def edit(self, value):
        j = self.component.value() - 1
        self.edits[j] = value
        if self.k.value() <= j:
            self.k.setValue(j + 1)
        else:
            self.refresh()

    def restore(self):
        self.edits.clear()
        self.select_component()

    def refresh(self):
        if not self.study:
            return
        args = (
            self.study,
            self.sample_id.currentIndex(),
            self.k.value(),
            self.component.value() - 1,
            self.edits.copy(),
            self.precision.currentText(),
        )
        self.result = None
        self.export.setEnabled(False)
        self.csv.setEnabled(False)
        self.submit(lambda: evaluate(*args), self.display)

    def display(self, r):
        self.result = r
        self.export.setEnabled(True)
        self.csv.setEnabled(True)
        s = self.study
        k = self.k.value()
        A = s.data[self.sample_id.currentIndex()]
        score = r["score"]
        storage = r["storage"]
        images = [
            ("Original", A),
            ("Reconstruction  ·  k = " + str(k), r["B"]),
            (
                "Absolute error  ·  peak {:.3g}".format(r["error"].max()),
                heat(r["error"]),
            ),
        ]
        if s.noisy is not None:
            images.insert(1, ("Noisy input", s.noisy))
        for pic, (name, a) in zip(self.photos, images):
            pic.show_array(name, a)
        self.status.setText(
            f"{'Energy' if s.image else 'Variance'}  {r['retained']:.2%}     MSE  {score['MSE']:.3g}     PSNR  {score['PSNR']:.2f} dB     SSIM  {score['SSIM']:.4f}"
        )
        self.details.setText(
            f"Factors  {storage['bytes'] / 1024:.1f} KiB   ·   {storage['ratio']:.2f}×     PNG  {r['png'] / 1024:.1f} KiB"
        )
        info = f"{self.paths[self.mode].name}   /   {len(s.data)} × {A.shape[1]} × {A.shape[0]}   {'RGB' if A.ndim == 3 else 'gray'}   ·   Fit {s.elapsed:.1f} ms   ·   RMSE {score['RMSE']:.4f}   ·   Scalar ratio {storage['ideal']:.2f}×"
        if s.noisy is not None:
            info += f"   ·   Noisy MSE {score['Noisy MSE']:.4g}  →  " + (
                "improved" if score["MSE"] < score["Noisy MSE"] else "no improvement"
            )
        self.foot.setText(info)
        self.basis[0].show_array(
            "Original" if s.image else "Mean",
            A if s.image else s.pca.mean.reshape(A.shape),
        )
        self.basis[1].show_array(
            "Outer product" if s.image else "Principal direction",
            signed(r["direction"]),
        )
        self.basis[2].show_array(
            "Partial sum through term" if s.image else "Mean + contribution",
            r["partial"] if s.image else s.pca.mean.reshape(A.shape) + r["term"],
        )
        g = self.spectrum
        h = self.cumulative
        g.clear()
        h.clear()
        g.setLabel("left", "Singular value" if s.image else "Explained variance (%)")
        h.setLabel("left", "Energy (%)" if s.image else "Variance (%)")
        if s.image:
            for channel, color in zip(
                s.image.s, [ORANGE, TEAL, BLUE] if A.ndim == 3 else [BLUE]
            ):
                g.plot(
                    np.arange(1, len(channel) + 1),
                    channel,
                    pen=pg.mkPen(color, width=1.8),
                )
        else:
            y = ratios(s.spectrum) * 100
            if len(y):
                g.addItem(
                    pg.BarGraphItem(
                        x=np.arange(1, len(y) + 1),
                        height=y,
                        width=0.72,
                        brush=BLUE,
                        pen=None,
                    )
                )
        h.plot(np.r_[0, ratios(s.spectrum).cumsum() * 100], pen=pg.mkPen(TEAL, width=2))
        for plot in [g, h]:
            plot.addLine(x=k, pen=pg.mkPen("#9a6020", style=C.Qt.PenStyle.DashLine))
            plot.setXRange(0, max(1, len(s.spectrum)), padding=0.02)
        h.setYRange(0, 101, padding=0.02)

    def stop(self):
        self.clock.stop()
        self.play.setText("Animate")

    def animate(self):
        if self.clock.isActive():
            self.stop()
            return
        self.k.setValue(0)
        self.play.setText("Pause")
        self.clock.start(80)

    def next_rank(self):
        if self.job:
            return
        if self.k.value() == self.k.maximum():
            self.stop()
        else:
            self.k.setValue(self.k.value() + 1)

    def inspect_data(self):
        self.stop()
        s = self.study
        k = self.k.value()
        if s.image:
            channels = ["Red", "Green", "Blue"] if s.image.A.ndim == 3 else ["Gray"]
            data = {
                f"{name} · {color}": value
                for i, color in enumerate(channels)
                for name, value in s.image.inspect(k, i).items()
            }
        else:
            data = s.pca.inspect(s.X, k)
            if self.result is not None:
                data["Active scores"] = self.result["scores"]
                data["Active output"] = self.result["B"].reshape(-1)
        Inspector(self, data).exec()

    def run_trials(self):
        self.stop()
        self.debounce.stop()
        self.lock(True)
        self.status.setText("Benchmarking clean inputs…")
        args = (
            self.study.data,
            self.sample_id.currentIndex(),
            self.seed.value(),
            self.precision.currentText(),
        )

        def done(rows):
            self.lock(False)
            self.refresh()
            Benchmarks(self, rows).exec()

        self.submit(lambda: benchmark(*args), done)

    def export_row(self):
        self.stop()
        path = W.QFileDialog.getSaveFileName(
            self, "Save current experiment", "current.csv", "CSV (*.csv)"
        )[0]
        if not path:
            return
        s = self.study
        r = self.result
        record = dict(
            module=MODES[self.mode],
            sample=self.sample_id.currentText(),
            method="Image SVD" if s.image else s.pca.solver,
            k=self.k.value(),
            seed=self.seed.value(),
            noise=self.noise.currentText() if s.noisy is not None else "None",
            amount=self.amount.value() / 100 if s.noisy is not None else 0,
            precision=self.precision.currentText(),
            retained=r["retained"],
            fit_ms=s.elapsed,
            PNG=r["png"],
            edits_sigma=str(self.edits),
            **r["score"],
            **r["storage"],
        )
        write_csv(path, [record])

    def export_image(self):
        self.stop()
        path = W.QFileDialog.getSaveFileName(
            self, "Save reconstruction", "reconstruction.png", "PNG (*.png)"
        )[0]
        if path:
            Image.fromarray(pixels(self.result["B"])).save(path)

    def closeEvent(self, event):
        self.poll.stop()
        self.debounce.stop()
        self.stop()
        self.pool.shutdown(wait=False, cancel_futures=True)
        event.accept()


def application():
    app = W.QApplication.instance() or W.QApplication(sys.argv)
    if app.platformName() == "offscreen":
        from PySide6.QtGui import QFontDatabase

        for font in ["segoeui", "segoeuib", "seguisb", "consola"]:
            path = Path("C:/Windows/Fonts") / (font + ".ttf")
            if path.exists():
                QFontDatabase.addApplicationFont(str(path))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    pg.setConfigOptions(antialias=True, foreground="#50647b", background="w")
    return app


if __name__ == "__main__":
    app = application()
    window = Lab()
    window.show()
    sys.exit(app.exec())
