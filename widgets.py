"""Reusable native controls and bounded mathematical views."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore as C
from PySide6 import QtGui as G
from PySide6 import QtWidgets as W

from experiments import pixels, write_csv

BLUE = "#2461ba"
TEAL = "#008575"
ORANGE = "#bf6125"
COLORS = [BLUE, TEAL, ORANGE, "#9058b0", "#b34b70", "#546a85"]
STYLE = """
QWidget {font-family:"Segoe UI","DejaVu Sans"; font-size:13px; color:#203247}
QMainWindow,QDialog {background:#f4f6f9}
QFrame#card {background:white;border:1px solid #dce2eb;border-radius:7px}
QLabel#title {font-size:21px;font-weight:650;color:#172536}
QLabel#caption {font-size:13px;font-weight:600;color:#33465b}
QLabel#muted {color:#56697f}
QPushButton,QComboBox,QSpinBox,QDoubleSpinBox {background:white; border:1px solid #cdd7e3;border-radius:5px;padding:6px 10px}
QPushButton:hover {background:#edf3fb;border-color:#8aa9cc}
QPushButton:disabled {color:#a3adbb}
QPushButton#primary {background:#245db2;color:white;border-color:#245db2;font-weight:600}
QPushButton#primary:hover {background:#174d99}
QTabBar::tab {padding:10px 16px;color:#536579;border-bottom:2px solid transparent}
QTabBar::tab:selected {border-bottom:2px solid #2461ba;color:#1c56a8;font-weight:600}
QTabWidget::pane {background:white;border:1px solid #dce2eb}
QSlider::groove:horizontal {height:4px;background:#d8e0eb;border-radius:2px}
QSlider::sub-page:horizontal {background:#2461ba;border-radius:2px}
QSlider::handle:horizontal {background:#2461ba;width:14px;margin:-5px 0;border-radius:7px}
QTableWidget {background:white;gridline-color:#e4e9f0;border:none}
QHeaderView::section {background:#eef2f7;padding:6px;border:none;color:#465b74}
QPlainTextEdit {font-family:Consolas;font-size:14px;background:white;border:1px solid #dce2eb}
"""


def label(text="", name="muted"):
    w = W.QLabel(text)
    w.setObjectName(name)
    return w


def button(text, callback, primary=False):
    b = W.QPushButton(text)
    b.clicked.connect(lambda: callback())
    if primary:
        b.setObjectName("primary")
    return b


def combo(items):
    w = W.QComboBox()
    w.addItems(items)
    return w


def slider(lo, hi, value):
    s = W.QSlider(C.Qt.Horizontal)
    s.setRange(lo, hi)
    s.setValue(value)
    s.setMinimumWidth(90)
    return s


def row(*items):
    w = W.QWidget()
    layout = W.QHBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(10)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(label(item) if isinstance(item, str) else item)
    return w


def card():
    w = W.QFrame()
    w.setObjectName("card")
    v = W.QVBoxLayout(w)
    v.setContentsMargins(14, 10, 14, 12)
    return w, v


def graph(x, y):
    g = pg.PlotWidget(background="w")
    g.setLabel("bottom", x)
    g.setLabel("left", y)
    g.showGrid(x=True, y=True, alpha=0.18)
    g.setMinimumHeight(115)
    g.setMouseEnabled(x=True, y=True)
    return g


def signed(x):
    return 0.5 + 0.5 * x / (np.max(abs(x)) or 1)


def heat(A):
    t = A / (A.max() or 1)
    ramp = (
        np.array(
            [
                [16, 30, 53],
                [37, 102, 164],
                [49, 174, 163],
                [251, 209, 101],
                [255, 247, 223],
            ]
        )
        / 255
    )
    return np.stack([np.interp(t, np.linspace(0, 1, 5), r) for r in ramp.T], -1)


class Picture(W.QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("card")
        layout = W.QVBoxLayout(self)
        self.title = label("", "caption")
        layout.addWidget(self.title)
        self.photo = W.QLabel(alignment=C.Qt.AlignCenter)
        self.photo.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Ignored)
        self.photo.setMinimumSize(75, 70)
        layout.addWidget(self.photo, 1)
        self.pm = None

    def show_array(self, title, A):
        self.title.setText(title)
        a = pixels(A)
        fmt = G.QImage.Format_RGB888 if a.ndim == 3 else G.QImage.Format_Grayscale8
        self.pm = G.QPixmap.fromImage(
            G.QImage(a.data, a.shape[1], a.shape[0], a.strides[0], fmt).copy()
        )
        self.scale()

    def scale(self):
        if self.pm:
            self.photo.setPixmap(
                self.pm.scaled(
                    self.photo.size(), C.Qt.KeepAspectRatio, C.Qt.SmoothTransformation
                )
            )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        C.QTimer.singleShot(0, self.scale)


NOTES = {
    "X": "Each row is one observation. Each column is one feature, including color channels.",
    "μ": "Column averages define the origin of the learned affine subspace.",
    "Xc": "Subtract the mean row so translation does not dominate the principal directions.",
    "C": "C = XcᵀXc / (n − 1). Off-diagonal entries measure how features vary together.",
    "λ": "λᵢ = σᵢ² / (n − 1). Each value measures sample variance along one principal direction.",
    "Eigenvectors": "Columns are orthonormal directions of sample variation. Their signs are arbitrary.",
    "U": "Left singular vectors are orthonormal directions in row-index space.",
    "Σ": "Nonnegative singular values scale the paired directions. Only the diagonal is nonzero.",
    "Vᵀ": "Rows are right singular vectors. For centered data these diagonalize C because XcᵀXc = VΣ²Vᵀ.",
    "Wk": "The first k loading columns define a basis. Wk Wkᵀ is the orthogonal projector.",
    "Z": "Z = Xc Wk. Each row stores k coordinates relative to the mean.",
    "X̂": "X̂ = Z Wkᵀ + μ. This reconstructs the training rows with their original coefficients.",
    "Residual": "Original minus reconstruction. Squared entries sum to the lost energy.",
    "A": "One spatial intensity matrix. Its rows are image scanlines, not independent training images.",
    "Aₖ": "Sum the first k weighted outer products. This minimizes Frobenius error at rank k.",
    "Numerical rank": "The retained nonzero spectrum uses a floating-point tolerance. Covariance loses precision on weak modes.",
    "Singular values": "Each σᵢ is the amplitude of one rank-one image term.",
    "Variance ratio": "Divide each eigenvalue by their sum. Constant data has no variance to apportion.",
    "Energy ratio": "σᵢ² divided by total squared pixel intensity in this channel.",
}


class Inspector(W.QDialog):
    def __init__(self, parent, matrices):
        super().__init__(parent)
        self.setWindowTitle("Matrix inspector")
        self.resize(1020, 540)
        self.data = matrices
        v = W.QVBoxLayout(self)
        self.pick = combo(list(matrices))
        self.shape = label("", "caption")
        v.addWidget(row(self.pick, self.shape, None, "Leading block  ·  up to 10 × 10"))
        self.note = label()
        self.note.setWordWrap(True)
        v.addWidget(self.note)
        self.text = W.QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(W.QPlainTextEdit.NoWrap)
        v.addWidget(self.text)
        self.pick.currentTextChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        name = self.pick.currentText()
        a = self.data[name]
        block, shape = a if isinstance(a, tuple) else (a, a.shape)
        self.shape.setText(" × ".join(map(str, shape)))
        self.note.setText(
            NOTES.get(
                name.split(" · ")[0],
                "Current sample after any coefficient edits or noise.",
            )
        )
        self.text.setPlainText(
            "\n".join(
                " ".join(f"{v:11.5g}" for v in r)
                for r in np.atleast_2d(block)[:10, :10]
            )
        )


class Benchmarks(W.QDialog):
    def __init__(self, parent, rows):
        super().__init__(parent)
        self.setWindowTitle("Algorithm comparison")
        self.resize(1150, 720)
        self.rows = rows
        v = W.QVBoxLayout(self)
        self.family = combo(["Single image"])
        if any(r["method"] == "Thin SVD" for r in rows) and self.family.count() == 1:
            self.family.addItem("Dataset")
        self.metric = combo(
            [
                "RMSE",
                "PSNR",
                "SSIM",
                "MSE",
                "retained",
                "ms",
                "bytes",
                "ratio",
                "model_bytes",
                "PNG",
            ]
        )
        v.addWidget(
            row(
                self.family,
                self.metric,
                None,
                button("Export all CSV", self.export, True),
            )
        )
        self.plot = graph("Retained dimensions", "RMSE")
        self.plot.addLegend()
        v.addWidget(self.plot, 1)
        self.table = W.QTableWidget()
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        v.addWidget(self.table, 1)
        note = label(
            "Time includes fit and reconstruction. Model bytes count cached arrays. Bytes include NPZ metadata. PNG is the encoded output size. Both ratios use uncompressed input. Retained means pixel energy for SVD and centered variance for PCA."
        )
        note.setWordWrap(True)
        v.addWidget(note)
        for w in (self.family, self.metric):
            w.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def refresh(self):
        self.plot.clear()
        key = self.metric.currentText()
        self.plot.setLabel("left", key)
        methods = [["Image SVD", "Randomized SVD"], ["Thin SVD", "Covariance"]][
            self.family.currentIndex()
        ]
        data = [r for r in self.rows if r["method"] in methods]
        for color, m in zip(COLORS, methods):
            pts = [
                (r["k"], r[key])
                for r in data
                if r["method"] == m and np.isfinite(r[key])
            ]
            if pts:
                self.plot.plot(
                    *zip(*pts),
                    pen=pg.mkPen(color, width=2),
                    symbol="o",
                    symbolSize=6,
                    symbolBrush=color,
                    name=m,
                )
        keys = list(data[0])
        self.table.setColumnCount(len(keys))
        self.table.setHorizontalHeaderLabels(keys)
        self.table.setRowCount(len(data))
        for i, r in enumerate(data):
            for j, val in enumerate(r.values()):
                self.table.setItem(
                    i,
                    j,
                    W.QTableWidgetItem(
                        f"{val:.6g}" if isinstance(val, float) else str(val)
                    ),
                )
        self.table.resizeColumnsToContents()
        self.plot.enableAutoRange()

    def export(self):
        path = W.QFileDialog.getSaveFileName(
            self, "Save experiments", "experiments.csv", "CSV (*.csv)"
        )[0]
        if path:
            write_csv(path, self.rows)
