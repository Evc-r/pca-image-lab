"""Interactive principal-axis geometry and rotatable 3D score projection."""

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets as W

from algebra import PCA, cloud, project
from widgets import (
    BLUE,
    COLORS,
    ORANGE,
    TEAL,
    Inspector,
    button,
    card,
    combo,
    graph,
    label,
    row,
    slider,
)


class Scores(W.QWidget):
    def __init__(self):
        super().__init__()
        v = W.QVBoxLayout(self)
        self.plot = graph("PC 1", "PC 2")
        self.plot.addLegend()
        self.dim = combo(["2D", "3D"])
        self.yaw = slider(-180, 180, 30)
        self.pitch = slider(-90, 90, 24)
        self.controls = row("Yaw", self.yaw, "Pitch", self.pitch)
        v.addWidget(row(self.dim, self.controls, None))
        v.addWidget(self.plot)
        self.dim.currentIndexChanged.connect(self.draw)
        self.yaw.valueChanged.connect(self.draw)
        self.pitch.valueChanged.connect(self.draw)
        self.points = None

    def set_data(self, study, index):
        self.points = np.zeros((len(study.data), 3))
        Z = study.pca.encode(study.X, 3)
        self.points[:, : Z.shape[1]] = Z
        self.labels = np.array(study.labels)
        self.index = index
        self.draw()

    def draw(self):
        if self.points is None:
            return
        view3 = bool(self.dim.currentIndex())
        self.controls.setVisible(view3)
        a, b = np.deg2rad([self.yaw.value(), self.pitch.value()])
        c, s = np.cos(a), np.sin(a)
        axes = (
            np.array([[c, -s * np.sin(b)], [s, c * np.sin(b)], [0, np.cos(b)]])
            if view3
            else np.eye(3)[:, :2]
        )
        xy = self.points @ axes
        g = self.plot
        g.clear()
        g.setLabel("bottom", "Projected horizontal" if view3 else "PC 1")
        g.setLabel("left", "Projected vertical" if view3 else "PC 2")
        if view3:
            for i, p in enumerate(axes * max(0.01, np.max(abs(xy)) * 0.7)):
                g.plot([0, p[0]], [0, p[1]], pen=COLORS[i])
                text = pg.TextItem(f"PC {i + 1}", color=COLORS[i])
                text.setPos(*p)
                g.addItem(text)
        for i, name in enumerate(np.unique(self.labels)):
            g.plot(
                *xy[self.labels == name].T,
                pen=None,
                symbol="o",
                symbolSize=7,
                symbolBrush=COLORS[i % len(COLORS)],
                symbolPen=None,
                name=str(name),
            )
        g.plot(
            *xy[[self.index]].T,
            pen=None,
            symbol="o",
            symbolSize=13,
            symbolBrush=None,
            symbolPen=pg.mkPen("#162233", width=2),
        )
        g.enableAutoRange()


class Geometry(W.QWidget):
    def __init__(self):
        super().__init__()
        layout = W.QHBoxLayout(self)
        panel, v = card()
        panel.setFixedWidth(324)
        layout.addWidget(panel)
        self.plot = graph("Feature 1", "Feature 2")
        self.plot.setAspectLocked()
        layout.addWidget(self.plot, 1)
        self.kind = combo(["Gaussian", "Uniform", "Two clusters"])
        v.addWidget(self.kind)
        self.controls = {}
        self.values = {}
        for text, lo, hi, val in [
            ("Samples", 20, 500, 120),
            ("Seed", 0, 999, 42),
            ("Orientation °", -90, 90, 32),
            ("Major spread × 0.1", 1, 45, 23),
            ("Minor spread × 0.1", 0, 25, 7),
            ("Axis offset °", -90, 90, 0),
        ]:
            control = slider(lo, hi, val)
            self.controls[text] = control
            self.values[text] = label()
            v.addWidget(row(text, None, self.values[text]))
            v.addWidget(control)
        self.center = W.QCheckBox("Subtract the mean")
        self.lines = W.QCheckBox("Project and show residuals")
        self.lines.setChecked(True)
        v.addWidget(self.center)
        v.addWidget(self.lines)
        self.stats = label("", "caption")
        v.addWidget(self.stats)
        note = label(
            "Blue and green axes span ±2 standard deviations. The ellipse is their contour. Rotate the orange line away from PC 1. The sum of projected variance and residual variance stays fixed."
        )
        note.setWordWrap(True)
        v.addWidget(note)
        v.addWidget(
            button("Align to PC 1", lambda: self.controls["Axis offset °"].setValue(0))
        )
        v.addWidget(
            button(
                "Inspect matrices",
                lambda: Inspector(self, self.model.inspect(self.X, 1)).exec(),
            )
        )
        v.addStretch()
        self.kind.currentIndexChanged.connect(self.draw)
        for widget in self.controls.values():
            widget.valueChanged.connect(self.draw)
        for widget in (self.center, self.lines):
            widget.toggled.connect(self.draw)
        self.draw()

    def draw(self):
        for key, widget in self.controls.items():
            self.values[key].setText(str(widget.value()))
        n, seed, angle, a, b, offset = [w.value() for w in self.controls.values()]
        self.X = cloud(seed, angle, a / 10, b / 10, self.kind.currentText(), n)
        self.model = P = PCA.fit(self.X, "Covariance")
        D = self.X - P.mean
        origin = np.zeros(2) if self.center.isChecked() else P.mean
        direction = P.W[:, 0]
        theta = np.arctan2(direction[1], direction[0]) + np.deg2rad(offset)
        axis = np.array([np.cos(theta), np.sin(theta)])
        Y = project(D, axis)
        g = self.plot
        g.clear()

        def line(points, color, width=1):
            g.plot(*points.T, pen=pg.mkPen(color, width=width))

        def dots(points, color, size):
            g.plot(
                *points.T,
                pen=None,
                symbol="o",
                symbolBrush=color,
                symbolPen=None,
                symbolSize=size,
            )

        if self.lines.isChecked():
            pairs = np.stack((D, Y), axis=1).reshape(-1, 2) + origin
            g.plot(*pairs.T, connect="pairs", pen="#c7d2e2")
            line(origin + np.outer([-1, 1], axis) * np.max(abs(D @ axis)), ORANGE, 2)
            dots(Y + origin, ORANGE, 4)
        dots(D + origin, "#477dbba0", 7)
        t = np.linspace(0, 2 * np.pi, 160)
        axes = P.W * (2 * np.sqrt(P.eigenvalues))
        line(
            origin + np.column_stack((np.cos(t), np.sin(t)))[:, : len(P.s)] @ axes.T,
            TEAL,
            1.6,
        )
        for col, color in zip(axes.T, [BLUE, TEAL]):
            line(origin + np.outer([-1, 1], col), color, 3)
        dots(origin[None], "#182b43", 12)
        retained = np.sum(Y**2) / (n - 1)
        loss = np.sum((D - Y) ** 2)
        self.stats.setText(
            f"Mean   ({origin[0]:.2f}, {origin[1]:.2f})\nProjected variance   {retained:.3f}\nResidual sum of squares   {loss:.3f}\nMinimum   {np.sum(P.s[1:] ** 2):.3f}"
        )
        g.enableAutoRange()
