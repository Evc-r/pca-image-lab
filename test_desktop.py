"""Exercise real Qt widgets in the offscreen platform plugin."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import time

import numpy as np
import pytest
from PIL import Image

from main import Benchmarks, Inspector, Lab, W, application


def wait(app, w):
    deadline = time.monotonic() + 30
    while w.job or w.debounce.isActive():
        app.processEvents()
        time.sleep(0.01)
        assert time.monotonic() < deadline
    app.processEvents()
    assert w.result is not None, w.foot.text()


@pytest.fixture(scope="module")
def window():
    app = application()
    w = Lab()
    w.show()
    wait(app, w)
    yield app, w
    w.close()
    app.processEvents()


def test_compression(window, tmp_path, monkeypatch):
    app, w = window
    w.nav.setCurrentIndex(0)
    wait(app, w)
    original = w.study.image
    for k in (2, 6, 13):
        w.k.setValue(k)
    wait(app, w)
    assert w.study.image is original and w.kbox.value() == 13
    w.gray.click()
    wait(app, w)
    assert w.result["B"].ndim == 2
    w.play.click()
    deadline = time.monotonic() + 10
    while w.k.value() < 1:
        app.processEvents()
        time.sleep(0.01)
        assert time.monotonic() < deadline
    w.play.click()
    wait(app, w)
    assert w.k.value() > 0
    w.component.setValue(3)
    wait(app, w)
    for suffix, fn in [("png", w.export_image), ("csv", w.export_row)]:
        out = tmp_path / f"current.{suffix}"
        monkeypatch.setattr(
            W.QFileDialog, "getSaveFileName", lambda *a, out=out: (str(out), "")
        )
        fn()
        assert out.stat().st_size > 50
    monkeypatch.setattr(
        W.QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "current.png"), "")
    )
    w.open_file.click()
    wait(app, w)
    assert w.study.names[0] == "current.png"


def test_pca_and_faces(window, tmp_path, monkeypatch):
    app, w = window
    w.nav.setCurrentIndex(1)
    wait(app, w)
    w.tabs.setCurrentIndex(2)
    w.scores.dim.setCurrentIndex(1)
    w.scores.yaw.setValue(50)
    w.scores.pitch.setValue(-10)
    w.tabs.setCurrentIndex(3)
    original = w.result["B"]
    w.solver.setCurrentIndex(1)
    wait(app, w)
    np.testing.assert_allclose(original, w.result["B"], atol=1e-9)
    w.gray.click()
    wait(app, w)
    assert w.study.X.shape[1] == 112 * 128 * 3
    for i in range(4):
        Image.new("RGB", (16, 16), (50 * i, 0, 0)).save(tmp_path / f"{i}.png")
    monkeypatch.setattr(W.QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path))
    w.open_dir.click()
    wait(app, w)
    assert w.study.X.shape == (4, 768)
    w.nav.setCurrentIndex(2)
    wait(app, w)
    w.tabs.setCurrentIndex(1)
    w.sample_id.setCurrentIndex(2)
    wait(app, w)
    original = w.result["B"]
    w.coefficient.setValue(2)
    wait(app, w)
    assert not np.allclose(original, w.result["B"])
    w.restore()
    wait(app, w)
    np.testing.assert_allclose(original, w.result["B"])
    w.precision.setCurrentIndex(1)
    wait(app, w)
    assert w.result["storage"]["bytes"] > 0


def test_denoising_and_geometry(window):
    app, w = window
    w.nav.setCurrentIndex(3)
    wait(app, w)
    w.seed.setValue(13)
    w.noise.setCurrentIndex(1)
    w.amount.setValue(20)
    wait(app, w)
    noisy = w.study.noisy
    w.solver.setCurrentIndex(1)
    wait(app, w)
    np.testing.assert_equal(noisy, w.study.noisy)
    assert "Noisy MSE" in w.result["score"]
    w.nav.setCurrentIndex(4)
    for i in range(3):
        w.geo.kind.setCurrentIndex(i)
    w.geo.center.click()
    w.geo.lines.click()
    for ctrl in w.geo.controls.values():
        ctrl.setValue(ctrl.minimum())
    w.geo.lines.click()
    app.processEvents()
    assert len(w.geo.model.s) == 1


def test_dialogs(window, monkeypatch, tmp_path):
    app, w = window
    w.nav.setCurrentIndex(2)
    wait(app, w)
    shown = []

    def inspect(d):
        d.show()
        for i in range(d.pick.count()):
            d.pick.setCurrentIndex(i)
            assert len(d.text.toPlainText()) < 2200
        shown.append("matrix")
        d.close()

    def trials(d):
        d.show()
        for group in range(2):
            d.family.setCurrentIndex(group)
            for i in range(d.metric.count()):
                d.metric.setCurrentIndex(i)
            assert d.table.rowCount() > 0
        d.export()
        shown.append("trials")
        d.close()

    monkeypatch.setattr(Inspector, "exec", inspect)
    monkeypatch.setattr(Benchmarks, "exec", trials)
    out = tmp_path / "experiment.csv"
    monkeypatch.setattr(W.QFileDialog, "getSaveFileName", lambda *a: (str(out), ""))
    w.inspect.click()
    w.compare.click()
    wait(app, w)
    assert shown == ["matrix", "trials"] and "Randomized SVD" in out.read_text()
