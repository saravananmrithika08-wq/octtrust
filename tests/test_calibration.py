"""Tests for octtrust.calibration."""

import json
from pathlib import Path

import numpy as np
import pytest

from octtrust.calibration import (
    analyze_calibration,
    compute_brier_score,
    compute_ece,
    compute_negative_log_likelihood,
    count_high_confidence_errors,
    evaluate_model_calibration,
    plot_confidence_histogram,
    plot_reliability_diagram,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_compute_ece_perfectly_calibrated_toy_set() -> None:
    # 10 samples at 0.80 confidence with 8/10 correct; 10 at 0.50 confidence with 5/10 correct.
    conf = np.array([0.80] * 10 + [0.50] * 10, dtype=np.float64)
    corr = np.array(([True] * 8 + [False] * 2) + ([True] * 5 + [False] * 5), dtype=bool)
    ece, bins = compute_ece(conf, corr, n_bins=15)
    assert len(bins) == 15
    assert ece == pytest.approx(0.0, abs=1e-12)


def test_compute_ece_known_overconfident_toy_set() -> None:
    # With 15 equal-width bins:
    # Bin 14 is (14/15, 1.0] = (0.9333..., 1.0]: 2 samples at 0.96, 1 correct -> acc=0.50, gap=0.46
    # Bin 11 is (11/15, 12/15] = (0.7333..., 0.80]: 2 samples at 0.76, 1 correct -> acc=0.50, gap=0.26
    # Hand-computed ECE = (2/4)*0.46 + (2/4)*0.26 = 0.23 + 0.13 = 0.36.
    conf = np.array([0.96, 0.96, 0.76, 0.76], dtype=np.float64)
    corr = np.array([True, False, True, False], dtype=bool)
    ece, bins = compute_ece(conf, corr, n_bins=15)
    assert ece == pytest.approx(0.36, abs=1e-12)
    assert bins[14]["count"] == 2
    assert bins[11]["count"] == 2

    with pytest.raises(ValueError, match="n_bins"):
        compute_ece(conf, corr, n_bins=0)
    with pytest.raises(ValueError, match="within \\[0.0, 1.0\\]"):
        compute_ece(np.array([1.2]), np.array([True]))


def test_compute_brier_and_nll_and_high_conf_errors() -> None:
    y_true = np.array([0, 1], dtype=np.int64)
    probs = np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float64)
    # Sample 0 squared error: (0.8-1)^2 + (0.2-0)^2 = 0.04 + 0.04 = 0.08
    # Sample 1 squared error: (0.1-0)^2 + (0.9-1)^2 = 0.01 + 0.01 = 0.02
    # Mean Brier = 0.05
    assert compute_brier_score(y_true, probs) == pytest.approx(0.05, abs=1e-12)
    expected_nll = -0.5 * (np.log(0.8) + np.log(0.9))
    assert compute_negative_log_likelihood(y_true, probs) == pytest.approx(
        float(expected_nll), abs=1e-12
    )

    counts = count_high_confidence_errors(
        np.array([0.995, 0.96, 0.999, 0.80]),
        np.array([False, False, True, False]),
    )
    assert counts == {"gt_0.99": 1, "gt_0.95": 2}

    with pytest.raises(ValueError, match="2D"):
        compute_brier_score(y_true, np.array([0.5, 0.5]))
    with pytest.raises(ValueError, match="eps"):
        compute_negative_log_likelihood(y_true, probs, eps=0.0)


def test_evaluate_and_plot_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1], dtype=np.int64)
    probs = np.array(
        [[0.9, 0.1], [0.02, 0.98], [0.1, 0.9], [0.005, 0.995]], dtype=np.float64
    )
    res = evaluate_model_calibration(y_true, y_pred, probs, n_bins=15)
    assert res["n_samples"] == 4
    assert res["n_correct"] == 3
    assert res["n_errors"] == 1
    assert res["errors_confidence"] == {"gt_0.99": 0, "gt_0.95": 1}

    captured_texts: list[str] = []
    import matplotlib.pyplot as plt

    orig_close = plt.close

    def _capture_and_close(fig: object = None) -> None:
        if hasattr(fig, "axes"):
            for ax in fig.axes:  # type: ignore[union-attr]
                captured_texts.extend(t.get_text() for t in ax.texts)
        orig_close(fig)  # type: ignore[arg-type]

    monkeypatch.setattr(plt, "close", _capture_and_close)
    rel_png = plot_reliability_diagram(
        res["bins"], res["ece"], "TestModel", tmp_path / "rel.png"
    )
    assert sorted(captured_texts) == ["n=2", "n=2"]
    hist_png = plot_confidence_histogram(
        np.max(probs, axis=1), y_pred == y_true, "TestModel", tmp_path / "hist.png"
    )
    assert rel_png.is_file() and rel_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert hist_png.is_file() and hist_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_analyze_calibration_real_bundle(tmp_path: Path) -> None:
    out_json = tmp_path / "calibration.json"
    fig_dir = tmp_path / "figures"
    report = analyze_calibration(
        REAL_BUNDLE, output_json=out_json, figures_dir=fig_dir, n_bins=15
    )
    assert out_json.is_file()
    decoded = json.loads(out_json.read_text(encoding="utf-8"))

    assert decoded["models"]["cnn"]["errors_confidence"]["gt_0.99"] == 5
    assert decoded["models"]["hybrid"]["errors_confidence"]["gt_0.99"] == 16
    assert decoded["models"]["cnn"]["errors_confidence"]["gt_0.95"] == 17
    assert decoded["models"]["hybrid"]["errors_confidence"]["gt_0.95"] == 28
    assert len(decoded["figures"]) == 4
    assert decoded["figures"] == {
        "reliability_cnn": "figures/reliability_cnn.png",
        "confidence_hist_cnn": "figures/confidence_hist_cnn.png",
        "reliability_hybrid": "figures/reliability_hybrid.png",
        "confidence_hist_hybrid": "figures/confidence_hist_hybrid.png",
    }
    for fig_name in (
        "reliability_cnn.png",
        "reliability_hybrid.png",
        "confidence_hist_cnn.png",
        "confidence_hist_hybrid.png",
    ):
        fpath = fig_dir / fig_name
        assert fpath.is_file()
        assert fpath.stat().st_size > 1000
    assert report["models"]["hybrid"]["brier_score"] < report["models"]["cnn"]["brier_score"]
