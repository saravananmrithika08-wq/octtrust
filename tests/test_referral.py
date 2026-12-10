"""Tests for octtrust.referral."""

import json
from pathlib import Path

import numpy as np
import pytest

from octtrust.referral import (
    PROVENANCE_NOTE,
    analyze_referral,
    compute_risk_coverage_curve,
    compute_uncertainty_scores,
    cross_fit_referral_threshold,
    evaluate_agreement_only,
    evaluate_fixed_referral_rates,
    plot_risk_coverage_curves,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_compute_uncertainty_scores_exact_values() -> None:
    cnn_probs = np.array([[0.8, 0.2, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    hyb_probs = np.array([[0.7, 0.2, 0.1], [0.5, 0.5, 0.0]], dtype=np.float64)
    cnn_pred = np.array([0, 0], dtype=np.int64)
    hyb_pred = np.array([0, 1], dtype=np.int64)

    res = compute_uncertainty_scores(cnn_probs, hyb_probs, cnn_pred, hyb_pred)
    assert res["cnn"]["one_minus_max_prob"] == pytest.approx([0.2, 0.0], abs=1e-12)
    assert res["cnn"]["one_minus_margin"] == pytest.approx([0.4, 0.0], abs=1e-12)
    expected_ent_0 = -(0.8 * np.log(0.8) + 0.2 * np.log(0.2))
    assert res["cnn"]["entropy"] == pytest.approx([expected_ent_0, 0.0], abs=1e-12)
    assert np.array_equal(res["cnn"]["model_disagreement"], np.array([0.0, 1.0]))
    assert np.array_equal(res["hybrid"]["model_disagreement"], np.array([0.0, 1.0]))

    with pytest.raises(ValueError, match="matching shape"):
        compute_uncertainty_scores(cnn_probs, hyb_probs[:, :2], cnn_pred, hyb_pred)


def test_risk_coverage_curve_monotonicity_ties_and_aurc() -> None:
    # 4 samples: errors are the 2 most unsure samples -> ideal ranking gives lower AURC
    # than reversed ranking where errors are the 2 most confident samples.
    correct = np.array([True, True, False, False], dtype=bool)
    good_scores = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    bad_scores = np.array([0.9, 0.8, 0.2, 0.1], dtype=np.float64)

    good_curve = compute_risk_coverage_curve(correct, good_scores)
    bad_curve = compute_risk_coverage_curve(correct, bad_scores)
    assert len(good_curve["coverages"]) == 4
    assert np.all(np.diff(good_curve["coverages"]) > 0)
    assert good_curve["coverages"][-1] == pytest.approx(1.0, abs=1e-12)
    assert good_curve["aurc"] < bad_curve["aurc"]

    # Tie-averaging check: 4 items all tied at 0.5 with 1 error -> flat risk = 0.25 everywhere.
    tied_curve = compute_risk_coverage_curve(
        np.array([False, True, True, True]), np.array([0.5, 0.5, 0.5, 0.5])
    )
    assert np.allclose(tied_curve["risks"], 0.25, atol=1e-12)
    assert tied_curve["aurc"] == pytest.approx(0.25, abs=1e-12)


def test_fixed_referral_rates_and_agreement_only() -> None:
    y_true = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    cnn_pred = np.array([0, 0, 1, 0, 2], dtype=np.int64)
    hyb_pred = np.array([0, 0, 1, 1, 0], dtype=np.int64)
    scores = np.array([0.1, 0.2, 0.3, 0.9, 0.4], dtype=np.float64)

    fixed = evaluate_fixed_referral_rates(cnn_pred == y_true, scores, rates=(0.0, 0.2))
    assert fixed[0]["kept_count"] == 5
    assert fixed[0]["kept_accuracy"] == pytest.approx(0.8, abs=1e-12)
    assert fixed[1]["referred_count"] == 1
    assert fixed[1]["kept_count"] == 4
    assert fixed[1]["kept_accuracy"] == pytest.approx(1.0, abs=1e-12)

    agr = evaluate_agreement_only(y_true, cnn_pred, hyb_pred)
    assert agr["kept_count"] == 3
    assert agr["referred_count"] == 2
    assert agr["kept_accuracy"] == pytest.approx(1.0, abs=1e-12)


def test_cross_fit_referral_threshold_swaps_and_labels() -> None:
    y_true = np.array([0] * 20 + [1] * 20, dtype=np.int64)
    correct = np.array([True] * 19 + [False] + [True] * 19 + [False], dtype=bool)
    uncertainty = np.array(
        [0.05] * 19 + [0.95] + [0.05] * 19 + [0.95], dtype=np.float64
    )
    res = cross_fit_referral_threshold(
        y_true, correct, uncertainty, target_referral_rate=0.05, seed=42
    )
    assert res["provenance_note"] == PROVENANCE_NOTE
    assert len(res["folds"]) == 2
    assert res["mean_eval_kept_accuracy"] == pytest.approx(1.0, abs=1e-12)
    assert res["mean_eval_referral_rate"] == pytest.approx(0.05, abs=1e-12)


def test_plot_risk_coverage_curves_creates_png(tmp_path: Path) -> None:
    curve = compute_risk_coverage_curve(
        np.array([True, True, False]), np.array([0.1, 0.2, 0.9])
    )
    out = plot_risk_coverage_curves(
        {"one_minus_max_prob": curve}, "TestModel", tmp_path / "rc.png"
    )
    assert out.is_file()
    assert out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_analyze_referral_real_bundle(tmp_path: Path) -> None:
    out_csv = tmp_path / "referral.csv"
    fig_dir = tmp_path / "figures"
    df = analyze_referral(REAL_BUNDLE, output_csv=out_csv, figures_dir=fig_dir, seed=42)
    assert out_csv.is_file()
    assert set(df["provenance_note"].unique()) == {PROVENANCE_NOTE}

    # Check 0% referral matches overall accuracy for every model/score.
    zero_ref = df[(df["record_type"] == "fixed_referral") & (df["target_referral_rate"] == 0.0)]
    assert len(zero_ref) == 8
    for _, row in zero_ref[zero_ref["model"] == "cnn"].iterrows():
        assert row["kept_accuracy"] == pytest.approx(2664 / 2797, abs=1e-12)
    for _, row in zero_ref[zero_ref["model"] == "hybrid"].iterrows():
        assert row["kept_accuracy"] == pytest.approx(2709 / 2797, abs=1e-12)

    # Check agreement-only matches Task 4 comparison.json (2684 kept, 2633/2684 accuracy).
    agr_row = df[df["record_type"] == "agreement_only"].iloc[0]
    assert int(agr_row["kept_count"]) == 2684
    assert int(agr_row["referred_count"]) == 113
    assert agr_row["kept_accuracy"] == pytest.approx(2633 / 2684, abs=1e-12)

    # Check figures exist and are non-empty PNGs.
    for fname in ("risk_coverage_cnn.png", "risk_coverage_hybrid.png"):
        fpath = fig_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 1000
