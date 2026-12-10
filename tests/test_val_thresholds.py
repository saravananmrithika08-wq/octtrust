"""Tests for octtrust.val_thresholds (including strict zero-test-leakage checks)."""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd
import pytest
from scipy.special import softmax

from octtrust.val_thresholds import (
    VALIDATION_LABEL,
    analyze_validation_thresholds,
    apply_temperature_scaling,
    evaluate_temperature_scaling,
    evaluate_threshold_on_split,
    fit_referral_threshold,
    fit_temperature,
    load_aligned_val_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"
REAL_VAL_DIR = REPO_ROOT / "data" / "derived"


def test_fit_and_apply_temperature_scaling_toy_overconfident() -> None:
    rng = np.random.default_rng(7)
    n_samples = 120
    logits = rng.normal(0.0, 1.0, size=(n_samples, 4))
    true_probs = softmax(logits, axis=1)
    y_true = np.array([rng.choice(4, p=row) for row in true_probs], dtype=np.int64)

    # Make probabilities artificially overconfident (effective T = 2.5 to undo).
    overconf_probs = softmax(logits * 2.5, axis=1)
    fitted_t = fit_temperature(overconf_probs, y_true)
    assert fitted_t > 1.5

    scaled = apply_temperature_scaling(overconf_probs, fitted_t)
    assert scaled.shape == overconf_probs.shape
    assert np.allclose(scaled.sum(axis=1), 1.0, atol=1e-12)

    with pytest.raises(ValueError, match="2D"):
        fit_temperature(np.array([0.5, 0.5]), np.array([0]))
    with pytest.raises(ValueError, match="positive"):
        apply_temperature_scaling(overconf_probs, 0.0)


def test_evaluate_temperature_scaling_and_referral_helpers() -> None:
    val_probs = np.array([[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]], dtype=np.float64)
    val_y = np.array([0, 0, 1, 1], dtype=np.int64)
    test_probs = np.array([[0.85, 0.15], [0.4, 0.6], [0.1, 0.9], [0.7, 0.3]], dtype=np.float64)
    test_y = np.array([0, 1, 1, 1], dtype=np.int64)
    test_pred = np.argmax(test_probs, axis=1)

    res = evaluate_temperature_scaling(val_probs, val_y, test_probs, test_y, test_pred)
    assert res["temperature"] > 0.0
    assert "ece" in res["test_before"] and "ece" in res["test_after"]

    thr = fit_referral_threshold(np.array([0.1, 0.2, 0.3, 0.8]), 0.25)
    assert thr == pytest.approx(0.425, abs=1e-12)
    ev = evaluate_threshold_on_split(
        np.array([0.1, 0.2, 0.6, 0.9]), np.array([True, True, False, False]), thr
    )
    assert ev["kept_count"] == 2
    assert ev["referred_count"] == 2
    assert ev["kept_accuracy"] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="target_referral_rate"):
        fit_referral_threshold(np.array([0.1, 0.2]), 1.0)


def test_load_aligned_val_predictions_real_and_mismatch(tmp_path: Path) -> None:
    val_y, val_cnn_p, val_hyb_p, val_cnn_pr, val_hyb_pr = load_aligned_val_predictions(
        REAL_VAL_DIR
    )
    assert len(val_y) == 2793
    assert val_cnn_pr.shape == (2793, 8)
    assert val_hyb_pr.shape == (2793, 8)
    assert float(np.mean(val_cnn_p == val_y)) == pytest.approx(0.9556032939491587, abs=1e-12)
    assert float(np.mean(val_hyb_p == val_y)) == pytest.approx(0.9670605084138919, abs=1e-12)

    # Mismatched validation paths fail cleanly.
    shutil.copyfile(REAL_VAL_DIR / "val_predictions_cnn.csv", tmp_path / "val_predictions_cnn.csv")
    df_h = pd.read_csv(REAL_VAL_DIR / "val_predictions_hybrid.csv").iloc[1:]
    df_h.to_csv(tmp_path / "val_predictions_hybrid.csv", index=False)
    with pytest.raises(ValueError, match="image_path sequences do not match"):
        load_aligned_val_predictions(tmp_path)


def test_zero_test_data_leakage_when_test_shuffled_and_perturbed(tmp_path: Path) -> None:
    """Prove fitting T and referral thresholds never inspects any test row."""
    orig_temp, orig_ref = analyze_validation_thresholds(REAL_BUNDLE, REAL_VAL_DIR)

    # Create a bundle copy where test rows are shuffled AND test probabilities are replaced
    # with random probabilities on a different permutation.
    tampered_bundle = tmp_path / "shuffled_bundle"
    shutil.copytree(REAL_BUNDLE, tampered_bundle)
    rng = np.random.default_rng(12345)

    for model_name in ("cnn", "hybrid"):
        csv_path = tampered_bundle / model_name / "predictions.csv"
        df = pd.read_csv(csv_path)
        prob_cols = [c for c in df.columns if c.startswith("probability_")]
        # Shuffle all test rows and replace probabilities with random Dirichlet draws.
        shuffled = df.sample(frac=1.0, random_state=99).reset_index(drop=True)
        rand_probs = rng.dirichlet(np.ones(8), size=len(shuffled))
        shuffled[prob_cols] = rand_probs
        class_names = [c.removeprefix("probability_") for c in prob_cols]
        shuffled["predicted_class"] = [class_names[i] for i in np.argmax(rand_probs, axis=1)]
        shuffled.to_csv(csv_path, index=False)

    shuf_temp, shuf_ref = analyze_validation_thresholds(tampered_bundle, REAL_VAL_DIR)

    # Fitted temperatures and every single validation threshold must be bit-for-bit identical!
    assert shuf_temp["models"]["cnn"]["temperature"] == orig_temp["models"]["cnn"]["temperature"]
    assert (
        shuf_temp["models"]["hybrid"]["temperature"]
        == orig_temp["models"]["hybrid"]["temperature"]
    )
    assert list(shuf_ref["val_threshold"]) == list(orig_ref["val_threshold"])
    assert list(shuf_ref["val_realized_referral_rate"]) == list(
        orig_ref["val_realized_referral_rate"]
    )
    assert set(orig_ref["provenance_note"].unique()) == {VALIDATION_LABEL}
    assert len(orig_ref) == 24  # 2 models * 4 scores * 3 rates (2%, 5%, 10%)
