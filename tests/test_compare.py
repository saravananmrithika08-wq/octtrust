"""Tests for octtrust.compare."""

import json
from pathlib import Path

import numpy as np
import pytest

from octtrust.compare import (
    compare_models,
    compute_agreement_table,
    compute_disagreement_stats,
    exact_mcnemar_test,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_compute_agreement_table_and_validation() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    cnn_pred = np.array([0, 0, 2, 1, 0, 0], dtype=np.int64)
    hyb_pred = np.array([0, 2, 1, 2, 0, 1], dtype=np.int64)
    # Sample 0: both correct (0, 0)
    # Sample 1: only CNN correct (0, 2)
    # Sample 2: only Hybrid correct (2, 1)
    # Sample 3: only CNN correct (1, 2)
    # Sample 4: both wrong same prediction (0, 0)
    # Sample 5: both wrong different prediction (0, 1)
    res = compute_agreement_table(y_true, cnn_pred, hyb_pred)
    assert res == {
        "total": 6,
        "both_correct": 1,
        "only_cnn_correct": 2,
        "only_hybrid_correct": 1,
        "both_wrong": 2,
        "both_wrong_same_prediction": 1,
        "both_wrong_different_prediction": 1,
    }

    with pytest.raises(ValueError, match="non-empty"):
        compute_agreement_table(
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
            np.array([], dtype=np.int64),
        )


def test_exact_mcnemar_test_textbook_examples_and_validation() -> None:
    # Textbook exact binomial McNemar example: b=1, c=10 (n=11 discordant pairs)
    # Two-sided exact p-value = 2 * (C(11,0) + C(11,1)) / 2^11 = 24 / 2048 = 0.01171875.
    res = exact_mcnemar_test(1, 10)
    assert res["discordant_total"] == 11
    assert res["hybrid_over_cnn_discordant_ratio"] == pytest.approx(10.0, abs=1e-12)
    assert res["p_value"] == pytest.approx(24.0 / 2048.0, abs=1e-12)

    # Symmetry check: swapping discordant counts gives identical two-sided p-value.
    res_swapped = exact_mcnemar_test(10, 1)
    assert res_swapped["p_value"] == pytest.approx(res["p_value"], abs=1e-12)

    # Zero discordant pairs -> p_value == 1.0, ratio is None.
    res_zero = exact_mcnemar_test(0, 0)
    assert res_zero["discordant_total"] == 0
    assert res_zero["hybrid_over_cnn_discordant_ratio"] is None
    assert res_zero["p_value"] == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="non-negative"):
        exact_mcnemar_test(-1, 5)


def test_compute_disagreement_stats_handmade() -> None:
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    cnn_pred = np.array([0, 1, 1, 0], dtype=np.int64)
    hyb_pred = np.array([0, 1, 0, 1], dtype=np.int64)
    # Agree on indices 0 (right) and 1 (both wrong) -> acc_when_agree = 0.5.
    # Disagree on indices 2 (CNN right) and 3 (Hybrid right).
    stats = compute_disagreement_stats(y_true, cnn_pred, hyb_pred, classes=("A", "B"))
    assert stats["total"] == 4
    assert stats["agreements"] == 2
    assert stats["disagreements"] == 2
    assert stats["correct_when_agree"] == 1
    assert stats["accuracy_when_agree"] == pytest.approx(0.5, abs=1e-12)
    assert stats["cnn_accuracy_when_disagree"] == pytest.approx(0.5, abs=1e-12)
    assert stats["hybrid_accuracy_when_disagree"] == pytest.approx(0.5, abs=1e-12)
    assert stats["per_class"]["A"]["agreements"] == 2
    assert stats["per_class"]["B"]["disagreements"] == 2

    with pytest.raises(ValueError, match="non-empty"):
        compute_disagreement_stats(
            np.array([0], dtype=np.int64),
            np.array([0, 1], dtype=np.int64),
            np.array([0], dtype=np.int64),
        )


def test_compare_models_real_bundle(tmp_path: Path) -> None:
    out_json = tmp_path / "comparison.json"
    report = compare_models(REAL_BUNDLE, output_path=out_json)
    assert out_json.is_file()
    decoded = json.loads(out_json.read_text(encoding="utf-8"))

    agr = decoded["agreement_table"]
    assert agr["total"] == 2797
    assert agr["both_correct"] == 2633
    assert agr["only_cnn_correct"] == 31
    assert agr["only_hybrid_correct"] == 76
    assert agr["both_wrong"] == 57
    assert agr["both_wrong_same_prediction"] + agr["both_wrong_different_prediction"] == 57

    dis = decoded["disagreement_stats"]
    assert dis["disagreements"] == 113
    assert dis["agreements"] == 2797 - 113
    assert dis["correct_when_agree"] == 2633
    assert dis["accuracy_when_agree"] == pytest.approx(2633 / (2797 - 113), abs=1e-12)

    mcn = decoded["mcnemar_exact"]
    assert mcn["discordant_total"] == 107
    assert mcn["p_value"] < 1e-4
    assert report["mcnemar_exact"]["p_value"] == pytest.approx(mcn["p_value"], abs=1e-15)
