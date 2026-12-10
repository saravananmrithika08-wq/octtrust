"""Tests for octtrust.errors."""

from pathlib import Path

import numpy as np
import pytest

from octtrust.errors import (
    analyze_errors,
    build_error_catalogue,
    rank_confusion_pairs,
)
from octtrust.load import CLASS_TO_INDEX, load_confusion_matrix_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_build_error_catalogue_synthetic_and_empty() -> None:
    paths = np.array(["a.jpg", "b.jpg", "c.jpg", "d.jpg"], dtype=object)
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    cnn_pred = np.array([0, 1, 0, 1], dtype=np.int64)
    hyb_pred = np.array([0, 1, 1, 0], dtype=np.int64)
    # a: both right
    # b: both wrong (cnn conf 0.80, hyb conf 0.70)
    # c: only cnn wrong with conf 0.96 (>0.95)
    # d: only hyb wrong with conf 0.90 (<=0.95) -> excluded
    cnn_probs = np.array(
        [[0.9, 0.1], [0.2, 0.8], [0.96, 0.04], [0.1, 0.9]], dtype=np.float64
    )
    hyb_probs = np.array(
        [[0.9, 0.1], [0.3, 0.7], [0.2, 0.8], [0.9, 0.1]], dtype=np.float64
    )
    df = build_error_catalogue(
        paths, y_true, cnn_pred, hyb_pred, cnn_probs, hyb_probs, classes=("A", "B")
    )
    assert list(df["image_path"]) == ["b.jpg", "c.jpg"]
    assert int(df["both_wrong"].sum()) == 1
    assert int(df["cnn_high_conf_error_gt_0_95"].sum()) == 1
    assert int(df["hybrid_high_conf_error_gt_0_95"].sum()) == 0

    empty_df = build_error_catalogue(
        np.array(["a.jpg"], dtype=object),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([0], dtype=np.int64),
        np.array([[1.0, 0.0]], dtype=np.float64),
        np.array([[1.0, 0.0]], dtype=np.float64),
        classes=("A", "B"),
    )
    assert len(empty_df) == 0

    with pytest.raises(ValueError, match="equal length"):
        build_error_catalogue(
            paths[:2], y_true, cnn_pred, hyb_pred, cnn_probs, hyb_probs, classes=("A", "B")
        )


def test_rank_confusion_pairs_ordering_and_validation() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    y_pred = np.array([1, 1, 2, 0, 1, 2], dtype=np.int64)
    pairs = rank_confusion_pairs(y_true, y_pred, "cnn", classes=("A", "B", "C"))
    assert list(pairs["rank"]) == [1, 2, 3]
    assert pairs.iloc[0]["true_class"] == "A"
    assert pairs.iloc[0]["predicted_class"] == "B"
    assert int(pairs.iloc[0]["count"]) == 2
    assert int(pairs["count"].sum()) == 4

    no_err = rank_confusion_pairs(
        np.array([0, 1], dtype=np.int64),
        np.array([0, 1], dtype=np.int64),
        "cnn",
        classes=("A", "B"),
    )
    assert len(no_err) == 0

    with pytest.raises(ValueError, match="non-empty"):
        rank_confusion_pairs(np.array([], dtype=np.int64), np.array([], dtype=np.int64), "cnn")


def test_analyze_errors_real_bundle_matches_confusion_matrices(tmp_path: Path) -> None:
    cat_csv = tmp_path / "error_catalogue.csv"
    pairs_csv = tmp_path / "confusion_pairs.csv"
    catalogue, pairs = analyze_errors(
        REAL_BUNDLE, catalogue_output=cat_csv, pairs_output=pairs_csv
    )
    assert cat_csv.is_file()
    assert pairs_csv.is_file()

    assert int(catalogue["both_wrong"].sum()) == 57
    assert int(catalogue["cnn_high_conf_error_gt_0_95"].sum()) == 17
    assert int(catalogue["hybrid_high_conf_error_gt_0_95"].sum()) == 28
    assert int(catalogue["cnn_high_conf_error_gt_0_99"].sum()) == 5
    assert int(catalogue["hybrid_high_conf_error_gt_0_99"].sum()) == 16
    assert catalogue["image_path"].is_unique

    for model_name, expected_err in (("cnn", 133), ("hybrid", 88)):
        cm = load_confusion_matrix_csv(REAL_BUNDLE / model_name / "confusion_matrix.csv")
        sub = pairs[pairs["model"] == model_name].reset_index(drop=True)
        assert int(sub["count"].sum()) == expected_err
        # Verify strictly descending/non-increasing rank order and exact CM cell match.
        assert list(sub["count"]) == sorted(sub["count"], reverse=True)
        for _, row in sub.iterrows():
            ti = CLASS_TO_INDEX[row["true_class"]]
            pi = CLASS_TO_INDEX[row["predicted_class"]]
            assert int(row["count"]) == int(cm[ti, pi])
