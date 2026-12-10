"""Tests for octtrust.metrics."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from octtrust.metrics import (
    compute_classification_metrics,
    compute_paired_metrics_with_ci,
    generate_metrics_table,
    stratified_bootstrap_indices,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_compute_classification_metrics_matches_sklearn() -> None:
    y_true = np.array([0, 0, 1, 1, 2, 2], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 0, 0], dtype=np.int64)
    classes = ("C0", "C1", "C2")
    res = compute_classification_metrics(y_true, y_pred, classes=classes)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )
    assert res["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred), abs=1e-12)
    assert res["macro_precision"] == pytest.approx(float(np.mean(prec)), abs=1e-12)
    assert res["macro_recall"] == pytest.approx(float(np.mean(rec)), abs=1e-12)
    assert res["macro_f1"] == pytest.approx(float(np.mean(f1)), abs=1e-12)
    assert res["total_support"] == 6
    for idx, cname in enumerate(classes):
        assert res["per_class"][cname]["precision"] == pytest.approx(float(prec[idx]), abs=1e-12)
        assert res["per_class"][cname]["recall"] == pytest.approx(float(rec[idx]), abs=1e-12)
        assert res["per_class"][cname]["f1"] == pytest.approx(float(f1[idx]), abs=1e-12)
        assert res["per_class"][cname]["support"] == int(sup[idx])

    with pytest.raises(ValueError, match="non-empty"):
        compute_classification_metrics(np.array([], dtype=np.int64), np.array([], dtype=np.int64))


def test_stratified_bootstrap_indices_preserves_class_counts_and_seed() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 2], dtype=np.int64)
    idx_a = stratified_bootstrap_indices(y_true, n_bootstrap=25, seed=42)
    idx_b = stratified_bootstrap_indices(y_true, n_bootstrap=25, seed=42)
    assert idx_a.shape == (25, 6)
    assert np.array_equal(idx_a, idx_b)

    for row in idx_a:
        sampled_y = y_true[row]
        assert int(np.sum(sampled_y == 0)) == 3
        assert int(np.sum(sampled_y == 1)) == 2
        assert int(np.sum(sampled_y == 2)) == 1

    with pytest.raises(ValueError, match="n_bootstrap"):
        stratified_bootstrap_indices(y_true, n_bootstrap=0)
    with pytest.raises(ValueError, match="non-empty"):
        stratified_bootstrap_indices(np.array([], dtype=np.int64), n_bootstrap=5)


def test_paired_bootstrap_on_handmade_example() -> None:
    # Hand-made 4-sample dataset across 2 classes:
    # Class A (indices 0, 1): CNN gets [0, 1] (50%), Hybrid gets [0, 0] (100%).
    # Class B (indices 2, 3): CNN gets [1, 1] (100%), Hybrid gets [1, 1] (100%).
    y_true = np.array([0, 0, 1, 1], dtype=np.int64)
    cnn_pred = np.array([0, 1, 1, 1], dtype=np.int64)
    hybrid_pred = np.array([0, 0, 1, 1], dtype=np.int64)
    classes = ("A", "B")

    df = compute_paired_metrics_with_ci(
        y_true=y_true,
        cnn_pred=cnn_pred,
        hybrid_pred=hybrid_pred,
        classes=classes,
        n_bootstrap=2000,
        seed=42,
    )

    # Exact point estimates:
    # CNN accuracy = 3/4 = 0.75; Hybrid accuracy = 4/4 = 1.00; diff = +0.25.
    cnn_acc = df[(df["model"] == "cnn") & (df["metric"] == "accuracy")].iloc[0]
    hyb_acc = df[(df["model"] == "hybrid") & (df["metric"] == "accuracy")].iloc[0]
    diff_acc = df[(df["model"] == "hybrid_minus_cnn") & (df["metric"] == "accuracy")].iloc[0]

    assert cnn_acc["estimate"] == pytest.approx(0.75, abs=1e-12)
    assert hyb_acc["estimate"] == pytest.approx(1.0, abs=1e-12)
    assert diff_acc["estimate"] == pytest.approx(0.25, abs=1e-12)

    # Hybrid is 100% on every sample -> zero variance -> CI collapses to [1.0, 1.0].
    assert hyb_acc["ci_low"] == pytest.approx(1.0, abs=1e-12)
    assert hyb_acc["ci_high"] == pytest.approx(1.0, abs=1e-12)

    # Class B is always [1, 1] -> CNN recall(B) is identically 1.0 across all resamples.
    cnn_rec_b = df[
        (df["model"] == "cnn") & (df["class_name"] == "B") & (df["metric"] == "recall")
    ].iloc[0]
    assert cnn_rec_b["estimate"] == pytest.approx(1.0, abs=1e-12)
    assert cnn_rec_b["ci_low"] == pytest.approx(1.0, abs=1e-12)
    assert cnn_rec_b["ci_high"] == pytest.approx(1.0, abs=1e-12)

    # Because CNN accuracy in {0.5, 0.75, 1.0} with P(0.5)=0.25, P(0.75)=0.5, P(1.0)=0.25,
    # 2.5th and 97.5th percentiles over 2000 resamples hit [0.5, 1.0], and diff hits [0.0, 0.5].
    assert cnn_acc["ci_low"] == pytest.approx(0.5, abs=1e-12)
    assert cnn_acc["ci_high"] == pytest.approx(1.0, abs=1e-12)
    assert diff_acc["ci_low"] == pytest.approx(0.0, abs=1e-12)
    assert diff_acc["ci_high"] == pytest.approx(0.5, abs=1e-12)


def test_generate_metrics_table_matches_evaluation_complete_and_reports(tmp_path: Path) -> None:
    out_csv = tmp_path / "metrics_with_ci.csv"
    df = generate_metrics_table(REAL_BUNDLE, output_path=out_csv, n_bootstrap=2000, seed=42)
    assert out_csv.is_file()
    assert len(df) == 84  # (4 overall + 8*3 per-class) * 3 series

    eval_complete = json.loads(
        (REAL_BUNDLE / "evaluation_complete.json").read_text(encoding="utf-8")
    )

    for model_name in ("cnn", "hybrid"):
        saved_test = eval_complete["models"][model_name]["test"]
        cr = json.loads(
            (REAL_BUNDLE / model_name / "classification_report.json").read_text(
                encoding="utf-8"
            )
        )
        for metric_name in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
            row = df[
                (df["model"] == model_name)
                & (df["scope"] == "overall")
                & (df["metric"] == metric_name)
            ].iloc[0]
            assert row["estimate"] == pytest.approx(saved_test[metric_name], abs=1e-9)
            assert row["ci_low"] <= row["estimate"] <= row["ci_high"]

        for cls_name in ("AMD", "CNV", "CSR", "DME", "DR", "DRUSEN", "MH", "NORMAL"):
            for metric_name, cr_key in [
                ("precision", "precision"),
                ("recall", "recall"),
                ("f1", "f1-score"),
            ]:
                row = df[
                    (df["model"] == model_name)
                    & (df["class_name"] == cls_name)
                    & (df["metric"] == metric_name)
                ].iloc[0]
                assert row["estimate"] == pytest.approx(cr[cls_name][cr_key], abs=1e-9)
                assert row["support"] == cr[cls_name]["support"]
                assert row["ci_low"] <= row["estimate"] <= row["ci_high"]

    # Check paired difference equals hybrid - cnn everywhere.
    cnn_df = df[df["model"] == "cnn"].reset_index(drop=True)
    hyb_df = df[df["model"] == "hybrid"].reset_index(drop=True)
    diff_df = df[df["model"] == "hybrid_minus_cnn"].reset_index(drop=True)
    assert np.allclose(
        diff_df["estimate"].to_numpy(),
        hyb_df["estimate"].to_numpy() - cnn_df["estimate"].to_numpy(),
        atol=1e-12,
    )
    assert np.all(diff_df["ci_low"] <= diff_df["estimate"])
    assert np.all(diff_df["estimate"] <= diff_df["ci_high"])
