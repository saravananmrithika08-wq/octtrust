"""Tests for octtrust.load."""

from pathlib import Path

import numpy as np
import pytest

from octtrust.load import (
    CLASSES,
    encode_labels,
    load_aligned_bundle,
    load_confusion_matrix_csv,
    load_json,
    load_model_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_load_json_reads_dict_and_rejects_non_dict(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text('{"a": 1}', encoding="utf-8")
    assert load_json(good) == {"a": 1}

    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="Expected JSON object"):
        load_json(bad)


def test_load_model_predictions_sorts_and_validates_columns(tmp_path: Path) -> None:
    prob_cols = ",".join(f"probability_{c}" for c in CLASSES)
    csv_path = tmp_path / "preds.csv"
    csv_path.write_text(
        f"image_path,true_class,predicted_class,{prob_cols}\n"
        "test/CNV/b.jpg,CNV,CNV,0,1,0,0,0,0,0,0\n"
        "test/AMD/a.jpg,AMD,AMD,1,0,0,0,0,0,0,0\n",
        encoding="utf-8",
    )
    preds = load_model_predictions(csv_path, "cnn")
    assert list(preds.image_paths) == ["test/AMD/a.jpg", "test/CNV/b.jpg"]
    assert list(preds.true_classes) == ["AMD", "CNV"]
    assert preds.probabilities.shape == (2, 8)
    assert preds.probabilities[0, 0] == pytest.approx(1.0)

    bad_cols = tmp_path / "bad_cols.csv"
    bad_cols.write_text("image_path,true_class\na,AMD\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected columns"):
        load_model_predictions(bad_cols, "cnn")


def test_encode_labels_valid_and_unknown() -> None:
    encoded = encode_labels(np.array(["NORMAL", "AMD", "DRUSEN"], dtype=object))
    assert np.array_equal(encoded, np.array([7, 0, 5], dtype=np.int64))

    with pytest.raises(ValueError, match="Unknown class label"):
        encode_labels(np.array(["AMD", "BOGUS"], dtype=object))


def test_load_confusion_matrix_csv_valid_and_invalid(tmp_path: Path) -> None:
    cm_path = REAL_BUNDLE / "cnn" / "confusion_matrix.csv"
    cm = load_confusion_matrix_csv(cm_path)
    assert cm.shape == (8, 8)
    assert int(np.trace(cm)) == 2664
    assert int(cm.sum()) == 2797

    bad_cm = tmp_path / "cm.csv"
    bad_cm.write_text("actual/predicted,AMD\nAMD,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected confusion matrix header"):
        load_confusion_matrix_csv(bad_cm)


def test_load_aligned_bundle_real_and_mismatch(tmp_path: Path) -> None:
    bundle = load_aligned_bundle(REAL_BUNDLE)
    assert bundle.classes == CLASSES
    assert len(bundle.image_paths) == 2797
    assert list(bundle.image_paths) == sorted(bundle.image_paths)
    assert int(np.sum(bundle.y_true == bundle.cnn_pred)) == 2664
    assert int(np.sum(bundle.y_true == bundle.hybrid_pred)) == 2709
    assert bundle.cnn_probs.shape == (2797, 8)
    assert bundle.hybrid_probs.shape == (2797, 8)

    # Misaligned true label fails cleanly.
    prob_cols = ",".join(f"probability_{c}" for c in CLASSES)
    for model_name, truth in [("cnn", "AMD"), ("hybrid", "CNV")]:
        mdir = tmp_path / model_name
        mdir.mkdir()
        (mdir / "predictions.csv").write_text(
            f"image_path,true_class,predicted_class,{prob_cols}\n"
            f"test/AMD/a.jpg,{truth},{truth},1,0,0,0,0,0,0,0\n",
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="true_class labels do not match"):
        load_aligned_bundle(tmp_path)
