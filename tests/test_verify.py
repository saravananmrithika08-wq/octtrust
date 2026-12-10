"""Tests for octtrust.verify including real-bundle verification and tamper tests."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from octtrust.load import load_model_predictions
from octtrust.verify import (
    check_argmax_predictions,
    check_manifest_hash,
    check_model_alignment,
    check_path_folder_labels,
    check_paths_in_manifest,
    check_probability_sums,
    check_saved_metrics_and_confusion_matrices,
    verify_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def _copy_real_bundle(tmp_path: Path) -> Path:
    dest = tmp_path / "bundle"
    shutil.copytree(REAL_BUNDLE, dest)
    return dest


def test_individual_checks_pass_on_real_bundle() -> None:
    manifest = json.loads((REAL_BUNDLE / "kept_manifest.json").read_text(encoding="utf-8"))
    cnn = load_model_predictions(REAL_BUNDLE / "cnn" / "predictions.csv", "cnn")
    hybrid = load_model_predictions(REAL_BUNDLE / "hybrid" / "predictions.csv", "hybrid")
    preds = {"cnn": cnn, "hybrid": hybrid}

    assert check_manifest_hash(REAL_BUNDLE)["passed"] is True
    assert check_paths_in_manifest(preds, manifest)["passed"] is True
    assert check_model_alignment(cnn, hybrid)["passed"] is True
    assert check_path_folder_labels(preds)["passed"] is True
    assert check_probability_sums(preds)["passed"] is True
    assert check_argmax_predictions(preds)["passed"] is True
    g_res = check_saved_metrics_and_confusion_matrices(REAL_BUNDLE, preds)
    assert g_res["passed"] is True
    assert g_res["models"]["cnn"]["recomputed_correct"] == 2664
    assert g_res["models"]["hybrid"]["recomputed_correct"] == 2709


def test_verify_bundle_real_writes_report(tmp_path: Path) -> None:
    out_json = tmp_path / "verification.json"
    report = verify_bundle(REAL_BUNDLE, output_path=out_json)
    assert report["overall_passed"] is True
    assert out_json.is_file()
    decoded = json.loads(out_json.read_text(encoding="utf-8"))
    assert decoded["overall_passed"] is True
    assert decoded["checks"]["g_saved_metrics_and_confusion_matrix"]["models"]["cnn"][
        "recomputed_correct"
    ] == 2664
    assert decoded["checks"]["g_saved_metrics_and_confusion_matrix"]["models"]["hybrid"][
        "recomputed_correct"
    ] == 2709


def test_tamper_change_one_true_label_fails_cli_and_checks(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    csv_path = bundle / "cnn" / "predictions.csv"
    df = pd.read_csv(csv_path)
    original = df.loc[0, "true_class"]
    df.loc[0, "true_class"] = "CNV" if original != "CNV" else "AMD"
    df.to_csv(csv_path, index=False)

    out_json = tmp_path / "v_label.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "octtrust.cli",
            "verify",
            "--bundle",
            str(bundle),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_passed"] is False
    assert report["checks"]["c_model_alignment"]["passed"] is False
    assert report["checks"]["d_path_folder_equals_true_class"]["passed"] is False


def test_tamper_change_one_predicted_label_fails_argmax_and_metrics(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    csv_path = bundle / "hybrid" / "predictions.csv"
    df = pd.read_csv(csv_path)
    original = df.loc[0, "predicted_class"]
    df.loc[0, "predicted_class"] = "NORMAL" if original != "NORMAL" else "AMD"
    df.to_csv(csv_path, index=False)

    out_json = tmp_path / "v_pred.json"
    report = verify_bundle(bundle, output_path=out_json)
    assert report["overall_passed"] is False
    assert report["checks"]["f_argmax_equals_predicted_class"]["passed"] is False
    assert report["checks"]["g_saved_metrics_and_confusion_matrix"]["passed"] is False


def test_tamper_drop_one_row_fails_cli_and_checks(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    csv_path = bundle / "hybrid" / "predictions.csv"
    df = pd.read_csv(csv_path).iloc[1:].reset_index(drop=True)
    df.to_csv(csv_path, index=False)

    out_json = tmp_path / "v_drop.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "octtrust.cli",
            "verify",
            "--bundle",
            str(bundle),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_passed"] is False
    assert report["checks"]["b_manifest_test_paths"]["passed"] is False
    assert report["checks"]["c_model_alignment"]["passed"] is False


def test_tamper_edit_one_probability_sum_fails_cli_and_checks(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    csv_path = bundle / "cnn" / "predictions.csv"
    df = pd.read_csv(csv_path)
    df.loc[0, "probability_AMD"] = float(df.loc[0, "probability_AMD"]) + 0.05
    df.to_csv(csv_path, index=False)

    out_json = tmp_path / "v_prob_sum.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "octtrust.cli",
            "verify",
            "--bundle",
            str(bundle),
            "--output",
            str(out_json),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["overall_passed"] is False
    assert report["checks"]["e_probability_sums"]["passed"] is False


def test_tamper_edit_probability_argmax_mismatch_fails(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    csv_path = bundle / "cnn" / "predictions.csv"
    df = pd.read_csv(csv_path)
    # Force row 0 probabilities to sum to 1.0 while argmax disagrees with predicted_class.
    pred_cls = str(df.loc[0, "predicted_class"])
    other_cls = "CNV" if pred_cls != "CNV" else "AMD"
    for col in [c for c in df.columns if c.startswith("probability_")]:
        df.loc[0, col] = 0.0
    df.loc[0, f"probability_{other_cls}"] = 1.0
    df.to_csv(csv_path, index=False)

    report = verify_bundle(bundle)
    assert report["overall_passed"] is False
    assert report["checks"]["e_probability_sums"]["passed"] is True
    assert report["checks"]["f_argmax_equals_predicted_class"]["passed"] is False


def test_tamper_manifest_hash_and_confusion_matrix_fail(tmp_path: Path) -> None:
    bundle = _copy_real_bundle(tmp_path)
    manifest_path = bundle / "kept_manifest.json"
    manifest_path.write_text(manifest_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    cm_path = bundle / "cnn" / "confusion_matrix.csv"
    cm_text = cm_path.read_text(encoding="utf-8").replace("349", "348", 1)
    cm_path.write_text(cm_text, encoding="utf-8")

    report = verify_bundle(bundle)
    assert report["overall_passed"] is False
    assert report["checks"]["a_manifest_sha256"]["passed"] is False
    assert report["checks"]["g_saved_metrics_and_confusion_matrix"]["passed"] is False
