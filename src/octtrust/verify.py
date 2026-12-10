"""Verification checks for saved OCT evaluation bundles."""

import json
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix

from octtrust.integrity import compute_sha256
from octtrust.load import (
    CLASSES,
    ModelPredictions,
    encode_labels,
    load_confusion_matrix_csv,
    load_json,
    load_model_predictions,
)

EXPECTED_TEST_COUNT = 2797


def check_manifest_hash(bundle_dir: Path) -> dict[str, Any]:
    """Check (a): ``kept_manifest.json`` SHA-256 equals ``evaluation_complete.json``."""
    actual_sha256 = compute_sha256(bundle_dir / "kept_manifest.json")
    eval_complete = load_json(bundle_dir / "evaluation_complete.json")
    expected_sha256 = eval_complete.get("dataset_manifest_sha256")
    cnn_summary = load_json(bundle_dir / "cnn" / "evaluation_summary.json")
    hybrid_summary = load_json(bundle_dir / "hybrid" / "evaluation_summary.json")
    summary_hashes_match = (
        cnn_summary.get("dataset_manifest_sha256") == expected_sha256
        and hybrid_summary.get("dataset_manifest_sha256") == expected_sha256
    )
    passed = (
        isinstance(expected_sha256, str)
        and actual_sha256 == expected_sha256
        and summary_hashes_match
    )
    return {
        "passed": passed,
        "actual_manifest_sha256": actual_sha256,
        "expected_manifest_sha256": expected_sha256,
        "summary_hashes_match": summary_hashes_match,
    }


def check_paths_in_manifest(
    predictions_by_model: dict[str, ModelPredictions],
    manifest: dict[str, Any],
    expected_count: int = EXPECTED_TEST_COUNT,
) -> dict[str, Any]:
    """Check (b): each model has 2,797 unique paths all present under ``test/``."""
    manifest_test_paths = {
        path for path in manifest if isinstance(path, str) and path.startswith("test/")
    }
    model_details: dict[str, Any] = {}
    all_passed = True

    for name, preds in predictions_by_model.items():
        path_list = list(preds.image_paths)
        path_set = set(path_list)
        not_in_test = sorted(path_set - manifest_test_paths)
        missing_from_csv = sorted(manifest_test_paths - path_set)
        model_passed = (
            len(path_list) == expected_count
            and len(path_set) == expected_count
            and len(not_in_test) == 0
            and len(missing_from_csv) == 0
        )
        all_passed = all_passed and model_passed
        model_details[name] = {
            "passed": model_passed,
            "row_count": len(path_list),
            "unique_path_count": len(path_set),
            "paths_not_in_manifest_test_count": len(not_in_test),
            "manifest_test_paths_missing_count": len(missing_from_csv),
        }

    return {
        "passed": all_passed,
        "expected_count": expected_count,
        "manifest_test_count": len(manifest_test_paths),
        "models": model_details,
    }


def check_model_alignment(
    cnn: ModelPredictions, hybrid: ModelPredictions
) -> dict[str, Any]:
    """Check (c): both models share identical path sets, true labels, and valid classes."""
    cnn_set = set(cnn.image_paths)
    hybrid_set = set(hybrid.image_paths)
    same_path_set = cnn_set == hybrid_set
    same_sorted_paths = bool(np.array_equal(cnn.image_paths, hybrid.image_paths))

    cnn_truth_map = dict(zip(cnn.image_paths, cnn.true_classes, strict=True))
    hybrid_truth_map = dict(zip(hybrid.image_paths, hybrid.true_classes, strict=True))
    common_paths = sorted(cnn_set & hybrid_set)
    label_mismatches = [
        path for path in common_paths if cnn_truth_map[path] != hybrid_truth_map[path]
    ]
    same_true_labels = same_path_set and len(label_mismatches) == 0

    valid_set = set(CLASSES)
    unknown_labels = {
        "cnn_true": sorted(set(cnn.true_classes) - valid_set),
        "cnn_pred": sorted(set(cnn.predicted_classes) - valid_set),
        "hybrid_true": sorted(set(hybrid.true_classes) - valid_set),
        "hybrid_pred": sorted(set(hybrid.predicted_classes) - valid_set),
    }
    no_unknown_labels = all(len(v) == 0 for v in unknown_labels.values())

    passed = (
        same_path_set
        and same_sorted_paths
        and same_true_labels
        and no_unknown_labels
    )
    return {
        "passed": passed,
        "same_path_set": same_path_set,
        "same_sorted_paths": same_sorted_paths,
        "same_true_labels": same_true_labels,
        "true_label_mismatch_count": len(label_mismatches),
        "unknown_labels": unknown_labels,
    }


def check_path_folder_labels(
    predictions_by_model: dict[str, ModelPredictions],
) -> dict[str, Any]:
    """Check (d): the class folder in ``image_path`` equals ``true_class``."""
    model_details: dict[str, Any] = {}
    all_passed = True

    for name, preds in predictions_by_model.items():
        mismatches: list[dict[str, str]] = []
        for path, true_cls in zip(preds.image_paths, preds.true_classes, strict=True):
            parts = PurePosixPath(path).parts
            folder_cls = parts[1] if len(parts) == 3 else ""
            if folder_cls != true_cls:
                mismatches.append(
                    {
                        "image_path": str(path),
                        "folder_class": folder_cls,
                        "true_class": str(true_cls),
                    }
                )
        model_passed = len(mismatches) == 0
        all_passed = all_passed and model_passed
        model_details[name] = {
            "passed": model_passed,
            "mismatch_count": len(mismatches),
            "sample_mismatches": mismatches[:5],
        }

    return {"passed": all_passed, "models": model_details}


def check_probability_sums(
    predictions_by_model: dict[str, ModelPredictions], atol: float = 1e-5
) -> dict[str, Any]:
    """Check (e): probabilities are finite, in [0, 1], and sum to 1 within ``atol``."""
    model_details: dict[str, Any] = {}
    all_passed = True

    for name, preds in predictions_by_model.items():
        probs = preds.probabilities
        non_finite = int(np.sum(~np.isfinite(probs)))
        out_of_bounds = int(np.sum((probs < 0.0) | (probs > 1.0)))
        row_sums = probs.sum(axis=1)
        abs_errors = np.abs(row_sums - 1.0)
        bad_rows = int(np.sum(~np.isfinite(abs_errors) | (abs_errors > atol)))
        max_err = (
            float(np.nanmax(abs_errors)) if len(abs_errors) and non_finite == 0 else float("nan")
        )
        model_passed = non_finite == 0 and out_of_bounds == 0 and bad_rows == 0
        all_passed = all_passed and model_passed
        model_details[name] = {
            "passed": model_passed,
            "non_finite_count": non_finite,
            "out_of_bounds_count": out_of_bounds,
            "sum_mismatch_count": bad_rows,
            "max_abs_sum_error": max_err if np.isfinite(max_err) else None,
        }

    return {"passed": all_passed, "tolerance": atol, "models": model_details}


def check_argmax_predictions(
    predictions_by_model: dict[str, ModelPredictions],
) -> dict[str, Any]:
    """Check (f): argmax of probabilities equals ``predicted_class`` on every row."""
    model_details: dict[str, Any] = {}
    all_passed = True

    for name, preds in predictions_by_model.items():
        argmax_indices = np.argmax(preds.probabilities, axis=1)
        mismatches: list[dict[str, str]] = []
        for idx, (path, pred_cls, argmax_idx) in enumerate(
            zip(preds.image_paths, preds.predicted_classes, argmax_indices, strict=True)
        ):
            argmax_cls = CLASSES[int(argmax_idx)]
            if argmax_cls != pred_cls:
                mismatches.append(
                    {
                        "row_index": str(idx),
                        "image_path": str(path),
                        "predicted_class": str(pred_cls),
                        "argmax_class": argmax_cls,
                    }
                )
        model_passed = len(mismatches) == 0
        all_passed = all_passed and model_passed
        model_details[name] = {
            "passed": model_passed,
            "mismatch_count": len(mismatches),
            "sample_mismatches": mismatches[:5],
        }

    return {"passed": all_passed, "models": model_details}


def check_saved_metrics_and_confusion_matrices(
    bundle_dir: Path, predictions_by_model: dict[str, ModelPredictions]
) -> dict[str, Any]:
    """Check (g): recomputed counts and confusion matrices match saved files."""
    model_details: dict[str, Any] = {}
    all_passed = True
    eval_complete = load_json(bundle_dir / "evaluation_complete.json")

    for name, preds in predictions_by_model.items():
        summary = load_json(bundle_dir / name / "evaluation_summary.json")
        test_summary = summary.get("test", {})
        complete_test = eval_complete.get("models", {}).get(name, {}).get("test", {})
        saved_cm = load_confusion_matrix_csv(bundle_dir / name / "confusion_matrix.csv")

        try:
            y_true = encode_labels(preds.true_classes)
            y_pred = encode_labels(preds.predicted_classes)
        except ValueError as exc:
            all_passed = False
            model_details[name] = {
                "passed": False,
                "error": str(exc),
            }
            continue

        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASSES))))
        correct = int(np.sum(y_true == y_pred))
        total = int(len(y_true))
        errors = total - correct
        accuracy = correct / total if total else 0.0

        cm_match = bool(np.array_equal(cm, saved_cm))
        summary_match = (
            test_summary.get("test_images") == total
            and test_summary.get("correct_predictions") == correct
            and test_summary.get("errors") == errors
            and bool(np.isclose(float(test_summary.get("accuracy", -1.0)), accuracy, atol=1e-12))
            and complete_test.get("correct_predictions") == correct
            and complete_test.get("test_images") == total
        )
        model_passed = cm_match and summary_match
        all_passed = all_passed and model_passed
        model_details[name] = {
            "passed": model_passed,
            "test_images": total,
            "recomputed_correct": correct,
            "saved_correct": test_summary.get("correct_predictions"),
            "recomputed_errors": errors,
            "recomputed_accuracy": accuracy,
            "confusion_matrix_match": cm_match,
            "summary_match": summary_match,
        }

    return {"passed": all_passed, "models": model_details}


def verify_bundle(
    bundle_dir: Path, output_path: Path | None = None
) -> dict[str, Any]:
    """Run checks (a)-(g) on ``bundle_dir`` and optionally write JSON report."""
    resolved = bundle_dir.resolve()
    manifest = load_json(resolved / "kept_manifest.json")
    cnn = load_model_predictions(resolved / "cnn" / "predictions.csv", "cnn")
    hybrid = load_model_predictions(resolved / "hybrid" / "predictions.csv", "hybrid")
    predictions_by_model = {"cnn": cnn, "hybrid": hybrid}

    checks = {
        "a_manifest_sha256": check_manifest_hash(resolved),
        "b_manifest_test_paths": check_paths_in_manifest(predictions_by_model, manifest),
        "c_model_alignment": check_model_alignment(cnn, hybrid),
        "d_path_folder_equals_true_class": check_path_folder_labels(predictions_by_model),
        "e_probability_sums": check_probability_sums(predictions_by_model),
        "f_argmax_equals_predicted_class": check_argmax_predictions(predictions_by_model),
        "g_saved_metrics_and_confusion_matrix": check_saved_metrics_and_confusion_matrices(
            resolved, predictions_by_model
        ),
    }

    report: dict[str, Any] = {
        "bundle_dir": resolved.name,
        "classes": list(CLASSES),
        "overall_passed": all(bool(item["passed"]) for item in checks.values()),
        "checks": checks,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    return report
