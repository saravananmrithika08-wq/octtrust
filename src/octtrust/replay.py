"""Optional TensorFlow replay verification against saved checkpoints and OCT splits."""

import csv
import importlib
import json
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from octtrust.integrity import compute_sha256
from octtrust.load import CLASSES, load_json, load_model_predictions

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
)
IMAGE_SIZE: tuple[int, int] = (224, 224)
BATCH_SIZE: int = 16
EXPECTED_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "cnn": {"model_name": "OCT_CNN_Only", "parameters": 238888},
    "hybrid": {"model_name": "OCT_CNN_Transformer", "parameters": 521768},
}


def _import_tensorflow() -> tuple[Any, Any]:
    """Lazily import TensorFlow and Keras only when replay inference runs."""
    try:
        tf = importlib.import_module("tensorflow")
        keras = importlib.import_module("tensorflow.keras")
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for 'octtrust replay'. "
            "Install the optional replay extra with: pip install -e '.[replay]'"
        ) from exc
    return tf, keras


def verify_checkpoint_hashes(
    cnn_checkpoint: Path,
    hybrid_checkpoint: Path,
    eval_complete: dict[str, Any],
) -> dict[str, Any]:
    """Verify CNN and Hybrid ``.keras`` checkpoint SHA-256 digests against metadata."""
    checkpoints = {"cnn": cnn_checkpoint, "hybrid": hybrid_checkpoint}
    details: dict[str, Any] = {}

    for model_key, ckpt_path in checkpoints.items():
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing {model_key} checkpoint: {ckpt_path}")
        expected = eval_complete.get("models", {}).get(model_key, {}).get("checkpoint_sha256")
        if not isinstance(expected, str):
            raise ValueError(f"Missing expected checkpoint_sha256 for {model_key}")
        actual = compute_sha256(ckpt_path)
        if actual != expected:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch for {model_key}: "
                f"actual={actual} != expected={expected}"
            )
        details[model_key] = {
            "passed": True,
            "checkpoint_name": ckpt_path.name,
            "sha256": actual,
        }

    return {"passed": True, "models": details}


def verify_dataset_splits_against_manifest(
    dataset_dir: Path,
    manifest: dict[str, Any],
    splits: tuple[str, ...] = ("val", "test"),
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """Hash every image in ``splits`` and verify exact membership against ``kept_manifest.json``."""
    resolved_data = dataset_dir.resolve()
    if not resolved_data.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {resolved_data}")

    expected_split_hashes: dict[str, str] = {
        path: digest
        for path, digest in manifest.items()
        if isinstance(path, str) and any(path.startswith(f"{sp}/") for sp in splits)
    }

    actual_hashes: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    expected_classes = sorted(classes)

    for split in splits:
        split_dir = resolved_data / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {split_dir}")
        found_classes = sorted(p.name for p in split_dir.iterdir() if p.is_dir())
        if found_classes != expected_classes:
            raise ValueError(
                f"Unexpected class folders in {split_dir}: {found_classes} != {expected_classes}"
            )
        count = 0
        for cls_name in classes:
            cls_dir = split_dir / cls_name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in IMAGE_EXTENSIONS:
                    rel = img_path.relative_to(resolved_data).as_posix()
                    actual_hashes[rel] = compute_sha256(img_path)
                    count += 1
        split_counts[split] = count

    missing = sorted(set(expected_split_hashes) - set(actual_hashes))
    extra = sorted(set(actual_hashes) - set(expected_split_hashes))
    changed = sorted(
        path
        for path in (set(expected_split_hashes) & set(actual_hashes))
        if expected_split_hashes[path] != actual_hashes[path]
    )
    if missing or extra or changed:
        raise ValueError(
            "Dataset image hashes do not match kept_manifest.json "
            f"(missing={len(missing)}, extra={len(extra)}, changed={len(changed)})."
        )

    return {
        "passed": True,
        "verified_images": len(actual_hashes),
        "split_counts": split_counts,
    }


def compare_replayed_test_predictions(
    replayed_paths: list[str],
    replayed_probs: np.ndarray,
    saved_csv_path: Path,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """Compare replayed test predictions and probabilities against saved ``predictions.csv``."""
    saved = load_model_predictions(saved_csv_path, "saved")
    order = np.argsort(np.array(replayed_paths, dtype=object), kind="mergesort")
    sorted_paths = np.array(replayed_paths, dtype=object)[order]
    sorted_probs = np.asarray(replayed_probs, dtype=np.float64)[order]

    if not np.array_equal(sorted_paths, saved.image_paths):
        raise ValueError("Replayed test image paths do not match saved predictions.csv")

    pred_indices = np.argmax(sorted_probs, axis=1)
    replayed_pred_classes = np.array([classes[int(idx)] for idx in pred_indices], dtype=object)

    label_mismatches = int(np.sum(replayed_pred_classes != saved.predicted_classes))
    abs_diffs = np.abs(sorted_probs - saved.probabilities)
    max_abs_prob_diff = float(np.max(abs_diffs))
    mean_abs_prob_diff = float(np.mean(abs_diffs))
    replayed_correct = int(np.sum(replayed_pred_classes == saved.true_classes))
    total = int(len(saved.image_paths))

    return {
        "test_images": total,
        "label_mismatches": label_mismatches,
        "max_abs_prob_diff": max_abs_prob_diff,
        "mean_abs_prob_diff": mean_abs_prob_diff,
        "replayed_correct": replayed_correct,
        "replayed_accuracy": replayed_correct / total,
    }


def write_predictions_csv(
    output_path: Path,
    image_paths: list[str],
    targets: np.ndarray,
    probabilities: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> Path:
    """Write predictions CSV sorted by ``image_path`` using the exact raw schema."""
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(targets, dtype=np.int64)
    if len(image_paths) == 0 or not (len(image_paths) == len(truth) == len(probs)):
        raise ValueError("image_paths, targets, and probabilities must be non-empty and equal length")

    order = np.argsort(np.array(image_paths, dtype=object), kind="mergesort")
    sorted_paths = [image_paths[int(i)] for i in order]
    sorted_truth = truth[order]
    sorted_probs = probs[order]
    sorted_preds = np.argmax(sorted_probs, axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["image_path", "true_class", "predicted_class", *[f"probability_{c}" for c in classes]]
        )
        for path, t_idx, p_idx, row_probs in zip(
            sorted_paths, sorted_truth, sorted_preds, sorted_probs, strict=True
        ):
            writer.writerow(
                [path, classes[int(t_idx)], classes[int(p_idx)], *row_probs.tolist()]
            )
    return output_path


def _load_keras_split_and_predict(
    model: Any,
    keras: Any,
    dataset_dir: Path,
    split: str,
    classes: tuple[str, ...] = CLASSES,
    image_size: tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load a split exactly like ``evaluation_source.py`` and return paths, targets, probs."""
    dataset = keras.utils.image_dataset_from_directory(
        dataset_dir / split,
        class_names=list(classes),
        image_size=image_size,
        batch_size=batch_size,
        color_mode="rgb",
        label_mode="int",
        interpolation="bilinear",
        shuffle=False,
    )
    paths = [Path(p).relative_to(dataset_dir).as_posix() for p in dataset.file_paths]
    prefetched = dataset.prefetch(1)

    target_chunks, score_chunks = [], []
    for images, labels in prefetched:
        probabilities = model(images, training=False).numpy()
        if (
            probabilities.shape != (len(labels), len(classes))
            or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or np.any(probabilities > 1)
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
        ):
            raise ValueError(f"Model returned invalid class probabilities on split {split}.")
        target_chunks.append(labels.numpy())
        score_chunks.append(probabilities)

    targets = np.concatenate(target_chunks)
    scores = np.concatenate(score_chunks)
    expected_labels = np.array(
        [classes.index(PurePosixPath(path).parts[1]) for path in paths], dtype=np.int64
    )
    if len(scores) != len(paths) or not np.array_equal(targets, expected_labels):
        raise ValueError(f"Predictions and image labels are misaligned on split {split}.")
    return paths, targets, scores


def replay_models(
    bundle_dir: Path,
    dataset_dir: Path,
    cnn_checkpoint: Path,
    hybrid_checkpoint: Path,
    derived_dir: Path,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Verify checkpoints/dataset, replay test & val splits, and save replay outputs."""
    resolved_bundle = bundle_dir.resolve()
    resolved_dataset = dataset_dir.resolve()
    resolved_derived = derived_dir.resolve()

    eval_complete = load_json(resolved_bundle / "evaluation_complete.json")
    manifest = load_json(resolved_bundle / "kept_manifest.json")

    ckpt_check = verify_checkpoint_hashes(cnn_checkpoint, hybrid_checkpoint, eval_complete)
    data_check = verify_dataset_splits_against_manifest(resolved_dataset, manifest)

    tf, keras = _import_tensorflow()
    checkpoints = {"cnn": cnn_checkpoint, "hybrid": hybrid_checkpoint}
    model_reports: dict[str, Any] = {}
    overall_passed = True

    for model_key in ("cnn", "hybrid"):
        ckpt_path = checkpoints[model_key]
        spec = EXPECTED_MODEL_SPECS[model_key]
        model = keras.models.load_model(ckpt_path, compile=False)
        try:
            if (
                model.count_params() != spec["parameters"]
                or model.name != spec["model_name"]
                or model.input_shape != (None, *IMAGE_SIZE, 3)
                or model.output_shape != (None, len(CLASSES))
            ):
                raise ValueError(f"Unexpected loaded architecture for {model_key}.")

            test_paths, _, test_probs = _load_keras_split_and_predict(
                model, keras, resolved_dataset, "test"
            )
            test_cmp = compare_replayed_test_predictions(
                test_paths, test_probs, resolved_bundle / model_key / "predictions.csv"
            )

            val_paths, val_targets, val_probs = _load_keras_split_and_predict(
                model, keras, resolved_dataset, "val"
            )
            val_csv_path = resolved_derived / f"val_predictions_{model_key}.csv"
            write_predictions_csv(val_csv_path, val_paths, val_targets, val_probs)

            val_preds = np.argmax(val_probs, axis=1)
            val_correct = int(np.sum(val_preds == val_targets))
            val_acc = float(val_correct / len(val_targets))
            expected_val_acc = float(
                eval_complete["models"][model_key]["validation_replay"]["accuracy"]
            )
            val_acc_matches = bool(np.isclose(val_acc, expected_val_acc, atol=1e-6, rtol=0.0))

            model_passed = (test_cmp["label_mismatches"] == 0) and val_acc_matches
            overall_passed = overall_passed and model_passed

            try:
                rel_val_csv = val_csv_path.relative_to(Path.cwd().resolve()).as_posix()
            except ValueError:
                rel_val_csv = (derived_dir / val_csv_path.name).as_posix()
            model_reports[model_key] = {
                "passed": model_passed,
                "checkpoint_sha256": ckpt_check["models"][model_key]["sha256"],
                "test_replay": test_cmp,
                "validation_replay": {
                    "val_images": int(len(val_targets)),
                    "val_correct": val_correct,
                    "replayed_val_accuracy": val_acc,
                    "expected_val_accuracy": expected_val_acc,
                    "abs_diff": abs(val_acc - expected_val_acc),
                    "accuracy_matches": val_acc_matches,
                    "saved_csv": rel_val_csv,
                },
            }
        finally:
            del model
            keras.backend.clear_session()

    report: dict[str, Any] = {
        "bundle_dir": resolved_bundle.name,
        "tensorflow_version": tf.__version__,
        "keras_version": keras.__version__,
        "overall_passed": overall_passed,
        "checkpoint_verification": ckpt_check,
        "dataset_verification": data_check,
        "models": model_reports,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    return report
