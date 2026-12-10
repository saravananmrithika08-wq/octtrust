"""Evaluate the two completed custom OCT checkpoints on the shared cleaned split."""

import csv
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
)

from clean_oct_dataset import (
    CLASSES, CLEANED_DATASET_DIR, sha256_file, verify_cleaned_dataset,
)

PROJECT_DIR = Path(__file__).resolve().parent
RUNS = {
    "hybrid": {
        "directory": PROJECT_DIR / "conference_hybrid_runs" / "20261120_193819_248301",
        "checkpoint": "best_hybrid.keras",
        "parameters": 521768,
        "model_name": "OCT_CNN_Transformer",
    },
    "cnn": {
        "directory": PROJECT_DIR / "conference_cnn_runs" / "20261121_125652_423026",
        "checkpoint": "best_cnn_only.keras",
        "parameters": 238888,
        "model_name": "OCT_CNN_Only",
    },
}
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def validate_run(specification, dataset_hash):
    run_dir = specification["directory"]
    configuration = read_json(run_dir / "configuration.json")
    summary = read_json(run_dir / "run_summary.json")
    checkpoint = run_dir / specification["checkpoint"]

    if configuration["class_names"] != CLASSES or configuration["image_size"] != list(IMAGE_SIZE):
        raise ValueError(f"Unexpected class order or image size in {run_dir}.")
    if configuration["total_parameters"] != specification["parameters"]:
        raise ValueError(f"Architecture parameter count differs in {run_dir}.")
    if (configuration["model"] != specification["model_name"]
            or configuration["batch_size"] != BATCH_SIZE):
        raise ValueError(f"Model name or batch size differs in {run_dir}.")
    if (configuration["dataset_manifest_sha256"] != dataset_hash
            or summary["dataset_manifest_sha256"] != dataset_hash):
        raise ValueError(f"Dataset manifest changed since training: {run_dir}.")
    if sha256_file(checkpoint) != summary["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from the recorded training result: {checkpoint}.")
    if not (1 <= summary["best_epoch"] <= summary["epochs_completed"]):
        raise ValueError(f"Invalid epoch record in {run_dir}.")
    return configuration, summary


def load_split(data_dir, split, expected_count, manifest):
    dataset = keras.utils.image_dataset_from_directory(
        data_dir / split,
        class_names=CLASSES,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        color_mode="rgb",
        label_mode="int",
        interpolation="bilinear",
        shuffle=False,
    )
    paths = [Path(path).relative_to(data_dir).as_posix() for path in dataset.file_paths]
    expected_paths = {path for path in manifest if path.startswith(split + "/")}
    if len(paths) != expected_count or len(set(paths)) != len(paths) or set(paths) != expected_paths:
        raise ValueError(f"Unexpected image membership in {split}.")
    return dataset.prefetch(1), paths


def predict_split(model, dataset, paths):
    targets, scores = [], []
    for images, labels in dataset:
        # The saved model performs its own 1/255 rescaling.
        probabilities = model(images, training=False).numpy()
        if (probabilities.shape != (len(labels), len(CLASSES))
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or np.any(probabilities > 1)
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
            raise ValueError("Model returned invalid class probabilities.")
        targets.append(labels.numpy())
        scores.append(probabilities)
    targets = np.concatenate(targets)
    scores = np.concatenate(scores)
    expected_labels = np.array([CLASSES.index(Path(path).parts[1]) for path in paths])
    if len(scores) != len(paths) or not np.array_equal(targets, expected_labels):
        raise ValueError("Predictions and image labels are misaligned.")
    predictions = scores.argmax(axis=1)
    losses = keras.losses.sparse_categorical_crossentropy(targets, scores).numpy()
    return targets, predictions, scores, {
        "accuracy": float(np.mean(targets == predictions)),
        "loss": float(np.mean(losses, dtype=np.float64)),
    }


def export_test_results(folder, paths, targets, predictions, scores, metrics):
    folder.mkdir()
    labels = list(range(len(CLASSES)))
    matrix = confusion_matrix(targets, predictions, labels=labels)
    report = classification_report(
        targets, predictions, labels=labels, target_names=CLASSES,
        output_dict=True, zero_division=0,
    )
    if int(matrix.sum()) != len(paths):
        raise ValueError("Confusion matrix count differs from the evaluated test inventory.")
    with (folder / "predictions.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "true_class", "predicted_class",
                         *[f"probability_{name}" for name in CLASSES]])
        for path, truth, guess, probabilities in zip(
                paths, targets, predictions, scores, strict=True):
            writer.writerow([path, CLASSES[truth], CLASSES[guess], *probabilities])
    with (folder / "confusion_matrix.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual/predicted", *CLASSES])
        writer.writerows([name, *row] for name, row in zip(CLASSES, matrix, strict=True))
    (folder / "classification_report.txt").write_text(
        classification_report(
            targets, predictions, labels=labels, target_names=CLASSES,
            digits=6, zero_division=0,
        ), encoding="utf-8",
    )
    write_json(folder / "classification_report.json", report)
    figure, axis = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay(matrix, display_labels=CLASSES).plot(
        ax=axis, cmap="Blues", xticks_rotation=45, values_format="d", colorbar=False,
    )
    axis.set_title("Cleaned OCT C8 test set")
    figure.tight_layout()
    figure.savefig(folder / "confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close(figure)
    return {
        **metrics,
        "test_images": len(paths),
        "correct_predictions": int(np.trace(matrix)),
        "errors": int(matrix.sum() - np.trace(matrix)),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
    }


def main():
    data_dir = Path(CLEANED_DATASET_DIR)
    print("Verifying the shared cleaned dataset...", flush=True)
    audit = verify_cleaned_dataset(data_dir)
    dataset_hash = audit["manifest_sha256"]
    manifest = read_json(data_dir / "kept_manifest.json")
    validated = {name: validate_run(spec, dataset_hash) for name, spec in RUNS.items()}
    validation_data, validation_paths = load_split(data_dir, "val", 2793, manifest)
    test_data, test_paths = load_split(data_dir, "test", 2797, manifest)

    output_root = PROJECT_DIR / "conference_evaluations"
    output_root.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = output_root / (stamp + "_incomplete")
    output.mkdir()
    shutil.copyfile(Path(__file__), output / "evaluation_source.py")
    shutil.copyfile(data_dir / "kept_manifest.json", output / "kept_manifest.json")
    results = {}
    comparison_rows = []

    # Confirm both checkpoints reproduce their validation results before testing.
    for name, specification in RUNS.items():
        print(f"Replaying validation for {name}...", flush=True)
        checkpoint = specification["directory"] / specification["checkpoint"]
        model = keras.models.load_model(checkpoint, compile=False)
        if (model.count_params() != specification["parameters"]
                or model.name != specification["model_name"]
                or model.input_shape != (None, 224, 224, 3)
                or model.output_shape != (None, 8)):
            raise ValueError(f"Unexpected loaded architecture for {name}.")
        _, summary = validated[name]
        _, _, _, replay = predict_split(model, validation_data, validation_paths)
        if not np.isclose(replay["accuracy"],
                          summary["reloaded_checkpoint_validation_accuracy"],
                          atol=1e-6, rtol=0):
            raise ValueError(f"Validation accuracy replay failed for {name}.")
        if not np.isclose(replay["loss"],
                          summary["reloaded_checkpoint_validation_loss"],
                          atol=1e-4, rtol=1e-4):
            raise ValueError(f"Validation loss replay failed for {name}.")
        results[name] = {"validation_replay": replay}
        del model
        keras.backend.clear_session()

    for name, specification in RUNS.items():
        print(f"Evaluating {name} on 2,797 test images...", flush=True)
        checkpoint = specification["directory"] / specification["checkpoint"]
        configuration, summary = validated[name]
        if sha256_file(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed during validation: {name}.")
        model = keras.models.load_model(checkpoint, compile=False)
        targets, predictions, scores, metrics = predict_split(model, test_data, test_paths)
        test_result = export_test_results(
            output / name, test_paths, targets, predictions, scores, metrics,
        )
        if sha256_file(checkpoint) != summary["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed during evaluation: {name}.")
        results[name].update({
            "test": test_result,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": summary["checkpoint_sha256"],
            "dataset_manifest_sha256": dataset_hash,
            "selected_epoch": summary["best_epoch"],
            "epochs_completed": summary["epochs_completed"],
        })
        write_json(output / name / "evaluation_summary.json", results[name])
        shutil.copyfile(specification["directory"] / "configuration.json",
                        output / name / "training_configuration.json")
        shutil.copyfile(specification["directory"] / "run_summary.json",
                        output / name / "training_run_summary.json")
        comparison_rows.append({
            "model": name,
            "selected_epoch": summary["best_epoch"],
            "completed_epochs": summary["epochs_completed"],
            "parameters": configuration["total_parameters"],
            "validation_accuracy_percent": 100 * results[name]["validation_replay"]["accuracy"],
            "test_accuracy_percent": 100 * test_result["accuracy"],
            "test_correct": test_result["correct_predictions"],
            "test_images": test_result["test_images"],
            "test_loss": test_result["loss"],
            "macro_precision": test_result["macro_precision"],
            "macro_recall": test_result["macro_recall"],
            "macro_f1": test_result["macro_f1"],
        })
        del model
        keras.backend.clear_session()

    # Verify that the on-disk dataset still matches its reference after inference.
    final_audit = verify_cleaned_dataset(data_dir, verbose=False)
    if final_audit["manifest_sha256"] != dataset_hash:
        raise ValueError("Dataset manifest changed during evaluation.")
    with (output / "model_comparison.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)
    write_json(output / "evaluation_complete.json", {
        "models": results, "dataset_manifest_sha256": dataset_hash,
        "test_images": len(test_paths), "tensorflow_version": tf.__version__,
        "python_version": sys.version,
        "evaluation_source_sha256": sha256_file(Path(__file__)),
    })
    final_output = output_root / stamp
    output.rename(final_output)
    print("\nCONFERENCE TEST EVALUATION COMPLETED")
    for name, result in results.items():
        test = result["test"]
        print(f"{name.upper()}: test accuracy {100 * test['accuracy']:.4f}% | "
              f"correct {test['correct_predictions']}/{test['test_images']} | "
              f"macro F1 {test['macro_f1']:.6f}")
    print("Results folder:", final_output)


if __name__ == "__main__":
    main()
