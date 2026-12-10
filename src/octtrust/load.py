"""Load saved OCT classifier predictions and evaluation summaries (read-only)."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CLASSES: tuple[str, ...] = (
    "AMD",
    "CNV",
    "CSR",
    "DME",
    "DR",
    "DRUSEN",
    "MH",
    "NORMAL",
)
CLASS_TO_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}
PROBABILITY_COLUMNS: list[str] = [f"probability_{name}" for name in CLASSES]
EXPECTED_COLUMNS: list[str] = [
    "image_path",
    "true_class",
    "predicted_class",
    *PROBABILITY_COLUMNS,
]


@dataclass(frozen=True)
class ModelPredictions:
    """Sorted predictions and class probabilities loaded from one ``predictions.csv``."""

    model_name: str
    image_paths: np.ndarray
    true_classes: np.ndarray
    predicted_classes: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class AlignedBundle:
    """Aligned CNN and Hybrid prediction arrays sharing identical sorted ``image_paths``."""

    bundle_dir: Path
    classes: tuple[str, ...]
    image_paths: np.ndarray
    y_true: np.ndarray
    cnn_pred: np.ndarray
    hybrid_pred: np.ndarray
    cnn_probs: np.ndarray
    hybrid_probs: np.ndarray


def load_json(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON file and return its decoded dictionary."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def load_model_predictions(csv_path: Path, model_name: str) -> ModelPredictions:
    """Load one ``predictions.csv`` file sorted deterministically by ``image_path``."""
    frame = pd.read_csv(
        csv_path,
        dtype={
            "image_path": str,
            "true_class": str,
            "predicted_class": str,
        },
    )
    if list(frame.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {csv_path}: {list(frame.columns)} != {EXPECTED_COLUMNS}"
        )
    if frame[["image_path", "true_class", "predicted_class"]].isna().any().any():
        raise ValueError(f"Missing string values in {csv_path}")

    sorted_frame = frame.sort_values("image_path", kind="mergesort").reset_index(drop=True)
    probs = sorted_frame[PROBABILITY_COLUMNS].to_numpy(dtype=np.float64)
    return ModelPredictions(
        model_name=model_name,
        image_paths=sorted_frame["image_path"].to_numpy(dtype=object),
        true_classes=sorted_frame["true_class"].to_numpy(dtype=object),
        predicted_classes=sorted_frame["predicted_class"].to_numpy(dtype=object),
        probabilities=probs,
    )


def encode_labels(labels: np.ndarray, classes: tuple[str, ...] = CLASSES) -> np.ndarray:
    """Convert string class labels into integer indices matching ``classes``."""
    mapping = {name: idx for idx, name in enumerate(classes)}
    encoded = np.empty(len(labels), dtype=np.int64)
    for idx, label in enumerate(labels):
        if label not in mapping:
            raise ValueError(f"Unknown class label {label!r}; expected one of {classes}")
        encoded[idx] = mapping[label]
    return encoded


def load_confusion_matrix_csv(
    csv_path: Path, classes: tuple[str, ...] = CLASSES
) -> np.ndarray:
    """Load a saved ``confusion_matrix.csv`` file and validate its 8-class order."""
    frame = pd.read_csv(csv_path)
    expected_header = ["actual/predicted", *classes]
    if list(frame.columns) != expected_header:
        raise ValueError(
            f"Unexpected confusion matrix header in {csv_path}: "
            f"{list(frame.columns)} != {expected_header}"
        )
    if list(frame["actual/predicted"]) != list(classes):
        raise ValueError(
            f"Unexpected confusion matrix row labels in {csv_path}: "
            f"{list(frame['actual/predicted'])} != {list(classes)}"
        )
    return frame[list(classes)].to_numpy(dtype=np.int64)


def load_aligned_bundle(bundle_dir: Path) -> AlignedBundle:
    """Load and align CNN and Hybrid predictions from an evaluation bundle."""
    resolved = bundle_dir.resolve()
    cnn = load_model_predictions(resolved / "cnn" / "predictions.csv", "cnn")
    hybrid = load_model_predictions(resolved / "hybrid" / "predictions.csv", "hybrid")

    if len(cnn.image_paths) != len(set(cnn.image_paths)):
        raise ValueError("Duplicate image_path entries found in cnn/predictions.csv")
    if not np.array_equal(cnn.image_paths, hybrid.image_paths):
        raise ValueError("CNN and Hybrid image_path sequences do not match")
    if not np.array_equal(cnn.true_classes, hybrid.true_classes):
        raise ValueError("CNN and Hybrid true_class labels do not match")

    return AlignedBundle(
        bundle_dir=resolved,
        classes=CLASSES,
        image_paths=cnn.image_paths,
        y_true=encode_labels(cnn.true_classes),
        cnn_pred=encode_labels(cnn.predicted_classes),
        hybrid_pred=encode_labels(hybrid.predicted_classes),
        cnn_probs=cnn.probabilities,
        hybrid_probs=hybrid.probabilities,
    )
