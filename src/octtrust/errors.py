"""Error catalogue (both-wrong and high-confidence errors) and confusion pairs."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from octtrust.load import CLASSES, load_aligned_bundle

HIGH_CONF_THRESHOLD = 0.95
ULTRA_HIGH_CONF_THRESHOLD = 0.99


def build_error_catalogue(
    image_paths: np.ndarray,
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
    cnn_probs: np.ndarray,
    hybrid_probs: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
    high_conf_threshold: float = HIGH_CONF_THRESHOLD,
) -> pd.DataFrame:
    """Build deduplicated table of both-wrong scans and errors with confidence > threshold."""
    n_samples = len(image_paths)
    if (
        n_samples == 0
        or len(y_true) != n_samples
        or len(cnn_pred) != n_samples
        or len(hybrid_pred) != n_samples
        or len(cnn_probs) != n_samples
        or len(hybrid_probs) != n_samples
    ):
        raise ValueError("All aligned inputs must be non-empty and have equal length")

    cnn_conf = np.max(cnn_probs, axis=1)
    hyb_conf = np.max(hybrid_probs, axis=1)
    cnn_correct = cnn_pred == y_true
    hyb_correct = hybrid_pred == y_true
    both_wrong = (~cnn_correct) & (~hyb_correct)
    cnn_hi_95 = (~cnn_correct) & (cnn_conf > high_conf_threshold)
    hyb_hi_95 = (~hyb_correct) & (hyb_conf > high_conf_threshold)
    any_hi_95 = cnn_hi_95 | hyb_hi_95

    selected = np.flatnonzero(both_wrong | any_hi_95)
    rows: list[dict[str, Any]] = []
    for idx in selected:
        c_ok = bool(cnn_correct[idx])
        h_ok = bool(hyb_correct[idx])
        c_conf = float(cnn_conf[idx])
        h_conf = float(hyb_conf[idx])
        err_confs = [v for ok, v in ((c_ok, c_conf), (h_ok, h_conf)) if not ok]
        rows.append(
            {
                "image_path": str(image_paths[idx]),
                "true_class": classes[int(y_true[idx])],
                "cnn_pred": classes[int(cnn_pred[idx])],
                "cnn_confidence": c_conf,
                "cnn_correct": c_ok,
                "hybrid_pred": classes[int(hybrid_pred[idx])],
                "hybrid_confidence": h_conf,
                "hybrid_correct": h_ok,
                "both_wrong": bool(both_wrong[idx]),
                "cnn_high_conf_error_gt_0_95": bool(cnn_hi_95[idx]),
                "hybrid_high_conf_error_gt_0_95": bool(hyb_hi_95[idx]),
                "any_high_conf_error_gt_0_95": bool(any_hi_95[idx]),
                "cnn_high_conf_error_gt_0_99": bool(
                    (not c_ok) and (c_conf > ULTRA_HIGH_CONF_THRESHOLD)
                ),
                "hybrid_high_conf_error_gt_0_99": bool(
                    (not h_ok) and (h_conf > ULTRA_HIGH_CONF_THRESHOLD)
                ),
                "models_agree_on_pred": bool(cnn_pred[idx] == hybrid_pred[idx]),
                "_max_err_conf": max(err_confs) if err_confs else 0.0,
            }
        )

    columns = [
        "image_path",
        "true_class",
        "cnn_pred",
        "cnn_confidence",
        "cnn_correct",
        "hybrid_pred",
        "hybrid_confidence",
        "hybrid_correct",
        "both_wrong",
        "cnn_high_conf_error_gt_0_95",
        "hybrid_high_conf_error_gt_0_95",
        "any_high_conf_error_gt_0_95",
        "cnn_high_conf_error_gt_0_99",
        "hybrid_high_conf_error_gt_0_99",
        "models_agree_on_pred",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    df = df.sort_values(
        by=["both_wrong", "_max_err_conf", "image_path"],
        ascending=[False, False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df[columns]


def rank_confusion_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str,
    classes: tuple[str, ...] = CLASSES,
) -> pd.DataFrame:
    """Rank all non-zero off-diagonal confusion pairs (true -> predicted) by count."""
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length")

    labels = list(range(len(classes)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    total_errors = int(cm.sum() - np.trace(cm))
    class_supports = cm.sum(axis=1)

    rows: list[dict[str, Any]] = []
    for t_idx, t_name in enumerate(classes):
        support = int(class_supports[t_idx])
        for p_idx, p_name in enumerate(classes):
            if t_idx == p_idx:
                continue
            count = int(cm[t_idx, p_idx])
            if count > 0:
                rows.append(
                    {
                        "model": model_name,
                        "true_class": t_name,
                        "predicted_class": p_name,
                        "count": count,
                        "share_of_model_errors": (count / total_errors) if total_errors > 0 else 0.0,
                        "share_of_true_class": (count / support) if support > 0 else 0.0,
                    }
                )

    columns = [
        "model",
        "rank",
        "true_class",
        "predicted_class",
        "count",
        "share_of_model_errors",
        "share_of_true_class",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows).sort_values(
        by=["count", "true_class", "predicted_class"],
        ascending=[False, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    df.insert(1, "rank", np.arange(1, len(df) + 1, dtype=np.int64))
    return df[columns]


def analyze_errors(
    bundle_dir: Path,
    catalogue_output: Path | None = None,
    pairs_output: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate error catalogue and ranked confusion pairs tables from a bundle."""
    aligned = load_aligned_bundle(bundle_dir)
    catalogue = build_error_catalogue(
        image_paths=aligned.image_paths,
        y_true=aligned.y_true,
        cnn_pred=aligned.cnn_pred,
        hybrid_pred=aligned.hybrid_pred,
        cnn_probs=aligned.cnn_probs,
        hybrid_probs=aligned.hybrid_probs,
        classes=aligned.classes,
    )
    cnn_pairs = rank_confusion_pairs(
        aligned.y_true, aligned.cnn_pred, "cnn", classes=aligned.classes
    )
    hyb_pairs = rank_confusion_pairs(
        aligned.y_true, aligned.hybrid_pred, "hybrid", classes=aligned.classes
    )
    pairs = pd.concat([cnn_pairs, hyb_pairs], ignore_index=True)

    if catalogue_output is not None:
        catalogue_output.parent.mkdir(parents=True, exist_ok=True)
        catalogue.to_csv(catalogue_output, index=False)
    if pairs_output is not None:
        pairs_output.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(pairs_output, index=False)

    return catalogue, pairs
