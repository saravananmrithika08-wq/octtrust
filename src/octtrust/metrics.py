"""Point metrics and stratified paired bootstrap confidence intervals."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from octtrust.load import CLASSES, load_aligned_bundle

DEFAULT_N_BOOTSTRAP = 2000
DEFAULT_SEED = 42


def _metrics_vector(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(metric_vector, class_support)`` for fast vectorized metric evaluation."""
    cm = np.bincount(
        y_true * num_classes + y_pred, minlength=num_classes * num_classes
    ).reshape(num_classes, num_classes)

    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.int64)
    support_f = support.astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)

    precision = np.divide(
        tp, pred_count, out=np.zeros(num_classes, dtype=np.float64), where=pred_count > 0
    )
    recall = np.divide(
        tp, support_f, out=np.zeros(num_classes, dtype=np.float64), where=support_f > 0
    )
    pr_sum = precision + recall
    f1 = np.divide(
        2.0 * precision * recall,
        pr_sum,
        out=np.zeros(num_classes, dtype=np.float64),
        where=pr_sum > 0,
    )

    vec = np.empty(4 + 3 * num_classes, dtype=np.float64)
    vec[0] = tp.sum() / len(y_true)
    vec[1] = np.mean(precision)
    vec[2] = np.mean(recall)
    vec[3] = np.mean(f1)
    for idx in range(num_classes):
        base = 4 + 3 * idx
        vec[base] = precision[idx]
        vec[base + 1] = recall[idx]
        vec[base + 2] = f1[idx]
    return vec, support


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """Compute accuracy, macro P/R/F1, and per-class P/R/F1/support from integer labels."""
    num_classes = len(classes)
    if len(y_true) == 0 or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty arrays of equal length")

    vec, support = _metrics_vector(y_true, y_pred, num_classes)
    per_class = {
        cls_name: {
            "precision": float(vec[4 + 3 * idx]),
            "recall": float(vec[4 + 3 * idx + 1]),
            "f1": float(vec[4 + 3 * idx + 2]),
            "support": int(support[idx]),
        }
        for idx, cls_name in enumerate(classes)
    }

    return {
        "accuracy": float(vec[0]),
        "macro_precision": float(vec[1]),
        "macro_recall": float(vec[2]),
        "macro_f1": float(vec[3]),
        "total_support": int(len(y_true)),
        "per_class": per_class,
    }


def stratified_bootstrap_indices(
    y_true: np.ndarray,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Generate ``(n_bootstrap, len(y_true))`` indices stratified by ``y_true``."""
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be >= 1")
    if len(y_true) == 0:
        raise ValueError("y_true must be non-empty")

    rng = np.random.default_rng(seed)
    unique_classes = np.unique(y_true)
    class_indices = [np.flatnonzero(y_true == cls_id) for cls_id in unique_classes]

    parts = [
        rng.choice(idx_arr, size=(n_bootstrap, len(idx_arr)), replace=True)
        for idx_arr in class_indices
    ]
    return np.concatenate(parts, axis=1)


def compute_paired_metrics_with_ci(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Compute point metrics and stratified paired 95% bootstrap CIs for CNN vs Hybrid."""
    if not (len(y_true) == len(cnn_pred) == len(hybrid_pred)):
        raise ValueError("y_true, cnn_pred, and hybrid_pred must have equal length")

    num_classes = len(classes)
    point_cnn, _ = _metrics_vector(y_true, cnn_pred, num_classes)
    point_hyb, _ = _metrics_vector(y_true, hybrid_pred, num_classes)
    point_diff = point_hyb - point_cnn

    boot_idx = stratified_bootstrap_indices(y_true, n_bootstrap=n_bootstrap, seed=seed)
    n_metrics = 4 + 3 * num_classes
    boot_cnn = np.empty((n_bootstrap, n_metrics), dtype=np.float64)
    boot_hyb = np.empty((n_bootstrap, n_metrics), dtype=np.float64)

    for b_idx in range(n_bootstrap):
        sample = boot_idx[b_idx]
        yt_b = y_true[sample]
        boot_cnn[b_idx], _ = _metrics_vector(yt_b, cnn_pred[sample], num_classes)
        boot_hyb[b_idx], _ = _metrics_vector(yt_b, hybrid_pred[sample], num_classes)

    boot_diff = boot_hyb - boot_cnn
    ci_cnn = np.percentile(boot_cnn, [2.5, 97.5], axis=0)
    ci_hyb = np.percentile(boot_hyb, [2.5, 97.5], axis=0)
    ci_diff = np.percentile(boot_diff, [2.5, 97.5], axis=0)

    total_support = int(len(y_true))
    class_supports = [int(np.sum(y_true == idx)) for idx in range(num_classes)]

    metric_specs: list[tuple[str, str, str, int, int]] = [
        ("overall", "ALL", "accuracy", total_support, 0),
        ("overall", "ALL", "macro_precision", total_support, 1),
        ("overall", "ALL", "macro_recall", total_support, 2),
        ("overall", "ALL", "macro_f1", total_support, 3),
    ]
    for idx, cls_name in enumerate(classes):
        base = 4 + 3 * idx
        sup = class_supports[idx]
        metric_specs.append(("per_class", cls_name, "precision", sup, base))
        metric_specs.append(("per_class", cls_name, "recall", sup, base + 1))
        metric_specs.append(("per_class", cls_name, "f1", sup, base + 2))

    rows: list[dict[str, Any]] = []
    series = [
        ("cnn", point_cnn, ci_cnn),
        ("hybrid", point_hyb, ci_hyb),
        ("hybrid_minus_cnn", point_diff, ci_diff),
    ]
    for model_label, point_vec, ci_arr in series:
        for scope, cls_name, metric_name, sup, col_idx in metric_specs:
            rows.append(
                {
                    "model": model_label,
                    "scope": scope,
                    "class_name": cls_name,
                    "metric": metric_name,
                    "support": sup,
                    "estimate": float(point_vec[col_idx]),
                    "ci_low": float(ci_arr[0, col_idx]),
                    "ci_high": float(ci_arr[1, col_idx]),
                    "n_bootstrap": int(n_bootstrap),
                    "seed": int(seed),
                }
            )

    return pd.DataFrame(rows)


def generate_metrics_table(
    bundle_dir: Path,
    output_path: Path | None = None,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    """Load an aligned bundle, compute metrics with CIs, and optionally write CSV."""
    aligned = load_aligned_bundle(bundle_dir)
    table = compute_paired_metrics_with_ci(
        y_true=aligned.y_true,
        cnn_pred=aligned.cnn_pred,
        hybrid_pred=aligned.hybrid_pred,
        classes=aligned.classes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output_path, index=False)
    return table
