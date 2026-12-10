"""Model agreement, exact McNemar test, and disagreement analysis."""

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from octtrust.load import CLASSES, load_aligned_bundle


def compute_agreement_table(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
) -> dict[str, int]:
    """Compute paired correctness counts across CNN and Hybrid predictions."""
    if len(y_true) == 0 or not (len(y_true) == len(cnn_pred) == len(hybrid_pred)):
        raise ValueError("y_true, cnn_pred, and hybrid_pred must be non-empty and equal length")

    cnn_ok = cnn_pred == y_true
    hyb_ok = hybrid_pred == y_true
    same_pred = cnn_pred == hybrid_pred

    return {
        "total": int(len(y_true)),
        "both_correct": int(np.sum(cnn_ok & hyb_ok)),
        "only_cnn_correct": int(np.sum(cnn_ok & ~hyb_ok)),
        "only_hybrid_correct": int(np.sum(~cnn_ok & hyb_ok)),
        "both_wrong": int(np.sum(~cnn_ok & ~hyb_ok)),
        "both_wrong_same_prediction": int(np.sum(~cnn_ok & ~hyb_ok & same_pred)),
        "both_wrong_different_prediction": int(np.sum(~cnn_ok & ~hyb_ok & ~same_pred)),
    }


def exact_mcnemar_test(
    only_cnn_correct: int, only_hybrid_correct: int
) -> dict[str, Any]:
    """Run two-sided exact McNemar binomial test on discordant correctness pairs."""
    if only_cnn_correct < 0 or only_hybrid_correct < 0:
        raise ValueError("Discordant counts must be non-negative")

    discordant_total = int(only_cnn_correct + only_hybrid_correct)
    if discordant_total == 0:
        p_value = 1.0
    else:
        minor = min(int(only_cnn_correct), int(only_hybrid_correct))
        p_value = float(binomtest(minor, n=discordant_total, p=0.5, alternative="two-sided").pvalue)

    odds_ratio = (
        float(only_hybrid_correct / only_cnn_correct)
        if only_cnn_correct > 0
        else None
    )
    return {
        "method": "exact_binomial_two_sided",
        "only_cnn_correct": int(only_cnn_correct),
        "only_hybrid_correct": int(only_hybrid_correct),
        "discordant_total": discordant_total,
        "hybrid_over_cnn_discordant_ratio": odds_ratio,
        "p_value": p_value,
    }


def compute_disagreement_stats(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
    classes: tuple[str, ...] = CLASSES,
) -> dict[str, Any]:
    """Compute overall and per-class disagreement counts and accuracy when models agree."""
    if len(y_true) == 0 or not (len(y_true) == len(cnn_pred) == len(hybrid_pred)):
        raise ValueError("y_true, cnn_pred, and hybrid_pred must be non-empty and equal length")

    agree_mask = cnn_pred == hybrid_pred
    disagree_mask = ~agree_mask
    total = int(len(y_true))
    agreements = int(np.sum(agree_mask))
    disagreements = int(np.sum(disagree_mask))
    correct_when_agree = int(np.sum(y_true[agree_mask] == cnn_pred[agree_mask]))

    cnn_ok = cnn_pred == y_true
    hyb_ok = hybrid_pred == y_true

    per_class: dict[str, Any] = {}
    for idx, cls_name in enumerate(classes):
        cls_mask = y_true == idx
        cls_support = int(np.sum(cls_mask))
        cls_agree = cls_mask & agree_mask
        cls_agree_count = int(np.sum(cls_agree))
        cls_disagree_count = int(np.sum(cls_mask & disagree_mask))
        cls_agree_acc = (
            float(np.mean(y_true[cls_agree] == cnn_pred[cls_agree]))
            if cls_agree_count > 0
            else None
        )
        per_class[cls_name] = {
            "support": cls_support,
            "agreements": cls_agree_count,
            "disagreements": cls_disagree_count,
            "accuracy_when_agree": cls_agree_acc,
            "only_cnn_correct": int(np.sum(cls_mask & cnn_ok & ~hyb_ok)),
            "only_hybrid_correct": int(np.sum(cls_mask & ~cnn_ok & hyb_ok)),
            "both_wrong": int(np.sum(cls_mask & ~cnn_ok & ~hyb_ok)),
        }

    return {
        "total": total,
        "agreements": agreements,
        "disagreements": disagreements,
        "agreement_rate": agreements / total,
        "disagreement_rate": disagreements / total,
        "correct_when_agree": correct_when_agree,
        "accuracy_when_agree": (correct_when_agree / agreements) if agreements > 0 else None,
        "cnn_accuracy_when_disagree": (
            float(np.mean(y_true[disagree_mask] == cnn_pred[disagree_mask]))
            if disagreements > 0
            else None
        ),
        "hybrid_accuracy_when_disagree": (
            float(np.mean(y_true[disagree_mask] == hybrid_pred[disagree_mask]))
            if disagreements > 0
            else None
        ),
        "per_class": per_class,
    }


def compare_models(
    bundle_dir: Path, output_path: Path | None = None
) -> dict[str, Any]:
    """Run paired agreement, McNemar, and disagreement analysis on a bundle."""
    aligned = load_aligned_bundle(bundle_dir)
    agreement = compute_agreement_table(
        aligned.y_true, aligned.cnn_pred, aligned.hybrid_pred
    )
    mcnemar = exact_mcnemar_test(
        agreement["only_cnn_correct"], agreement["only_hybrid_correct"]
    )
    disagreement = compute_disagreement_stats(
        aligned.y_true, aligned.cnn_pred, aligned.hybrid_pred, classes=aligned.classes
    )

    report: dict[str, Any] = {
        "bundle_dir": aligned.bundle_dir.name,
        "classes": list(aligned.classes),
        "agreement_table": agreement,
        "mcnemar_exact": mcnemar,
        "disagreement_stats": disagreement,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return report
