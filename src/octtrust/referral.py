"""Selective prediction, risk-coverage AURC, and cross-fitted referral thresholds."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from octtrust.load import load_aligned_bundle

PROVENANCE_NOTE = "exploratory, test set, no validation probabilities available"
FIXED_REFERRAL_RATES: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.20)
SCORE_DISPLAY_NAMES: dict[str, str] = {
    "one_minus_max_prob": "1 - max prob",
    "one_minus_margin": "1 - margin (top1 - top2)",
    "entropy": "Entropy",
    "model_disagreement": "Model disagreement",
}


def compute_uncertainty_scores(
    cnn_probs: np.ndarray,
    hybrid_probs: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
) -> dict[str, dict[str, np.ndarray]]:
    """Compute the four uncertainty scores per sample for CNN and Hybrid."""
    if cnn_probs.ndim != 2 or hybrid_probs.ndim != 2 or cnn_probs.shape != hybrid_probs.shape:
        raise ValueError("cnn_probs and hybrid_probs must be 2D arrays of matching shape")
    n_samples = len(cnn_probs)
    if n_samples == 0 or len(cnn_pred) != n_samples or len(hybrid_pred) != n_samples:
        raise ValueError("Predictions and probabilities must be non-empty with equal length")

    disagreement = (cnn_pred != hybrid_pred).astype(np.float64)
    scores_by_model: dict[str, dict[str, np.ndarray]] = {}

    for model_key, probs in (("cnn", cnn_probs), ("hybrid", hybrid_probs)):
        sorted_p = np.sort(probs, axis=1)
        one_minus_max = 1.0 - sorted_p[:, -1]
        one_minus_margin = (
            1.0 - (sorted_p[:, -1] - sorted_p[:, -2])
            if probs.shape[1] >= 2
            else one_minus_max.copy()
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            entropy_terms = np.where(probs > 0.0, -probs * np.log(probs), 0.0)
        entropy = np.sum(entropy_terms, axis=1)
        scores_by_model[model_key] = {
            "one_minus_max_prob": one_minus_max,
            "one_minus_margin": one_minus_margin,
            "entropy": entropy,
            "model_disagreement": disagreement.copy(),
        }

    return scores_by_model


def compute_risk_coverage_curve(
    correct: np.ndarray, uncertainty: np.ndarray
) -> dict[str, Any]:
    """Compute tie-averaged selective risk-coverage curve and AURC over [0, 1]."""
    corr = np.asarray(correct, dtype=bool)
    scores = np.asarray(uncertainty, dtype=np.float64)
    if corr.ndim != 1 or scores.ndim != 1 or len(corr) == 0 or len(corr) != len(scores):
        raise ValueError("correct and uncertainty must be non-empty 1D arrays of equal length")
    if np.any(~np.isfinite(scores)):
        raise ValueError("uncertainty scores must be finite")

    n_samples = len(corr)
    errors = (~corr).astype(np.float64)

    # Group by unique sorted score so tied scores are averaged uniformly and order-invariantly.
    unique_scores, inverse = np.unique(scores, return_inverse=True)
    block_counts = np.bincount(inverse)
    block_errors = np.bincount(inverse, weights=errors)

    expected_cum_errors = np.empty(n_samples, dtype=np.float64)
    ties_inside = np.zeros(n_samples, dtype=bool)
    pos = 0
    running_errors = 0.0
    for count, err_sum in zip(block_counts, block_errors, strict=True):
        count_int = int(count)
        mean_err = float(err_sum) / count_int
        for step in range(1, count_int + 1):
            expected_cum_errors[pos] = running_errors + step * mean_err
            ties_inside[pos] = step < count_int
            pos += 1
        running_errors += float(err_sum)

    kept_counts = np.arange(1, n_samples + 1, dtype=np.int64)
    coverages = kept_counts.astype(np.float64) / n_samples
    risks = expected_cum_errors / kept_counts.astype(np.float64)
    accuracies = 1.0 - risks

    cov_ext = np.concatenate(([0.0], coverages))
    risk_ext = np.concatenate(([risks[0]], risks))
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    aurc = float(trapz_fn(risk_ext, cov_ext))

    return {
        "n_samples": n_samples,
        "n_unique_thresholds": int(len(unique_scores)),
        "kept_counts": kept_counts,
        "coverages": coverages,
        "risks": risks,
        "accuracies": accuracies,
        "ties_inside": ties_inside,
        "aurc": aurc,
    }


def evaluate_fixed_referral_rates(
    correct: np.ndarray,
    uncertainty: np.ndarray,
    rates: tuple[float, ...] = FIXED_REFERRAL_RATES,
) -> list[dict[str, Any]]:
    """Evaluate kept-scan accuracy and risk at fixed referral rates."""
    curve = compute_risk_coverage_curve(correct, uncertainty)
    n_samples = curve["n_samples"]
    rows: list[dict[str, Any]] = []

    for rate in rates:
        if not (0.0 <= rate < 1.0):
            raise ValueError(f"Referral rate must lie in [0, 1), got {rate}")
        n_referred = int(round(rate * n_samples))
        n_kept = n_samples - n_referred
        idx = n_kept - 1
        rows.append(
            {
                "target_referral_rate": float(rate),
                "referred_count": n_referred,
                "kept_count": n_kept,
                "actual_referral_rate": n_referred / n_samples,
                "coverage": float(curve["coverages"][idx]),
                "kept_accuracy": float(curve["accuracies"][idx]),
                "kept_error_rate": float(curve["risks"][idx]),
                "ties_at_cutoff": bool(curve["ties_inside"][idx]),
            }
        )
    return rows


def evaluate_agreement_only(
    y_true: np.ndarray,
    cnn_pred: np.ndarray,
    hybrid_pred: np.ndarray,
) -> dict[str, Any]:
    """Compute exact kept-scan accuracy when referring all model disagreements."""
    if len(y_true) == 0 or not (len(y_true) == len(cnn_pred) == len(hybrid_pred)):
        raise ValueError("y_true, cnn_pred, and hybrid_pred must be non-empty and equal length")
    agree = cnn_pred == hybrid_pred
    kept_count = int(np.sum(agree))
    total = int(len(y_true))
    referred_count = total - kept_count
    kept_acc = float(np.mean(y_true[agree] == cnn_pred[agree])) if kept_count > 0 else 0.0
    return {
        "total": total,
        "kept_count": kept_count,
        "referred_count": referred_count,
        "actual_referral_rate": referred_count / total,
        "coverage": kept_count / total,
        "kept_accuracy": kept_acc,
        "kept_error_rate": 1.0 - kept_acc,
    }


def cross_fit_referral_threshold(
    y_true: np.ndarray,
    correct: np.ndarray,
    uncertainty: np.ndarray,
    target_referral_rate: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Select a target-referral threshold on one stratified fold and evaluate on the other."""
    if not (0.0 < target_referral_rate < 1.0):
        raise ValueError("target_referral_rate must lie in (0, 1)")
    y_arr = np.asarray(y_true, dtype=np.int64)
    corr = np.asarray(correct, dtype=bool)
    scores = np.asarray(uncertainty, dtype=np.float64)
    if not (len(y_arr) == len(corr) == len(scores)) or len(y_arr) < 2:
        raise ValueError("Arrays must have equal length >= 2")

    splitter = StratifiedKFold(n_splits=2, shuffle=True, random_state=seed)
    fold_results: list[dict[str, Any]] = []
    for fold_idx, (fit_idx, eval_idx) in enumerate(splitter.split(scores, y_arr), start=1):
        threshold = float(np.quantile(scores[fit_idx], 1.0 - target_referral_rate))
        kept_mask = scores[eval_idx] <= threshold
        eval_kept = int(np.sum(kept_mask))
        eval_total = int(len(eval_idx))
        eval_ref_rate = (eval_total - eval_kept) / eval_total
        eval_acc = (
            float(np.mean(corr[eval_idx][kept_mask])) if eval_kept > 0 else None
        )
        fold_results.append(
            {
                "fold": fold_idx,
                "fit_size": int(len(fit_idx)),
                "eval_size": eval_total,
                "threshold": threshold,
                "eval_kept_count": eval_kept,
                "eval_referral_rate": eval_ref_rate,
                "eval_kept_accuracy": eval_acc,
                "eval_kept_error_rate": (1.0 - eval_acc) if eval_acc is not None else None,
            }
        )

    valid_accs = [f["eval_kept_accuracy"] for f in fold_results if f["eval_kept_accuracy"] is not None]
    mean_acc = float(np.mean(valid_accs)) if len(valid_accs) == 2 else None
    mean_ref = float(np.mean([f["eval_referral_rate"] for f in fold_results]))

    return {
        "target_referral_rate": float(target_referral_rate),
        "seed": int(seed),
        "provenance_note": PROVENANCE_NOTE,
        "folds": fold_results,
        "mean_eval_referral_rate": mean_ref,
        "mean_eval_kept_accuracy": mean_acc,
        "mean_eval_kept_error_rate": (1.0 - mean_acc) if mean_acc is not None else None,
    }


def plot_risk_coverage_curves(
    curves_by_score: dict[str, dict[str, Any]],
    model_label: str,
    output_path: Path,
) -> Path:
    """Plot risk-coverage curves for all uncertainty scores of one model."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))

    for score_key, curve in curves_by_score.items():
        label = f"{SCORE_DISPLAY_NAMES.get(score_key, score_key)} (AURC={curve['aurc']:.5f})"
        ax.plot(curve["coverages"], curve["risks"], linewidth=1.8, label=label)

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, None)
    ax.set_xlabel("Coverage (fraction of scans kept)")
    ax.set_ylabel("Selective error rate on kept scans")
    ax.set_title(
        f"{model_label} Risk-Coverage Curves\n({PROVENANCE_NOTE})",
        fontsize=11,
    )
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def analyze_referral(
    bundle_dir: Path,
    output_csv: Path | None = None,
    figures_dir: Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Run full referral analysis and optionally save ``referral.csv`` and PNG curves."""
    aligned = load_aligned_bundle(bundle_dir)
    scores_by_model = compute_uncertainty_scores(
        aligned.cnn_probs, aligned.hybrid_probs, aligned.cnn_pred, aligned.hybrid_pred
    )
    agree_only = evaluate_agreement_only(
        aligned.y_true, aligned.cnn_pred, aligned.hybrid_pred
    )

    records: list[dict[str, Any]] = []
    model_specs = [
        ("cnn", "CNN-Only", aligned.cnn_pred == aligned.y_true),
        ("hybrid", "Hybrid CNN-Transformer", aligned.hybrid_pred == aligned.y_true),
    ]

    for model_key, display_name, correct in model_specs:
        curves_for_plot: dict[str, dict[str, Any]] = {}
        overall_acc = float(np.mean(correct))

        for score_key, uncertainty in scores_by_model[model_key].items():
            curve = compute_risk_coverage_curve(correct, uncertainty)
            curves_for_plot[score_key] = curve

            records.append(
                {
                    "record_type": "aurc",
                    "model": model_key,
                    "score": score_key,
                    "target_referral_rate": np.nan,
                    "actual_referral_rate": np.nan,
                    "coverage": 1.0,
                    "kept_count": curve["n_samples"],
                    "referred_count": 0,
                    "kept_accuracy": overall_acc,
                    "kept_error_rate": 1.0 - overall_acc,
                    "aurc": curve["aurc"],
                    "threshold": np.nan,
                    "ties_at_cutoff": False,
                    "provenance_note": PROVENANCE_NOTE,
                }
            )

            for row in evaluate_fixed_referral_rates(correct, uncertainty):
                records.append(
                    {
                        "record_type": "fixed_referral",
                        "model": model_key,
                        "score": score_key,
                        "target_referral_rate": row["target_referral_rate"],
                        "actual_referral_rate": row["actual_referral_rate"],
                        "coverage": row["coverage"],
                        "kept_count": row["kept_count"],
                        "referred_count": row["referred_count"],
                        "kept_accuracy": row["kept_accuracy"],
                        "kept_error_rate": row["kept_error_rate"],
                        "aurc": curve["aurc"],
                        "threshold": np.nan,
                        "ties_at_cutoff": row["ties_at_cutoff"],
                        "provenance_note": PROVENANCE_NOTE,
                    }
                )

            cross_fit = cross_fit_referral_threshold(
                aligned.y_true, correct, uncertainty, target_referral_rate=0.05, seed=seed
            )
            records.append(
                {
                    "record_type": "cross_fit_5pct_mean",
                    "model": model_key,
                    "score": score_key,
                    "target_referral_rate": cross_fit["target_referral_rate"],
                    "actual_referral_rate": cross_fit["mean_eval_referral_rate"],
                    "coverage": 1.0 - cross_fit["mean_eval_referral_rate"],
                    "kept_count": np.nan,
                    "referred_count": np.nan,
                    "kept_accuracy": cross_fit["mean_eval_kept_accuracy"],
                    "kept_error_rate": cross_fit["mean_eval_kept_error_rate"],
                    "aurc": np.nan,
                    "threshold": float(
                        np.mean([f["threshold"] for f in cross_fit["folds"]])
                    ),
                    "ties_at_cutoff": False,
                    "provenance_note": PROVENANCE_NOTE,
                }
            )
            for fold_item in cross_fit["folds"]:
                records.append(
                    {
                        "record_type": f"cross_fit_5pct_fold{fold_item['fold']}",
                        "model": model_key,
                        "score": score_key,
                        "target_referral_rate": cross_fit["target_referral_rate"],
                        "actual_referral_rate": fold_item["eval_referral_rate"],
                        "coverage": 1.0 - fold_item["eval_referral_rate"],
                        "kept_count": fold_item["eval_kept_count"],
                        "referred_count": fold_item["eval_size"] - fold_item["eval_kept_count"],
                        "kept_accuracy": fold_item["eval_kept_accuracy"],
                        "kept_error_rate": fold_item["eval_kept_error_rate"],
                        "aurc": np.nan,
                        "threshold": fold_item["threshold"],
                        "ties_at_cutoff": False,
                        "provenance_note": PROVENANCE_NOTE,
                    }
                )

        if figures_dir is not None:
            plot_risk_coverage_curves(
                curves_for_plot, display_name, figures_dir / f"risk_coverage_{model_key}.png"
            )

    records.append(
        {
            "record_type": "agreement_only",
            "model": "agreed_pair",
            "score": "model_disagreement",
            "target_referral_rate": agree_only["actual_referral_rate"],
            "actual_referral_rate": agree_only["actual_referral_rate"],
            "coverage": agree_only["coverage"],
            "kept_count": agree_only["kept_count"],
            "referred_count": agree_only["referred_count"],
            "kept_accuracy": agree_only["kept_accuracy"],
            "kept_error_rate": agree_only["kept_error_rate"],
            "aurc": np.nan,
            "threshold": 0.0,
            "ties_at_cutoff": False,
            "provenance_note": PROVENANCE_NOTE,
        }
    )

    df = pd.DataFrame(records)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_csv, index=False)
    return df
