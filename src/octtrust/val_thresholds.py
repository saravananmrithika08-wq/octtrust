"""Validation-fitted temperature scaling and validation-chosen referral thresholds."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax

from octtrust.calibration import (
    DEFAULT_ECE_BINS,
    compute_brier_score,
    compute_ece,
    compute_negative_log_likelihood,
    count_high_confidence_errors,
)
from octtrust.load import (
    CLASSES,
    encode_labels,
    load_aligned_bundle,
    load_model_predictions,
)
from octtrust.referral import compute_uncertainty_scores

VALIDATION_LABEL = "thresholds chosen on validation"
VAL_REFERRAL_RATES: tuple[float, ...] = (0.02, 0.05, 0.10)


def fit_temperature(
    val_probs: np.ndarray,
    val_y_true: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Fit scalar temperature ``T > 0`` on validation data only by minimizing NLL."""
    probs = np.asarray(val_probs, dtype=np.float64)
    truth = np.asarray(val_y_true, dtype=np.int64)
    if probs.ndim != 2 or len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("val_probs must be 2D and match non-empty val_y_true length")

    log_probs = np.log(np.clip(probs, eps, 1.0))
    row_indices = np.arange(len(truth))

    def _val_nll(temperature: float) -> float:
        scaled_log_probs = log_softmax(log_probs / temperature, axis=1)
        return float(-np.mean(scaled_log_probs[row_indices, truth]))

    result = minimize_scalar(_val_nll, bounds=(0.05, 10.0), method="bounded")
    return float(result.x)


def apply_temperature_scaling(
    probs: np.ndarray,
    temperature: float,
    eps: float = 1e-15,
) -> np.ndarray:
    """Apply fitted scalar temperature ``T`` to probabilities via ``softmax(log(p) / T)``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or len(arr) == 0:
        raise ValueError("probs must be a non-empty 2D array")
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be positive and finite")
    log_probs = np.log(np.clip(arr, eps, 1.0))
    return np.exp(log_softmax(log_probs / float(temperature), axis=1))


def evaluate_temperature_scaling(
    val_probs: np.ndarray,
    val_y_true: np.ndarray,
    test_probs: np.ndarray,
    test_y_true: np.ndarray,
    test_pred: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Fit temperature on validation only and report test ECE/Brier/NLL before and after."""
    temperature = fit_temperature(val_probs, val_y_true)
    val_scaled = apply_temperature_scaling(val_probs, temperature)
    test_scaled = apply_temperature_scaling(test_probs, temperature)

    def _metrics_block(probs: np.ndarray) -> dict[str, Any]:
        conf = np.max(probs, axis=1)
        correct = test_pred == test_y_true
        ece, _ = compute_ece(conf, correct, n_bins=n_bins)
        return {
            "ece": ece,
            "brier_score": compute_brier_score(test_y_true, probs),
            "negative_log_likelihood": compute_negative_log_likelihood(test_y_true, probs),
            "errors_confidence": count_high_confidence_errors(conf, correct),
        }

    return {
        "temperature": temperature,
        "val_nll_before": compute_negative_log_likelihood(val_y_true, val_probs),
        "val_nll_after": compute_negative_log_likelihood(val_y_true, val_scaled),
        "test_before": _metrics_block(test_probs),
        "test_after": _metrics_block(test_scaled),
    }


def fit_referral_threshold(
    val_scores: np.ndarray, target_referral_rate: float
) -> float:
    """Choose a referral cutoff on validation uncertainty scores only."""
    scores = np.asarray(val_scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) == 0 or np.any(~np.isfinite(scores)):
        raise ValueError("val_scores must be a non-empty finite 1D array")
    if not (0.0 < target_referral_rate < 1.0):
        raise ValueError("target_referral_rate must lie in (0, 1)")
    return float(np.quantile(scores, 1.0 - target_referral_rate))


def evaluate_threshold_on_split(
    scores: np.ndarray, correct: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Evaluate a fixed threshold on a split without refitting."""
    score_arr = np.asarray(scores, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    if len(score_arr) == 0 or len(score_arr) != len(corr):
        raise ValueError("scores and correct must be non-empty arrays of equal length")

    kept_mask = score_arr <= threshold
    total = int(len(score_arr))
    kept_count = int(np.sum(kept_mask))
    referred_count = total - kept_count
    kept_acc = float(np.mean(corr[kept_mask])) if kept_count > 0 else None
    return {
        "total": total,
        "kept_count": kept_count,
        "referred_count": referred_count,
        "actual_referral_rate": referred_count / total,
        "coverage": kept_count / total,
        "kept_accuracy": kept_acc,
        "kept_error_rate": (1.0 - kept_acc) if kept_acc is not None else None,
    }


def load_aligned_val_predictions(
    val_dir: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load and align ``val_predictions_{cnn,hybrid}.csv`` from ``val_dir``."""
    resolved = val_dir.resolve()
    val_cnn = load_model_predictions(resolved / "val_predictions_cnn.csv", "cnn")
    val_hyb = load_model_predictions(resolved / "val_predictions_hybrid.csv", "hybrid")

    if not np.array_equal(val_cnn.image_paths, val_hyb.image_paths):
        raise ValueError("Validation image_path sequences do not match between models")
    if not np.array_equal(val_cnn.true_classes, val_hyb.true_classes):
        raise ValueError("Validation true_class labels do not match between models")

    val_y = encode_labels(val_cnn.true_classes, CLASSES)
    val_cnn_pred = encode_labels(val_cnn.predicted_classes, CLASSES)
    val_hyb_pred = encode_labels(val_hyb.predicted_classes, CLASSES)
    return (
        val_y,
        val_cnn_pred,
        val_hyb_pred,
        val_cnn.probabilities,
        val_hyb.probabilities,
    )


def analyze_validation_thresholds(
    bundle_dir: Path,
    val_dir: Path,
    temp_json_path: Path | None = None,
    referral_csv_path: Path | None = None,
    n_bins: int = DEFAULT_ECE_BINS,
    rates: tuple[float, ...] = VAL_REFERRAL_RATES,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Fit temperature scaling & referral thresholds on val only; evaluate on test."""
    test_bundle = load_aligned_bundle(bundle_dir)
    val_y, val_cnn_pred, val_hyb_pred, val_cnn_probs, val_hyb_probs = (
        load_aligned_val_predictions(val_dir)
    )

    temp_report: dict[str, Any] = {
        "bundle_dir": test_bundle.bundle_dir.name,
        "provenance_note": VALIDATION_LABEL,
        "n_val": int(len(val_y)),
        "n_test": int(len(test_bundle.y_true)),
        "n_bins": int(n_bins),
        "models": {
            "cnn": evaluate_temperature_scaling(
                val_cnn_probs,
                val_y,
                test_bundle.cnn_probs,
                test_bundle.y_true,
                test_bundle.cnn_pred,
                n_bins=n_bins,
            ),
            "hybrid": evaluate_temperature_scaling(
                val_hyb_probs,
                val_y,
                test_bundle.hybrid_probs,
                test_bundle.y_true,
                test_bundle.hybrid_pred,
                n_bins=n_bins,
            ),
        },
    }

    val_scores = compute_uncertainty_scores(
        val_cnn_probs, val_hyb_probs, val_cnn_pred, val_hyb_pred
    )
    test_scores = compute_uncertainty_scores(
        test_bundle.cnn_probs,
        test_bundle.hybrid_probs,
        test_bundle.cnn_pred,
        test_bundle.hybrid_pred,
    )

    val_correct_by_model = {
        "cnn": val_cnn_pred == val_y,
        "hybrid": val_hyb_pred == val_y,
    }
    test_correct_by_model = {
        "cnn": test_bundle.cnn_pred == test_bundle.y_true,
        "hybrid": test_bundle.hybrid_pred == test_bundle.y_true,
    }

    rows: list[dict[str, Any]] = []
    for model_key in ("cnn", "hybrid"):
        for score_key in val_scores[model_key]:
            v_sc = val_scores[model_key][score_key]
            t_sc = test_scores[model_key][score_key]
            v_corr = val_correct_by_model[model_key]
            t_corr = test_correct_by_model[model_key]

            for rate in rates:
                threshold = fit_referral_threshold(v_sc, rate)
                val_eval = evaluate_threshold_on_split(v_sc, v_corr, threshold)
                test_eval = evaluate_threshold_on_split(t_sc, t_corr, threshold)
                rows.append(
                    {
                        "model": model_key,
                        "score": score_key,
                        "target_referral_rate": float(rate),
                        "val_threshold": threshold,
                        "val_realized_referral_rate": val_eval["actual_referral_rate"],
                        "val_kept_accuracy": val_eval["kept_accuracy"],
                        "test_total": test_eval["total"],
                        "test_kept_count": test_eval["kept_count"],
                        "test_referred_count": test_eval["referred_count"],
                        "test_actual_referral_rate": test_eval["actual_referral_rate"],
                        "test_coverage": test_eval["coverage"],
                        "test_kept_accuracy": test_eval["kept_accuracy"],
                        "test_kept_error_rate": test_eval["kept_error_rate"],
                        "provenance_note": VALIDATION_LABEL,
                    }
                )

    referral_df = pd.DataFrame(rows)

    if temp_json_path is not None:
        temp_json_path.parent.mkdir(parents=True, exist_ok=True)
        temp_json_path.write_text(
            json.dumps(temp_report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    if referral_csv_path is not None:
        referral_csv_path.parent.mkdir(parents=True, exist_ok=True)
        referral_df.to_csv(referral_csv_path, index=False)

    return temp_report, referral_df
