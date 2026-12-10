"""Calibration metrics, high-confidence error counts, and diagnostic figures."""

from pathlib import Path
from typing import Any
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from octtrust.load import load_aligned_bundle

DEFAULT_ECE_BINS = 15


def compute_ece(
    confidences: np.ndarray,
    correct: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute equal-width Expected Calibration Error (ECE) and per-bin summaries."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    if conf.ndim != 1 or corr.ndim != 1 or len(conf) == 0 or len(conf) != len(corr):
        raise ValueError("confidences and correct must be non-empty 1D arrays of equal length")
    if np.any(~np.isfinite(conf)) or np.any((conf < 0.0) | (conf > 1.0)):
        raise ValueError("confidences must be finite and within [0.0, 1.0]")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(conf)
    ece = 0.0
    bins: list[dict[str, Any]] = []

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        if idx == 0:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf > low) & (conf <= high)
        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(conf[mask]))
            acc = float(np.mean(corr[mask].astype(np.float64)))
            gap = abs(acc - mean_conf)
            ece += (count / total) * gap
        else:
            mean_conf = None
            acc = None
            gap = None
        bins.append(
            {
                "bin_index": idx,
                "bin_low": low,
                "bin_high": high,
                "count": count,
                "mean_confidence": mean_conf,
                "accuracy": acc,
                "abs_gap": gap,
            }
        )

    return float(ece), bins


def compute_brier_score(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    """Compute multiclass Brier score over one-hot true class indicators."""
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int64)
    if probs.ndim != 2 or len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("probabilities must be 2D and match non-empty y_true length")
    one_hot = np.eye(probs.shape[1], dtype=np.float64)[truth]
    return float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))


def compute_negative_log_likelihood(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    eps: float = 1e-15,
) -> float:
    """Compute mean cross-entropy (negative log-likelihood) of saved probabilities."""
    probs = np.asarray(probabilities, dtype=np.float64)
    truth = np.asarray(y_true, dtype=np.int64)
    if probs.ndim != 2 or len(truth) == 0 or len(truth) != len(probs):
        raise ValueError("probabilities must be 2D and match non-empty y_true length")
    if not (0.0 < eps < 1.0):
        raise ValueError("eps must lie in (0, 1)")
    p_true = np.clip(probs[np.arange(len(truth)), truth], eps, 1.0)
    return float(-np.mean(np.log(p_true)))


def count_high_confidence_errors(
    confidences: np.ndarray,
    correct: np.ndarray,
    thresholds: tuple[float, ...] = (0.99, 0.95),
) -> dict[str, int]:
    """Count incorrect predictions strictly exceeding each confidence threshold."""
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    if len(conf) == 0 or len(conf) != len(corr):
        raise ValueError("confidences and correct must be non-empty arrays of equal length")
    wrong = ~corr
    return {
        f"gt_{threshold}": int(np.sum(wrong & (conf > threshold)))
        for threshold in thresholds
    }


def evaluate_model_calibration(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probabilities: np.ndarray,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Compute ECE, Brier score, NLL, confidence stats, and high-confidence errors."""
    conf = np.max(probabilities, axis=1)
    correct = y_pred == y_true
    ece, bins = compute_ece(conf, correct, n_bins=n_bins)
    brier = compute_brier_score(y_true, probabilities)
    nll = compute_negative_log_likelihood(y_true, probabilities)
    high_conf_errors = count_high_confidence_errors(conf, correct)

    corr_conf = conf[correct]
    wrong_conf = conf[~correct]

    return {
        "n_samples": int(len(y_true)),
        "n_correct": int(np.sum(correct)),
        "n_errors": int(np.sum(~correct)),
        "ece_15_bins" if n_bins == 15 else f"ece_{n_bins}_bins": ece,
        "ece": ece,
        "n_bins": int(n_bins),
        "brier_score": brier,
        "negative_log_likelihood": nll,
        "errors_confidence": high_conf_errors,
        "mean_confidence_correct": float(np.mean(corr_conf)) if len(corr_conf) else None,
        "mean_confidence_wrong": float(np.mean(wrong_conf)) if len(wrong_conf) else None,
        "median_confidence_correct": float(np.median(corr_conf)) if len(corr_conf) else None,
        "median_confidence_wrong": float(np.median(wrong_conf)) if len(wrong_conf) else None,
        "bins": bins,
    }


def plot_reliability_diagram(
    bins: list[dict[str, Any]],
    ece: float,
    model_label: str,
    output_path: Path,
) -> Path:
    """Save a reliability diagram PNG from computed ECE bin summaries."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    centers = [0.5 * (b["bin_low"] + b["bin_high"]) for b in bins]
    widths = [b["bin_high"] - b["bin_low"] for b in bins]
    accuracies = [b["accuracy"] if b["accuracy"] is not None else 0.0 for b in bins]
    counts = [b["count"] for b in bins]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="black", linewidth=1.2, label="Perfect calibration")

    non_empty_x = [c for c, cnt in zip(centers, counts, strict=True) if cnt > 0]
    non_empty_y = [a for a, cnt in zip(accuracies, counts, strict=True) if cnt > 0]
    non_empty_w = [w * 0.9 for w, cnt in zip(widths, counts, strict=True) if cnt > 0]
    non_empty_cnt = [cnt for cnt in counts if cnt > 0]
    ax.bar(
        non_empty_x,
        non_empty_y,
        width=non_empty_w,
        alpha=0.75,
        edgecolor="#1f4e79",
        color="#4a90d9",
        label=f"{model_label} accuracy",
    )
    for x_pos, y_pos, cnt in zip(non_empty_x, non_empty_y, non_empty_cnt, strict=True):
        ax.text(
            x_pos,
            y_pos + 0.015,
            f"n={cnt}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            rotation=90,
            color="#1f2933",
        )

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.25)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Confidence (max predicted probability)")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"{model_label} Reliability Diagram (ECE = {ece:.4f})")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confidence_histogram(
    confidences: np.ndarray,
    correct: np.ndarray,
    model_label: str,
    output_path: Path,
    n_bins: int = 20,
) -> Path:
    """Save a two-panel confidence histogram PNG comparing correct vs wrong predictions."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    conf = np.asarray(confidences, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(6.8, 5.8), sharex=True)
    ax_top.hist(conf[corr], bins=edges, color="#2e7d32", alpha=0.8, edgecolor="white")
    ax_top.set_ylabel("Correct count")
    ax_top.set_title(f"{model_label} Confidence Distribution (Correct vs Wrong)")
    ax_top.grid(alpha=0.25)

    ax_bot.hist(conf[~corr], bins=edges, color="#c62828", alpha=0.8, edgecolor="white")
    ax_bot.set_ylabel("Wrong count")
    ax_bot.set_xlabel("Confidence (max predicted probability)")
    ax_bot.grid(alpha=0.25)

    for axis in (ax_top, ax_bot):
        axis.axvline(0.95, color="#555555", linestyle=":", linewidth=1.1, label="0.95")
        axis.axvline(0.99, color="#111111", linestyle="--", linewidth=1.1, label="0.99")
    ax_bot.legend(loc="upper left", title="Thresholds")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def analyze_calibration(
    bundle_dir: Path,
    output_json: Path | None = None,
    figures_dir: Path | None = None,
    n_bins: int = DEFAULT_ECE_BINS,
) -> dict[str, Any]:
    """Run calibration analysis and generate optional JSON report and PNG figures."""
    aligned = load_aligned_bundle(bundle_dir)
    models_data = [
        ("cnn", "CNN-Only", aligned.cnn_pred, aligned.cnn_probs),
        ("hybrid", "Hybrid CNN-Transformer", aligned.hybrid_pred, aligned.hybrid_probs),
    ]

    model_reports: dict[str, Any] = {}
    generated_figures: dict[str, str] = {}

    for key, display_name, pred, probs in models_data:
        report = evaluate_model_calibration(
            aligned.y_true, pred, probs, n_bins=n_bins
        )
        model_reports[key] = report
        if figures_dir is not None:
            rel_path = figures_dir / f"reliability_{key}.png"
            hist_path = figures_dir / f"confidence_hist_{key}.png"
            plot_reliability_diagram(report["bins"], report["ece"], display_name, rel_path)
            plot_confidence_histogram(
                np.max(probs, axis=1), pred == aligned.y_true, display_name, hist_path
            )
            if output_json is not None:
                base_dir = output_json.resolve().parent
                rel_fig = Path(os.path.relpath(rel_path.resolve(), base_dir)).as_posix()
                hist_fig = Path(os.path.relpath(hist_path.resolve(), base_dir)).as_posix()
            else:
                rel_fig = f"figures/{rel_path.name}"
                hist_fig = f"figures/{hist_path.name}"
            generated_figures[f"reliability_{key}"] = rel_fig
            generated_figures[f"confidence_hist_{key}"] = hist_fig

    result: dict[str, Any] = {
        "bundle_dir": aligned.bundle_dir.name,
        "n_bins": int(n_bins),
        "models": model_reports,
        "figures": generated_figures,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return result
