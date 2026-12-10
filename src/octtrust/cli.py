"""Command-line interface for octtrust."""

import argparse
from collections.abc import Sequence
from pathlib import Path

from octtrust import __version__
from octtrust.calibration import DEFAULT_ECE_BINS, analyze_calibration
from octtrust.compare import compare_models
from octtrust.errors import analyze_errors
from octtrust.gradcam import (
    DEFAULT_SEED as GRADCAM_DEFAULT_SEED,
    HIGH_CONF_THRESHOLD,
    PER_CLASS_CORRECT_DEFAULT,
    generate_gradcam_outputs,
)
from octtrust.metrics import DEFAULT_N_BOOTSTRAP, DEFAULT_SEED, generate_metrics_table
from octtrust.referral import PROVENANCE_NOTE, analyze_referral
from octtrust.replay import replay_models
from octtrust.report import run_report_pipeline
from octtrust.val_thresholds import VALIDATION_LABEL, analyze_validation_thresholds
from octtrust.verify import verify_bundle


def build_parser() -> argparse.ArgumentParser:
    """Create and return the top-level CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="octtrust",
        description=(
            "Offline trust and referral analysis for saved retinal OCT "
            "classifier predictions (research analysis only)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command")
    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify saved prediction CSVs, manifest hashes, and confusion matrices.",
    )
    verify_parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Path to the evaluation bundle directory (e.g. data/raw/20261122_003514_875687).",
    )
    verify_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "verification.json",
        help="Output JSON path for verification results (default: outputs/verification.json).",
    )

    metrics_parser = subparsers.add_parser(
        "metrics",
        help="Compute point metrics and stratified paired bootstrap 95% CIs.",
    )
    metrics_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    metrics_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "metrics_with_ci.csv",
        help="Output CSV path (default: outputs/metrics_with_ci.csv).",
    )
    metrics_parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Number of stratified bootstrap resamples (default: {DEFAULT_N_BOOTSTRAP}).",
    )
    metrics_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for bootstrap resampling (default: {DEFAULT_SEED}).",
    )

    compare_parser = subparsers.add_parser(
        "compare",
        help="Compute agreement table, exact McNemar test, and disagreement stats.",
    )
    compare_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    compare_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "comparison.json",
        help="Output JSON path (default: outputs/comparison.json).",
    )

    calibrate_parser = subparsers.add_parser(
        "calibrate",
        help="Compute ECE, Brier, NLL, high-confidence errors, and calibration plots.",
    )
    calibrate_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    calibrate_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "calibration.json",
        help="Output JSON path (default: outputs/calibration.json).",
    )
    calibrate_parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs") / "figures",
        help="Directory for generated PNG figures (default: outputs/figures).",
    )
    calibrate_parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_ECE_BINS,
        help=f"Number of equal-width ECE bins (default: {DEFAULT_ECE_BINS}).",
    )

    referral_parser = subparsers.add_parser(
        "referral",
        help="Compute uncertainty scores, risk-coverage AURC, and cross-fitted referral.",
    )
    referral_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    referral_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "referral.csv",
        help="Output CSV path (default: outputs/referral.csv).",
    )
    referral_parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("outputs") / "figures",
        help="Directory for generated PNG figures (default: outputs/figures).",
    )
    referral_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for 2-fold stratified cross-fitting (default: {DEFAULT_SEED}).",
    )

    errors_parser = subparsers.add_parser(
        "errors",
        help="Build error catalogue (both-wrong and conf > 0.95) and confusion pairs.",
    )
    errors_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    errors_parser.add_argument(
        "--catalogue-output",
        type=Path,
        default=Path("outputs") / "error_catalogue.csv",
        help="Output CSV path for error catalogue (default: outputs/error_catalogue.csv).",
    )
    errors_parser.add_argument(
        "--pairs-output",
        type=Path,
        default=Path("outputs") / "confusion_pairs.csv",
        help="Output CSV path for confusion pairs (default: outputs/confusion_pairs.csv).",
    )

    report_parser = subparsers.add_parser(
        "report",
        help="Run verify (abort on failure), execute all analyses, and write FINDINGS.md.",
    )
    report_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the evaluation bundle directory.",
    )
    report_parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs"),
        help="Output directory for generated reports and figures (default: outputs/).",
    )
    report_parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=DEFAULT_N_BOOTSTRAP,
        help=f"Number of stratified bootstrap resamples (default: {DEFAULT_N_BOOTSTRAP}).",
    )
    report_parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for bootstrap and cross-fitting (default: {DEFAULT_SEED}).",
    )
    report_parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_ECE_BINS,
        help=f"Number of equal-width ECE bins (default: {DEFAULT_ECE_BINS}).",
    )
    report_parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data") / "derived",
        help="Optional directory with val_predictions_{cnn,hybrid}.csv (default: data/derived).",
    )

    val_parser = subparsers.add_parser(
        "val-thresholds",
        help="Fit temperature scaling and 2/5/10% referral thresholds on validation.",
    )
    val_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the raw evaluation bundle directory.",
    )
    val_parser.add_argument(
        "--val-dir",
        type=Path,
        default=Path("data") / "derived",
        help="Directory containing val_predictions_{cnn,hybrid}.csv (default: data/derived).",
    )
    val_parser.add_argument(
        "--temp-output",
        type=Path,
        default=Path("outputs") / "temperature_scaling.json",
        help="Output JSON path for temperature scaling (default: outputs/temperature_scaling.json).",
    )
    val_parser.add_argument(
        "--referral-output",
        type=Path,
        default=Path("outputs") / "validation_referral.csv",
        help="Output CSV path for validation-chosen referral (default: outputs/validation_referral.csv).",
    )
    val_parser.add_argument(
        "--bins",
        type=int,
        default=DEFAULT_ECE_BINS,
        help=f"Number of equal-width ECE bins (default: {DEFAULT_ECE_BINS}).",
    )

    gradcam_parser = subparsers.add_parser(
        "gradcam",
        help="Generate Grad-CAM overlays and contact sheets for hard and sampled cases.",
    )
    gradcam_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the raw evaluation bundle directory.",
    )
    gradcam_parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to the cleaned OCT dataset directory containing test/.",
    )
    gradcam_parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        required=True,
        help="Path to best_cnn_only.keras.",
    )
    gradcam_parser.add_argument(
        "--hybrid-checkpoint",
        type=Path,
        required=True,
        help="Path to best_hybrid.keras.",
    )
    gradcam_parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "gradcam",
        help="Output directory for overlays and contact sheets (default: outputs/gradcam).",
    )
    gradcam_parser.add_argument(
        "--seed",
        type=int,
        default=GRADCAM_DEFAULT_SEED,
        help=f"Random seed for correct-scan sampling (default: {GRADCAM_DEFAULT_SEED}).",
    )
    gradcam_parser.add_argument(
        "--per-class-correct",
        type=int,
        default=PER_CLASS_CORRECT_DEFAULT,
        help=f"Correctly classified scans sampled per class (default: {PER_CLASS_CORRECT_DEFAULT}).",
    )
    gradcam_parser.add_argument(
        "--conf-threshold",
        type=float,
        default=HIGH_CONF_THRESHOLD,
        help=f"Confidence threshold for high-confidence errors (default: {HIGH_CONF_THRESHOLD}).",
    )

    replay_parser = subparsers.add_parser(
        "replay",
        help="Replay saved .keras checkpoints on val/test OCT images (requires [replay]).",
    )
    replay_parser.add_argument(
        "--bundle",
        type=Path,
        default=Path("data") / "raw" / "20261122_003514_875687",
        help="Path to the raw evaluation bundle directory.",
    )
    replay_parser.add_argument(
        "--dataset-dir",
        type=Path,
        required=True,
        help="Path to the cleaned OCT dataset directory containing val/ and test/.",
    )
    replay_parser.add_argument(
        "--cnn-checkpoint",
        type=Path,
        required=True,
        help="Path to best_cnn_only.keras.",
    )
    replay_parser.add_argument(
        "--hybrid-checkpoint",
        type=Path,
        required=True,
        help="Path to best_hybrid.keras.",
    )
    replay_parser.add_argument(
        "--derived-dir",
        type=Path,
        default=Path("data") / "derived",
        help="Directory for derived validation prediction CSVs (default: data/derived).",
    )
    replay_parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs") / "replay" / "replay_report.json",
        help="Output JSON path (default: outputs/replay/replay_report.json).",
    )
    return parser


def run_replay(
    bundle_dir: Path,
    dataset_dir: Path,
    cnn_checkpoint: Path,
    hybrid_checkpoint: Path,
    derived_dir: Path,
    output_path: Path,
) -> int:
    """Execute checkpoint/dataset verification and TensorFlow replay."""
    report = replay_models(
        bundle_dir=bundle_dir,
        dataset_dir=dataset_dir,
        cnn_checkpoint=cnn_checkpoint,
        hybrid_checkpoint=hybrid_checkpoint,
        derived_dir=derived_dir,
        output_json=output_path,
    )
    for model_key in ("cnn", "hybrid"):
        m = report["models"][model_key]
        t_rep = m["test_replay"]
        v_rep = m["validation_replay"]
        print(
            f"  {model_key}: test_mismatches={t_rep['label_mismatches']} | "
            f"max_prob_diff={t_rep['max_abs_prob_diff']:.3e} | "
            f"val_acc={v_rep['replayed_val_accuracy']:.16f} "
            f"(expected={v_rep['expected_val_accuracy']:.16f})"
        )
    print(f"Replay report written to {output_path.as_posix()}")
    return 0 if report["overall_passed"] else 1


def run_report(
    bundle_dir: Path,
    out_dir: Path,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    n_bins: int = DEFAULT_ECE_BINS,
    val_dir: Path | None = Path("data") / "derived",
) -> int:
    """Run full verified report pipeline and return non-zero if verification fails."""
    result = run_report_pipeline(
        bundle_dir,
        out_dir,
        n_bootstrap=n_bootstrap,
        seed=seed,
        n_bins=n_bins,
        val_dir=val_dir,
    )
    if not result["overall_passed"]:
        print(
            f"Verification failed; aborting report generation. "
            f"See {(out_dir / 'verification.json').as_posix()}"
        )
        return 1
    print(f"Report pipeline complete. Findings written to {(out_dir / 'FINDINGS.md').as_posix()}")
    return 0


def run_val_thresholds(
    bundle_dir: Path,
    val_dir: Path,
    temp_output: Path,
    referral_output: Path,
    n_bins: int = DEFAULT_ECE_BINS,
) -> int:
    """Fit temperature scaling and referral thresholds on validation and evaluate on test."""
    temp_report, ref_df = analyze_validation_thresholds(
        bundle_dir=bundle_dir,
        val_dir=val_dir,
        temp_json_path=temp_output,
        referral_csv_path=referral_output,
        n_bins=n_bins,
    )
    print(f"Validation calibration & referral ({VALIDATION_LABEL}):")
    for model_key in ("cnn", "hybrid"):
        tm = temp_report["models"][model_key]
        print(
            f"  {model_key}: T={tm['temperature']:.6f} | "
            f"ECE {tm['test_before']['ece']:.6f}->{tm['test_after']['ece']:.6f} | "
            f"Brier {tm['test_before']['brier_score']:.6f}->{tm['test_after']['brier_score']:.6f} | "
            f"NLL {tm['test_before']['negative_log_likelihood']:.6f}->"
            f"{tm['test_after']['negative_log_likelihood']:.6f}"
        )
    print(
        f"Saved {temp_output.as_posix()} and {len(ref_df)} rows to {referral_output.as_posix()}"
    )
    return 0


def run_gradcam(
    bundle_dir: Path,
    dataset_dir: Path,
    cnn_checkpoint: Path,
    hybrid_checkpoint: Path,
    output_dir: Path,
    seed: int,
    per_class_correct: int,
    conf_threshold: float,
) -> int:
    """Generate Grad-CAM overlays and contact sheets and print summary."""
    manifest = generate_gradcam_outputs(
        bundle_dir=bundle_dir,
        dataset_dir=dataset_dir,
        cnn_checkpoint=cnn_checkpoint,
        hybrid_checkpoint=hybrid_checkpoint,
        output_dir=output_dir,
        seed=seed,
        per_class_correct=per_class_correct,
        conf_threshold=conf_threshold,
    )
    print(
        f"cases={manifest['case_count']} | cnn_overlays={manifest['cnn_overlay_count']} | "
        f"hybrid_overlays={manifest['hybrid_overlay_count']} | "
        f"layers=({manifest['target_layers']['cnn']['layer_name']}, "
        f"{manifest['target_layers']['hybrid']['layer_name']})"
    )
    print(f"Grad-CAM outputs written to {output_dir.as_posix()}")
    return 0


def run_errors(
    bundle_dir: Path, catalogue_output: Path, pairs_output: Path
) -> int:
    """Build error catalogue and confusion pairs tables, save CSVs, and print summary."""
    catalogue, pairs = analyze_errors(
        bundle_dir, catalogue_output=catalogue_output, pairs_output=pairs_output
    )
    both_wrong_count = int(catalogue["both_wrong"].sum()) if len(catalogue) else 0
    cnn_hi = int(catalogue["cnn_high_conf_error_gt_0_95"].sum()) if len(catalogue) else 0
    hyb_hi = int(catalogue["hybrid_high_conf_error_gt_0_95"].sum()) if len(catalogue) else 0
    print(
        f"both_wrong={both_wrong_count} | cnn_err>0.95={cnn_hi} | "
        f"hybrid_err>0.95={hyb_hi} | catalogue_rows={len(catalogue)} | "
        f"confusion_pair_rows={len(pairs)}"
    )
    print(
        f"Saved {catalogue_output.as_posix()} and {pairs_output.as_posix()}"
    )
    return 0


def run_referral(
    bundle_dir: Path, output_path: Path, figures_dir: Path, seed: int
) -> int:
    """Execute referral analysis, save CSV and PNG curves, and print summary."""
    df = analyze_referral(
        bundle_dir, output_csv=output_path, figures_dir=figures_dir, seed=seed
    )
    print(f"Referral summary ({PROVENANCE_NOTE}):")
    aurc_rows = df[df["record_type"] == "aurc"]
    for _, row in aurc_rows.iterrows():
        print(f"  {row['model']} | {row['score']}: AURC={row['aurc']:.6f}")
    agr = df[df["record_type"] == "agreement_only"].iloc[0]
    print(
        f"  agreement_only: kept={int(agr['kept_count'])}, "
        f"referred={int(agr['referred_count'])}, kept_acc={agr['kept_accuracy']:.6f}"
    )
    print(f"Saved {len(df)} rows to {output_path.as_posix()} and figures to {figures_dir.as_posix()}")
    return 0


def run_calibrate(
    bundle_dir: Path, output_path: Path, figures_dir: Path, n_bins: int
) -> int:
    """Execute calibration analysis, save JSON and PNG figures, and print summary."""
    report = analyze_calibration(
        bundle_dir, output_json=output_path, figures_dir=figures_dir, n_bins=n_bins
    )
    for model_key in ("cnn", "hybrid"):
        m = report["models"][model_key]
        errs = m["errors_confidence"]
        print(
            f"  {model_key}: ece={m['ece']:.6f} | brier={m['brier_score']:.6f} | "
            f"nll={m['negative_log_likelihood']:.6f} | "
            f"err>0.99={errs['gt_0.99']} | err>0.95={errs['gt_0.95']}"
        )
    print(f"Saved calibration to {output_path.as_posix()} and figures to {figures_dir.as_posix()}")
    return 0


def run_compare(bundle_dir: Path, output_path: Path) -> int:
    """Execute paired model comparison, save JSON, and print summary."""
    report = compare_models(bundle_dir, output_path=output_path)
    agr = report["agreement_table"]
    mcn = report["mcnemar_exact"]
    dis = report["disagreement_stats"]
    print(
        f"both_correct={agr['both_correct']} | only_cnn={agr['only_cnn_correct']} | "
        f"only_hybrid={agr['only_hybrid_correct']} | both_wrong={agr['both_wrong']} | "
        f"disagreements={dis['disagreements']} | "
        f"acc_when_agree={dis['accuracy_when_agree']:.6f} | "
        f"mcnemar_p={mcn['p_value']:.6e}"
    )
    print(f"Saved comparison to {output_path.as_posix()}")
    return 0


def run_metrics(
    bundle_dir: Path, output_path: Path, n_bootstrap: int, seed: int
) -> int:
    """Compute metrics with 95% bootstrap CIs, save CSV, and print summary."""
    table = generate_metrics_table(
        bundle_dir,
        output_path=output_path,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )
    overall = table[table["scope"] == "overall"]
    for model_label in ("cnn", "hybrid", "hybrid_minus_cnn"):
        acc_row = overall[(overall["model"] == model_label) & (overall["metric"] == "accuracy")].iloc[0]
        f1_row = overall[(overall["model"] == model_label) & (overall["metric"] == "macro_f1")].iloc[0]
        print(
            f"  {model_label}: acc={acc_row['estimate']:.6f} "
            f"[{acc_row['ci_low']:.6f}, {acc_row['ci_high']:.6f}] | "
            f"macro_f1={f1_row['estimate']:.6f} "
            f"[{f1_row['ci_low']:.6f}, {f1_row['ci_high']:.6f}]"
        )
    print(f"Saved {len(table)} rows to {output_path.as_posix()}")
    return 0


def run_verify(bundle_dir: Path, output_path: Path) -> int:
    """Execute bundle verification, print a concise summary, and return exit code."""
    report = verify_bundle(bundle_dir, output_path=output_path)
    g_models = report["checks"]["g_saved_metrics_and_confusion_matrix"]["models"]
    cnn_correct = g_models.get("cnn", {}).get("recomputed_correct")
    hybrid_correct = g_models.get("hybrid", {}).get("recomputed_correct")
    status = "PASS" if report["overall_passed"] else "FAIL"
    print(
        f"verify [{status}] | cnn_correct={cnn_correct} | "
        f"hybrid_correct={hybrid_correct} | output={output_path.as_posix()}"
    )
    for check_name, result in report["checks"].items():
        mark = "PASS" if result["passed"] else "FAIL"
        print(f"  {check_name}: {mark}")
    return 0 if report["overall_passed"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the octtrust CLI and return an exit status code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "verify":
        return run_verify(args.bundle, args.output)
    if args.command == "metrics":
        return run_metrics(args.bundle, args.output, args.n_bootstrap, args.seed)
    if args.command == "compare":
        return run_compare(args.bundle, args.output)
    if args.command == "calibrate":
        return run_calibrate(args.bundle, args.output, args.figures_dir, args.bins)
    if args.command == "referral":
        return run_referral(args.bundle, args.output, args.figures_dir, args.seed)
    if args.command == "errors":
        return run_errors(args.bundle, args.catalogue_output, args.pairs_output)
    if args.command == "report":
        return run_report(
            args.bundle,
            args.out,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
            n_bins=args.bins,
            val_dir=args.val_dir,
        )
    if args.command == "val-thresholds":
        return run_val_thresholds(
            args.bundle,
            args.val_dir,
            args.temp_output,
            args.referral_output,
            n_bins=args.bins,
        )
    if args.command == "gradcam":
        return run_gradcam(
            args.bundle,
            args.dataset_dir,
            args.cnn_checkpoint,
            args.hybrid_checkpoint,
            args.output_dir,
            seed=args.seed,
            per_class_correct=args.per_class_correct,
            conf_threshold=args.conf_threshold,
        )
    if args.command == "replay":
        return run_replay(
            args.bundle,
            args.dataset_dir,
            args.cnn_checkpoint,
            args.hybrid_checkpoint,
            args.derived_dir,
            args.output,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
