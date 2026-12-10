"""End-to-end report pipeline and FINDINGS.md generator (reads generated outputs only)."""

from pathlib import Path
from typing import Any

import pandas as pd

from octtrust.calibration import DEFAULT_ECE_BINS, analyze_calibration
from octtrust.compare import compare_models
from octtrust.errors import analyze_errors
from octtrust.load import load_json
from octtrust.metrics import DEFAULT_N_BOOTSTRAP, DEFAULT_SEED, generate_metrics_table
from octtrust.referral import PROVENANCE_NOTE, analyze_referral
from octtrust.val_thresholds import VALIDATION_LABEL, analyze_validation_thresholds
from octtrust.verify import verify_bundle


def _format_pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def build_findings_markdown(out_dir: Path) -> str:
    """Render FINDINGS.md solely from generated artifacts inside ``out_dir``."""
    resolved = out_dir.resolve()
    verification = load_json(resolved / "verification.json")
    metrics_df = pd.read_csv(resolved / "metrics_with_ci.csv")
    comparison = load_json(resolved / "comparison.json")
    calibration = load_json(resolved / "calibration.json")
    referral_df = pd.read_csv(resolved / "referral.csv")
    catalogue_df = pd.read_csv(resolved / "error_catalogue.csv")
    pairs_df = pd.read_csv(resolved / "confusion_pairs.csv")

    checks = verification["checks"]
    g_models = checks["g_saved_metrics_and_confusion_matrix"]["models"]
    cnn_n = int(g_models["cnn"]["test_images"])
    cnn_ok = int(g_models["cnn"]["recomputed_correct"])
    hyb_ok = int(g_models["hybrid"]["recomputed_correct"])
    manifest_sha = checks["a_manifest_sha256"]["actual_manifest_sha256"]

    overall_metrics = metrics_df[metrics_df["scope"] == "overall"]

    def get_metric_row(model: str, metric: str) -> pd.Series:
        return overall_metrics[
            (overall_metrics["model"] == model) & (overall_metrics["metric"] == metric)
        ].iloc[0]

    agr = comparison["agreement_table"]
    mcn = comparison["mcnemar_exact"]
    dis = comparison["disagreement_stats"]

    cal_cnn = calibration["models"]["cnn"]
    cal_hyb = calibration["models"]["hybrid"]

    agr_ref = referral_df[referral_df["record_type"] == "agreement_only"].iloc[0]
    cf_rows = referral_df[referral_df["record_type"] == "cross_fit_5pct_mean"]
    aurc_rows = referral_df[referral_df["record_type"] == "aurc"]

    both_wrong_n = int(catalogue_df["both_wrong"].sum()) if len(catalogue_df) else 0
    cnn_hi95 = int(catalogue_df["cnn_high_conf_error_gt_0_95"].sum()) if len(catalogue_df) else 0
    hyb_hi95 = int(catalogue_df["hybrid_high_conf_error_gt_0_95"].sum()) if len(catalogue_df) else 0

    lines: list[str] = [
        "# OCTTrust Analysis Findings",
        "",
        f"Bundle: `{verification['bundle_dir']}` | Test scans: `{cnn_n}` | "
        f"Manifest SHA-256: `{manifest_sha}`",
        "",
        "> **Scope notice**: Offline analysis of saved predictions only "
        f"({PROVENANCE_NOTE}). Not clinically validated; makes no claims of clinical "
        "use, diagnosis, or patient-level validity.",
        "",
        "## 1. Verification",
        "",
        f"- Overall verification status: `{'PASS' if verification['overall_passed'] else 'FAIL'}`",
        f"- CNN correct: `{cnn_ok}/{cnn_n}` | Hybrid correct: `{hyb_ok}/{cnn_n}`",
        "",
        "## 2. Classification Performance & Paired Bootstrap 95% CIs",
        "",
        "| Metric | CNN (95% CI) | Hybrid (95% CI) | Hybrid - CNN (95% CI) |",
        "|---|---|---|---|",
    ]

    for metric_key, label in (
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro Precision"),
        ("macro_recall", "Macro Recall"),
        ("macro_f1", "Macro F1"),
    ):
        rc = get_metric_row("cnn", metric_key)
        rh = get_metric_row("hybrid", metric_key)
        rd = get_metric_row("hybrid_minus_cnn", metric_key)
        lines.append(
            f"| {label} | "
            f"{rc['estimate']:.6f} ({rc['ci_low']:.6f}, {rc['ci_high']:.6f}) | "
            f"{rh['estimate']:.6f} ({rh['ci_low']:.6f}, {rh['ci_high']:.6f}) | "
            f"{rd['estimate']:+.6f} ({rd['ci_low']:+.6f}, {rd['ci_high']:+.6f}) |"
        )

    lines.extend(
        [
            "",
            "## 3. Model Agreement & Exact McNemar Test",
            "",
            f"- Both correct: `{agr['both_correct']}` | Only CNN correct: `{agr['only_cnn_correct']}` | "
            f"Only Hybrid correct: `{agr['only_hybrid_correct']}` | Both wrong: `{agr['both_wrong']}` "
            f"(`{agr['both_wrong_same_prediction']}` same wrong class, "
            f"`{agr['both_wrong_different_prediction']}` different wrong classes)",
            f"- Total prediction disagreements: `{dis['disagreements']}` "
            f"({_format_pct(dis['disagreement_rate'])}); accuracy when both agree "
            f"(`{dis['agreements']}` scans): `{dis['accuracy_when_agree']:.6f}` "
            f"({_format_pct(dis['accuracy_when_agree'])})",
            f"- Exact two-sided McNemar test on `{mcn['only_cnn_correct']}` vs "
            f"`{mcn['only_hybrid_correct']}` discordant pairs: `p = {mcn['p_value']:.6e}`",
            "",
            "## 4. Calibration & High-Confidence Errors",
            "",
            "| Model | ECE (15 bins) | Brier Score | NLL | Errors > 0.95 | Errors > 0.99 |",
            "|---|---:|---:|---:|---:|---:|",
            f"| CNN | {cal_cnn['ece']:.6f} | {cal_cnn['brier_score']:.6f} | "
            f"{cal_cnn['negative_log_likelihood']:.6f} | "
            f"{cal_cnn['errors_confidence']['gt_0.95']} | "
            f"{cal_cnn['errors_confidence']['gt_0.99']} |",
            f"| Hybrid | {cal_hyb['ece']:.6f} | {cal_hyb['brier_score']:.6f} | "
            f"{cal_hyb['negative_log_likelihood']:.6f} | "
            f"{cal_hyb['errors_confidence']['gt_0.95']} | "
            f"{cal_hyb['errors_confidence']['gt_0.99']} |",
            "",
            "## 5. Selective Referral Analysis",
            "",
            f"All referral metrics are labeled **{PROVENANCE_NOTE}**.",
            "",
            f"- Agreement-only operating point (`model_disagreement == 0`): "
            f"`{int(agr_ref['kept_count'])}` kept scans (`{int(agr_ref['referred_count'])}` referred, "
            f"{_format_pct(float(agr_ref['actual_referral_rate']))}), kept-scan accuracy = "
            f"`{float(agr_ref['kept_accuracy']):.6f}`",
            "",
            "| Model | Uncertainty Score | AURC | 2-Fold 5% Cross-Fit Kept Acc (Realized Ref Rate) |",
            "|---|---|---:|---:|",
        ]
    )

    for _, arow in aurc_rows.iterrows():
        m_key = str(arow["model"])
        s_key = str(arow["score"])
        cf_match = cf_rows[(cf_rows["model"] == m_key) & (cf_rows["score"] == s_key)].iloc[0]
        lines.append(
            f"| {m_key} | {s_key} | {float(arow['aurc']):.6f} | "
            f"{float(cf_match['kept_accuracy']):.6f} "
            f"({_format_pct(float(cf_match['actual_referral_rate']))}) |"
        )

    lines.extend(
        [
            "",
            "## 6. Error Catalogue & Top Confusion Pairs",
            "",
            f"- Error catalogue (`error_catalogue.csv`): `{len(catalogue_df)}` scans total "
            f"(`{both_wrong_n}` both-wrong; `{cnn_hi95}` CNN errors > 0.95; "
            f"`{hyb_hi95}` Hybrid errors > 0.95).",
            "- Top 5 confusion pairs per model (`confusion_pairs.csv`):",
        ]
    )

    for model_key in ("cnn", "hybrid"):
        top5 = pairs_df[pairs_df["model"] == model_key].head(5)
        formatted = ", ".join(
            f"{r['true_class']} -> {r['predicted_class']} ({int(r['count'])})"
            for _, r in top5.iterrows()
        )
        lines.append(f"  - **{model_key}**: {formatted}")

    temp_path = resolved / "temperature_scaling.json"
    val_ref_path = resolved / "validation_referral.csv"
    if temp_path.is_file() and val_ref_path.is_file():
        temp_data = load_json(temp_path)
        val_ref_df = pd.read_csv(val_ref_path)
        lines.extend(
            [
                "",
                "## 7. Validation-Fitted Temperature Scaling & Referral Thresholds",
                "",
                f"Fitted strictly on held-out validation predictions (`N = {temp_data['n_val']}`) "
                f"and evaluated on test (`N = {temp_data['n_test']}`); "
                f"**{VALIDATION_LABEL}**.",
                "",
                "| Model | Fitted T | Test ECE (Before -> After) | Test Brier (Before -> After) | Test NLL (Before -> After) | Errors > 0.99 (Before -> After) | Errors > 0.95 (Before -> After) |",
                "|---|---:|---|---|---|---|---|",
            ]
        )
        for model_key in ("cnn", "hybrid"):
            tm = temp_data["models"][model_key]
            b = tm["test_before"]
            a = tm["test_after"]
            lines.append(
                f"| {model_key} | {tm['temperature']:.6f} | "
                f"{b['ece']:.6f} -> {a['ece']:.6f} | "
                f"{b['brier_score']:.6f} -> {a['brier_score']:.6f} | "
                f"{b['negative_log_likelihood']:.6f} -> {a['negative_log_likelihood']:.6f} | "
                f"{b['errors_confidence']['gt_0.99']} -> {a['errors_confidence']['gt_0.99']} | "
                f"{b['errors_confidence']['gt_0.95']} -> {a['errors_confidence']['gt_0.95']} |"
            )
        lines.extend(
            [
                "",
                f"Referral results (**{VALIDATION_LABEL}**):",
                "",
                "| Model | Uncertainty Score | Target Ref | Val Threshold | Scans Referred | % Referred | Kept Accuracy |",
                "|---|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, vrow in val_ref_df.iterrows():
            lines.append(
                f"| {vrow['model']} | {vrow['score']} | "
                f"{_format_pct(float(vrow['target_referral_rate']))} | "
                f"{float(vrow['val_threshold']):.6f} | "
                f"{int(vrow['test_referred_count'])} | "
                f"{_format_pct(float(vrow['test_actual_referral_rate']))} | "
                f"{float(vrow['test_kept_accuracy']):.6f} |"
            )

    lines.extend(
        [
            "",
            "## 8. Limitations",
            "",
            "- The test split was seen/examined in earlier work; results reflect shared cleaned test-split evaluation rather than an untouched prospective set.",
            "- In the raw evaluation bundle, validation probabilities (`val/predictions.csv`) were absent, so Section 5's 2-fold cross-fit thresholds remain exploratory; Section 7 adds temperature scaling and referral thresholds chosen on replayed validation predictions (`data/derived/`).",
            "- Dataset deduplication used exact file-byte SHA-256 hashes only; near-duplicates were not checked, and patient-level independence across splits is not established.",
            "- CNN and Hybrid differ in parameter count, architecture, and training length; differences cannot be attributed to attention alone.",
            "- This package is not clinically validated and makes no claims of clinical use, diagnosis, or patient-level validity.",
            "",
        ]
    )

    return "\n".join(lines)


def run_report_pipeline(
    bundle_dir: Path,
    out_dir: Path,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    seed: int = DEFAULT_SEED,
    n_bins: int = DEFAULT_ECE_BINS,
    val_dir: Path | None = Path("data") / "derived",
) -> dict[str, Any]:
    """Run verify first (aborting on failure), then Tasks 3-7 (plus Task 11 if val CSVs exist)."""
    resolved_out = out_dir.resolve()
    resolved_out.mkdir(parents=True, exist_ok=True)
    figures_dir = resolved_out / "figures"

    verification_path = resolved_out / "verification.json"
    verification = verify_bundle(bundle_dir, output_path=verification_path)
    if not verification["overall_passed"]:
        return {
            "overall_passed": False,
            "verification_path": verification_path,
            "findings_path": None,
        }

    metrics_path = resolved_out / "metrics_with_ci.csv"
    comparison_path = resolved_out / "comparison.json"
    calibration_path = resolved_out / "calibration.json"
    referral_path = resolved_out / "referral.csv"
    catalogue_path = resolved_out / "error_catalogue.csv"
    pairs_path = resolved_out / "confusion_pairs.csv"
    findings_path = resolved_out / "FINDINGS.md"

    generate_metrics_table(
        bundle_dir, output_path=metrics_path, n_bootstrap=n_bootstrap, seed=seed
    )
    compare_models(bundle_dir, output_path=comparison_path)
    analyze_calibration(
        bundle_dir, output_json=calibration_path, figures_dir=figures_dir, n_bins=n_bins
    )
    analyze_referral(
        bundle_dir, output_csv=referral_path, figures_dir=figures_dir, seed=seed
    )
    analyze_errors(
        bundle_dir, catalogue_output=catalogue_path, pairs_output=pairs_path
    )

    temp_path: Path | None = None
    val_ref_path: Path | None = None
    if (
        val_dir is not None
        and (val_dir / "val_predictions_cnn.csv").is_file()
        and (val_dir / "val_predictions_hybrid.csv").is_file()
    ):
        temp_path = resolved_out / "temperature_scaling.json"
        val_ref_path = resolved_out / "validation_referral.csv"
        analyze_validation_thresholds(
            bundle_dir=bundle_dir,
            val_dir=val_dir,
            temp_json_path=temp_path,
            referral_csv_path=val_ref_path,
            n_bins=n_bins,
        )

    findings_text = build_findings_markdown(resolved_out)
    findings_path.write_text(findings_text, encoding="utf-8")

    return {
        "overall_passed": True,
        "verification_path": verification_path,
        "metrics_path": metrics_path,
        "comparison_path": comparison_path,
        "calibration_path": calibration_path,
        "referral_path": referral_path,
        "catalogue_path": catalogue_path,
        "pairs_path": pairs_path,
        "temperature_scaling_path": temp_path,
        "validation_referral_path": val_ref_path,
        "findings_path": findings_path,
        "figures_dir": figures_dir,
    }
