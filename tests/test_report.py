"""Tests for octtrust.report."""

from pathlib import Path
import shutil
import subprocess
import sys

import pandas as pd
import pytest

from octtrust.report import build_findings_markdown, run_report_pipeline

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_run_report_pipeline_aborts_when_verify_fails(tmp_path: Path) -> None:
    tampered = tmp_path / "tampered_bundle"
    shutil.copytree(REAL_BUNDLE, tampered)
    csv_path = tampered / "cnn" / "predictions.csv"
    df = pd.read_csv(csv_path)
    df.loc[0, "probability_AMD"] = float(df.loc[0, "probability_AMD"]) + 0.1
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "out_aborted"
    res = run_report_pipeline(tampered, out_dir, n_bootstrap=20, seed=42)
    assert res["overall_passed"] is False
    assert res["findings_path"] is None
    assert (out_dir / "verification.json").is_file()
    assert not (out_dir / "FINDINGS.md").exists()
    assert not (out_dir / "metrics_with_ci.csv").exists()

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "octtrust.cli",
            "report",
            "--bundle",
            str(tampered),
            "--out",
            str(tmp_path / "out_cli_abort"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0


def test_run_report_pipeline_and_build_findings_real_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_full"
    res = run_report_pipeline(REAL_BUNDLE, out_dir, n_bootstrap=50, seed=42, val_dir=None)
    assert res["overall_passed"] is True

    expected_files = [
        "verification.json",
        "metrics_with_ci.csv",
        "comparison.json",
        "calibration.json",
        "referral.csv",
        "error_catalogue.csv",
        "confusion_pairs.csv",
        "FINDINGS.md",
        "figures/reliability_cnn.png",
        "figures/reliability_hybrid.png",
        "figures/confidence_hist_cnn.png",
        "figures/confidence_hist_hybrid.png",
        "figures/risk_coverage_cnn.png",
        "figures/risk_coverage_hybrid.png",
    ]
    for rel in expected_files:
        assert (out_dir / rel).is_file(), f"Missing generated file: {rel}"

    findings = build_findings_markdown(out_dir)
    assert "2664/2797" in findings
    assert "2709/2797" in findings
    assert "`2633`" in findings
    assert "`31`" in findings
    assert "`76`" in findings
    assert "`57`" in findings
    assert "`113`" in findings
    assert "`2684`" in findings
    assert "exploratory, test set, no validation probabilities available" in findings
    assert "Not clinically validated" in findings

    for rel in (
        "verification.json",
        "metrics_with_ci.csv",
        "comparison.json",
        "calibration.json",
        "referral.csv",
        "error_catalogue.csv",
        "confusion_pairs.csv",
        "FINDINGS.md",
    ):
        text = (out_dir / rel).read_text(encoding="utf-8")
        assert ":/" not in text and ":\\" not in text, f"Absolute path found in {rel}"


def test_run_report_pipeline_with_validation_thresholds(tmp_path: Path) -> None:
    out_dir = tmp_path / "out_with_val"
    val_dir = REPO_ROOT / "data" / "derived"
    res = run_report_pipeline(
        REAL_BUNDLE, out_dir, n_bootstrap=20, seed=42, val_dir=val_dir
    )
    assert res["overall_passed"] is True
    assert (out_dir / "temperature_scaling.json").is_file()
    assert (out_dir / "validation_referral.csv").is_file()
    findings = (out_dir / "FINDINGS.md").read_text(encoding="utf-8")
    assert "exploratory, test set, no validation probabilities available" in findings
    assert "thresholds chosen on validation" in findings
    assert "Validation-Fitted Temperature Scaling" in findings
