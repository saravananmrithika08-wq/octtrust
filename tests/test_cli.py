"""Tests for the octtrust CLI entry point."""

from pathlib import Path
import subprocess
import sys

import pytest

from octtrust import __version__
from octtrust.cli import (
    build_parser,
    main,
    run_calibrate,
    run_compare,
    run_errors,
    run_gradcam,
    run_metrics,
    run_referral,
    run_replay,
    run_report,
    run_val_thresholds,
    run_verify,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = REPO_ROOT / "data" / "raw" / "20261122_003514_875687"


def test_build_parser_prog_name() -> None:
    parser = build_parser()
    assert parser.prog == "octtrust"


def test_main_no_args_returns_zero() -> None:
    assert main([]) == 0


def test_main_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"octtrust {__version__}"


def test_run_verify_and_main_verify_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "verification.json"
    code = run_verify(REAL_BUNDLE, out_json)
    assert code == 0
    assert out_json.is_file()
    output = capsys.readouterr().out
    assert "cnn_correct=2664" in output
    assert "hybrid_correct=2709" in output

    out_json_2 = tmp_path / "verification2.json"
    assert main(["verify", "--bundle", str(REAL_BUNDLE), "--output", str(out_json_2)]) == 0
    assert out_json_2.is_file()


def test_run_metrics_and_main_metrics(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_csv = tmp_path / "metrics.csv"
    assert run_metrics(REAL_BUNDLE, out_csv, n_bootstrap=20, seed=42) == 0
    assert out_csv.is_file()
    out = capsys.readouterr().out
    assert "cnn: acc=0.952449" in out
    assert "hybrid: acc=0.968538" in out

    out_csv_2 = tmp_path / "metrics2.csv"
    assert (
        main(
            [
                "metrics",
                "--bundle",
                str(REAL_BUNDLE),
                "--output",
                str(out_csv_2),
                "--n-bootstrap",
                "20",
                "--seed",
                "42",
            ]
        )
        == 0
    )
    assert out_csv_2.is_file()


def test_run_compare_and_main_compare(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "comparison.json"
    assert run_compare(REAL_BUNDLE, out_json) == 0
    assert out_json.is_file()
    out = capsys.readouterr().out
    assert "both_correct=2633" in out
    assert "only_cnn=31" in out
    assert "only_hybrid=76" in out
    assert "both_wrong=57" in out
    assert "disagreements=113" in out

    out_json_2 = tmp_path / "comparison2.json"
    assert (
        main(["compare", "--bundle", str(REAL_BUNDLE), "--output", str(out_json_2)])
        == 0
    )
    assert out_json_2.is_file()


def test_run_calibrate_and_main_calibrate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_json = tmp_path / "calibration.json"
    fig_dir = tmp_path / "figs"
    assert run_calibrate(REAL_BUNDLE, out_json, fig_dir, n_bins=15) == 0
    assert out_json.is_file()
    out = capsys.readouterr().out
    assert "err>0.99=5" in out
    assert "err>0.99=16" in out

    out_json_2 = tmp_path / "calibration2.json"
    fig_dir_2 = tmp_path / "figs2"
    assert (
        main(
            [
                "calibrate",
                "--bundle",
                str(REAL_BUNDLE),
                "--output",
                str(out_json_2),
                "--figures-dir",
                str(fig_dir_2),
            ]
        )
        == 0
    )
    assert out_json_2.is_file()
    assert (fig_dir_2 / "reliability_cnn.png").is_file()


def test_run_referral_and_main_referral(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_csv = tmp_path / "referral.csv"
    fig_dir = tmp_path / "figs"
    assert run_referral(REAL_BUNDLE, out_csv, fig_dir, seed=42) == 0
    assert out_csv.is_file()
    out = capsys.readouterr().out
    assert "exploratory, test set, no validation probabilities available" in out
    assert "kept=2684" in out

    out_csv_2 = tmp_path / "referral2.csv"
    fig_dir_2 = tmp_path / "figs2"
    assert (
        main(
            [
                "referral",
                "--bundle",
                str(REAL_BUNDLE),
                "--output",
                str(out_csv_2),
                "--figures-dir",
                str(fig_dir_2),
                "--seed",
                "42",
            ]
        )
        == 0
    )
    assert out_csv_2.is_file()
    assert (fig_dir_2 / "risk_coverage_cnn.png").is_file()


def test_run_errors_and_main_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cat_csv = tmp_path / "error_catalogue.csv"
    pairs_csv = tmp_path / "confusion_pairs.csv"
    assert run_errors(REAL_BUNDLE, cat_csv, pairs_csv) == 0
    assert cat_csv.is_file()
    assert pairs_csv.is_file()
    out = capsys.readouterr().out
    assert "both_wrong=57" in out

    cat_csv_2 = tmp_path / "error_catalogue2.csv"
    pairs_csv_2 = tmp_path / "confusion_pairs2.csv"
    assert (
        main(
            [
                "errors",
                "--bundle",
                str(REAL_BUNDLE),
                "--catalogue-output",
                str(cat_csv_2),
                "--pairs-output",
                str(pairs_csv_2),
            ]
        )
        == 0
    )
    assert cat_csv_2.is_file()
    assert pairs_csv_2.is_file()


def test_run_report_and_main_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_dir = tmp_path / "report_out"
    assert run_report(REAL_BUNDLE, out_dir, n_bootstrap=20, seed=42) == 0
    assert (out_dir / "FINDINGS.md").is_file()
    assert "Report pipeline complete" in capsys.readouterr().out

    out_dir_2 = tmp_path / "report_out_2"
    assert (
        main(
            [
                "report",
                "--bundle",
                str(REAL_BUNDLE),
                "--out",
                str(out_dir_2),
                "--n-bootstrap",
                "20",
                "--seed",
                "42",
            ]
        )
        == 0
    )
    assert (out_dir_2 / "FINDINGS.md").is_file()


def test_run_replay_and_main_replay_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import octtrust.cli as cli_mod

    fake_report = {
        "overall_passed": True,
        "models": {
            "cnn": {
                "test_replay": {"label_mismatches": 0, "max_abs_prob_diff": 1e-7},
                "validation_replay": {
                    "replayed_val_accuracy": 0.9556032939491587,
                    "expected_val_accuracy": 0.9556032939491587,
                },
            },
            "hybrid": {
                "test_replay": {"label_mismatches": 0, "max_abs_prob_diff": 1e-7},
                "validation_replay": {
                    "replayed_val_accuracy": 0.9670605084138919,
                    "expected_val_accuracy": 0.9670605084138919,
                },
            },
        },
    }
    monkeypatch.setattr(cli_mod, "replay_models", lambda **kwargs: fake_report)

    out_json = tmp_path / "replay.json"
    code = run_replay(
        REAL_BUNDLE,
        tmp_path / "ds",
        tmp_path / "cnn.keras",
        tmp_path / "hyb.keras",
        tmp_path / "derived",
        out_json,
    )
    assert code == 0
    assert "test_mismatches=0" in capsys.readouterr().out

    assert (
        main(
            [
                "replay",
                "--bundle",
                str(REAL_BUNDLE),
                "--dataset-dir",
                str(tmp_path / "ds"),
                "--cnn-checkpoint",
                str(tmp_path / "cnn.keras"),
                "--hybrid-checkpoint",
                str(tmp_path / "hyb.keras"),
                "--derived-dir",
                str(tmp_path / "derived"),
                "--output",
                str(out_json),
            ]
        )
        == 0
    )


def test_run_val_thresholds_and_main_val_thresholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    val_dir = REPO_ROOT / "data" / "derived"
    temp_out = tmp_path / "temp.json"
    ref_out = tmp_path / "val_ref.csv"
    assert run_val_thresholds(REAL_BUNDLE, val_dir, temp_out, ref_out) == 0
    assert temp_out.is_file()
    assert ref_out.is_file()
    out = capsys.readouterr().out
    assert "thresholds chosen on validation" in out

    temp_out_2 = tmp_path / "temp2.json"
    ref_out_2 = tmp_path / "val_ref2.csv"
    assert (
        main(
            [
                "val-thresholds",
                "--bundle",
                str(REAL_BUNDLE),
                "--val-dir",
                str(val_dir),
                "--temp-output",
                str(temp_out_2),
                "--referral-output",
                str(ref_out_2),
            ]
        )
        == 0
    )
    assert temp_out_2.is_file()
    assert ref_out_2.is_file()


def test_run_gradcam_and_main_gradcam_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import octtrust.cli as cli_mod

    fake_manifest = {
        "case_count": 229,
        "cnn_overlay_count": 229,
        "hybrid_overlay_count": 229,
        "target_layers": {
            "cnn": {"layer_name": "cnn_stage_4_refine_activation"},
            "hybrid": {"layer_name": "activation_3"},
        },
    }
    monkeypatch.setattr(cli_mod, "generate_gradcam_outputs", lambda **kwargs: fake_manifest)

    out_dir = tmp_path / "gradcam"
    code = run_gradcam(
        REAL_BUNDLE,
        tmp_path / "ds",
        tmp_path / "cnn.keras",
        tmp_path / "hyb.keras",
        out_dir,
        seed=42,
        per_class_correct=20,
        conf_threshold=0.95,
    )
    assert code == 0
    assert "cases=229" in capsys.readouterr().out

    assert (
        main(
            [
                "gradcam",
                "--bundle",
                str(REAL_BUNDLE),
                "--dataset-dir",
                str(tmp_path / "ds"),
                "--cnn-checkpoint",
                str(tmp_path / "cnn.keras"),
                "--hybrid-checkpoint",
                str(tmp_path / "hyb.keras"),
                "--output-dir",
                str(out_dir),
            ]
        )
        == 0
    )


def test_cli_entry_point_subprocess() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "octtrust.cli", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == f"octtrust {__version__}"
