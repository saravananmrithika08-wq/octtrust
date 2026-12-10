# octtrust

`octtrust` is a Python package that studies when two retinal OCT classifiers — a custom CNN (`OCT_CNN_Only`) and a CNN–Transformer hybrid (`OCT_CNN_Transformer`) — agree, how well-calibrated their probabilities are, and when an uncertain scan should be referred to a human reviewer. It analyzes **saved predictions only** under `data/raw/` (treated as strictly read-only) and uses no TensorFlow, no model training, and no OCT image files.

## Installation & Usage

Requires Python 3.11+ on Windows or Linux.

```bash
pip install -e ".[dev]"
octtrust --version
octtrust report --bundle data/raw/20261122_003514_875687 --out outputs
pytest -q
```

`octtrust report` runs integrity verification first (aborting non-zero on any failure), then executes all analysis modules (`metrics`, `compare`, `calibrate`, `referral`, `errors`) and writes `outputs/FINDINGS.md` strictly from the generated output files.

Individual subcommands are also available:

- `octtrust verify --bundle data/raw/20261122_003514_875687`
- `octtrust metrics --bundle data/raw/20261122_003514_875687`
- `octtrust compare --bundle data/raw/20261122_003514_875687`
- `octtrust calibrate --bundle data/raw/20261122_003514_875687`
- `octtrust referral --bundle data/raw/20261122_003514_875687`
- `octtrust errors --bundle data/raw/20261122_003514_875687`
- `octtrust val-thresholds --bundle data/raw/20261122_003514_875687 --val-dir data/derived`
- `octtrust replay --bundle data/raw/20261122_003514_875687 --dataset-dir <path> --cnn-checkpoint <path> --hybrid-checkpoint <path>` (optional `[replay]` extra; replay ran on **Keras 3.16.0** while training used **3.15.1**, and results still matched with `0` test label mismatches, max probability diff `2.977e-08` CNN / `7.701e-07` Hybrid, and exact validation accuracies `0.955603` / `0.967061`)
- `octtrust gradcam --bundle data/raw/20261122_003514_875687 --dataset-dir <path> --cnn-checkpoint <path> --hybrid-checkpoint <path>` (optional `[replay]` extra; also invocable via `python -m octtrust ...`)

## Results Summary (`data/raw/20261122_003514_875687`, $N = 2{,}797$ test scans)

| Metric | CNN | Hybrid | Hybrid - CNN |
|---|---:|---:|---:|
| Correct / Total | 2,664 / 2,797 | 2,709 / 2,797 | +45 |
| Accuracy (95% CI) | 0.952449 (0.944575, 0.959957) | 0.968538 (0.962460, 0.974616) | +0.016089 (+0.009296, +0.023597) |
| Macro Precision (95% CI) | 0.952941 (0.945242, 0.960255) | 0.968842 (0.962783, 0.974907) | +0.015901 (+0.009282, +0.023349) |
| Macro Recall (95% CI) | 0.952399 (0.944516, 0.959913) | 0.968507 (0.962422, 0.974590) | +0.016108 (+0.009311, +0.023621) |
| Macro F1 (95% CI) | 0.952331 (0.944450, 0.959795) | 0.968479 (0.962331, 0.974572) | +0.016148 (+0.009352, +0.023693) |
| ECE (15 equal-width bins) | 0.011112 | 0.014005 | — |
| Brier Score | 0.070187 | 0.048980 | — |
| Negative Log-Likelihood | 0.134052 | 0.105358 | — |
| Errors with confidence > 0.95 | 17 | 28 | — |
| Errors with confidence > 0.99 | 5 | 16 | — |
| AURC (`1 - margin`) | 0.004668 | 0.002948 | — |

- **Paired agreement & McNemar**: both correct `2,633`, only CNN `31`, only Hybrid `76`, both wrong `57` (`51` same wrong class, `6` different wrong classes); exact two-sided McNemar `p = 1.602859e-05`.
- **Disagreements & selective referral** (*exploratory, test set, no validation probabilities available*): models disagree on `113` scans (`4.04%`); on the `2,684` agreed scans, kept-scan accuracy is `0.980999` (`2,633 / 2,684`). Using 2-fold stratified cross-fitting (`seed=42`, 5% target referral) with `1 - margin`, mean held-out kept accuracy is `0.974904` (CNN) and `0.985330` (Hybrid).
- **AURC formula**: Trapezoidal integral over `[0, 1]` on `{(0, r_1)} U {(k/N, r_k)}_{k=1..N}`, where `r_k` is the tie-averaged expected error rate among the `k` lowest-uncertainty scans (`AURC = trapz([r_1, r_1, ..., r_N], [0, 1/N, ..., 1])`).
- **Error catalogue**: `69` scans total (`57` both-wrong plus high-confidence `> 0.95` errors); top confusion pairs are `DRUSEN -> NORMAL` (`24`) for CNN and `CNV -> DRUSEN` (`18`) for Hybrid.

### Validation-Fitted Temperature Scaling & Referral (`thresholds chosen on validation`, $N_{\text{val}} = 2{,}793$)

| Model | Fitted T | Test ECE (Before -> After) | Test Brier (Before -> After) | Test NLL (Before -> After) | Errors > 0.99 (Before -> After) | Errors > 0.95 (Before -> After) |
|---|---:|---|---|---|---|---|
| cnn | 1.042575 | 0.011112 -> 0.007292 | 0.070187 -> 0.070200 | 0.134052 -> 0.134020 | 5 -> 5 | 17 -> 15 |
| hybrid | 1.410662 | 0.014005 -> 0.004829 | 0.048980 -> 0.048408 | 0.105358 -> 0.097665 | 16 -> 2 | 28 -> 18 |

Validation-chosen referral results (`2%`, `5%`, `10%` targets; **thresholds chosen on validation**, copied from [outputs/FINDINGS.md](outputs/FINDINGS.md)):

| Model | Uncertainty Score | Target Ref | Val Threshold | Scans Referred | % Referred | Kept Accuracy |
|---|---|---:|---:|---:|---:|---:|
| cnn | one_minus_max_prob | 2.00% | 0.427083 | 67 | 2.40% | 0.965568 |
| cnn | one_minus_max_prob | 5.00% | 0.300378 | 131 | 4.68% | 0.972618 |
| cnn | one_minus_max_prob | 10.00% | 0.152280 | 292 | 10.44% | 0.983234 |
| cnn | one_minus_margin | 2.00% | 0.809988 | 58 | 2.07% | 0.964221 |
| cnn | one_minus_margin | 5.00% | 0.558749 | 129 | 4.61% | 0.972264 |
| cnn | one_minus_margin | 10.00% | 0.278015 | 289 | 10.33% | 0.983254 |
| cnn | entropy | 2.00% | 0.887327 | 54 | 1.93% | 0.962085 |
| cnn | entropy | 5.00% | 0.703645 | 143 | 5.11% | 0.972118 |
| cnn | entropy | 10.00% | 0.486375 | 293 | 10.48% | 0.984026 |
| cnn | model_disagreement | 2.00% | 1.000000 | 0 | 0.00% | 0.952449 |
| cnn | model_disagreement | 5.00% | 0.000000 | 113 | 4.04% | 0.980999 |
| cnn | model_disagreement | 10.00% | 0.000000 | 113 | 4.04% | 0.980999 |
| hybrid | one_minus_max_prob | 2.00% | 0.321148 | 51 | 1.82% | 0.977422 |
| hybrid | one_minus_max_prob | 5.00% | 0.097725 | 153 | 5.47% | 0.986384 |
| hybrid | one_minus_max_prob | 10.00% | 0.026252 | 318 | 11.37% | 0.990319 |
| hybrid | one_minus_margin | 2.00% | 0.598323 | 59 | 2.11% | 0.978086 |
| hybrid | one_minus_margin | 5.00% | 0.189736 | 152 | 5.43% | 0.986389 |
| hybrid | one_minus_margin | 10.00% | 0.050025 | 305 | 10.90% | 0.990369 |
| hybrid | entropy | 2.00% | 0.668424 | 51 | 1.82% | 0.976693 |
| hybrid | entropy | 5.00% | 0.345408 | 148 | 5.29% | 0.985277 |
| hybrid | entropy | 10.00% | 0.129699 | 314 | 11.23% | 0.990334 |
| hybrid | model_disagreement | 2.00% | 1.000000 | 0 | 0.00% | 0.968538 |
| hybrid | model_disagreement | 5.00% | 0.000000 | 113 | 4.04% | 0.980999 |
| hybrid | model_disagreement | 10.00% | 0.000000 | 113 | 4.04% | 0.980999 |

## Grad-CAM

- **Target layers**: CNN uses `cnn_stage_4_refine_activation`; Hybrid uses `activation_3` (the shared stage-4 convolutional feature map **before** the `spatial_context` + Transformer branch, so it does not show the Transformer branch's contribution).
- **Case selection (`229` unique scans)**: `57` both-wrong scans, `35` high-confidence errors (`> 0.95`), and `160` correctly classified controls (`20` per class, `seed=42`).
- **Warning**: Heat maps show where the model looked, not proof of why it was right or wrong. Some confident hybrid errors put heat off the retina or on image borders.
- **Contact sheets**: [outputs/gradcam/contact_sheet_both_wrong.jpg](outputs/gradcam/contact_sheet_both_wrong.jpg), [outputs/gradcam/contact_sheet_high_conf_errors.jpg](outputs/gradcam/contact_sheet_high_conf_errors.jpg), [outputs/gradcam/contact_sheet_correct_sample.jpg](outputs/gradcam/contact_sheet_correct_sample.jpg).
- **Regenerate overlays and contact sheets**:
  ```bash
  python -m octtrust gradcam --bundle data/raw/20261122_003514_875687 --dataset-dir <path> --cnn-checkpoint <path> --hybrid-checkpoint <path> --output-dir outputs/gradcam
  ```

## Figures

Running `octtrust report` generates the following figures under `outputs/figures/`:

![Hybrid CNN-Transformer Risk-Coverage Curves](outputs/figures/risk_coverage_hybrid.png)

![Hybrid CNN-Transformer Reliability Diagram](outputs/figures/reliability_hybrid.png)

- Reliability diagrams: [outputs/figures/reliability_cnn.png](outputs/figures/reliability_cnn.png), [outputs/figures/reliability_hybrid.png](outputs/figures/reliability_hybrid.png)
- Confidence histograms (correct vs wrong): [outputs/figures/confidence_hist_cnn.png](outputs/figures/confidence_hist_cnn.png), [outputs/figures/confidence_hist_hybrid.png](outputs/figures/confidence_hist_hybrid.png)
- Risk–coverage curves (*exploratory, test set, no validation probabilities available*): [outputs/figures/risk_coverage_cnn.png](outputs/figures/risk_coverage_cnn.png), [outputs/figures/risk_coverage_hybrid.png](outputs/figures/risk_coverage_hybrid.png)
- Grad-CAM contact sheets: [contact_sheet_both_wrong.jpg](outputs/gradcam/contact_sheet_both_wrong.jpg), [contact_sheet_high_conf_errors.jpg](outputs/gradcam/contact_sheet_high_conf_errors.jpg), [contact_sheet_correct_sample.jpg](outputs/gradcam/contact_sheet_correct_sample.jpg) (see [Grad-CAM](#grad-cam) for details and caveats).

## LIMITATIONS

1. **Test set seen in earlier work**: The shared cleaned test split (`2,797` images) was examined in prior work on this dataset; these metrics represent evaluation on a shared cleaned test split rather than an untouched prospective test cohort.
2. **Raw bundle lacked validation probabilities**: Only test-split `predictions.csv` files exist inside `data/raw/`, so the 2-fold cross-fit thresholds in `outputs/referral.csv` remain **exploratory only**. Validation-fitted temperature scaling and referral thresholds (`thresholds chosen on validation`) use validation predictions replayed from the original verified checkpoints into `data/derived/`.
3. **Exact-byte deduplication only; patient independence not established**: Dataset cleaning computed SHA-256 hashes over raw file bytes (`24,000 -> 23,850` images) and did not check near-duplicates or re-encoded copies. Filenames are anonymized, and **patient-level independence across train/val/test splits is not established**.
4. **Confounded architectural differences**: The CNN (`238,888` parameters, `25` epochs completed, best epoch `15`) and Hybrid (`521,768` parameters, `31` epochs completed, best epoch `21`) differ in parameter count, capacity, branching, and training length, so observed gains cannot be credited to self-attention alone.
5. **Not clinically validated**: `octtrust` is an offline research analysis package over saved predictions and makes **no claims of clinical use, diagnosis, or patient-level validity**.
