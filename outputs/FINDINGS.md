# OCTTrust Analysis Findings

Bundle: `20261122_003514_875687` | Test scans: `2797` | Manifest SHA-256: `d09e38c2043e12468c2a488fc34fa4c321ef03200c33da59fc21514b8f8ac695`

> **Scope notice**: Offline analysis of saved predictions only (exploratory, test set, no validation probabilities available). Not clinically validated; makes no claims of clinical use, diagnosis, or patient-level validity.

## 1. Verification

- Overall verification status: `PASS`
- CNN correct: `2664/2797` | Hybrid correct: `2709/2797`

## 2. Classification Performance & Paired Bootstrap 95% CIs

| Metric | CNN (95% CI) | Hybrid (95% CI) | Hybrid - CNN (95% CI) |
|---|---|---|---|
| Accuracy | 0.952449 (0.944575, 0.959957) | 0.968538 (0.962460, 0.974616) | +0.016089 (+0.009296, +0.023597) |
| Macro Precision | 0.952941 (0.945242, 0.960255) | 0.968842 (0.962783, 0.974907) | +0.015901 (+0.009282, +0.023349) |
| Macro Recall | 0.952399 (0.944516, 0.959913) | 0.968507 (0.962422, 0.974590) | +0.016108 (+0.009311, +0.023621) |
| Macro F1 | 0.952331 (0.944450, 0.959795) | 0.968479 (0.962331, 0.974572) | +0.016148 (+0.009352, +0.023693) |

## 3. Model Agreement & Exact McNemar Test

- Both correct: `2633` | Only CNN correct: `31` | Only Hybrid correct: `76` | Both wrong: `57` (`51` same wrong class, `6` different wrong classes)
- Total prediction disagreements: `113` (4.04%); accuracy when both agree (`2684` scans): `0.980999` (98.10%)
- Exact two-sided McNemar test on `31` vs `76` discordant pairs: `p = 1.602859e-05`

## 4. Calibration & High-Confidence Errors

| Model | ECE (15 bins) | Brier Score | NLL | Errors > 0.95 | Errors > 0.99 |
|---|---:|---:|---:|---:|---:|
| CNN | 0.011112 | 0.070187 | 0.134052 | 17 | 5 |
| Hybrid | 0.014005 | 0.048980 | 0.105358 | 28 | 16 |

## 5. Selective Referral Analysis

All referral metrics are labeled **exploratory, test set, no validation probabilities available**.

- Agreement-only operating point (`model_disagreement == 0`): `2684` kept scans (`113` referred, 4.04%), kept-scan accuracy = `0.980999`

| Model | Uncertainty Score | AURC | 2-Fold 5% Cross-Fit Kept Acc (Realized Ref Rate) |
|---|---|---:|---:|
| cnn | one_minus_max_prob | 0.004700 | 0.975214 (5.51%) |
| cnn | one_minus_margin | 0.004668 | 0.974904 (5.26%) |
| cnn | entropy | 0.004870 | 0.971863 (5.18%) |
| cnn | model_disagreement | 0.019586 | 0.981006 (4.04%) |
| hybrid | one_minus_max_prob | 0.002963 | 0.984947 (5.18%) |
| hybrid | one_minus_margin | 0.002948 | 0.985330 (5.18%) |
| hybrid | entropy | 0.002973 | 0.984944 (5.15%) |
| hybrid | model_disagreement | 0.019257 | 0.981006 (4.04%) |

## 6. Error Catalogue & Top Confusion Pairs

- Error catalogue (`error_catalogue.csv`): `69` scans total (`57` both-wrong; `17` CNN errors > 0.95; `28` Hybrid errors > 0.95).
- Top 5 confusion pairs per model (`confusion_pairs.csv`):
  - **cnn**: DRUSEN -> NORMAL (24), DRUSEN -> CNV (21), NORMAL -> DME (20), DME -> NORMAL (16), CNV -> DRUSEN (15)
  - **hybrid**: CNV -> DRUSEN (18), DME -> NORMAL (17), DME -> CNV (13), DRUSEN -> CNV (10), DRUSEN -> NORMAL (10)

## 7. Validation-Fitted Temperature Scaling & Referral Thresholds

Fitted strictly on held-out validation predictions (`N = 2793`) and evaluated on test (`N = 2797`); **thresholds chosen on validation**.

| Model | Fitted T | Test ECE (Before -> After) | Test Brier (Before -> After) | Test NLL (Before -> After) | Errors > 0.99 (Before -> After) | Errors > 0.95 (Before -> After) |
|---|---:|---|---|---|---|---|
| cnn | 1.042575 | 0.011112 -> 0.007292 | 0.070187 -> 0.070200 | 0.134052 -> 0.134020 | 5 -> 5 | 17 -> 15 |
| hybrid | 1.410662 | 0.014005 -> 0.004829 | 0.048980 -> 0.048408 | 0.105358 -> 0.097665 | 16 -> 2 | 28 -> 18 |

Referral results (**thresholds chosen on validation**):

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

## 8. Limitations

- The test split was seen/examined in earlier work; results reflect shared cleaned test-split evaluation rather than an untouched prospective set.
- In the raw evaluation bundle, validation probabilities (`val/predictions.csv`) were absent, so Section 5's 2-fold cross-fit thresholds remain exploratory; Section 7 adds temperature scaling and referral thresholds chosen on replayed validation predictions (`data/derived/`).
- Dataset deduplication used exact file-byte SHA-256 hashes only; near-duplicates were not checked, and patient-level independence across splits is not established.
- CNN and Hybrid differ in parameter count, architecture, and training length; differences cannot be attributed to attention alone.
- This package is not clinically validated and makes no claims of clinical use, diagnosis, or patient-level validity.
