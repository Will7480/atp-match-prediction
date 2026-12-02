# Frozen-model evaluation: 2024–2025

The user authorized this evaluation on 1 December 2026. The exact previously selected models were evaluated without refitting or changing hyperparameters, blend weights, the 21-day buffer, the .5 decision threshold, eligible targets, or missing-price fallback. Coefficients remain fitted through 2022.

| Period | Model | Correct / matches | Accuracy | Log loss | Brier | AUC |
|---|---|---:|---:|---:|---:|---:|
| 2023 replay | R5 history-only | 1,715 / 2,588 | 66.27% | 0.6099 | 0.2117 | 0.7262 |
| 2023 replay | Opening odds + fixed fallback | 1,728 / 2,588 | 66.77% | 0.5916 | 0.2042 | 0.7446 |
| 2023 replay | Opening odds + history | 1,760 / 2,588 | 68.01% | 0.5967 | 0.2064 | 0.7404 |
| 2024 | R5 history-only | 1,733 / 2,590 | 66.91% | 0.5971 | 0.2069 | 0.7355 |
| 2024 | Opening odds + fixed fallback | 1,761 / 2,590 | 67.99% | 0.5866 | 0.2018 | 0.7514 |
| 2024 | Opening odds + history | 1,743 / 2,590 | 67.30% | 0.5919 | 0.2043 | 0.7437 |
| 2025 | R5 history-only | 1,640 / 2,498 | 65.65% | 0.6133 | 0.2132 | 0.7208 |
| 2025 | Opening odds + fixed fallback | 1,692 / 2,498 | 67.73% | 0.5963 | 0.2061 | 0.7397 |
| 2025 | Opening odds + history | 1,697 / 2,498 | 67.93% | 0.6022 | 0.2084 | 0.7358 |
| 2024–2025 | R5 history-only | 3,373 / 5,088 | 66.29% | 0.6050 | 0.2100 | 0.7284 |
| 2024–2025 | Opening odds + fixed fallback | 3,453 / 5,088 | 67.87% | 0.5913 | 0.2039 | 0.7458 |
| 2024–2025 | Opening odds + history | 3,440 / 5,088 | 67.61% | 0.5970 | 0.2063 | 0.7400 |

The 2023 development gain does not persist in the combined final period: the correction loses 18 correct predictions relative to opening odds in 2024, gains 5 in 2025, and loses 13 overall (−0.26 percentage points). Its log loss, Brier score and AUC also worsen. No replacement model or coefficient is selected after seeing these results.

## Coverage and data

All 5,088 targets are retained. Usable matched opening prices cover 2,012/2,590 (2024) and 2,362/2,498 (2025). The remaining 578 and 136 use exactly the saved R4 `add_age_spline_C0.01` reference, in both market systems. This dependency is part of the original 68.01% system; replacing it with R5 would change the model.

On the secondary price-covered subset (4,374 rows), raw opening odds score 2,981/4,374 = 68.15%, versus 2,968/4,374 = 67.86% for the correction. These are coverage diagnostics, not a replacement denominator. Most unmatched 2024 records fail the original player-pair/date/surface/round candidate test; the protocol does not relax matching after scoring.

[Valuebetennis](https://www.valuebetennis.com/en/donnees.htm) supplied the Pinnacle archives for 2024 and 2025, under CC BY 4.0. Quote timestamps are absent. Download hashes, counts and URLs are in `market_manifest.json`. Test-period outcome labels were restored from the existing pinned Tour/Challenger/qualifying files by unique source match ID, with player/date/surface checks. Inventory membership and all original data hashes remain unchanged.

## Verification and interpretation

- Both model hashes match the protocol recorded before test evaluation; zero new fits.
- All 326 reconstructed 2023 features match the archived matrix exactly (max error 0). Both selected development prediction vectors and the odds baseline replay within 1e−12.
- Default development callers retain the 2023 boundary. Only the explicit final-evaluation context extends feature construction to 2025. Existing tests plus final-scope tests cover default rejection, scope restoration, cutoff inclusivity, and outcome-blind odds matching.
- Earlier test-period results can update later historical features only under T−21; model coefficients remain fixed. Target labels are removed before feature construction and odds linkage.
- These are new scores for the two selected versions, but an earlier project model had already been evaluated on these calendar years. Do not describe them as a project-wide never-inspected holdout.

## Reproduction

From this worktree, with the original sibling model archive present: `../atp-match-prediction/.venv/bin/python -m scripts.evaluate_frozen_final`. The runner verifies model and inventory hashes and reads the fixed protocol; it performs inference and evaluation only. Source CSVs and feature matrices remain local. `scores.csv`, `coverage.csv`, `replay_checks.json`, and `test_predictions.csv.gz` provide the compact evidence.
