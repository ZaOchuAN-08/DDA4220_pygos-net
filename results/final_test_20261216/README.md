# Final Test · Pygos-Net

[Validation and training records](../../experiments/final_ablation_epoch200_20261216/) · [Five-seed table](test_summary.csv) · [Three-seed table](original_three_seed_summary.csv) · [Figure](five_seed_test.pdf)

| Model | MAE (mean ± SD) | RMSE (mean ± SD) |
|---|---:|---:|
| baseline | 22.56 ± 1.84 | 40.12 ± 4.80 |
| plus_dcb | 21.47 ± 0.74 | 37.58 ± 2.04 |
| plus_hardneg | 22.51 ± 1.31 | 39.04 ± 4.36 |
| pygos_net | 22.75 ± 1.36 | 41.95 ± 5.42 |

## Interpretation

+DCB had the lowest mean MAE and RMSE and the smallest across-seed SD on both metrics. It improved both errors against Baseline in three of five pairs. Full had the lowest L1 errors. +HN had the lowest L3 RMSE. L3 and L4 contained only 14 and 4 images. Treat subgroup findings as exploratory.

## Reading the files

- test_results.csv contains 20 runs. The stage field distinguishes the initial 16 from four supplementary runs added after the first test review. The three-seed summary uses seeds 42–44. The five-seed results include all five seeds and should be identified as an extended analysis.
- Individual runs use the same 146 images. Summary tables give means and sample SD over seeds. The 2,920 rows in per_image.csv are repeated predictions on those images. The score is MAE + RMSE. Paired deltas use model minus reference and cover all six model pairs.
- test_tiers.csv and tier_summary.csv cover L0–L4. diagnostics.csv gives per-run image means. For spatial metrics use density_metrics.csv with valid sample counts. error_sources.csv and masking_effect.csv report the evaluator's tier breakdowns.
- weights.csv lists the SHA-256 of each evaluated file. For seed 45–46 Baseline and Full these identify the evaluation exports. Consult the training README for the cross-device initialization limitation.
- protocol.json records the reference version, hardware, threshold and split hashes. The local evaluation checkout used the same src tree and scripts/evaluate.py as the reference version. Predictions were generated once per selected checkpoint in evaluation mode, then scored from raw density and segmentation using --manifest data/splits/test.jsonl --use-seg --mask-threshold 0.50 --input-stride 8 --sigma 4. Counts sum masked density directly. All 20 runs were checked against direct counts, with maximum absolute discrepancy below 0.000135.
