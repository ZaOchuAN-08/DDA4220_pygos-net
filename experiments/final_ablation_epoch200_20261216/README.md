# Five-seed validation ablation · 200 epochs

The 20 runs cover seeds 42–46. The initial 16 runs comprised four models on seeds 42–44 and Baseline and Full on seeds 45–46. The four supplementary runs were planned after reviewing the first test results. Keep that distinction in the report.

| Model | MAE (mean ± SD) | RMSE (mean ± SD) |
|---|---:|---:|
| baseline | 19.57 ± 0.71 | 39.74 ± 0.46 |
| plus_dcb | 20.42 ± 1.09 | 39.48 ± 2.66 |
| plus_hardneg | 20.18 ± 0.51 | 39.75 ± 0.97 |
| pygos_net | 19.06 ± 0.49 | 39.75 ± 1.55 |

Each row summarizes five seeds using sample SD. Use validation.csv for replay metrics and deviations from training history. The score is MAE + RMSE. In paired.csv values are model minus reference, so negative errors favor the model. The earliest validation score minimum from epoch 1 selected the checkpoint. The test split was held out during training.

## Sources

- [Seed 42](../final_ablation_epoch200_20261211/)
- [Seeds 43–44](../final_ablation_epoch200_20261215/)
- [Seeds 45–46 Baseline and Full](../../results/a_seed45_46_epoch200_20261215/)
- [Seed 45 supplements](seed45/) and [seed 46 supplements](seed46/)
- [Final Test](../../results/final_test_20261216/)

The supplementary runs used the RTX 4050 environment. The original seed 45–46 Baseline and Full runs used an RTX 3050. Initialization files have different SHA-256 values across machines. The supplementary tensor digests match the reference in the handoff. The original A files were unavailable for direct tensor comparison. File paths inside archived configurations describe the training machine's repository-relative layout.
