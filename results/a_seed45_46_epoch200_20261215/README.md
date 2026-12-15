# Baseline and Full · seed 45/46 validation pairs

Each run trained for 200 epochs on an RTX 3050 Laptop GPU with PyTorch 2.6.0+cu124 and CUDA 12.4 at commit `bab47dcc6bcffa0849caa345a81e01a9369b3765`. Baseline and Full shared one untrained initialization per seed and used the same 446 training and 146 validation tiles, Adam learning rate `1e-5`, and batch size 1. Full enabled DCB and Hard Negative with `rho=0.10` and `lambda_bg=0.05`. Validation selected the earliest minimum of MAE + RMSE over epochs 1–200. The test split was held out.

| Seed | Model | Best epoch | Validation MAE | Validation RMSE | Score |
| ---: | --- | ---: | ---: | ---: | ---: |
| 45 | Baseline | 166 | 20.3400 | 40.1346 | 60.4746 |
| 45 | Full | 115 | 19.1445 | 41.4545 | 60.5990 |
| 46 | Baseline | 168 | 19.2767 | 39.3168 | 58.5935 |
| 46 | Full | 62 | 19.5770 | 38.4461 | 58.0230 |

[Paired summary](a_seed45_46_summary.csv) uses the existing result column order and appends seed and epoch budget. Deltas equal Full minus the same-seed Baseline. The best-score delta is +0.1244 for seed 45 and −0.5705 for seed 46. Report these as supplemental Baseline–Full pairs alongside the four-model ablation on seeds 42–44. Late statistics use epochs 181–200.

Each snapshot contains the effective configuration, original 200-epoch history, run metadata, and per-image validation predictions from the best checkpoint. The prediction summaries use repository-relative paths and label the evaluated split as validation. The [checkpoint manifest](checkpoint_manifest.json) records the original local paths and SHA-256 values for the separately distributed weights.

[Runtime notes](runtime_notes.json) identify the confirmed standby interruptions in seed 46. Typical epoch-duration summaries omit the affected epochs. The original history files retain the logged times and scores.

![Validation trajectories for the two supplemental seed pairs](learning-curves.png)
