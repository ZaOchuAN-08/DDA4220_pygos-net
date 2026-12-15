# Validation ablation · seeds 42–44

[Seed 42](../final_ablation_epoch200_20261211/) · [Seed 43](seed43/) · [Seed 44](seed44/)

Each seed contributes one run per model. Seed 43 Baseline and Full reuse the two runs reported in the [prior diagnostics](../final_validation_diagnostics_20261213/seed43/). Do not double-count them. All values below use validation data only.

| Model | MAE | RMSE | MAE + RMSE |
|---|---:|---:|---:|
| Baseline | 19.42 ± 0.80 | 39.75 ± 0.51 | 59.17 ± 1.28 |
| +DCB | 20.21 ± 1.29 | 40.68 ± 2.59 | 60.89 ± 3.51 |
| +HN | 20.14 ± 0.50 | 40.24 ± 0.65 | 60.38 ± 0.64 |
| Full | 18.86 ± 0.54 | 39.61 ± 1.58 | 58.47 ± 2.10 |

[Mean and sample SD](summary.csv) across three seeds at the earliest minimum validation MAE + RMSE over epochs 1–200. DCB and HN denote +DCB and +HN. [Paired gains](paired.csv) equal Baseline minus Full. Full reduced MAE in all three seeds and reduced the combined score in two. At seed 44 the RMSE increase outweighed the MAE reduction.

[Selection sensitivity](selection_sensitivity.csv) averages per-run scores across seeds. The official rule favors Full. Retrospective selection over epochs 101–200 favors Baseline. Last score and last-20 mean refer to epoch 200 and epochs 181–200, respectively. All calculations use unrounded values. Config output paths are relative and test manifest fields are omitted. The metadata records the actual code versions.

![Three-seed validation](ablation.png)
