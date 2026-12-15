# Windows CUDA 200-epoch ablation · seed 43

Shared initialization across four models. Validation on 146 images. Earliest minimum of validation MAE + RMSE across epochs 1–200. Test held out.

Baseline and Full used a9e700b with a local change exposing the background factor, set to 0.10. +DCB and +HN used 5933b6d. The top-level commit is null because revisions differ. See each run for the actual revision.

| Model | Best epoch | Validation MAE | Validation RMSE | Best MAE + RMSE | Epoch 200 MAE + RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline | 46 | 19.9709 | 40.2730 | 60.2440 | 85.9438 |
| +DCB | 110 | 18.8717 | 40.1997 | 59.0715 | 85.4811 |
| +HN | 166 | 19.6550 | 40.8535 | 60.5085 | 91.5675 |
| Full | 146 | 18.7792 | 38.8897 | 57.6689 | 95.3108 |

![Training and validation curves](learning-curves.png)

See summary.json for final-20 statistics and checkpoint fingerprints. The weights remain local.
