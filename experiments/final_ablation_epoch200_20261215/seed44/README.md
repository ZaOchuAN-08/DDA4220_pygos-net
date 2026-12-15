# Windows CUDA 200-epoch ablation · seed 44

Shared initialization across four models. Validation on 146 images. Earliest minimum of validation MAE + RMSE across epochs 1–200. Test held out.

All models used 5933b6d.

| Model | Best epoch | Validation MAE | Validation RMSE | Best MAE + RMSE | Epoch 200 MAE + RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline | 186 | 19.7773 | 39.7229 | 59.5002 | 88.3105 |
| +DCB | 91 | 21.4524 | 43.4759 | 64.9282 | 72.9552 |
| +HN | 80 | 20.1171 | 39.5634 | 59.6805 | 84.0302 |
| Full | 195 | 19.4330 | 41.4209 | 60.8539 | 82.1451 |

![Training and validation curves](learning-curves.png)

See summary.json for final-20 statistics and checkpoint fingerprints. The weights remain local.
