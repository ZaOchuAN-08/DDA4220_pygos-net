# Windows CUDA 200-epoch ablation

All four models were trained for 200 epochs on commit `5933b6d75304d1cd642e41e6ee2b231799ea22a1` with seed 42, batch size 1 and the same shared initialization and dataset manifests. The validation split contains 146 images. The test split was held out.

The trainer selected the checkpoint with the lowest validation MAE + RMSE from epoch 1 onward. The earlier checkpoint wins a tie.

| Model | Best epoch | Validation MAE | Validation RMSE | Best MAE + RMSE | Epoch 200 MAE + RMSE |
|---|---:|---:|---:|---:|---:|
| Baseline | 150 | 18.4994 | 39.2535 | 57.7529 | 73.6367 |
| +DCB | 189 | 20.2955 | 38.3599 | 58.6554 | 74.3407 |
| +HN | 62 | 20.6478 | 40.2990 | 60.9468 | 75.6927 |
| Full | 93 | 18.3722 | 38.5231 | 56.8952 | 82.6585 |

Full had the lowest combined validation score in this single-seed run. Validation scores continued to fluctuate in the final 20 epochs.

![Training and validation curves](learning-curves.png)

Each model folder contains the effective configuration, epoch history and run metadata. The configuration output paths are relative to the repository for portability. The summary includes checkpoint SHA-256 fingerprints and final-20-epoch statistics. Model checkpoint files remain in the original local training directories.
