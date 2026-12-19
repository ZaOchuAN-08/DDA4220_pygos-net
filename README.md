# Pygos-Net: Exploring Dilated Context and Background Suppression for Antarctic Penguin Counting

DDA4220 Deep Learning · Fall 2026 · Xinyi Hu, Xuan Zhang, Yibing Zhang, Ruidi Jia

Pygos-Net counts penguins in aerial photographs. A VGG-19 encoder feeds two heads. One predicts where penguins are likely to appear. The other estimates their density. We sum the density in cells with a foreground probability of at least 0.50 to get the count.

We tested two changes to the [segmentation-guided baseline](https://doi.org/10.1002/ece3.9903). The **Dilated Context Block (DCB)** lets both heads see a wider area. The **hard-negative loss (HN)** gives extra weight to strong false responses on the background during training. **Full** combines both.

## Results

**+DCB had the lowest average test error**, with the largest gains on crowded tiles. Compared with Baseline, mean absolute error (MAE) fell by 4.8% and root mean squared error (RMSE) by 6.3%. Both paired 95% bootstrap intervals included zero, so the size and consistency of the gains remain uncertain.

| Model | Validation MAE | Validation RMSE | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|
| Baseline | 19.57 ± 0.71 | 39.74 ± 0.46 | 22.56 ± 1.84 | 40.12 ± 4.80 |
| +DCB | 20.42 ± 1.09 | **39.48 ± 2.66** | **21.47 ± 0.74** | **37.58 ± 2.04** |
| +HN | 20.18 ± 0.51 | 39.75 ± 0.97 | 22.51 ± 1.31 | 39.04 ± 4.36 |
| Full | **19.06 ± 0.49** | 39.75 ± 1.55 | 22.75 ± 1.36 | 41.95 ± 5.42 |

Errors are in penguins per tile, reported as mean ± sample standard deviation across seeds 42–46. Lower is better. We added +DCB and +HN for seeds 45–46 after the first test review, so the five-seed comparison is exploratory.

+HN reduced predicted background density by 48.7% before masking. The baseline mask already removed most of that density, and final MAE changed by just 0.05. Full had the lowest MAE on tiles with 1–100 penguins, but larger errors on crowded tiles outweighed those gains.

[Validation runs](experiments/final_ablation_epoch200_20261216/) · [Test results](results/final_test_20261216/) · [Errors by density](results/final_test_20261216/tier_summary.csv) · [Uncertainty and reproducibility](experiments/final_review_20261216/)

## Quick start

Use Python 3.10 or newer in a virtual environment. Run these commands from the repository root. A full checkout includes the images, split manifests and evaluation weights.

```bash
python -m pip install -e ".[dev]"
python scripts/test_real_data_pipeline.py --checkpoint results/final_test_20261216/eval_weights/seed42_plus_dcb_best_eval.pt --use-dcb --output outputs/seed42_dcb.csv
```

This evaluates one +DCB checkpoint on all 146 test tiles using CUDA if available. Expect MAE around **20.39** and RMSE around **34.65** for seed 42. The script writes per-tile counts to `outputs/seed42_dcb.csv` and metrics to `outputs/seed42_dcb_summary.json`.

Use `--use-dcb` for +DCB and Full, or `--no-use-dcb` for Baseline and +HN. The [main weights folder](results/final_test_20261216/eval_weights/) contains 16 checkpoints. The [other four](results/a_seed45_46_epoch200_20261215/eval_weights/) cover Baseline and Full for seeds 45–46.

## Training

The [final configurations](configs/final/) use the same [seed-42 initialization](initialization/) for shared layers. Choose one command per model. A CUDA GPU is recommended.

```bash
python scripts/train.py --config configs/final/baseline.yaml --output-dir outputs/baseline
python scripts/train.py --config configs/final/plus_dcb.yaml --output-dir outputs/plus_dcb
python scripts/train.py --config configs/final/plus_hardneg.yaml --output-dir outputs/plus_hardneg
python scripts/train.py --config configs/final/pygos_net.yaml --output-dir outputs/pygos_net
```

Each run trains for 200 epochs with Adam, learning rate `1e-5`, weight decay `1e-4` and batch size 1. The earliest epoch with the lowest validation MAE + RMSE determines `best.pt`. To resume a run, repeat its command with `--resume` pointing to its `last.pt`.

## Data and evaluation scope

The [British Antarctic Survey dataset](https://doi.org/10.5061/dryad.8931zcrv8) contains 738 tiles of 448 × 448 pixels. We used box centers as point labels and kept LUKE’s annotations for 13 overlapping image IDs, yielding 134,767 points.

We reconstructed the published split sizes with seed 42 and kept [the same tiles](data/splits/) across runs. Training uses 446 tiles, validation 146 and testing 146. Every test photograph also supplied training tiles, so the results describe new tiles from familiar photographs. Generalization to unseen colonies remains open.

Training uses random 256 × 256 crops and horizontal flips. We regenerate Gaussian targets from the transformed points and sum over 8 × 8 blocks to preserve the count. Validation and testing use full tiles.

## Code and checks

- [Data pipeline](src/pygosnet/data/) and [annotation checks](experiments/data_audit/)
- [Model](src/pygosnet/models/), [losses](src/pygosnet/losses/) and [training loop](src/pygosnet/engine/)
- [Evaluation](src/pygosnet/eval/) and [per-tile test predictions](results/final_test_20261216/per_image.csv)
- [Tests](tests/) — run `python -m pytest -q tests`
