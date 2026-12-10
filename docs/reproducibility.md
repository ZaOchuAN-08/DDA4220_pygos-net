# Reproduce the Final Baseline

## Data and split

The paper/proposal specifies 738 tiles and a 446/146/146 train/validation/test split. The distributed Dryad archive does not include a per-image split list in its root. `scripts/prepare_data.py` therefore creates a fixed-seed random reconstruction with seed 42 and writes the exact selected filenames to JSONL. This is a reproducible local split, not a recovered original-author split.

The Labelbox export audit and generated manifests are described in [the Final data and training report sections](final_report_a.md). The Final runs use the LUKE overlap policy. The four JSON reports under `experiments/data_audit/` capture the source version, annotation reconciliation, split checks, and density mass checks.

Install the project into a Python environment with an appropriate CUDA-enabled PyTorch build for formal training. From the repository root, run:

```bash
python -m pip install -e ".[dev]"
python scripts/audit_final_data.py
python -m pytest
```

To rebuild manifests from a fresh copy of the dataset, use `python scripts/prepare_data.py --archive <dryad-zip> --seed 42 --duplicate-source LUKE`. With the repository's extracted raw tree, use `python scripts/prepare_data.py --use-local-raw --seed 42 --duplicate-source LUKE`. Preparation writes the manifest and split files. The read-only audit of the input data is a separate command and writes the four reports.

## Targets

- Each Labelbox bounding box is converted to a point at `(left + width/2, top + height/2)`.
- A normalized isotropic Gaussian with sigma 4 input pixels is rendered around each point.
- Each point contributes one unit of density mass, including points near image borders.
- The 448x448 density map is sum-pooled into a 56x56 target (stride 8); its sum remains the image count.
- Segmentation support is `density_target > 1e-3` at stride-8 resolution.
- Training randomly crops 256x256 images and rebuilds the density target from points inside the crop. Horizontal flipping also transforms point coordinates.
- Validation and test use full 448x448 images.

## Training protocol

The Final YAML and checkpoint rule are described in [the Final training protocol](final_training_protocol.md). Start and resume the seed-42 Baseline with:

```bash
python scripts/train.py --config configs/final/baseline.yaml --require-cuda
python scripts/train.py --config configs/final/baseline.yaml --require-cuda --resume experiments/final/baseline/seed_42/last.pt
```

Verify B's shared weights independently with `python scripts/prepare_initial_weights.py --output initialization/shared_init_seed42.pt --verify-only`. The seed-42 Final configuration checks the artifact's SHA-256 from `common_training.yaml` and the model loads the bundled VGG-19 ImageNet weights from that artifact. With additional seeds, use a matching artifact and digest for each seed.

Use `--stop-after N` to pause after epoch N while preserving the configured total budget. For a separate debug run, use `--epochs 2 --output-dir outputs/final-baseline-smoke`. Debug runs before the checkpoint selection window produce `last.pt`.

Use `experiments/final/baseline/seed_42/history.csv` to inspect learning rate, training loss components, validation MAE and RMSE, and per-epoch runtime. Check `run_metadata.json` for software versions, hardware, Git state, and input hashes. Use `config.yaml` for the resolved training configuration. Compare `best.pt` and `last.pt` using the checkpoint epoch and the corresponding CSV rows.

For the A portion of the submission bundle, include the source, scripts, configs, tests, docs, four audit JSON reports, manifest and split files, and the completed Baseline bundle. Keep the shared initialization and checkpoint weights in the bundle or alongside it in group storage with their paths and SHA-256 values recorded. Review permissions and size limits before bundling the raw images.

## Shared interface with B and C

Model: `model(images) -> {"density": raw_density, "segmentation": segmentation_probabilities}`.

Loss: `criterion(outputs, batch) -> {"total": scalar, ...}`. `batch` contains `image`, `density`, `seg_mask`, `count`, `tier`, `image_id`.

The trainer applies the proposal's inference mask only for counting: `D_out = D * 1[S >= 0.5]`. The loss receives the raw density output so C can compute background loss before output masking.
