# Final training protocol

Use `configs/final/common_training.yaml` as the shared protocol and inherit it from each variant configuration. The current seed-42 Baseline configuration sets `model.kwargs.use_dcb` and `loss.kwargs.use_hard_negative` to `false`. Keep architecture and loss choices in the variant YAML and use the same shared training configuration for the four-way comparison.

| Setting | Current protocol |
| --- | --- |
| Data | Fixed BAS manifests with 446 training, 146 validation, and 146 test images |
| Augmentation | 256 × 256 random crop, horizontal flip with probability 0.5, ImageNet normalization |
| Validation | Full 448 × 448 images every epoch, segmentation probability threshold of 0.5 for counting |
| Density target | Gaussian σ = 4 input pixels, sum-pooling stride 8, support threshold 0.001 |
| Initialization | B's seed-42 artifact with VGG-19 `IMAGENET1K_V1`, identical encoder and head parameters across all variants, and identical DCB parameters for DCB and Full |
| Optimizer | Adam with learning rate `1e-5` and weight decay `1e-4` |
| Budget | Batch size 1, 200 epochs, seed 42 |
| Checkpoint rule | Lowest validation MAE + RMSE from epoch 101, with the earlier epoch winning ties |

Use the training split for updates and the validation split for model selection. Give the test manifest and selected checkpoint to the evaluation owner once the protocol is frozen. Use the same seed roster across variants. Start with seed 42 and report the number of completed seeds explicitly.

All seed-42 variants use `initialization/shared_init_seed42.pt`, prepared by B. The training entry point checks the file against `shared_initialization_sha256` before constructing the model and records the verified digest in the run metadata. New runs construct the model with `pretrained: false` and load B's weights, which already include the ImageNet encoder. Models with DCB load the DCB tensors from the same artifact. After model and loss setup, the entry point resets the training RNG before building the optimizer and data loaders. On resume, it verifies the artifact and restores model and RNG state from the run checkpoint. Before adding another seed, use B's preparation tool to create that seed's artifact and update the configured seed, path, and digest together.

Each run writes `history.csv`, `config.yaml`, and `run_metadata.json` in its own directory. The CSV records training loss components, validation metrics, learning rate, epoch duration, and peak CUDA memory when applicable. `best.pt` is the selected checkpoint. `best_mae.pt` and `best_rmse.pt` are diagnostic checkpoints from the same selection window, and `last.pt` is written every epoch. Keep run bundles and large weights in group storage.

The trainer saves model, optimizer, optional scheduler, and Python, NumPy, PyTorch CPU and CUDA random states at epoch boundaries. It also saves both DataLoader generators. Worker processes are recreated and seeded per epoch when enabled. The current protocol uses full precision and PyTorch's default random sampler backed by the saved train generator. Use the same software, hardware, and worker configuration for a reproducibility comparison. Older checkpoints can restore weights and optimizer state, with the available random state determined by what they recorded.

## Integration handoff

- **B** inherits the shared YAML, sets `model.kwargs.use_dcb`, and checks that the common encoder and head tensors load. The trainer consumes raw `density` and segmentation probabilities. `CombinedLoss` also consumes `segmentation_logits`.
- **C** controls `loss.kwargs.use_hard_negative` and its hyperparameters. The trainer logs `total`, `structural`, `segmentation`, and `background` when returned by the loss. The loss receives density before output masking.
- **D** receives the selected checkpoint with its effective `config.yaml`, `history.csv`, manifest and initialization hashes, and `run_metadata.json`. `scripts/test_real_data_pipeline.py` is the existing checkpoint loader and CSV count prediction entry point. The tier evaluator in `scripts/evaluate.py` expects a JSON list of evaluation keys and per-tile density maps. At integration, build keys from the audited manifest's `annotation_source` and `image_id`, using the evaluator's site capitalization. Export raw density and segmentation probabilities so the evaluation mask is applied once.
