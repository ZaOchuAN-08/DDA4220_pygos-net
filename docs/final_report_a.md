# Final report draft for Member A

## Dataset and preprocessing

We used the March 2023 BAS release of aerial penguin tiles and Labelbox export files. The audit found 738 decodable RGB tiles at 448 × 448 pixels. The four raw exports contain 137,365 annotated objects in 753 records for 740 unique image IDs. Thirteen image IDs have overlapping LUKE and MAISIE records. We used LUKE for these overlaps and carried forward the single available record for other tiles. Two MAISIE records have no matched tile and contain zero objects. The resulting manifest contains 134,767 selected centers, with zero selected coordinates outside the input tiles. [BAS release and file checksums](https://zenodo.org/records/7702635)

| Split | Images | Selected penguin annotations |
| --- | ---: | ---: |
| Train | 446 | 83,875 |
| Validation | 146 | 23,771 |
| Test | 146 | 27,121 |
| Total | 738 | 134,767 |

We reconstructed the published split sizes with a fixed seed of 42. The audit checked the saved order, matched all split rows to the full manifest, and found no shared image IDs or pixel-identical RGB tiles across splits. The split is at the tile level. A test of generalization to unseen sites would require holding out complete sites or source mosaics. [Published split sizes in Qian et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10082175/#ece39903-tbl-0001)

For each Labelbox box we used its center as point supervision. We rendered an isotropic Gaussian with σ = 4 input pixels, truncated and renormalized the kernel near image edges, and sum-pooled to stride 8. We defined support where the pooled density exceeded 0.001. Random 256 × 256 crops and horizontal flips transform the points before target generation. Validation and test use the full tile. The mass check passed on 12 sampled tiles per split and two synthetic cases covering empty annotations and near-edge points.

## Training and reproducibility

The Final Baseline configuration uses a VGG-19 ImageNet-1K V1 encoder, Adam with learning rate `1e-5` and weight decay `1e-4`, batch size 1, and seed 42. DCB and hard-negative suppression are disabled in the Baseline. All seed-42 runs use Member B's untrained initialization artifact. It supplies the same encoder and two heads across all variants and the same DCB parameters for the two DCB-enabled variants. The training entry point verifies the artifact SHA-256 before use and records the verified digest. Model selection uses the smallest validation MAE + RMSE among eligible epochs with the earlier epoch chosen on a tie. The current protocol budgets 200 epochs and begins selection at epoch 101. Training completion and selected metrics should be transcribed from the run's CSV and checkpoint after the experiment finishes.

The run bundle records the effective configuration, source revision and worktree status, manifest and initialization hashes, software, device, and per-epoch losses and validation errors. Epoch checkpoints capture optimizer and random state for training continuation. The validation loop counts by summing the predicted density where the predicted segmentation probability is at least 0.5.

## Annotation discrepancy and limitations

The paper's split totals sum to 135,279. The locally selected LUKE-priority manifest contains 512 fewer annotations. Selecting MAISIE instead yields 134,660, or 619 fewer than the published total. Even allowing a different export choice for each overlapping tile, keeping one record per tile gives a total between 134,566 and 134,861. The available exports and table totals do not identify the remaining per-tile differences. The audit found 46 exact repeated center occurrences across all raw records, 45 of which are in the selected manifest. Identical coordinates alone are insufficient to adjudicate those labels. The four image archives match the published checksums byte for byte. The JSON exports match after normalizing the Windows checkout's line endings to LF. [Qian et al., Table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC10082175/) [Published release checksums](https://zenodo.org/records/7702635)

## Team contribution

Member A prepared and audited the data and density targets, maintained the shared training protocol and epoch-level checkpoint recovery, and prepared the Baseline run and reproducibility package for the ablation and evaluation owners.
