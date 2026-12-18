# PyGOS-Net · Member C handoff

## Deliverables for manuscript integration

| Deliverable | Manuscript location | Handoff |
|---|---|---|
| Loss formulation and hard-negative mining | §4.3 | Manuscript text and equations below |
| Notation check for training and inference | §4.4 | Implementation check for Member B below |
| Table A and Figure A | §§5.4–5.5 | Three-seed validation ablation, four models, mean ± sample SD |
| Figure B | §5.5 | Five completed same-seed Baseline–Full validation pairs, with per-pair deltas |
| Table B | §5.6 | Tuning inventory and interpretation, with checkpoint-level CSV |
| Held-out test table | §5.4 | Published test results for the original and extended cohorts |

The handoff archive contains the figures as vector PDFs and 360 dpi PNGs, the underlying CSVs, and `build_member_c.py`. Member D can use the captions and text below for the manuscript. The source paths are relative to the PyGOS-Net repository unless otherwise noted.

## §4.3 Loss functions and hard-negative mining

Let $\widehat D$ denote the nonnegative density predicted by the density head before the final output mask, $D^{\ast}$ the ground-truth density, and $z$ the segmentation logits. Let $M$ be the ground-truth structural support and $S$ the binary segmentation target. The standard dataset supplies a support map obtained by thresholding the stride-8 target density at $10^{-3}$. When the batch supplies no separate structural support, the loss uses $M=S$.

The structural term supervises the arrangement of density on the annotated support at three spatial scales. Both maps are masked before pooling. Let $P_1$ be the identity and $P_2,P_4$ be nonoverlapping average pooling with factors 2 and 4. The implementation averages one minus local SSIM across the three scales.

$$
\mathcal L_{\mathrm{dens}}=\frac{1}{3}\sum_{s\in\{1,2,4\}}
\left[1-\operatorname{SSIM}\bigl(P_s(\widehat D\odot M),\ P_s(D^{\ast}\odot M)\bigr)\right].
$$

Local SSIM uses a window up to $7\times7$ and a data range of 1. The segmentation objective is pixel-wise binary cross-entropy evaluated directly from logits. With foreground and background weights $w_+,w_-$, let $w_i=w_+$ when $S_i\ge0.5$ and $w_i=w_-$ otherwise. The formal experiments set both weights to 1.

$$
\mathcal L_{\mathrm{seg}}=
\frac{\sum_i w_i\,[\operatorname{softplus}(z_i)-S_i z_i]}{\sum_i w_i}.
$$

For image $b$, the eligible background set $\mathcal B_b$ excludes the square dilation of $M$ by a one-cell margin and all cells with strictly positive target density, including the tails of the truncated Gaussian. If a valid-region mask is supplied, mining is further restricted to its valid cells. The dense term penalizes diffuse background density. The hard term emphasizes the largest false density responses. For $N_b=|\mathcal B_b|>0$, let $\mathcal K_b$ contain the $k_b=\max(1,\lceil\rho N_b\rceil)$ eligible cells with the largest $\widehat D$. The indices are selected using detached predictions, and gradients pass through the selected density values.

$$
\begin{aligned}
\ell_{\mathrm{bg},b}
&=(1-\eta)\frac{1}{N_b}\sum_{i\in\mathcal B_b}\widehat D_{b,i}^{\,2}
+\eta\frac{1}{k_b}\sum_{i\in\mathcal K_b}\widehat D_{b,i}^{\,2},\\
\mathcal L_{\mathrm{bg}}&=\frac{1}{B}\sum_{b=1}^{B}\ell_{\mathrm{bg},b},\\
\mathcal L&=\mathcal L_{\mathrm{dens}}
+\lambda_{\mathrm{seg}}\mathcal L_{\mathrm{seg}}
+h\lambda_{\mathrm{bg}}\mathcal L_{\mathrm{bg}}.
\end{aligned}
$$

An image with no eligible cells contributes zero to $\mathcal L_{\mathrm{bg}}$. The formal settings are $\lambda_{\mathrm{seg}}=0.10$, $\lambda_{\mathrm{bg}}=0.05$, $\eta=0.50$, and $\rho=0.10$. The Hard Negative switch $h$ is enabled in +HN and Full and disabled in Baseline and +DCB. The DCB switch independently controls the encoder context block. The formal ablations set the Hard Negative switch explicitly. The code also supports a legacy background MSE mode when that switch is omitted.

**§4.4 notation check for Member B.** Use $p_i=\sigma(z_i)$ for the segmentation probability. The internal feature gate retains full feature strength at $p_i\ge0.50$ and retains 0.10 times the feature strength otherwise in the formal setup. Apply the §4.3 losses to $\widehat D$ and $z$. In validation and inference, compute $\widehat C=\sum_i \widehat D_i\,\mathbf 1[p_i\ge0.50]$ directly on the stride-8 grid. Training's hard feature gate and inference's final density mask are distinct operations. The target uses count-preserving sum pooling, so the count follows from the grid sum.

Implementation sources are `src/pygosnet/losses/{combined,structural,segmentation,background}.py`, `src/pygosnet/data/{dataset,density}.py`, `src/pygosnet/models/pygosnet.py`, `src/pygosnet/engine/trainer.py`, and `configs/final/common_training.yaml`.

## Table A. Original validation ablation

| Model | DCB | Hard Negative | Seeds | MAE ↓ | RMSE ↓ |
|---|:---:|:---:|---:|---:|---:|
| Baseline | Off | Off | 3 | 19.42 ± 0.80 | 39.75 ± 0.51 |
| +DCB | On | Off | 3 | 20.21 ± 1.29 | 40.68 ± 2.59 |
| +HN | Off | On | 3 | 20.14 ± 0.50 | 40.24 ± 0.65 |
| Full | On | On | 3 | **18.86 ± 0.54** | **39.61 ± 1.58** |

**Table A caption.** Validation counting errors over the original common seeds 42–44. Each run trained for 200 epochs and selected the earliest checkpoint with the lowest validation MAE + RMSE. Each checkpoint was scored on the same 146 validation images at an output-mask threshold of 0.50. Entries report mean ± sample SD across seeds in penguins per image. Lower is better. Sources are `experiments/final_ablation_epoch200_20261215/summary.csv` and `experiments/final_ablation_epoch200_20261216/validation.csv`.

**Figure A caption.** Validation MAE (a) and RMSE (b) for the four-model ablation on seeds 42–44. Bars show the mean and whiskers show ±1 sample SD across the three seeds. The labels above the whiskers report means. Lower is better. Figure data are in `table_A_validation.csv` and `validation_and_test_per_seed.csv`.

The Full model had the lowest mean validation MAE and RMSE in the original cohort. The differences from Baseline were 0.55 MAE and 0.14 RMSE. Both single-module variants had higher mean validation errors than Baseline on these three seeds.

## Figure B. Baseline–Full validation pairs

| Seed | Baseline / Full best epoch | ΔMAE | ΔRMSE | Δ(MAE + RMSE) |
|---:|---:|---:|---:|---:|
| 42 | 150 / 93 | −0.13 | −0.73 | −0.86 |
| 43 | 46 / 146 | −1.19 | −1.38 | −2.58 |
| 44 | 186 / 195 | −0.34 | +1.70 | +1.35 |
| 45 | 166 / 115 | −1.20 | +1.32 | +0.12 |
| 46 | 168 / 62 | +0.30 | −0.87 | −0.57 |
| Mean ± sample SD | 5 pairs | −0.51 ± 0.67 | +0.01 ± 1.40 | −0.50 ± 1.44 |

**Figure B caption.** Paired validation MAE (a) and RMSE (b) for Baseline and Full after 200 epochs. Each line connects the two validation-selected checkpoints for one seed. Solid lines denote seeds 42–44 and dashed lines denote the supplemental Baseline–Full pairs at seeds 45–46. Lower is better. Numerical deltas are Full minus Baseline. Sources are `experiments/final_ablation_epoch200_20261216/{validation,paired}.csv` and `results/a_seed45_46_epoch200_20261215/`.

Full lowered MAE in four of five pairs and RMSE in three of five. The average paired RMSE difference was close to zero. The seed 45–46 Baseline and Full pairs shared settings, initialization within seed, and hardware within each pair. The later +DCB and +HN supplements for those seeds used a different training environment and are outside Table A's original cohort.

## Table B. Validation tuning

The full `table_B_tuning.csv` reports the configuration field, setting, seed, training budget, analyzed window, checkpoint type and epoch, threshold, MAE, RMSE, score, and available endpoint statistics. Blank cells indicate unavailable values. Scores below are validation MAE + RMSE in the order of the settings shown. Each row uses one seed, and repeat runs of the same seed remain separate records.

| Field and settings | Model, seed | Analyzed epochs | Best score by setting | Design |
|---|---|---:|---|---|
| `feature_background_factor` 0.10 → 0.20 | +DCB, 42 | 50 | 63.93 → 64.24 | Independent training runs |
| `feature_background_factor` 0.10 → 0.20 | Full, 42 | 50 | 64.07 → 62.39 | Independent training runs |
| `feature_background_factor` 0.10 → 0.20 | Full, 43 | 50 | 65.55 → 61.42 | Matched training pair |
| `feature_background_factor` 0.10 → 0.20 | Full, 43 | 200 | 57.67 → 59.13 | Matched training pair |
| Output threshold 0.45 / 0.50 / 0.55 | Full, 42 | 200 | 56.83 / 56.90 / 57.12 | Same best checkpoint, epoch 93 |
| `dcb_mix` α = 1.00 → 0.50 | Full, 42 | 50 | 67.85 → 64.84 | Matched training pair |
| `dcb_mix` α = 1.00 → 0.50 | Full, 43 | 50 | 64.30 → 65.95 | Matched training pair |
| `lambda_bg` 0.025 / 0.05 / 0.10 | +HN, 42 | 50 | 66.32 / 59.43 / 63.06 | Training sweep |
| `encoder_lr` 1e−5 → 3e−6 | Baseline, 42 | 50 | 62.66 → 65.46 | Cross-device pilot against historical prefix |
| `encoder_lr` 1e−5 → 3e−6 | Full, 42 | 50 | 64.69 → 66.63 | Cross-device pilot against historical prefix |
| `encoder_lr` 1e−5 → 3e−6 | Baseline, 42 | 100 | 60.89 → 63.58 | Matched training pair |
| `encoder_lr` 1e−5 → 3e−6 | Baseline, 42 | 200 | 58.69 → 59.97 | Matched training pair |
| `encoder_lr` 1e−5 → 3e−6 | Full, 42 | 200 | 58.87 → 64.70 | Matched training pair |
| `rho` 0.10 → 0.05 | +HN, 42 | 50 / 100 | 67.00 → 62.11 / 60.95 → 60.76 | Separate C runs against historical prefixes |
| `rho` 0.10 → 0.05 | Full, 42 | 50 / 100 | 64.69 → 60.45 / 56.90 → 59.26 | Separate C runs against historical prefixes |
| `rho` 0.10 → 0.05 | Full, 42 | 200 | 58.45 → 57.50 | Matched B training pair |

**Table B caption.** Single-seed validation tuning, reported at matched analysis windows within each contrast. An analysis window can be a prefix of a longer training budget. Training sweeps use the earliest minimum of MAE + RMSE within the stated window. Threshold sweeps re-score fixed checkpoints and distinguish best and last. Training sweeps retain the formal inference threshold of 0.50. The CSV also includes the original background-factor control prefixes and the complete threshold grid. Sources are `experiments/final_validation_diagnostics_20261213/tuning/`, `experiments/abc_pilot_50_20261213/`, `experiments/abc_{baseline,full}_lr_paired/`, `results/c_rho_summary.csv`, `results/c_rho_full/snapshot/`, `../results_100/c_rho_plus_hn/snapshot/`, and `results/b_rho_full_epoch200_20261215/`.

**Feature retention and inference threshold.** The seed-42 Full 2×2 comparison separates feature retention during training from the output threshold applied to each saved checkpoint. At thresholds 0.45 and 0.50, the score was 63.82 and 64.07 for a retention factor of 0.10, compared with 61.38 and 62.39 for 0.20. Across the four formal seed-42 models and their best and last checkpoints, changing the threshold among 0.45, 0.50, and 0.55 changed the score by at most 1.45 per checkpoint. For seed 43 at 200 epochs, the 0.20 feature factor raised the best score by 1.46 while lowering the final-20 mean from 85.03 to 82.48. The change in ranking across budgets limits the interpretation of the short runs. The two α seeds also favored different settings.

**Learning rate and mining fraction.** Lowering the encoder learning rate while retaining the other parameter groups at 1e−5 worsened the best score in all three matched learning-rate pairs. The original C 50-epoch pilots favored ρ = 0.05 on the best score, although the Full final-20 mean rose from 96.03 to 100.73. In the separate 100-epoch follow-up, the +HN best-score gap narrowed to 0.19, and Full favored ρ = 0.10 on best score by 2.36. Its ρ = 0.05 run switched from Tesla T4 to local CPU at epoch 81. In B's same-environment 200-epoch Full pair, ρ = 0.05 lowered the best score by 0.95 and lowered the final-20 mean by 4.45. This single-seed result supports a budget- and protocol-specific observation. The validation ablation and held-out test retain their published checkpoint cohorts.

## Held-out test

| Model | Original MAE, n = 3 ↓ | Original RMSE, n = 3 ↓ | Extended MAE, n = 5 ↓ | Extended RMSE, n = 5 ↓ |
|---|---:|---:|---:|---:|
| Baseline | 22.43 ± 2.53 | 39.29 ± 5.92 | 22.56 ± 1.84 | 40.12 ± 4.80 |
| +DCB | **21.21 ± 0.82** | **36.91 ± 2.22** | **21.47 ± 0.74** | **37.58 ± 2.04** |
| +HN | 22.22 ± 0.60 | 37.97 ± 0.67 | 22.51 ± 1.31 | 39.04 ± 4.36 |
| Full | 22.55 ± 1.00 | 41.09 ± 3.37 | 22.75 ± 1.36 | 41.95 ± 5.42 |

**Test caption.** Mean ± sample SD across seeds on 146 held-out test tiles evaluated with a 0.50 mask threshold and validation-selected checkpoints. The original cohort uses seeds 42–44. The extended analysis includes seeds 45–46 and four supplementary training runs added after the first test review. Both cohorts evaluate the same 146 tiles. +DCB had the lowest mean test MAE and RMSE in both cohorts. Sources are `results/final_test_20261216/{test_results,test_summary,original_three_seed_summary}.csv` and `results/final_test_20261216/protocol.json`.

## Discussion updates from the December 16 final review

**Source overlap.** Validation and test contain distinct tiles drawn from aerial images also represented in training. All 14 test source groups and all 15 validation source groups appear in the training set. Of the 146 test tiles, 128 share an edge with a training tile from the same image. The corresponding validation count is 124 of 146. The results measure generalization to held-out tiles within these sources. Generalization to unseen aerial scenes remains untested. Source is `experiments/final_review_20261216/source_overlap.csv`.

**Uncertainty in the test ranking.** In the extended cohort, the paired mean test RMSE difference for +DCB minus Baseline was −2.54 penguins per image. The 95% percentile interval from shared resampling of test source groups and training seeds was [−8.31, 4.19]. Dropping one test source group at a time with checkpoints fixed gave differences from −3.18 to −0.92. The observed ranking supports a descriptive comparison on this split, with substantial uncertainty in the estimated gain. Source is `experiments/final_review_20261216/paired_intervals.csv`.

**Count error and spatial diagnostics.** Under- and over-counting are the positive parts of ground truth minus prediction and prediction minus ground truth, respectively. Historical `missed_mass` and `true_suppressed_mass` measure point-cell overlap and overlap removed by masking. For spatial interpretation, the updated evaluator computes deficits and excess against the Gaussian training target. Per-image count errors should support any statement about under- or over-counting. Reduced background mass alone does not establish a causal Hard Negative effect. Sources are `docs/eval_protocol.md` and `experiments/final_review_20261216/spatial.csv`.

**Replay and retrospective analyses.** Replaying all 20 selected checkpoints reproduced the archived test MAE and RMSE to within 0.003 and 0.006, respectively. Several evaluation exports have file hashes that differ from the listed originals. The close replay supports numerical reproducibility, while parameter identity remains unverified for exports without the original files. Five-seed ensembles, source-removal diagnostics, and budget analyses are retrospective. The formal test table reports individual-model metrics averaged across seeds. Sources are `experiments/final_review_20261216/{README.md,provenance.csv,weight_checks.csv,ensemble.csv,budget.csv}`.

## Contribution and reproducibility

**Contribution text for the team statement.** Member C documented the structural, segmentation, and hard-negative background objectives, ran the C mining-fraction pilot and follow-up, and consolidated the tuning results. Member C prepared the validation ablation table, the paired analysis, and the corresponding figures, and cross-checked the published held-out test summary for manuscript integration.

The figures and numeric tables can be regenerated with Python and Matplotlib. They were first built at local HEAD `c56a7bfdcadfdde0741f72f2c8d285c3e9468412`; regeneration at `ad46268bc5fcd981c44fbc2f7556217d5c72e072` reproduced all five data CSVs and both PNG figures byte for byte. The discussion above incorporates the final review at the newer commit.

```sh
python build_member_c.py /path/to/DDA4220_pygos-net /path/to/output
```

The optional local +HN 100-epoch follow-up CSV is included only when the sibling `results_100` directory is available. Equations and the §4.4 check above are ready for integration. Member B and Member D can reconcile these symbols with the final typeset Algorithm 1 during manuscript assembly.
