# PyGOS-Net · Member C mathematical analysis

This note collects the equations for the loss, checkpoint selection, validation ablation, tuning comparisons, and final-review diagnostics. The corresponding manuscript sections are §4.3, §4.4, and §§5.4–5.6. MAE and RMSE have units of penguins per tile.

## 1. Density target, segmentation, and counting

For tile $b$, let $\mathcal A_b$ be its valid point annotations. For each point $a\in\mathcal A_b$, let $W_a$ be its clipped square window of radius $\lceil3\sigma\rceil$ pixels, centered on the rounded annotation location. The kernel itself uses the original annotation coordinates. With $\sigma=4$ pixels, define

$$
g_a(u)=\frac{\mathbf 1[u\in W_a]\exp\!\left(-\frac{\lVert u-a\rVert_2^2}{2\sigma^2}\right)}
{\displaystyle\sum_{v\in W_a}\exp\!\left(-\frac{\lVert v-a\rVert_2^2}{2\sigma^2}\right)},\qquad
D_b^{\mathrm{hi}}(u)=\sum_{a\in\mathcal A_b}g_a(u).
$$

The stride-8 target at grid cell $i$ sums the pixels in its $8\times8$ block $Q_i$. Normalization after clipping and sum pooling preserve count.

$$
D^*_{bi}=\sum_{u\in Q_i}D_b^{\mathrm{hi}}(u),\qquad
C_b=|\mathcal A_b|=\sum_i D^*_{bi},\qquad
M_{bi}=\mathbf 1[D^*_{bi}>10^{-3}].
$$

Let $z_{bi}$ be the segmentation logit, $p_{bi}=\operatorname{sigmoid}(z_{bi})$, and $F_{bi}$ the encoder or DCB feature vector. The formal feature gate retains the fraction $\beta=0.10$ at cells whose probability is below 0.50.

$$
g_\beta(p)=\beta+(1-\beta)\mathbf 1[p\ge0.50],\qquad
\widehat D_b=\operatorname{DensityHead}\bigl(g_\beta(p_b)\odot F_b\bigr).
$$

$\widehat D$ is the density head's nonnegative output before the final output mask. The hard comparison in the feature gate passes no density gradient to the segmentation logit through the comparison. The final mask acts on the predicted density during validation and inference. The threshold $\tau$ is 0.50 in the formal runs.

$$
\widehat D^{\mathrm{out}}_{bi}(\tau)=\widehat D_{bi}\mathbf 1[p_{bi}\ge\tau],\qquad
\widehat C_b(\tau)=\sum_i\widehat D^{\mathrm{out}}_{bi}(\tau),\qquad
\widehat C_b^{\mathrm{raw}}=\sum_i\widehat D_{bi}.
$$

**Sources.** `src/pygosnet/data/density.py`, `src/pygosnet/data/dataset.py`, `src/pygosnet/models/pygosnet.py`, and `src/pygosnet/engine/trainer.py`.

## 2. Training objective

### Structural density loss

The segmentation target is $S_{bi}\in\{0,1\}$. The dataset supplies $S=M$ in the formal batches. The loss can use a separately supplied structural mask $M$. Let $P_s$ denote nonoverlapping average pooling by factor $s$, with $P_1$ the identity. Masking precedes pooling.

$$
\mathcal L_{\mathrm{dens}}=\frac13\sum_{s\in\{1,2,4\}}\left[1-\overline{\operatorname{SSIM}}\bigl(P_s(\widehat D\odot M),\ P_s(D^*\odot M)\bigr)\right].
$$

For maps $X,Y$, the local SSIM of a window is

$$
\operatorname{SSIM}(X,Y)=
\frac{(2\mu_X\mu_Y+C_1)(2\sigma_{XY}+C_2)}
{\max\{(\mu_X^2+\mu_Y^2+C_1)(\sigma_X^2+\sigma_Y^2+C_2),10^{-12}\}},\qquad
C_1=(0.01L)^2,\quad C_2=(0.03L)^2.
$$

Here $L=1$, local means use an odd window up to $7\times7$ with boundary padding excluded, $\sigma_X^2=\max(\mathbb E[X^2]-\mu_X^2,0)$, and $\sigma_{XY}=\mathbb E[XY]-\mu_X\mu_Y$. The overbar denotes the mean over output locations and batch entries.

### Segmentation loss

The implementation uses weighted logit-space binary cross-entropy. Let $w_{bi}=w_+$ at foreground cells and $w_{bi}=w_-$ at background cells. The formal settings use $w_+=w_-=1$.

$$
\mathcal L_{\mathrm{seg}}=\frac{\sum_{b,i}w_{bi}\bigl[\operatorname{softplus}(z_{bi})-S_{bi}z_{bi}\bigr]}{\max\{\sum_{b,i}w_{bi},10^{-8}\}}.
$$

### Background loss and Top-K hard negatives

Let $\operatorname{Dil}_r(M_b)$ be the set of cells reached by square dilation of the structural support by $r=1$ grid cell, and let $V_b$ be the valid-cell set or the entire grid when no valid mask is supplied. For each image,

$$
\mathcal B_b=V_b\setminus\left(\operatorname{Dil}_{1}(M_b)\cup\{i:D^*_{bi}>0\}\right),\qquad N_b=|\mathcal B_b|.
$$

For $N_b>0$, the selected set $\mathcal K_b$ contains the $k_b=\max(1,\lceil\rho N_b\rceil)$ largest raw predictions over $\mathcal B_b$. The implementation detaches the values for index selection and evaluates the penalty using the original predictions.

$$
\begin{aligned}
\ell_{\mathrm{bg},b} &=(1-\eta)\frac1{N_b}\sum_{i\in\mathcal B_b}\widehat D_{bi}^{\,2}
+\eta\frac1{k_b}\sum_{i\in\mathcal K_b}\widehat D_{bi}^{\,2},\qquad N_b>0,\\
\ell_{\mathrm{bg},b}&=0,\qquad N_b=0,\\
\mathcal L_{\mathrm{bg}}&=\frac1B\sum_{b=1}^{B}\ell_{\mathrm{bg},b},\\
\mathcal L&=\mathcal L_{\mathrm{dens}}+\lambda_{\mathrm{seg}}\mathcal L_{\mathrm{seg}}
+h\lambda_{\mathrm{bg}}\mathcal L_{\mathrm{bg}}.
\end{aligned}
$$

The formal settings use $\lambda_{\mathrm{seg}}=0.10$, $\lambda_{\mathrm{bg}}=0.05$, $\eta=0.50$, and $\rho=0.10$. The hard-negative switch has $h=1$ in +HN and Full, and $h=0$ in Baseline and +DCB. DCB is controlled by its own architecture switch. The historical mode that omits the hard-negative switch uses the mean squared prediction on eligible background cells and is outside the four formal configurations.

### What changing $\rho$ does mathematically

For fixed eligibility and a fixed prediction map, let $x_{(1)}\ge\cdots\ge x_{(N_b)}\ge0$ be the sorted raw background values. The Top-K loss is $H_k=k^{-1}\sum_{j=1}^k x_{(j)}^2$. For $1\le k<N_b$,

$$
H_k-H_{k+1}=\frac{H_k-x_{(k+1)}^2}{k+1}\ge0.
$$

Thus $\rho=0.05$ concentrates the hard term on fewer or the same number of cells and weakly increases this term on a fixed map. With the selected indices held fixed, the per-image gradient on an eligible cell is

$$
\frac{\partial\ell_{\mathrm{bg},b}}{\partial\widehat D_{bi}}
=2\widehat D_{bi}\left[\frac{1-\eta}{N_b}+\frac{\eta}{k_b}\mathbf1[i\in\mathcal K_b]\right].
$$

The diffuse term still supervises the entire eligible background. The derivative explains the redistribution of training pressure. The validation effect after retraining is empirical.

**Sources.** `src/pygosnet/losses/{structural,segmentation,background,combined}.py` and `configs/final/common_training.yaml`.

## 3. Checkpoint selection, Table A, and Figure B

For residual $e_i=\widehat C_i-C_i$ on a split of $n$ tiles,

$$
\operatorname{MAE}=\frac1n\sum_{i=1}^{n}|e_i|,\qquad
\operatorname{RMSE}=\sqrt{\frac1n\sum_{i=1}^{n}e_i^2},\qquad
\operatorname{Bias}=\frac1n\sum_{i=1}^{n}e_i.
$$

For an analyzed training window $T$, use the earliest validation minimum of the selection score $q_t$.

$$
q_t=\operatorname{MAE}_{\mathrm{val},t}+\operatorname{RMSE}_{\mathrm{val},t},\qquad
t^*=\min\left\{t\in T:q_t=\min_{j\in T}q_j\right\}.
$$

The reported best MAE and RMSE both come from $t^*$. The final-epoch score is $q_{\max T}$. Test metrics use validation-selected checkpoints. For a metric $m_s$ measured for each of $S$ seeds, the table and error bars use

$$
\overline m=\frac1S\sum_s m_s,\qquad
s_m=\sqrt{\frac1{S-1}\sum_s(m_s-\overline m)^2}.
$$

For Figure B, $\Delta_s=m_{\mathrm{Full},s}-m_{\mathrm{Baseline},s}$ and $\overline\Delta=S^{-1}\sum_s\Delta_s$. Negative values favor Full. The three-seed validation ablation uses seeds 42–44 for all four models. In the five Baseline–Full validation pairs, the average differences were $-0.51$ MAE and $+0.01$ RMSE, with sample SDs $0.67$ and $1.40$, respectively. Full lowered MAE in four of five pairs and RMSE in three of five. The Figure A whiskers describe across-seed dispersion. The paired calculations use the seed as their unit.

**Sources.** `experiments/final_ablation_epoch200_20261216/{validation,paired}.csv`, `results/final_test_20261216/test_results.csv`, and `src/pygosnet/engine/trainer.py`.

## 4. Table B and tuning contrasts

For two settings evaluated under a shared analysis window, define the best-score and late-trajectory contrasts as

$$
\Delta_{\mathrm{best}}=q^*_{\mathrm{new}}-q^*_{\mathrm{control}},\qquad
\Delta_{\mathrm{late}}=\overline q^{\,20}_{\mathrm{new}}-\overline q^{\,20}_{\mathrm{control}},\qquad
\overline q^{\,20}=\frac1{20}\sum_{t=t_{\mathrm{end}}-19}^{t_{\mathrm{end}}}q_t.
$$

The late SD uses the sample SD formula over those 20 epoch scores with divisor 19. It describes temporal variation within one run. For the matched 200-epoch Full pair at seed 42, $\rho:0.10\to0.05$ gave $\Delta_{\mathrm{best}}=-0.95$ and $\Delta_{\mathrm{late}}=-4.45$. The 50- and 100-epoch cross-device pilots are distinct, single-seed comparisons. A 50-epoch prefix of a longer run and a separately launched 50-epoch run have distinct provenance.

A same-checkpoint threshold contrast compares $q(\tau_2)-q(\tau_1)$. For a descriptive feature-retention by threshold contrast, the difference of differences is

$$
I_{\beta,\tau}=[q(0.20,0.50)-q(0.20,0.45)]-[q(0.10,0.50)-q(0.10,0.45)].
$$

In the seed-42 Full 2×2 diagnostic, the scores for thresholds 0.45 and 0.50 were 63.82 and 64.07 at $\beta=0.10$, and 61.38 and 62.39 at $\beta=0.20$. The contrast from unrounded values is $+0.76$ score units. Each feature setting uses its own trained checkpoint, so this calculation describes those two checkpoints.

For DCB × HN, the additive interaction on a metric $m$ is computed within seed as

$$
I_{\mathrm{DCB,HN}}=m_{\mathrm{Full}}-m_{+\mathrm{DCB}}-m_{+\mathrm{HN}}+m_{\mathrm{Baseline}}.
$$

The extended-cohort test RMSE interaction was $+5.44$, with 95% percentile interval $[-2.36,13.89]$. Its sign remains uncertain. This contrasts model variants and their selected checkpoints as evaluated on this split.

**Sources.** `results/b_rho_full_epoch200_20261215/b_rho_summary.csv`, `experiments/final_validation_diagnostics_20261213/tuning/checkpoint-thresholds.csv`, and `experiments/final_review_20261216/paired_intervals.csv`.

## 5. Final-review diagnostics and uncertainty

### Count errors and spatial errors

Define per-tile under-count and over-count as $U_i=(-e_i)_+$ and $O_i=(e_i)_+$, where $(x)_+=\max(x,0)$. Then $e_i=O_i-U_i$, $|e_i|=O_i+U_i$, $\operatorname{Bias}=\overline O-\overline U$, and $\operatorname{MAE}=\overline O+\overline U$.

For a density map $P$ and Gaussian target $D^*$, use $G=\{i:D_i^*>0\}$ for this diagnostic. It is the positive Gaussian support in the target, whereas the training structural mask uses the $10^{-3}$ threshold. The review computes

$$
\begin{aligned}
\mathrm{Def}(P) &= \sum_{i\in G}(D_i^*-P_i)_+,&
\mathrm{Exc}(P) &= \sum_{i\in G}(P_i-D_i^*)_+,\\
\mathrm{Bg}(P) &= \sum_{i\notin G}P_i,&
\mathrm{Match}(P) &= \sum_i\min(P_i,D_i^*),\\
\sum_i P_i-\sum_iD_i^* &= \mathrm{Exc}(P)+\mathrm{Bg}(P)-\mathrm{Def}(P),&&\\
\mathrm{MatchedRemoved} &=\mathrm{Match}(\widehat D)-\mathrm{Match}(\widehat D^{\mathrm{out}}).&&
\end{aligned}
$$

For the historical point-cell decomposition, let $T^{\mathrm{point}}$ put annotation counts into the grid cells containing those points. The historical `missed_mass` is $(C-\sum_i\min(P_i,T_i^{\mathrm{point}}))_+$ and `true_suppressed_mass` is the drop in that point-cell overlap after masking. These statistics describe spatial overlap. A correctly counted tile can still have positive point-cell `missed_mass` because the predicted mass can be spread over neighboring cells. Use $U_i,O_i$ for statements about signed counting error.

### Paired resampling and ensembles

The post hoc test review resamples original aerial-image source groups and seeds independently in 10,000 replicates. Every model uses the same draws in each replicate. Let $a_g$ be the sampled multiplicity of source group $g$, $w_i=a_{g(i)}$ the weight of tile $i$, and $b_s$ the sampled multiplicity of seed $s$ among $S=5$ draws. The replicate metric is the weighted tile metric computed within each seed and then averaged across the sampled seeds.

$$
\begin{aligned}
m^{\mathrm{MAE}}_{j,s}(w)&=\frac{\sum_iw_i|e_{j,s,i}|}{\sum_iw_i},&
m^{\mathrm{RMSE}}_{j,s}(w)&=\sqrt{\frac{\sum_iw_i e_{j,s,i}^{2}}{\sum_iw_i}},\\
\Delta^*_{j,k}&=\sum_s\frac{b_s}{S}\left[m_{j,s}(w)-m_{k,s}(w)\right].&&
\end{aligned}
$$

The 95% interval uses the 2.5th and 97.5th percentiles of $\Delta^*$. For +DCB minus Baseline, the observed test RMSE difference was $-2.54$ with interval $[-8.31,4.19]$. In leave-one-source-out analysis, set $w_i=0$ on the omitted source and $w_i=1$ elsewhere, with equal seed weights and fixed checkpoints. This assesses sensitivity to individual sources among the evaluated tiles. All 14 test source groups appear in training, so the interval describes uncertainty on the available split and its resampling scheme.

For the retrospective ensemble, first mask within each seed and then average the final counts, $\widehat C_{\mathrm{ens},i}=S^{-1}\sum_s\widehat C_{s,i}(0.50)$. Compute MAE or RMSE from the resulting ensemble errors. The single-model table instead reports $S^{-1}\sum_s m_s$ for metrics computed separately per seed.

**Sources.** `docs/eval_protocol.md`, `src/pygosnet/eval/error_analysis.py`, `experiments/final_review_20261216/{review,compare}.py`, and the review's `paired_intervals.csv`, `spatial.csv`, and `source_overlap.csv`.
