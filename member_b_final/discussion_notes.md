# Notes for Discussion and Limitations

**Suggested takeaway.** Averaged over five training seeds, the context-only model had the lowest test errors. Full led on low-density tiles. The relative benefit of each module varied across density levels, and uncertainty remains substantial.

**What the original experiment supports.** Report seeds 42–44 first. Four runs on seeds 45–46 were added after reviewing the initial test, so the five-seed matrix is a retrospective extension. The additional runs used the local RTX 4050, while the seed 45–46 Baseline and Full models trained on an RTX 3050. Initialization files differed in SHA-256. The supplementary tensors matched the reference digest, but A's original initialization files were unavailable for a direct comparison. Avoid claiming identical environments or a fully blinded replication.

**Interpretation of HN.** Use the Gaussian support definition in the final review for background mass. The earlier point-cell accounting can produce both missed and excess mass even for a perfect Gaussian prediction. A value of missed_mass cannot be read as a number of missed penguins. Measure undercount as max(GT − prediction, 0). Changes in signed error can reflect cancellation across locations. The comparison of HN enabled versus disabled also introduces a background loss, so it cannot isolate the top-k selection rule alone.

**Uncertainty.** Seed variation and source variation answer different questions. The review resampled seeds and source photographs jointly across models in 10,000 paired replicates. The RMSE contrast interval includes zero. Removing one test source at a time gave a DCB-minus-Baseline RMSE range of −3.18 to −0.92 with fixed models. This sensitivity check preserves the original training overlap. The 2,920 predictions cover only 146 distinct tiles.

**A practical follow-up.** Split by source photograph before tiling. Compare diffuse-only background loss against diffuse plus hard mining with the same total weight. Predefine the dense-tile analysis and evaluate it once on fresh imagery. These experiments remain future work.

**Case selection.** Average absolute error over all 20 predictions for each tile. Rank by absolute distance from the within-tier median, resolving numerical ties at seven decimal places by lexical image key. For even-sized tiers both central observations can be equally close. The L4 example illustrates a local failure of +DCB even though its tier mean is lowest. The seed-43 ranking reversal on L3-11 belongs exclusively to validation.

**Slide cue.** Show the L3 row, ask which model comes closest to 669, then show the L4 row to explain why the aggregate winner can overcount a particular tile. The ensemble results in the later review use five forward passes per image and should stay separate from the single-model ablation.
