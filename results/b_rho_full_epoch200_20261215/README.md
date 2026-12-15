# Full · paired mining fraction comparison

Seed 42, 200 epochs each on the same RTX 4050 Laptop GPU. Both runs used 5933b6d, the same initialization and validation set, output threshold 0.50 and background loss weight 0.05. Only the mining fraction and output paths differed. Test held out.

| ρ | Best epoch | MAE | RMSE | Score | Last 20 mean ± sample SD |
|---|---:|---:|---:|---:|---:|
| 0.10 | 85 | 19.3485 | 39.0987 | 58.4472 | 81.82 ± 16.52 |
| 0.05 | 189 | 19.1218 | 38.3765 | 57.4984 | 77.38 ± 13.93 |

[Summary](b_rho_summary.csv) follows the C pilot column order. Deltas equal 0.05 minus 0.10. Best is the earliest minimum validation MAE + RMSE over epochs 1–200. Late statistics use epochs 181–200. The control is an independent repeat, separate from the formal seed 42 Full (56.90). Keep the original formal run for ablation. This pair covers a single seed. Each snapshot includes the effective config, history and metadata without test manifest fields.

![Validation trajectories](learning-curves.png)
