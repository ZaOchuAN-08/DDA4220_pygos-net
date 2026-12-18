# Pygos-Net | Member B figures

[Three-page gallery](preview.pdf) · [Discussion notes](discussion_notes.md) · [Case counts](source/case_counts.csv)

| Figure | Paper | Slides |
|---|---|---|
| Model architecture | [PDF](figures/model_architecture.pdf) | [PNG](figures/model_architecture.png) |
| Dilated context block | [PDF](figures/dcb_structure.pdf) | [PNG](figures/dcb_structure.png) |
| Prediction comparison | [PDF](figures/prediction_comparison.pdf) | [PNG](figures/prediction_comparison.png) |

The manuscript fragments are distributed separately. Extract the report ZIP inside this directory if you need them. Define the LaTeX command \newcommand{\Bfigdir}{member_b_final/figures} in the preamble when importing fragments from the parent folder. Load graphicx, amsmath, amssymb, booktabs and algorithm.

## Figures and reproduction


Use the three PDFs for LaTeX and the 300 dpi PNGs for slides. The diagrams are vector graphics. The prediction PDF embeds raster images with scalable labels. To rebuild locally, run Python with NumPy and Matplotlib on `source/draw.py`. The included cases.npz holds the three RGB tiles, target maps and averaged gated predictions. Rebuilding the figure needs no checkpoint or model inference. The case_counts.csv file gives the 60 underlying counts. The heatmaps use the same range within each row. A count printed below a map is the average across five gated predictions. The results tables average each seed's errors.

From this folder run `pdflatex preview.tex` twice to rebuild the proof. The gallery is independent of the manuscript.

## Data and implementation

- [Encoder and heads](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/main/src/pygosnet/models) and [training loss](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/main/src/pygosnet/losses)
- [Validation replay and initialization](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/main/experiments/final_ablation_epoch200_20261216)
- [Test tables and per-image counts](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/c56a7bfdcadfdde0741f72f2c8d285c3e9468412/results/final_test_20261216)
- [Spatial audit, paired intervals and source overlap](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/main/experiments/final_review_20261216)
- [Metric definitions](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/blob/main/docs/eval_protocol.md)
- [L3-11 validation diagnostic](https://github.com/ZaOchuAN-08/DDA4220_pygos-net/tree/main/experiments/final_validation_diagnostics_20261213/l3/l3-11-two-seed)

The original test numbers come from the RTX 4050 run. The later review supplies the Gaussian spatial analysis and uncertainty estimates. The manuscript keeps the two sources distinct.
