# FaceScore

**Count-corrected retrieval for probabilistic forecasting of remaining ratings in finite panels**

The task is to forecast a randomly selected vote among the ratings still hidden for an image. Each revealed rating changes the weights on historical rating distributions and reduces the count available at its level within each distribution.

## Reported results

| Dataset | Common test images | RPS ↓ | NLL ↓ | EMD ↓ | MAE ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| FaceScore | 171 | 0.01912 | 1.40513 | 0.12449 | 0.58825 |
| SCUT-FBP5500 | 5,500 | 0.008157 | 1.00863 | 0.06328 | 0.16986 |
| MEBeauty | 529 | 0.01701 | 2.07448 | 0.11050 | 0.66863 |

The means above use the Table 1 protocol. Each image must have at least six ratings so at least one held-out vote remains after five reveals. One, two and five revealed votes receive equal weight. SCUT-FBP5500 uses five official test folds of 1,100 images each.

| Source | Contents |
| --- | --- |
| [Common-cohort means](outputs/tables/rating_update_common_cohort_means.csv) | Table 1 with 24 forecasters, Table 5 with component ablations and Table A.1 with the 16 factorial settings |
| [Control and diagnostic results](outputs/tables/rating_update_control_results.csv) | Tables 2–4 and 6–12 at manuscript precision, including the intervals printed in Tables 9 and 12 |
| [Panel frequencies](outputs/tables/rating_update_panel_frequencies.csv) | Figure 4, one row for each observed test panel size and dataset |

The common-cohort file records the source of each row. The authors repeated the full-model evaluation under the same protocol for RPS and NLL on the three datasets and for EMD and MAE on SCUT-FBP5500. Only aggregate means are available for those eight measurements. The `remeasured_metrics` column identifies them, including repeated entries across tables. Remaining metrics come from the corresponding original evaluations. A measurement that appears in several tables counts as one estimate. Comparisons involving these means are descriptive. Per-image, per-seed and per-fold observations cannot be reconstructed from the released means.

In the control file, use `table` and `condition` together. Table 4 holds the visual inputs and the regularized neural predictor fixed. Its matched comparisons differ from the complete systems in Table 1. Table 9 reports transfer from FaceScore to MEBeauty. The difference rows contain the published paired 95% intervals. A blank `value` in Table 9 means that only the interval was tabulated. Table 12 expresses the RPS difference and its interval in units of 0.001, with clipping mass in percent. Unavailable measurements are omitted.

## Inspect the results and draw Figure 4

Open [addition_compare.ipynb](addition_compare.ipynb) in a fresh Python kernel at the repository root. Execute the last two cells for the public summaries and use the following commands. Only pandas, NumPy and Matplotlib are needed for this step.

```python
scores, component_gaps = reported_common_cohort()
print(scores)
plot_panel_coverage("outputs/tables/rating_update_panel_frequencies.csv", "Fig4.pdf")
```

Figure 4 is descriptive. An image with N ratings is eligible after m reveals if N > m. The figure counts test images, with each SCUT-FBP5500 photograph counted once across the five folds. With authorized access to the three datasets, `test_panel_frequencies()` recomputes these frequencies from the rating records.

## Run experiments

The opening notebook cell lists the dependencies, dataset layouts, experiment suites and seeds. Execute the last four code cells to define the forecasting and evaluation functions. Skip earlier exploratory cells. Training and scoring use the supplied data and checkpoints. The reporting functions read the released summaries separately and never inject them into new runs. Use a fresh output directory for new results.

Obtain SCUT-FBP5500, MEBeauty and KonIQ-10k from their providers under their respective terms. FaceScore photographs, individual ratings, private example permissions and prediction records are excluded from this release. Access to restricted data is subject to participant consent and applicable conditions. Contact the corresponding author for access requests.
