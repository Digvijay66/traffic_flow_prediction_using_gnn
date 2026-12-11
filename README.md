# Traffic Flow Prediction Using Graph Neural Networks

**Author:** Digvijay Dodde

An empirical study of short-horizon traffic-flow forecasting on PEMS08 under clean sensor inputs and simulated sensor masking.

## Study scope

The supplied research report evaluates Historical Average, Persistence, Multivariate LSTM, STGCN V2, AGCRN-style, and Robust AGCRN. It uses 12 historical time steps (60 minutes) to predict the next 5-minute interval for 170 sensors, with a chronological 70%/15%/15% split. Sensor masking is evaluated at 0%, 10%, 20%, and 30%.

These are study-specific implementations and variants, not exact reproductions of the original STGCN/AGCRN papers. No new GNN architecture is claimed. The supplied report describes single training runs and acknowledges reproducibility and timing limitations.

## Repository structure

- `src/models/`: LSTM, STGCN, STGCN V2, AGCRN.
- `src/baselines/`: baseline predictors.
- `src/data/`: preprocessing and graph utilities.
- `notebooks/eda.py`: exploratory data analysis.
- `experiments/`: training, robustness, and efficiency scripts.
- `data/graph/PEMS08.csv`: sensor graph edge list (not traffic time-series).
- `results/`: clean, robustness, and efficiency result tables.

## Supplied clean-test results

| Model | MAE | RMSE | MAPE (%) |
|---|---:|---:|---:|
| Historical Average | 90.1685 | 113.1460 | 85.4001 |
| Persistence | 16.0205 | 24.7638 | 10.0710 |
| LSTM | 19.3833 | 29.2444 | 11.3684 |
| STGCN V2 | 14.9914 | 22.6058 | 8.5626 |
| AGCRN | 14.2054 | 21.6570 | 8.0853 |
| Robust AGCRN | 18.5687 | 26.6726 | 11.4976 |

## MAE under test-time sensor masking

| Masking | LSTM | STGCN V2 | AGCRN | Robust AGCRN |
|---:|---:|---:|---:|---:|
| 0% | 19.3833 | 14.9914 | 14.2054 | 18.5687 |
| 10% | 23.7530 | 24.9328 | 24.2212 | 21.5210 |
| 20% | 26.0796 | 34.8685 | 34.1997 | 24.7434 |
| 30% | 32.1657 | 47.2494 | 46.5443 | 29.8285 |

The supplied report states that Robust AGCRN's MAE at 30% masking is about 36% lower than standard AGCRN-style. This is a single-run result, not statistically established.

## Efficiency results as supplied

| Model | Parameters | Training time (s) | Inference time (s) |
|---|---:|---:|---:|
| LSTM | 104746 | 12.14 | 0.07 |
| STGCN V2 | 29281 | 919.21 | 3.92 |
| AGCRN | 6697 | 332.40 | 2.27 |
| Robust AGCRN | 6697 | 456.16 | 2.02 |

Timing caveats: hardware was not recorded, timing procedures differed, and Robust AGCRN training time was entered manually rather than measured in the efficiency script. Treat timings as indicative. MAPE thresholds differ between non-learned baselines and neural models, so those MAPE values are not directly comparable across the groups.

## Data availability

`data/graph/PEMS08.csv` has columns `from,to,cost`; it is graph metadata, not the PEMS08 traffic time-series archive. The supplied report describes the time-series as a 17,856 × 170 × 3 array and uses channel 0 as flow, but the actual `PEMS08.npz` archive was not among the files provided for this repository. Verify graph provenance, indexing, directionality, and cost semantics before reproducing results.

## Reproducibility status

This repository contains the available Python source files, graph edge list, and supplied result CSVs. It is not yet a verified one-command reproducible package.

Before claiming reproducibility:

1. Add the actual PEMS08 time-series archive from a traceable source and record its version/checksum.
2. Pin Python and library dependencies.
3. Audit imports and file paths by running from a clean clone.
4. Document graph construction, node mapping, normalization, chronological split, and sequence generation.
5. Set random seeds and repeat experiments; report means and standard deviations.
6. Standardize timing methodology and record hardware.
7. Use consistent MAPE masks if comparing models.
8. Add exact run commands and expected outputs.
