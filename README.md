# Traffic Flow Prediction Using Graph Neural Networks

Research project on spatio-temporal traffic-flow forecasting with graph neural networks (GNNs), including clean-test benchmarking, sensor-masking robustness experiments, and computational-efficiency measurements.

## Repository status

This repository is being populated incrementally as project code, datasets, experiment outputs, and reports are provided.

## Current contents

- `data/graph/PEMS08.csv`: uploaded graph edge-list file with columns `from`, `to`, and `cost`. The uploaded file contains 295 edges. It is an adjacency/graph file, **not** the time-series traffic observations. Confirm its provenance, node-index convention, edge directionality, and interpretation of `cost` before treating it as the official PEMS08 graph.
- `results/clean_results.csv`: clean-test MAE, RMSE, and MAPE results for six forecasting approaches.
- `results/efficiency_results.csv`: parameter counts, training time, and inference time for four models.
- `results/robustness_results.csv`: MAE, RMSE, and MAPE under 0%, 10%, 20%, and 30% sensor masking.

## Models currently represented in results

Historical Average, Persistence, LSTM, STGCN V2, AGCRN, and Robust AGCRN.

## Preliminary result snapshot

On the supplied clean-test table, AGCRN has the lowest MAE (14.2054), RMSE (21.6570), and MAPE (8.0853%) among the listed models. Under the supplied sensor-masking experiment, Robust AGCRN has lower error than the other three neural models at 10%, 20%, and 30% masking. These are reported values from the supplied CSVs; they should be revalidated against the training/evaluation code, split protocol, random seeds, and masking implementation before publication.

## Important reproducibility checklist

Before finalizing the paper or claiming a model improvement, document:
1. Exact dataset source/version and graph source.
2. Chronological train/validation/test split and input/output horizons.
3. Feature scaling and inverse transformation used for metrics.
4. Whether metrics are averaged over all sensors, horizons, and time steps.
5. Sensor-masking procedure, mask generation, and whether masking is applied at train or test time.
6. Hardware, software versions, batch size, epochs, optimizer, and random seeds.
7. Timing methodology (warm-up, number of runs, batch size, device, and whether data loading is included).

## Directory structure

- `data/graph/` — graph structure files.
- `results/` — experiment result tables.
- `figures/` — plots generated from experiment results (to be added with the remaining project assets).
- `src/` — model and preprocessing code (to be added).
- `notebooks/` — exploration and experiment notebooks (to be added).
- `docs/` — literature survey, methodology, reports, and presentation (to be added).

## Reproducibility

No training or evaluation code has been included yet. Do not treat the current result tables alone as sufficient evidence to reproduce or validate the reported numbers.
