# Research Paper Overview

## Paper title
Traffic Flow Prediction Using Spatio-Temporal Graph Neural Networks: An Empirical Study on Clean Performance and Sensor Masking Robustness

## Study scope
This project evaluates traffic-flow prediction on PEMS08 under clean sensor inputs and simulated sensor masking. The study compares six predictors: Sensor-mean (Historical Average), Persistence, Multivariate LSTM, STGCN V2, AGCRN-style, and Robust AGCRN.

The forecasting setup uses 12 historical time steps (60 minutes) to predict the next 5-minute interval for 170 sensors. The input windows are split chronologically into 70% training, 15% validation, and 15% testing. Sensor masking is evaluated at 10%, 20%, and 30% during inference. Robust AGCRN is trained with 10% random sensor masking.

## Dataset description in the paper
- Dataset: PEMS08
- Source: Caltrans Performance Measurement System
- Region: San Bernardino, California
- Sensors: 170 loop detectors
- Period: July 1 to August 31, 2016
- Sampling interval: 5 minutes
- Time-series archive described by the paper: `PEMS08.npz`, shape 17,856 × 170 × 3
- Target: channel 0 (traffic flow)

## Main reported findings
- AGCRN-style has the best clean-input MAE (14.21) among the neural models reported.
- Robust AGCRN has the lowest MAE and RMSE among the neural models at each tested sensor-masking ratio.
- At 30% sensor masking, Robust AGCRN reports MAE 29.83, compared with 46.54 for AGCRN-style.
- The paper reports a trade-off: Robust AGCRN is less accurate than AGCRN-style on clean inputs but performs better under the tested masking conditions.

## Important limitations explicitly acknowledged
- The implementations are study-specific variants, not exact reproductions of the original STGCN and AGCRN papers.
- The experiments use a one-step forecast horizon, not multi-step forecasting.
- Each model is trained once; no random seeds or statistical significance tests are reported.
- The masking procedure is not fully documented.
- Only Robust AGCRN is trained with masked inputs, so the effect of masked training cannot be isolated from other training differences.
- Hardware was not recorded for timing comparisons.
- Robust AGCRN training time is manually entered in the efficiency script, not measured there.
- The inference timing procedures differ between models.
- MAPE thresholds differ between the two non-learned baselines and neural models, so those MAPE values are not directly comparable.

## Data files in this repository
- `data/graph/PEMS08.csv` is the sensor graph edge list with columns `from,to,cost`.
- This CSV is graph metadata, not the PEMS08 traffic time-series archive.
- The PEMS08 time-series archive (`PEMS08.npz`) described in the paper is still required to reproduce the experiments.

## Source document
The original seven-page research paper was supplied in this ChatGPT conversation. This overview records its scope and caveats; it is not a replacement for the original PDF.
