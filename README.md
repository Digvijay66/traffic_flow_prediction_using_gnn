# Traffic Flow Prediction Using Graph Neural Networks

Research project on short-term traffic-flow forecasting using spatio-temporal graph neural networks, with an additional evaluation of robustness to simulated sensor outages.

## Research focus

The current experimental study compares forecasting models on PEMS08 under:
- **Clean inputs:** standard short-horizon forecasting.
- **Sensor masking:** test-time masking of 10%, 20%, and 30% of sensor inputs.
- **Efficiency:** parameter count, training time, and inference time (with important measurement limitations noted below).

The reported setup uses the previous 12 time steps (60 minutes) to predict traffic flow at the next 5-minute interval across 170 sensors, with a chronological 70% / 15% / 15% train-validation-test split.

## Repository structure

```text
data/
  graph/
    PEMS08.csv                 # sensor graph edge list (from, to, cost)
experiments/
  agcrn_robustness.py          # AGCRN-style robustness evaluation
  stgcn_v2_robustness.py       # STGCN V2 robustness evaluation
notebooks/
  eda.py                       # exploratory data analysis
src/
  data/
    preprocessing.py           # preprocessing and sequence preparation
results/
  clean_results.csv            # clean-test metrics
  robustness_results.csv       # metrics under sensor masking
  efficiency_results.csv       # model size and timing measurements
docs/
  RESULTS_AND_LIMITATIONS.md   # interpretation and reproducibility caveats
```

## Models represented in the supplied results

Historical Average, Persistence, LSTM, STGCN V2, AGCRN-style, and Robust AGCRN.

## Preliminary findings (supplied result tables)

- **Clean test:** AGCRN-style has the lowest reported neural-model MAE (14.21), RMSE (21.66), and MAPE (8.09%).
- **Sensor masking:** Robust AGCRN has the lowest reported MAE and RMSE among the evaluated neural models at 10%, 20%, and 30% masking. LSTM has the lowest MAPE among the neural models at those masking levels.
- **Trade-off:** Robust AGCRN has worse clean-input error than the standard AGCRN-style model, but degrades more gradually as sensors are masked.

These are reported experiment outputs, not independently reproduced results. See [Results and limitations](docs/RESULTS_AND_LIMITATIONS.md) before interpreting or citing them.

## Dataset and graph files

`data/graph/PEMS08.csv` is an edge-list file with columns `from`, `to`, and `cost`. It is **not** the traffic time-series dataset. The provenance, node-index convention, edge directionality, and meaning/units of `cost` still need confirmation against the original dataset source.

The raw traffic time-series file (for example, the appropriate PEMS08 `.npz` file) is not currently stored in this repository. Obtain it from its authoritative source and follow its licence/usage terms. Do not commit large raw datasets unless redistribution is permitted; document download instructions instead.

## Reproducibility status

The repository currently contains preprocessing/EDA and selected robustness scripts plus result CSVs. The complete end-to-end training pipeline, all model definitions, exact raw dataset, checkpoint files, and final presentation/research-paper documents have not yet been committed.

Before treating the findings as publication-ready, verify:
1. Dataset source/version and the graph file's exact provenance.
2. Chronological split boundaries and sequence-generation code.
3. Feature selection, normalization, and inverse scaling.
4. Metric masks and averaging dimensions. In particular, the supplied paper notes that MAPE for the two non-learned baselines uses a different target threshold from neural models, so those baseline MAPE values are not directly comparable.
5. Sensor-mask generation, whether masking is random or fixed, and whether masks are shared across models.
6. Random seeds, number of runs, checkpoint-selection procedure, and variance across runs.
7. Hardware/software versions and complete timing protocol. The supplied paper flags timing values as unverified because the hardware was not recorded and GPU synchronization was not performed for some measurements.

## Environment

A dependency file and tested setup instructions will be added after the complete source scripts and execution environment are confirmed. Avoid assuming the current scripts are runnable without the corresponding dataset and model/checkpoint dependencies.
