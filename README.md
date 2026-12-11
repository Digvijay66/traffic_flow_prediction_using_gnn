# Traffic Flow Prediction Using Graph Neural Networks

Research project on short-term traffic-flow forecasting using spatio-temporal graph learning, with experiments on clean inputs, simulated sensor masking, and computational efficiency.

> **Repository status:** This repository is being assembled from the files supplied by the project team. Result tables are preserved as supplied. They are preliminary experimental outputs and are not independently reproduced by this repository yet.

## Research objective

Evaluate traffic-flow predictors under:
- Clean sensor observations.
- Simulated test-time sensor masking at 10%, 20%, and 30%.
- Computational-efficiency measurements (parameter count, training time, and inference time).

The supplied research paper describes a PEMS08 setup with 170 sensors, 5-minute sampling, 12 historical time steps (60 minutes) as input, and a one-step (5-minute) forecast. It reports a chronological 70%/15%/15% train/validation/test split. Confirm these settings against the final code and dataset before treating them as a fully reproducible protocol.

## Repository contents

### Data
- `data/graph/PEMS08.csv` — sensor graph edge list with columns `from`, `to`, and `cost`. This is graph metadata, **not** the traffic time-series dataset. Confirm its source, node indexing, directionality, and the meaning/units of `cost` before use.
- The PEMS08 traffic time-series archive (commonly distributed as an NPZ file) is not currently included. Obtain it from the cited dataset source and record its exact version/checksum. Do not commit large raw datasets unless licensing and repository-size constraints permit.

### Source code
- `src/data/preprocessing.py` — data preparation and sequence preprocessing.
- `notebooks/eda.py` — exploratory data analysis.
- `experiments/agcrn_robustness.py` — AGCRN sensor-masking evaluation.
- `experiments/stgcn_v2_robustness.py` — STGCN V2 sensor-masking evaluation.
- `experiments/agcrn_robust_evaluation.py` — Robust AGCRN evaluation.

**Code completeness note:** These files were supplied as individual scripts. Model definitions, training entry points/checkpoints, full dataset archive, and a clean environment specification are not yet present in this repository. Inspect the scripts and resolve their expected imports/files before claiming that a fresh clone can run the full experiments end to end.

### Results
- `results/clean_results.csv` — clean-test MAE, RMSE, and MAPE.
- `results/robustness_results.csv` — metrics at 0%, 10%, 20%, and 30% sensor masking.
- `results/efficiency_results.csv` — parameter count, training time, and inference time.

## Preliminary results (as supplied)

- AGCRN has the lowest reported clean-test MAE (14.21), RMSE (21.66), and MAPE (8.09%) among the listed neural models.
- At 30% test-time sensor masking, the supplied table reports MAE 46.54 for standard AGCRN-style and 29.83 for Robust AGCRN.
- The supplied paper reports a 36% lower MAE for Robust AGCRN than standard AGCRN-style at 30% masking (relative to the standard AGCRN-style value).

These are **reported results from the supplied files**, not independently verified results. The paper itself flags reproducibility limitations: single runs, no fixed random seed, incomplete hardware/timing records, and differing MAPE target thresholds for non-learned baselines versus neural models. Therefore, do not directly compare all MAPE entries across those groups, and treat timing as indicative rather than confirmed.

## Experimental protocol to document

Before publication or final submission, record and verify:
1. Exact PEMS08 traffic archive source, version, and checksum.
2. Exact source and construction of the sensor graph; node-index mapping and edge-weight meaning.
3. Chronological split boundaries and any validation/test window overlap policy.
4. Input length, forecast horizon, features, and target variable.
5. Scaling statistics fitted on training data only and inverse-scaling procedure.
6. Metric aggregation axes and MAPE threshold/mask for every model.
7. Sensor-mask generation, whether masks are fixed or resampled, and whether masking is applied during training, validation, or test.
8. Hardware, OS, Python/PyTorch versions, batch size, epochs, optimizer, and random seeds.
9. Timing methodology, warm-up, repetitions, synchronization, and whether data loading is included.

## Suggested structure

```text
data/
  graph/
src/
  data/
experiments/
notebooks/
results/
docs/
figures/
```

Add the final research paper, presentation, figures, and remaining model/training code under `docs/`, `figures/`, and `src/models/` as those files are supplied and checked.

## References

The project uses the PEMS traffic-sensor benchmark and builds on established traffic-forecasting work including STGCN and AGCRN. Full bibliographic details should be maintained in the research paper and a dedicated references file.
