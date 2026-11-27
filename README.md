# Regime-aware predictive maintenance

This project compares remaining useful life (RUL) predictors and near-failure warning classifiers on NASA C-MAPSS FD001–FD004. Read `report.pdf` for definitions, validation choices, and measured results.

## Run

Use Python 3.12. Download `CMAPSSData.zip` from the NASA data source below and place the `train_FD*.txt`, `test_FD*.txt`, and `RUL_FD*.txt` files directly in `data/`. From the project folder, install the pinned packages and run the stages in order.

```sh
python -m pip install -r requirements.txt
python stage1_prepare.py
python stage2_rul.py
python stage3_warnings.py
python stage4_analyze.py
python stage5_report.py
```

Stages 2 and 3 both use the preprocessing code in Stage 1. Stage 4 uses results from the first three stages, and Stage 5 builds the PDF from the measured results and figures.

| Stage | What it does | Results folder |
| --- | --- | --- |
| 1 | Cluster operating settings, fit regime-specific standardization and PCA, and select original sensors | `results/preprocessing/` |
| 2 | Compare Ridge regression and histogram gradient boosting within each operating regime | `results/rul/` |
| 3 | Compare decision trees, AdaBoost, and logistic regression and tune two warning decision matrices | `results/warnings/` |
| 4 | Join selected checkpoint predictions, compare a common cohort, and visualize example engines and sensor importance | `results/analysis/` |
| 5 | Build the PDF report | `report.pdf` |

## Stage 1 preprocessing and PCA

1. **Operating regimes.** Fit six clusters using the three operating settings from the training engines in each fold. `regime_summary.csv` lists the final cluster centers and cycle counts.
2. **Sensor shortlist.** Standardize the sensors within each regime, then retain enough principal components to explain at least 95% of the variance. Rank the original sensors by their share of the variance in those components. `pca_variance.csv` shows the component cutoff, and `selected_sensors.csv` shows the sensors whose cumulative ranking score first reaches 95%.
3. **Shortlist validation.** The 95% rule keeps all 16–17 sensors that pass the variance filter in each regime. To try a smaller set, use the top 10 ranked sensors to predict the remaining eligible readings with Ridge regression. `sensor_reconstruction.csv` compares error on held-out training engines with predicting each omitted sensor's training mean. `fraction_squared_error_reduced` is positive when the top 10 beat that baseline. Stages 2 and 3 still use the 95% shortlist.

The bundled `fold_audit.csv` records the original run. Run `python stage1_prepare.py` to regenerate it and the reconstruction table from the same set of folds.

## How to read a prediction

An engine is identified within its FD subset and split. Checkpoints are cycle 25, cycle 50, ten cycles before its final observed cycle (Final-10), and its final observed cycle (Final). Fixed-cycle checkpoints use engines observed at least that long. Final-10 is a retrospective evaluation point, and the models only see readings through the prediction cycle. True RUL at an earlier test cycle is NASA's final-cycle label plus the number of cycles between that earlier cycle and the final recorded cycle.

A lag window `W` uses the current reading and up to `W` earlier cycles. The selected sensor list comes from the current regime. Each reading is standardized using the regime it was observed in. At cycle `T` there are `min(T-1, W)` genuine past cycles in the window. Missing history is represented by zero in standardized units.

The warnings use strict `RUL < 20` and `RUL < 30` targets. Every candidate has a decision matrix with rows for true class and columns for predicted class. Negative true-positive cost is a reward for a correct warning. The matrix maps the fitted classifier's estimated risk to a yes/no decision. Selection compares candidates under a common validation cost of 5 per miss and 1 per false alarm.

`results/warnings/reward_tradeoff.csv` gives the coordinates and exact matrices behind the graph. The horizontal coordinate is the correct-warning reward divided by the missed-warning cost. `data/previous_endpoint_predictions.csv` preserves the forecasts from the previous project run for the report's matched 707-engine comparison. Both runs are scored against the current strict warning targets in that comparison. The earlier run used inclusive warning targets during training.

## Data source

[NASA Open Data Portal, CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)

The actual FD004 files contain 249 training and 248 test engine histories. NASA's dataset readme lists those two counts in the opposite order. The scripts use the observed histories and their matching labels.
