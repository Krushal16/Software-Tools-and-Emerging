# Outputs

Files in this folder are **created by the code**. I commit them to GitHub so the results can be seen without running the project.

| File | Created by | What it contains |
|---|---|---|
| `figures/01_missing_values.png` ... `figures/11_numeric_outliers.png` | `python -m src.eda` or notebook 01 | EDA charts |
| `figures/12_model_comparison.png` | `python -m src.train` or notebook 02 | MAE, RMSE and R² of all models |
| `figures/models/<model>_actual_vs_predicted.png` | `src.train` | predicted vs real price on the test set |
| `figures/models/<model>_residuals.png` | `src.train` | error distribution |
| `figures/models/<model>_feature_importance.png` | `src.train` | top 20 features of each model |
| `eda_summary.json` | `src.eda` or notebook 01 | key numbers from the EDA (rows, prices, medians, correlations) |
| `model_comparison.csv` / `model_comparison.md` | `src.train` | results table (the `.md` version can be pasted into the README) |
| `data_report.json` | `src.train` | rows removed in each cleaning step, outlier bounds, train/test size |
| `sample_predictions.csv` | `python -m src.predict` | predictions of the registered model for some test listings |

The same plots are also logged to MLflow as run artifacts.
