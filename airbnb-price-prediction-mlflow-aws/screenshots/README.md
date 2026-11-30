# Screenshots

These screenshots were taken from my own run of the project on 30 November 2026. They show that the data was stored in and loaded from AWS S3, and that every model run was tracked in MLflow and the best model was registered.

| # | File | What it shows |
|---|---|---|
| 1 | `01_s3_bucket.png` | My S3 bucket `staywise-airbnb-krushal-2026` with `airbnb/raw_data/listings.csv` (60.3 MB) |
| 2 | `02_s3_data_loading.png` | Uploading the file with `python -m src.upload_to_s3` and loading it back with `python -m src.data_loader --source s3 --no-fallback` (22,050 rows, 90 columns) |
| 3 | `03_mlflow_experiment_runs.png` | The `Airbnb_Price_Prediction` experiment with the five model runs; the Gradient Boosting run is linked to the registered model `AirbnbPriceModel` v1 |
| 4 | `04_mlflow_compare_runs.png` | Comparison of the five runs (parallel coordinates plot of hyperparameters and CV RMSE, and run details) |
| 5 | `05_mlflow_run_params_metrics.png` | The best run (Gradient Boosting): logged metrics, tags and the registered model |
| 6 | `06_mlflow_run_artifacts.png` | The actual vs predicted plot logged as an artifact of the Gradient Boosting run |
| 7 | `07_mlflow_logged_model.png` | The logged model files (`MLmodel`, `model.pkl`, `requirements.txt`, ...) with the sklearn flavour and input signature |
| 8 | `08_mlflow_model_registry.png` | The Model Registry: `AirbnbPriceModel` version 1 with the `@champion` alias |
| 9 | `09_mlflow_model_version.png` | Version 1 details: description with the test metrics, source run and input schema (49 features) |

The MLflow UI was started from the project folder with:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
