"""
Find the best run in the MLflow experiment and register its model in the
MLflow Model Registry.

Steps:
  1. Search all finished runs in the experiment and sort them by test RMSE.
  2. Register the model of the best run under the name "AirbnbPriceModel".
     Every new registration creates a new version (1, 2, 3, ...).
  3. Give that version the alias "champion" and add a description.
  4. Load the model back with the URI "models:/AirbnbPriceModel@champion"
     and make a few predictions to prove that it works.

Usage (from the project root, after running src.train):
    python -m src.register_model
"""
import argparse
import logging

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

from src.data_loader import load_raw_data
from src.preprocessing import prepare_data
from src.utils import get_tracking_uri, load_config, setup_logging

logger = logging.getLogger(__name__)


def find_best_run(config, metric=None):
    """Return (best run as a pandas Series, leaderboard DataFrame)."""
    mlflow.set_tracking_uri(get_tracking_uri(config))
    metric = metric or config["mlflow"]["selection_metric"]
    experiment = MlflowClient().get_experiment_by_name(config["mlflow"]["experiment_name"])
    if experiment is None:
        raise RuntimeError("Experiment not found. Run 'python -m src.train' first.")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
        order_by=[f"metrics.{metric} ASC"],
    )
    metric_col = f"metrics.{metric}"
    if runs.empty or metric_col not in runs.columns:
        raise RuntimeError("No finished runs with metrics were found. Run 'python -m src.train' first.")
    runs = runs.dropna(subset=[metric_col])

    columns = {"tags.mlflow.runName": "model", "metrics.mae": "mae", "metrics.rmse": "rmse",
               "metrics.r2": "r2", "run_id": "run_id", "start_time": "start_time"}
    leaderboard = runs[[c for c in columns if c in runs.columns]].rename(columns=columns)
    return runs.iloc[0], leaderboard


def register_best_model(config, metric=None):
    """Register the best model and set the alias. Returns the ModelVersion object."""
    best, leaderboard = find_best_run(config, metric)
    metric = metric or config["mlflow"]["selection_metric"]
    model_name = config["mlflow"]["registered_model_name"]
    alias = config["mlflow"]["model_alias"]
    run_id = best["run_id"]
    model_label = best.get("tags.mlflow.runName", "unknown model")

    print("\nTop runs by", metric.upper())
    print(leaderboard.drop(columns=["start_time"], errors="ignore").head(10)
          .round({"mae": 2, "rmse": 2, "r2": 3}).to_string(index=False))
    print(f"\nBest run: {model_label} (run id {run_id}, {metric} = {best[f'metrics.{metric}']:.2f})")

    # Use the exact URI saved by train.py. "runs:/<id>/model" is the older format and
    # only used as a backup.
    model_uri = best.get("tags.model_uri")
    if not isinstance(model_uri, str) or not model_uri:
        model_uri = f"runs:/{run_id}/model"

    version = mlflow.register_model(
        model_uri=model_uri,
        name=model_name,
        tags={"model_type": str(model_label), "selection_metric": metric},
    )
    client = MlflowClient()
    client.update_registered_model(
        name=model_name,
        description=("Predicts the nightly price of an Airbnb listing from location, property "
                     "details, amenities, host and review features. Input: the engineered feature "
                     "table from src/preprocessing.py. Trained for the StayWise pricing project."),
    )
    version_number = str(version.version)
    client.update_model_version(
        name=model_name,
        version=version_number,
        description=(f"{model_label} selected as the best model. Test MAE = {best['metrics.mae']:.2f}, "
                     f"RMSE = {best['metrics.rmse']:.2f}, R2 = {best['metrics.r2']:.3f}. "
                     f"Source run: {run_id}"),
    )
    client.set_model_version_tag(model_name, version_number, "source_run_id", run_id)
    # Aliases replace the old "Staging/Production" stages, which are deprecated in MLflow.
    client.set_registered_model_alias(model_name, alias, version_number)
    print(f"Registered '{model_name}' version {version_number} with alias '@{alias}'")
    return version


def load_registered_model(config, alias=None, version=None):
    """Load a registered model by alias (default) or by version number."""
    mlflow.set_tracking_uri(get_tracking_uri(config))
    name = config["mlflow"]["registered_model_name"]
    if version is not None:
        uri = f"models:/{name}/{version}"
    else:
        uri = f"models:/{name}@{alias or config['mlflow']['model_alias']}"
    logger.info("Loading model from %s", uri)
    return mlflow.pyfunc.load_model(uri), uri


def demo_predictions(config, n_rows=5):
    """Load the champion model and compare predictions with real prices from the test set."""
    model, uri = load_registered_model(config)
    raw_df, _ = load_raw_data(config)
    data = prepare_data(raw_df, config)
    sample_X = data["X_test"].head(n_rows)
    predictions = model.predict(sample_X)
    result = pd.DataFrame({
        "room_type": sample_X["room_type"].values if "room_type" in sample_X else None,
        "neighbourhood": sample_X["neighbourhood_cleansed"].values if "neighbourhood_cleansed" in sample_X else None,
        "accommodates": sample_X["accommodates"].values if "accommodates" in sample_X else None,
        "actual_price": data["y_test"].head(n_rows).values,
        "predicted_price": pd.Series(predictions).astype(float).round(2).values,
    })
    print(f"\nPredictions from {uri}:")
    print(result.to_string(index=False))
    return result


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Register the best model in the MLflow Model Registry.")
    parser.add_argument("--metric", help="metric to rank runs by (default: selection_metric in config)")
    parser.add_argument("--skip-demo", action="store_true", help="do not load the model afterwards")
    args = parser.parse_args()

    config = load_config()
    register_best_model(config, metric=args.metric)
    if not args.skip_demo:
        demo_predictions(config)


if __name__ == "__main__":
    main()
