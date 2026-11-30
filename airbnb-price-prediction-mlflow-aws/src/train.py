"""
Train several regression models and track every run with MLflow.

For each model, one MLflow run is created with:
  - the model name and its hyperparameters (params)
  - MAE, RMSE and R2 on the test set, plus train and cross-validation scores (metrics)
  - evaluation plots, the feature lists and the config file (artifacts)
  - the full Scikit-learn pipeline: preprocessing + model (logged MLflow model)

Usage (from the project root):
    python -m src.train                      # train all models in config.yaml
    python -m src.train --models ridge random_forest
    python -m src.train --cv-folds 0         # skip cross-validation (faster)
"""
import argparse
import json
import logging
import tempfile
import time
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.utils import estimator_html_repr

from src.data_loader import load_raw_data
from src.plot_style import ACCENT, NEUTRAL, PRIMARY, apply_style
from src.preprocessing import build_preprocessor, prepare_data
from src.utils import (ensure_dir, get_artifact_location, get_tracking_uri, load_config,
                       project_path, setup_logging)

logger = logging.getLogger(__name__)

# config key -> (readable name, model class, model family)
MODEL_CATALOG = {
    "linear_regression": ("Linear Regression", LinearRegression, "linear"),
    "ridge": ("Ridge Regression", Ridge, "linear"),
    "random_forest": ("Random Forest", RandomForestRegressor, "tree ensemble"),
    "gradient_boosting": ("Gradient Boosting", GradientBoostingRegressor, "tree ensemble"),
    "extra_trees": ("Extra Trees", ExtraTreesRegressor, "tree ensemble"),
}


# ----------------------------------------------------------------------------
# Model building and metrics
# ----------------------------------------------------------------------------
def build_model_pipeline(model_key, params, numeric, binary, categorical, config):
    """Pipeline = preprocessing (ColumnTransformer) + model.

    The model is wrapped in TransformedTargetRegressor: it learns log(1 + price),
    because prices are very skewed, but .predict() still returns dollars.
    """
    _, model_class, _ = MODEL_CATALOG[model_key]
    params = dict(params or {})
    if "random_state" in model_class().get_params() and "random_state" not in params:
        params["random_state"] = config["project"]["random_state"]
    estimator = model_class(**params)
    regressor = TransformedTargetRegressor(
        regressor=estimator, func=np.log1p, inverse_func=np.expm1, check_inverse=False
    )
    preprocessor = build_preprocessor(
        numeric, binary, categorical, config["features"]["min_category_frequency"]
    )
    return Pipeline([("preprocessor", preprocessor), ("model", regressor)])


def regression_metrics(y_true, y_pred, prefix=""):
    """MAE, RMSE and R2 in dollars."""
    return {
        f"{prefix}mae": float(mean_absolute_error(y_true, y_pred)),
        f"{prefix}rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        f"{prefix}r2": float(r2_score(y_true, y_pred)),
    }


def cross_validation_scores(pipeline, X, y, folds, random_state):
    """K-fold cross-validation on the training set only (the test set stays unseen)."""
    cv = KFold(n_splits=folds, shuffle=True, random_state=random_state)
    scores = cross_validate(
        pipeline, X, y, cv=cv,
        scoring={"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"},
    )
    return {
        "cv_rmse_mean": float(-scores["test_rmse"].mean()),
        "cv_rmse_std": float(scores["test_rmse"].std()),
        "cv_mae_mean": float(-scores["test_mae"].mean()),
        "cv_r2_mean": float(scores["test_r2"].mean()),
    }


def get_feature_importance(pipeline):
    """Feature importance for tree models, or absolute coefficients for linear models."""
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    estimator = pipeline.named_steps["model"].regressor_
    if hasattr(estimator, "feature_importances_"):
        values, kind = estimator.feature_importances_, "Importance"
    elif hasattr(estimator, "coef_"):
        values, kind = np.abs(np.ravel(estimator.coef_)), "Absolute coefficient (log-price scale)"
    else:
        return None, None
    table = pd.DataFrame({"feature": names, "importance": values})
    return table.sort_values("importance", ascending=False).reset_index(drop=True), kind


# ----------------------------------------------------------------------------
# Plots for each run
# ----------------------------------------------------------------------------
def plot_actual_vs_predicted(y_true, y_pred, model_name):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(y_true, y_pred, s=8, alpha=0.35, color=PRIMARY, linewidths=0)
    limit = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([0, limit], [0, limit], color=ACCENT, linestyle="--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_title(f"{model_name}: actual vs predicted (test set)")
    ax.set_xlabel("Actual price per night ($)")
    ax.set_ylabel("Predicted price per night ($)")
    ax.legend(loc="upper left")
    return fig


def plot_residuals(y_true, y_pred, model_name):
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].hist(residuals, bins=60, color=PRIMARY)
    axes[0].axvline(0, color=ACCENT, linestyle="--", linewidth=1.5)
    axes[0].set_title("Distribution of errors (actual - predicted)")
    axes[0].set_xlabel("Error ($)")
    axes[0].set_ylabel("Number of listings")
    axes[1].scatter(y_pred, residuals, s=8, alpha=0.35, color=PRIMARY, linewidths=0)
    axes[1].axhline(0, color=ACCENT, linestyle="--", linewidth=1.5)
    axes[1].set_title("Errors vs predicted price")
    axes[1].set_xlabel("Predicted price ($)")
    axes[1].set_ylabel("Error ($)")
    fig.suptitle(f"{model_name}: residual analysis", fontsize=12, fontweight="bold", y=1.02)
    return fig


def plot_feature_importance(table, kind, model_name, top_n=20):
    top = table.head(top_n).iloc[::-1]
    # "num__accommodates" -> "accommodates" (the prefix only shows which branch made the column)
    labels = top["feature"].str.replace(r"^(num|bin|cat)__", "", regex=True)
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(top) + 1.5))
    ax.barh(labels, top["importance"], color=PRIMARY, height=0.65)
    ax.set_title(f"{model_name}: top {len(top)} features")
    ax.set_xlabel(kind)
    return fig


def plot_model_comparison(results):
    """Bar charts of MAE, RMSE and R2 for all models. The best model is highlighted."""
    data = results.sort_values("rmse")
    best = data.iloc[0]["model"]
    colors = [ACCENT if m == best else PRIMARY for m in data["model"]]
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.5 * len(data) + 2.5))
    panels = [("mae", "MAE ($) - lower is better", "${:,.1f}"),
              ("rmse", "RMSE ($) - lower is better", "${:,.1f}"),
              ("r2", "R² - higher is better", "{:.3f}")]
    for ax, (metric, title, fmt) in zip(axes, panels):
        ax.barh(data["model"][::-1], data[metric][::-1], color=colors[::-1], height=0.6)
        for y, value in enumerate(data[metric][::-1]):
            ax.text(value, y, " " + fmt.format(value), va="center", fontsize=9)
        ax.set_title(title)
        ax.set_xlim(0, data[metric].max() * 1.25 if data[metric].max() > 0 else 1)
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle(f"Model comparison on the test set (best: {best})", fontsize=13, fontweight="bold", y=1.03)
    return fig


# ----------------------------------------------------------------------------
# MLflow
# ----------------------------------------------------------------------------
def setup_mlflow(config):
    """Point MLflow to the SQLite database and create the experiment if needed."""
    tracking_uri = get_tracking_uri(config)
    mlflow.set_tracking_uri(tracking_uri)
    name = config["mlflow"]["experiment_name"]
    client = MlflowClient()
    experiment = client.get_experiment_by_name(name)
    if experiment is None:
        experiment_id = client.create_experiment(name, artifact_location=get_artifact_location(config))
        logger.info("Created MLflow experiment '%s'", name)
    else:
        experiment_id = experiment.experiment_id
    mlflow.set_experiment(experiment_id=experiment_id)
    logger.info("MLflow tracking URI: %s | experiment: %s (id %s)", tracking_uri, name, experiment_id)
    return experiment_id


def _clean_params(params):
    """MLflow stores params as text, so turn every value into a short string."""
    return {key: str(value)[:500] for key, value in params.items()}


def train_one_model(model_key, params, data, config, experiment_id, data_source, cv_folds, plots_dir):
    """Train, evaluate and log one model as an MLflow run. Returns a results row."""
    model_name, _, family = MODEL_CATALOG[model_key]
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    report = data["report"]
    random_state = config["project"]["random_state"]

    pipeline = build_model_pipeline(model_key, params, data["numeric"], data["binary"],
                                    data["categorical"], config)

    with mlflow.start_run(run_name=model_name, experiment_id=experiment_id) as run:
        logger.info("Training %s (run id %s)", model_name, run.info.run_id)
        mlflow.set_tags({
            "model_key": model_key,
            "model_family": family,
            "data_source": data_source,
            "target_transform": "log1p (TransformedTargetRegressor)",
            "project": config["project"]["name"],
        })

        # --- params: model name, hyperparameters and data settings ---
        estimator_params = pipeline.named_steps["model"].regressor.get_params()
        mlflow.log_params(_clean_params({"model_name": model_name, **estimator_params}))
        mlflow.log_params(_clean_params({
            "test_size": config["split"]["test_size"],
            "split_random_state": random_state,
            "cv_folds": cv_folds,
            "n_train_rows": report["n_train"],
            "n_test_rows": report["n_test"],
            "n_input_features": report["n_features"],
            "price_lower_bound": report["price_lower_bound"],
            "price_upper_bound": report["price_upper_bound"],
            "min_category_frequency": config["features"]["min_category_frequency"],
        }))

        # --- cross-validation on the training set ---
        metrics = {}
        if cv_folds and cv_folds > 1:
            metrics.update(cross_validation_scores(pipeline, X_train, y_train, cv_folds, random_state))

        # --- final fit on the full training set ---
        start = time.time()
        pipeline.fit(X_train, y_train)
        metrics["training_time_sec"] = round(time.time() - start, 2)

        train_pred = pipeline.predict(X_train)
        test_pred = pipeline.predict(X_test)
        metrics.update(regression_metrics(y_test, test_pred))            # mae, rmse, r2 (test)
        metrics.update(regression_metrics(y_train, train_pred, "train_"))
        n_encoded = len(pipeline.named_steps["preprocessor"].get_feature_names_out())
        metrics["n_features_after_encoding"] = n_encoded
        mlflow.log_metrics(metrics)

        # --- evaluation plots (logged to MLflow and saved in outputs/) ---
        figures = {
            "actual_vs_predicted.png": plot_actual_vs_predicted(y_test, test_pred, model_name),
            "residuals.png": plot_residuals(y_test, test_pred, model_name),
        }
        importance, kind = get_feature_importance(pipeline)
        if importance is not None:
            figures["feature_importance.png"] = plot_feature_importance(importance, kind, model_name)
        for file_name, fig in figures.items():
            mlflow.log_figure(fig, f"plots/{file_name}")
            fig.savefig(plots_dir / f"{model_key}_{file_name}")
            plt.close(fig)

        # --- other artifacts: feature lists, importance table, pipeline diagram, config ---
        mlflow.log_dict({"numeric": data["numeric"], "binary": data["binary"],
                         "categorical": data["categorical"]}, "features/feature_lists.json")
        mlflow.log_dict(report, "data/data_report.json")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            if importance is not None:
                importance.to_csv(tmp / "feature_importance.csv", index=False)
                mlflow.log_artifact(str(tmp / "feature_importance.csv"), artifact_path="features")
            (tmp / "pipeline.html").write_text(estimator_html_repr(pipeline), encoding="utf-8")
            mlflow.log_artifact(str(tmp / "pipeline.html"), artifact_path="pipeline")
            sample = X_test.head(20).copy()
            sample["actual_price"] = y_test.head(20).values
            sample["predicted_price"] = test_pred[:20].round(2)
            sample.to_csv(tmp / "sample_predictions.csv", index=False)
            mlflow.log_artifact(str(tmp / "sample_predictions.csv"), artifact_path="predictions")
        mlflow.log_artifact(config["_config_path"], artifact_path="config")

        # --- the model itself: preprocessing + estimator in one pipeline ---
        signature = infer_signature(X_train.head(200), pipeline.predict(X_train.head(200)))
        # A few complete rows as an example input (rows without missing values are easier to read)
        input_example = X_train.dropna().head(5)
        if input_example.empty:
            input_example = X_train.head(5)
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            signature=signature,
            input_example=input_example,
            # cloudpickle keeps the numpy log1p/expm1 functions of the target transform.
            # Only load models that you created yourself.
            serialization_format="cloudpickle",
        )
        # Saved as a tag so register_model.py can find this exact model later
        mlflow.set_tag("model_uri", model_info.model_uri)

        logger.info("%s -> MAE $%.2f | RMSE $%.2f | R2 %.3f",
                    model_name, metrics["mae"], metrics["rmse"], metrics["r2"])
        return {
            "model": model_name,
            "mae": metrics["mae"],
            "rmse": metrics["rmse"],
            "r2": metrics["r2"],
            "train_rmse": metrics["train_rmse"],
            "train_r2": metrics["train_r2"],
            "cv_rmse_mean": metrics.get("cv_rmse_mean"),
            "cv_rmse_std": metrics.get("cv_rmse_std"),
            "training_time_sec": metrics["training_time_sec"],
            "run_id": run.info.run_id,
        }


def results_to_markdown(results):
    """Simple Markdown table (copy it into the README)."""
    cols = ["model", "mae", "rmse", "r2", "train_rmse", "cv_rmse_mean", "training_time_sec"]
    header = "| Model | MAE ($) | RMSE ($) | R² | Train RMSE ($) | CV RMSE ($) | Training time (s) |"
    lines = [header, "|---|---|---|---|---|---|---|"]
    for _, row in results[cols].iterrows():
        cv = "-" if pd.isna(row["cv_rmse_mean"]) else f"{row['cv_rmse_mean']:.2f}"
        lines.append(f"| {row['model']} | {row['mae']:.2f} | {row['rmse']:.2f} | {row['r2']:.3f} | "
                     f"{row['train_rmse']:.2f} | {cv} | {row['training_time_sec']:.1f} |")
    return "\n".join(lines) + "\n"


def run_training(config=None, model_keys=None, cv_folds=None, raw_df=None, data_source=None):
    """Full training workflow. Returns a DataFrame with one row per model."""
    apply_style()
    config = config or load_config()
    if raw_df is None:
        raw_df, data_source = load_raw_data(config)
    data = prepare_data(raw_df, config)

    model_cfg = config["training"]["models"]
    model_keys = model_keys or list(model_cfg.keys())
    unknown = [k for k in model_keys if k not in MODEL_CATALOG]
    if unknown:
        raise ValueError(f"Unknown model(s): {unknown}. Choose from {list(MODEL_CATALOG)}")
    cv_folds = config["training"].get("cv_folds", 0) if cv_folds is None else cv_folds

    experiment_id = setup_mlflow(config)
    results_dir = ensure_dir(project_path(config["outputs"]["results_dir"]))
    figures_dir = ensure_dir(project_path(config["outputs"]["figures_dir"]))
    plots_dir = ensure_dir(figures_dir / "models")

    rows = []
    for key in model_keys:
        rows.append(train_one_model(key, model_cfg.get(key, {}), data, config, experiment_id,
                                    data_source or "unknown", cv_folds, plots_dir))

    results = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    results.to_csv(results_dir / "model_comparison.csv", index=False)
    (results_dir / "model_comparison.md").write_text(results_to_markdown(results), encoding="utf-8")
    with open(results_dir / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(data["report"], f, indent=2)
    fig = plot_model_comparison(results)
    fig.savefig(figures_dir / "12_model_comparison.png")
    plt.close(fig)
    logger.info("Saved model comparison to %s", results_dir / "model_comparison.csv")
    return results


def main():
    import matplotlib
    matplotlib.use("Agg")
    setup_logging()
    parser = argparse.ArgumentParser(description="Train and compare Airbnb price models with MLflow.")
    parser.add_argument("--models", nargs="+", help=f"models to train: {list(MODEL_CATALOG)}")
    parser.add_argument("--cv-folds", type=int, help="override cv_folds in config.yaml (0 = no CV)")
    args = parser.parse_args()

    results = run_training(model_keys=args.models, cv_folds=args.cv_folds)
    pd.set_option("display.width", 140)
    print("\nModel comparison (test set, sorted by RMSE):")
    print(results.drop(columns=["run_id"]).round(3).to_string(index=False))
    print("\nNext steps: run 'python -m src.register_model' and open the MLflow UI with "
          "'mlflow ui --backend-store-uri sqlite:///mlflow.db'")


if __name__ == "__main__":
    main()
