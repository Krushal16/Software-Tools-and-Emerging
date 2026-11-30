"""
Use the registered "champion" model to predict nightly prices.

It shows two things:
  1. Predictions for some listings from the test set (with their real prices).
  2. A price suggestion for a NEW listing that has no reviews yet, which is the
     main business use case for StayWise hosts.

Usage (from the project root, after src.register_model):
    python -m src.predict
    python -m src.predict --rows 10
"""
import argparse
import logging

import numpy as np
import pandas as pd

from src.data_loader import load_raw_data
from src.preprocessing import prepare_data
from src.register_model import load_registered_model
from src.utils import ensure_dir, load_config, project_path, setup_logging

logger = logging.getLogger(__name__)


def make_new_listing(X_train, **changes):
    """Build one example listing.

    It starts from a "typical" listing (median of numeric columns, most common value
    of the other columns) and then applies the changes given as keyword arguments.
    """
    listing = {}
    for col in X_train.columns:
        series = X_train[col]
        is_flag = set(series.dropna().unique()) <= {0.0, 1.0}
        if pd.api.types.is_numeric_dtype(series) and not is_flag:
            listing[col] = float(series.median())
        else:
            listing[col] = series.mode().iloc[0]
    listing.update(changes)
    return pd.DataFrame([listing])[X_train.columns]


def new_listing_example(X_train):
    """A 2-bedroom entire apartment for 4 guests that has just joined the platform."""
    no_reviews_yet = {c: np.nan for c in X_train.columns if c.startswith("review_scores_")}
    changes = {
        "room_type": "Entire home/apt",
        "accommodates": 4.0,
        "bedrooms": 2.0,
        "beds": 2.0,
        "bathrooms": 1.0,
        "number_of_reviews": 0.0,
        "number_of_reviews_ltm": 0.0,
        "reviews_per_month": 0.0,
        "days_since_last_review": np.nan,
        "host_years": 0.5,
        **no_reviews_yet,
    }
    changes = {k: v for k, v in changes.items() if k in X_train.columns}
    return make_new_listing(X_train, **changes)


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Predict nightly prices with the registered model.")
    parser.add_argument("--rows", type=int, default=10, help="number of test listings to predict")
    args = parser.parse_args()

    config = load_config()
    model, uri = load_registered_model(config)
    raw_df, source = load_raw_data(config)
    data = prepare_data(raw_df, config)
    X_test, y_test = data["X_test"], data["y_test"]

    # 1) Test listings with known prices
    sample = X_test.sample(n=min(args.rows, len(X_test)), random_state=config["project"]["random_state"])
    predicted = np.asarray(model.predict(sample), dtype=float)
    table = pd.DataFrame({
        "room_type": sample["room_type"].values,
        "neighbourhood": sample["neighbourhood_cleansed"].values,
        "accommodates": sample["accommodates"].values,
        "actual_price": y_test.loc[sample.index].values,
        "predicted_price": predicted.round(2),
    })
    table["abs_error"] = (table["actual_price"] - table["predicted_price"]).abs().round(2)
    print(f"\nModel: {uri}   |   data: {source}")
    print(table.to_string(index=False))
    print(f"Mean absolute error on these {len(table)} listings: ${table['abs_error'].mean():,.2f}")

    out_dir = ensure_dir(project_path(config["outputs"]["results_dir"]))
    table.to_csv(out_dir / "sample_predictions.csv", index=False)

    # 2) A brand-new listing
    new_listing = new_listing_example(data["X_train"])
    price = float(np.asarray(model.predict(new_listing), dtype=float)[0])
    print("\nSuggested nightly price for a new 2-bedroom entire home (4 guests, no reviews yet) "
          f"in {new_listing['neighbourhood_cleansed'].iloc[0]}: ${price:,.2f}")


if __name__ == "__main__":
    main()
