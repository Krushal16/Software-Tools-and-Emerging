"""
Data cleaning, feature engineering and the Scikit-learn preprocessing pipeline.

The order of steps is important to avoid data leakage:
  1. clean_data()        - fixed rules only (duplicates, price format, invalid prices)
  2. engineer_features() - row-by-row features (no statistics from other rows)
  3. split_data()        - train/test split
  4. price outliers      - IQR bounds learned from the TRAINING set only
  5. build_preprocessor()- imputing, scaling and encoding inside a Pipeline,
                           so they are fitted on training data only
"""
import json
import logging
import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

TARGET = "price"


# ----------------------------------------------------------------------------
# Small parsing helpers
# ----------------------------------------------------------------------------
def clean_price(series):
    """Convert price strings like "$1,234.00" into numbers (1234.0)."""
    # astype(str) turns missing values into "nan", which to_numeric reads as NaN again.
    # This behaves the same in pandas 2 and pandas 3.
    cleaned = series.astype(str).str.replace(r"[$,\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def parse_percentage(series):
    """Convert "95%" into 95.0. Values like "N/A" become NaN."""
    cleaned = series.astype(str).str.replace("%", "", regex=False).str.strip()
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def parse_boolean(series):
    """Convert Inside Airbnb "t"/"f" values into 1.0/0.0 (missing stays NaN)."""
    mapping = {"t": 1.0, "f": 0.0, "true": 1.0, "false": 0.0}
    return series.astype(str).str.lower().str.strip().map(mapping).astype(float)


def parse_amenities(value):
    """Turn the amenities text into a Python list.

    New files use JSON: '["Wifi", "Kitchen"]'. Older files use '{Wifi,Kitchen}'.
    """
    if not isinstance(value, str) or value.strip() in ("", "[]", "{}"):
        return []
    text = value.strip()
    if text.startswith("["):
        try:
            return [str(a).strip() for a in json.loads(text)]
        except json.JSONDecodeError:
            pass
    text = text.strip("[]{}")
    return [a.strip().strip('"').strip("'") for a in text.split(",") if a.strip()]


def parse_bathrooms_text(series):
    """Get the number of bathrooms and a shared flag from text like "1.5 shared baths"."""
    missing = series.isna()
    text = series.astype(str).str.lower()
    number = pd.to_numeric(text.str.extract(r"(\d+(?:\.\d+)?)", expand=False), errors="coerce")
    # "Half-bath" or "Shared half-bath" has no number in the text
    is_half = text.str.contains("half", na=False) & ~missing
    number = number.where(~(number.isna() & is_half), 0.5)
    shared = text.str.contains("shared", na=False).astype(float).where(~missing, np.nan)
    return number.astype(float), shared


def haversine_km(lat1, lon1, lat2, lon2):
    """Distance between two points on Earth in kilometres."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------
# Step 1: cleaning with fixed rules
# ----------------------------------------------------------------------------
def clean_data(df, config):
    """Remove duplicates and invalid prices. Returns (clean DataFrame, report dict).

    Only fixed rules are used here (no averages or percentiles), so this step does
    not leak any information from the test set.
    """
    rules = config["cleaning"]
    report = {"rows_raw": int(len(df))}

    df = df.copy()
    exact_dups = int(df.duplicated().sum())
    df = df.drop_duplicates()
    id_dups = 0
    if "id" in df.columns:
        id_dups = int(df.duplicated(subset="id").sum())
        df = df.drop_duplicates(subset="id", keep="first")
    report["duplicate_rows_removed"] = exact_dups
    report["duplicate_ids_removed"] = id_dups

    df[TARGET] = clean_price(df[TARGET])
    report["missing_price_removed"] = int(df[TARGET].isna().sum())
    df = df[df[TARGET].notna()]

    invalid = (df[TARGET] < rules["min_price"]) | (df[TARGET] > rules["max_price"])
    report["invalid_price_removed"] = int(invalid.sum())
    df = df[~invalid].reset_index(drop=True)

    report["rows_after_cleaning"] = int(len(df))
    logger.info(
        "Cleaning: %d raw rows -> %d rows (duplicates: %d, missing price: %d, invalid price: %d)",
        report["rows_raw"], report["rows_after_cleaning"], exact_dups + id_dups,
        report["missing_price_removed"], report["invalid_price_removed"],
    )
    return df, report


# ----------------------------------------------------------------------------
# Step 2: feature engineering (row by row)
# ----------------------------------------------------------------------------
def _reference_date(df):
    """Date the data was scraped. Used instead of 'today' so results do not change over time."""
    if "last_scraped" in df.columns:
        dates = pd.to_datetime(df["last_scraped"], errors="coerce")
        return dates.fillna(dates.max())
    return pd.Series(pd.Timestamp.today().normalize(), index=df.index)


def engineer_features(df, config):
    """Create model features from the cleaned data.

    Every new column is calculated from the same row only, so this can safely run
    before the train/test split.
    Returns a DataFrame with the feature columns (and the target if it exists).
    """
    feat_cfg = config["features"]
    rules = config["cleaning"]
    out = pd.DataFrame(index=df.index)
    ref_date = _reference_date(df)

    # --- simple numeric columns (cast to float so missing values are allowed) ---
    plain_numeric = [
        "accommodates", "bedrooms", "beds", "latitude", "longitude", "minimum_nights",
        "availability_30", "availability_90", "availability_365", "number_of_reviews",
        "number_of_reviews_ltm", "reviews_per_month", "review_scores_rating",
        "review_scores_accuracy", "review_scores_cleanliness", "review_scores_checkin",
        "review_scores_communication", "review_scores_location", "review_scores_value",
        "host_total_listings_count", "calculated_host_listings_count",
    ]
    for col in plain_numeric:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

    # reviews_per_month is empty when a listing has no reviews, so 0 is the true value
    if "reviews_per_month" in out.columns and "number_of_reviews" in out.columns:
        no_reviews = out["number_of_reviews"] == 0
        out.loc[no_reviews, "reviews_per_month"] = out.loc[no_reviews, "reviews_per_month"].fillna(0.0)

    # Cap extreme night limits with fixed rules (some listings use 1000+ nights)
    if "minimum_nights" in out.columns:
        out["minimum_nights"] = out["minimum_nights"].clip(upper=rules["max_minimum_nights"])

    # --- bathrooms: numeric column first, then the text column ---
    bath_from_text, shared = (None, None)
    if "bathrooms_text" in df.columns:
        bath_from_text, shared = parse_bathrooms_text(df["bathrooms_text"])
    if "bathrooms" in df.columns:
        bathrooms = pd.to_numeric(df["bathrooms"], errors="coerce").astype(float)
        if bath_from_text is not None:
            bathrooms = bathrooms.fillna(bath_from_text)
        out["bathrooms"] = bathrooms
    elif bath_from_text is not None:
        out["bathrooms"] = bath_from_text
    if shared is not None:
        out["is_shared_bathroom"] = shared

    # --- host features ---
    for col in ["host_response_rate", "host_acceptance_rate"]:
        if col in df.columns:
            out[col] = parse_percentage(df[col])
    for col in ["host_is_superhost", "host_identity_verified", "host_has_profile_pic", "instant_bookable"]:
        if col in df.columns:
            out[col] = parse_boolean(df[col])
    if "host_since" in df.columns:
        host_since = pd.to_datetime(df["host_since"], errors="coerce")
        out["host_years"] = ((ref_date - host_since).dt.days / 365.25).astype(float)

    # --- review recency ---
    if "last_review" in df.columns:
        last_review = pd.to_datetime(df["last_review"], errors="coerce")
        out["days_since_last_review"] = (ref_date - last_review).dt.days.astype(float)

    # --- location: distance to the city centre ---
    if {"latitude", "longitude"}.issubset(out.columns):
        center = config["data"].get("city_center") or {}
        c_lat = center.get("latitude", out["latitude"].median())
        c_lon = center.get("longitude", out["longitude"].median())
        out["distance_to_center_km"] = haversine_km(out["latitude"], out["longitude"], c_lat, c_lon)

    # --- amenities ---
    if "amenities" in df.columns:
        amenity_lists = df["amenities"].apply(parse_amenities)
        out["amenities_count"] = amenity_lists.apply(len).astype(float)
        amenity_text = amenity_lists.apply(lambda items: " | ".join(items).lower())
        for name, pattern in feat_cfg.get("amenity_flags", {}).items():
            out[name] = amenity_text.str.contains(pattern, regex=True, flags=re.IGNORECASE).astype(float)

    # --- categorical columns: missing values become "Unknown" ---
    for col in feat_cfg["categorical"]:
        if col in df.columns:
            values = df[col].where(df[col].notna(), "Unknown").astype(str).str.strip()
            values = values.replace({"": "Unknown", "N/A": "Unknown", "nan": "Unknown"})
            out[col] = values.astype(object)

    # Keep only the configured features, in a fixed order
    numeric, binary, categorical = get_feature_lists(config, available=out.columns)
    features = out[numeric + binary + categorical].copy()

    # A column that is completely empty cannot help the model
    empty = [c for c in numeric + binary if features[c].isna().all()]
    if empty:
        logger.warning("Dropping empty feature columns: %s", empty)
        features = features.drop(columns=empty)

    if TARGET in df.columns:
        features[TARGET] = df[TARGET].astype(float)
    return features


def get_feature_lists(config, available=None):
    """Return (numeric, binary, categorical) feature names from the config.

    If `available` is given, features that do not exist in the data are skipped
    (so the code still works with Inside Airbnb files that have slightly different columns).
    """
    feat_cfg = config["features"]
    leakage = set(feat_cfg.get("leakage_columns", []))
    numeric = list(feat_cfg["numeric"])
    binary = list(feat_cfg["binary"]) + list(feat_cfg.get("amenity_flags", {}).keys())
    categorical = list(feat_cfg["categorical"])
    if available is not None:
        available = set(available)
        missing = [c for c in numeric + binary + categorical if c not in available]
        if missing:
            logger.warning("These configured features are not in the data and will be skipped: %s", missing)
        numeric = [c for c in numeric if c in available]
        binary = [c for c in binary if c in available]
        categorical = [c for c in categorical if c in available]
    numeric = [c for c in numeric if c not in leakage]
    binary = [c for c in binary if c not in leakage]
    categorical = [c for c in categorical if c not in leakage]
    return numeric, binary, categorical


# ----------------------------------------------------------------------------
# Step 3 and 4: split and price outliers
# ----------------------------------------------------------------------------
def split_data(features, config):
    """Reproducible 80/20 train/test split."""
    X = features.drop(columns=[TARGET])
    y = features[TARGET]
    return train_test_split(
        X, y,
        test_size=config["split"]["test_size"],
        random_state=config["project"]["random_state"],
    )


def iqr_price_bounds(y_train, multiplier=1.5):
    """IQR rule on log(price). Prices are very right-skewed, so the rule works
    much better on the log scale. Returns (lower, upper) bounds in dollars."""
    log_price = np.log1p(y_train)
    q1, q3 = np.percentile(log_price, [25, 75])
    iqr = q3 - q1
    lower = float(np.expm1(q1 - multiplier * iqr))
    upper = float(np.expm1(q3 + multiplier * iqr))
    return lower, upper


def remove_price_outliers(X, y, lower, upper):
    """Keep only rows whose price is inside the bounds."""
    mask = (y >= lower) & (y <= upper)
    return X[mask], y[mask], int((~mask).sum())


# ----------------------------------------------------------------------------
# Step 5: preprocessing pipeline (fitted on training data only)
# ----------------------------------------------------------------------------
def build_preprocessor(numeric, binary, categorical, min_frequency=20):
    """ColumnTransformer that imputes, scales and one-hot encodes the features.

    - numeric:     median imputation (+ a "was missing" indicator) and scaling
    - binary:      most frequent value imputation (values are already 0/1)
    - categorical: one-hot encoding; rare categories are grouped as "infrequent",
                   and categories never seen in training are ignored safely
    """
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric),
            ("bin", binary_pipe, binary),
            ("cat", categorical_pipe, categorical),
        ],
        remainder="drop",
    )


# ----------------------------------------------------------------------------
# One function that runs all steps (used by train.py and the notebook)
# ----------------------------------------------------------------------------
def prepare_data(raw_df, config):
    """Run cleaning, feature engineering, splitting and outlier removal.

    Returns a dictionary with X_train, X_test, y_train, y_test, the feature lists
    and a small report of what happened to the data.
    """
    clean_df, report = clean_data(raw_df, config)
    features = engineer_features(clean_df, config)
    X_train, X_test, y_train, y_test = split_data(features, config)

    lower, upper = iqr_price_bounds(y_train, config["cleaning"]["iqr_multiplier"])
    X_train, y_train, removed_train = remove_price_outliers(X_train, y_train, lower, upper)
    X_test, y_test, removed_test = remove_price_outliers(X_test, y_test, lower, upper)
    logger.info(
        "Price outlier bounds from training data: $%.0f - $%.0f (removed %d train, %d test rows)",
        lower, upper, removed_train, removed_test,
    )

    numeric, binary, categorical = get_feature_lists(config, available=X_train.columns)
    report.update({
        "price_lower_bound": round(lower, 2),
        "price_upper_bound": round(upper, 2),
        "outliers_removed_train": removed_train,
        "outliers_removed_test": removed_test,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(numeric) + len(binary) + len(categorical),
    })
    return {
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "numeric": numeric, "binary": binary, "categorical": categorical,
        "report": report,
    }
