"""
Exploratory Data Analysis (EDA) for the Airbnb listings data.

Every plot function returns a matplotlib Figure and also saves it as a PNG in
outputs/figures/. The notebook 01_data_exploration.ipynb uses the same functions.

Usage (from the project root):
    python -m src.eda
"""
import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

from src.data_loader import load_raw_data
from src.plot_style import ACCENT, DIVERGING, NEUTRAL, PRIMARY, SEQUENTIAL, apply_style
from src.preprocessing import TARGET, clean_data, clean_price, engineer_features, iqr_price_bounds
from src.utils import ensure_dir, load_config, project_path, setup_logging

logger = logging.getLogger(__name__)
dollars = FuncFormatter(lambda x, _: f"${x:,.0f}")


def _save(fig, name, figures_dir):
    if figures_dir is not None:
        path = ensure_dir(figures_dir) / name
        fig.savefig(path)
        logger.info("Saved %s", path)
    return fig


# ----------------------------------------------------------------------------
# Data quality
# ----------------------------------------------------------------------------
def missing_value_table(df):
    """Number and percentage of missing values per column (largest first)."""
    table = pd.DataFrame({
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    return table[table["missing_count"] > 0].sort_values("missing_pct", ascending=False)


def plot_missing_values(raw_df, top_n=20, figures_dir=None):
    table = missing_value_table(raw_df).head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(table) + 1.5))
    ax.barh(table.index, table["missing_pct"], color=PRIMARY, height=0.65)
    for y, value in enumerate(table["missing_pct"]):
        ax.text(value + 1, y, f"{value:.0f}%", va="center", fontsize=9)
    ax.set_xlim(0, 110)
    ax.set_title(f"Top {len(table)} columns with missing values (raw data)")
    ax.set_xlabel("Missing values (% of listings)")
    ax.set_ylabel("")
    return _save(fig, "01_missing_values.png", figures_dir)


# ----------------------------------------------------------------------------
# Price distribution and outliers
# ----------------------------------------------------------------------------
def _valid_raw_prices(raw_df):
    price = clean_price(raw_df[TARGET]).dropna()
    return price[price > 0]


def plot_price_distribution_raw(raw_df, figures_dir=None):
    price = _valid_raw_prices(raw_df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(price, bins=80, color=PRIMARY)
    axes[0].set_title("Nightly price before cleaning")
    axes[0].set_xlabel("Price per night")
    axes[0].set_ylabel("Number of listings")
    axes[0].xaxis.set_major_formatter(dollars)
    axes[0].tick_params(axis="x", rotation=30)

    bins = np.geomspace(max(price.min(), 1), price.max(), 60)
    axes[1].hist(price, bins=bins, color=PRIMARY)
    axes[1].set_xscale("log")
    axes[1].set_title("Same data on a log scale")
    axes[1].set_xlabel("Price per night (log scale)")
    axes[1].set_ylabel("Number of listings")
    axes[1].xaxis.set_major_formatter(dollars)
    fig.suptitle(f"{len(price):,} listings with a price  |  median ${price.median():,.0f}, "
                 f"max ${price.max():,.0f}", y=1.02, fontsize=11)
    return _save(fig, "02_price_distribution_raw.png", figures_dir)


def plot_price_outliers(raw_df, iqr_multiplier=1.5, figures_dir=None):
    price = _valid_raw_prices(raw_df)
    lower, upper = iqr_price_bounds(price, iqr_multiplier)
    n_low, n_high = int((price < lower).sum()), int((price > upper).sum())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(x=price, ax=axes[0], color=PRIMARY, fliersize=2)
    axes[0].set_title("Price before cleaning (dollars)")
    axes[0].set_xlabel("Price per night")
    axes[0].xaxis.set_major_formatter(dollars)

    sns.boxplot(x=np.log1p(price), ax=axes[1], color=PRIMARY, fliersize=2)
    for bound in (lower, upper):
        axes[1].axvline(np.log1p(bound), color=ACCENT, linestyle="--", linewidth=1.5)
    axes[1].set_title("log(1 + price) with IQR bounds")
    axes[1].set_xlabel("log(1 + price)")
    axes[1].text(0.02, 0.92, f"IQR bounds: ${lower:,.0f} - ${upper:,.0f}\n"
                 f"below: {n_low:,}  |  above: {n_high:,}",
                 transform=axes[1].transAxes, fontsize=9, va="top",
                 bbox=dict(facecolor="white", edgecolor="#cccccc"))
    fig.suptitle("Outlier analysis for nightly price", y=1.02, fontsize=11)
    return _save(fig, "03_price_outliers.png", figures_dir)


def plot_price_distribution_clean(clean_df, lower, upper, figures_dir=None):
    price = clean_df[TARGET]
    price = price[(price >= lower) & (price <= upper)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].hist(price, bins=60, color=PRIMARY)
    axes[0].axvline(price.median(), color=ACCENT, linestyle="--", linewidth=1.5,
                    label=f"median ${price.median():,.0f}")
    axes[0].set_title("Nightly price after cleaning")
    axes[0].set_xlabel("Price per night")
    axes[0].set_ylabel("Number of listings")
    axes[0].xaxis.set_major_formatter(dollars)
    axes[0].legend()

    axes[1].hist(np.log1p(price), bins=60, color=PRIMARY)
    axes[1].set_title("log(1 + price) after cleaning (model target)")
    axes[1].set_xlabel("log(1 + price)")
    axes[1].set_ylabel("Number of listings")
    return _save(fig, "04_price_distribution_clean.png", figures_dir)


# ----------------------------------------------------------------------------
# Price by category and location
# ----------------------------------------------------------------------------
def plot_price_by_room_type(clean_df, figures_dir=None):
    order = clean_df.groupby("room_type")[TARGET].median().sort_values(ascending=False).index
    counts = clean_df["room_type"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=clean_df, x="room_type", y=TARGET, order=order, color=PRIMARY,
                showfliers=False, ax=ax, width=0.55)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{rt}\n(n={counts[rt]:,})" for rt in order])
    for i, rt in enumerate(order):
        median = clean_df.loc[clean_df["room_type"] == rt, TARGET].median()
        ax.text(i, median, f" ${median:,.0f}", va="bottom", ha="left", fontsize=9, color="#191919")
    ax.set_title("Nightly price by room type (outliers hidden)")
    ax.set_xlabel("")
    ax.set_ylabel("Price per night")
    ax.yaxis.set_major_formatter(dollars)
    return _save(fig, "05_price_by_room_type.png", figures_dir)


def plot_price_by_property_type(clean_df, top_n=10, figures_dir=None):
    top_types = clean_df["property_type"].value_counts().head(top_n)
    data = clean_df[clean_df["property_type"].isin(top_types.index)]
    order = data.groupby("property_type")[TARGET].median().sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(order) + 1.5))
    sns.boxplot(data=data, y="property_type", x=TARGET, order=order, color=PRIMARY,
                showfliers=False, ax=ax, width=0.6)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([f"{pt} (n={top_types[pt]:,})" for pt in order])
    ax.set_title(f"Nightly price for the {len(order)} most common property types")
    ax.set_xlabel("Price per night")
    ax.set_ylabel("")
    ax.xaxis.set_major_formatter(dollars)
    return _save(fig, "06_price_by_property_type.png", figures_dir)


def plot_listings_by_neighbourhood(clean_df, top_n=15, min_listings=30, figures_dir=None):
    col = "neighbourhood_cleansed"
    counts = clean_df[col].value_counts().head(top_n).iloc[::-1]
    stats = clean_df.groupby(col)[TARGET].agg(["median", "count"])
    expensive = stats[stats["count"] >= min_listings].sort_values("median").tail(top_n)

    fig, axes = plt.subplots(1, 2, figsize=(15, 0.36 * top_n + 2))
    axes[0].barh(counts.index, counts.values, color=PRIMARY, height=0.65)
    axes[0].set_title(f"Neighbourhoods with the most listings (top {top_n})")
    axes[0].set_xlabel("Number of listings")
    axes[1].barh(expensive.index, expensive["median"], color=PRIMARY, height=0.65)
    axes[1].set_title(f"Highest median price (neighbourhoods with {min_listings}+ listings)")
    axes[1].set_xlabel("Median price per night")
    axes[1].xaxis.set_major_formatter(dollars)
    fig.tight_layout()
    return _save(fig, "07_listings_by_neighbourhood.png", figures_dir)


def plot_location_map(clean_df, center=None, figures_dir=None):
    data = clean_df.dropna(subset=["latitude", "longitude"])
    low, high = data[TARGET].quantile([0.05, 0.95])
    fig, ax = plt.subplots(figsize=(10, 7.5))
    points = ax.scatter(data["longitude"], data["latitude"], c=data[TARGET].clip(low, high),
                        cmap=SEQUENTIAL, s=6, alpha=0.7, linewidths=0)
    if center:
        ax.scatter(center["longitude"], center["latitude"], marker="*", s=250, color=ACCENT,
                   edgecolor="white", linewidth=1, label="City centre", zorder=3)
        ax.legend(loc="upper left")
    cbar = fig.colorbar(points, ax=ax, shrink=0.8)
    cbar.set_label("Price per night (5th-95th percentile)")
    cbar.ax.yaxis.set_major_formatter(dollars)
    ax.set_title("Where the listings are and how expensive they are")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1 / np.cos(np.radians(data["latitude"].mean())))
    return _save(fig, "08_listings_map.png", figures_dir)


# ----------------------------------------------------------------------------
# Relationships between features
# ----------------------------------------------------------------------------
def plot_correlation_heatmap(features_df, numeric_cols, top_n=15, figures_dir=None):
    data = features_df[numeric_cols].copy()
    data["log_price"] = np.log1p(features_df[TARGET])
    corr = data.corr(numeric_only=True)
    top = corr["log_price"].drop("log_price").abs().sort_values(ascending=False).head(top_n).index
    cols = list(top) + ["log_price"]
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr.loc[cols, cols], cmap=DIVERGING, vmin=-1, vmax=1, center=0, annot=True,
                fmt=".2f", annot_kws={"size": 8}, linewidths=0.5, linecolor="white",
                cbar_kws={"label": "Pearson correlation", "shrink": 0.8}, ax=ax)
    ax.set_title(f"Correlation of the {len(top)} numeric features most related to log(price)")
    return _save(fig, "09_correlation_heatmap.png", figures_dir)


def plot_price_by_amenities(features_df, figures_dir=None):
    bins = [-1, 10, 20, 30, 40, 50, 60, 1000]
    labels = ["0-10", "11-20", "21-30", "31-40", "41-50", "51-60", "60+"]
    groups = pd.cut(features_df["amenities_count"], bins=bins, labels=labels)
    data = pd.DataFrame({"amenities": groups, TARGET: features_df[TARGET]}).dropna()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=data, x="amenities", y=TARGET, color=PRIMARY, showfliers=False, ax=ax, width=0.55)
    ax.set_title("Nightly price by number of amenities (outliers hidden)")
    ax.set_xlabel("Number of amenities listed")
    ax.set_ylabel("Price per night")
    ax.yaxis.set_major_formatter(dollars)
    return _save(fig, "10_price_by_amenities.png", figures_dir)


def plot_numeric_outliers(features_df, columns=None, figures_dir=None):
    columns = columns or ["accommodates", "bedrooms", "minimum_nights", "number_of_reviews"]
    columns = [c for c in columns if c in features_df.columns]
    fig, axes = plt.subplots(len(columns), 1, figsize=(10, 1.6 * len(columns) + 1))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, columns):
        sns.boxplot(x=features_df[col].dropna(), ax=ax, color=PRIMARY, fliersize=2,
                    flierprops={"markerfacecolor": NEUTRAL, "markeredgecolor": NEUTRAL})
        ax.set_xlabel(col)
    fig.suptitle("Outliers in some numeric features (after cleaning)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return _save(fig, "11_numeric_outliers.png", figures_dir)


# ----------------------------------------------------------------------------
# Run everything
# ----------------------------------------------------------------------------
def build_summary(raw_df, clean_df, features_df, report, lower, upper, numeric_cols):
    """Key numbers from the EDA, saved to outputs/eda_summary.json.
    I use this file to write the findings section of the README with real numbers."""
    raw_price = _valid_raw_prices(raw_df)
    kept = clean_df[(clean_df[TARGET] >= lower) & (clean_df[TARGET] <= upper)]
    corr = features_df[numeric_cols].corrwith(np.log1p(features_df[TARGET])).dropna()
    top_corr = corr.reindex(corr.abs().sort_values(ascending=False).index).head(10)
    room = kept.groupby("room_type")[TARGET].agg(["count", "median"]).sort_values("count", ascending=False)
    return {
        "raw_rows": int(len(raw_df)),
        "raw_columns": int(raw_df.shape[1]),
        "cleaning_report": report,
        "missing_price_pct_raw": round(float(raw_df[TARGET].isna().mean() * 100), 2),
        "price_before_cleaning": {
            "median": round(float(raw_price.median()), 2),
            "mean": round(float(raw_price.mean()), 2),
            "max": round(float(raw_price.max()), 2),
        },
        "iqr_bounds_full_data": [round(lower, 2), round(upper, 2)],
        "listings_after_iqr": int(len(kept)),
        "price_after_cleaning": {
            "median": round(float(kept[TARGET].median()), 2),
            "mean": round(float(kept[TARGET].mean()), 2),
            "p25": round(float(kept[TARGET].quantile(0.25)), 2),
            "p75": round(float(kept[TARGET].quantile(0.75)), 2),
        },
        "room_type_count_and_median_price": {
            rt: {"count": int(r["count"]), "median_price": round(float(r["median"]), 2)}
            for rt, r in room.iterrows()
        },
        "top_neighbourhoods_by_count": kept["neighbourhood_cleansed"].value_counts().head(5).to_dict(),
        "top_correlations_with_log_price": {k: round(float(v), 3) for k, v in top_corr.items()},
        "top_missing_columns_pct": missing_value_table(raw_df)["missing_pct"].head(10).to_dict(),
    }


def run_eda(raw_df, config, close_figures=True):
    """Create all EDA figures and the summary file. Returns the summary dictionary."""
    apply_style()
    figures_dir = project_path(config["outputs"]["figures_dir"])
    results_dir = ensure_dir(project_path(config["outputs"]["results_dir"]))
    multiplier = config["cleaning"]["iqr_multiplier"]

    clean_df, report = clean_data(raw_df, config)
    features_df = engineer_features(clean_df, config)
    numeric_cols = [c for c in config["features"]["numeric"] if c in features_df.columns]
    # In the EDA the IQR bounds use all cleaned rows, only to show the effect.
    # During training the bounds are learned from the training split only.
    lower, upper = iqr_price_bounds(clean_df[TARGET], multiplier)
    center = config["data"].get("city_center")

    figures = [
        plot_missing_values(raw_df, figures_dir=figures_dir),
        plot_price_distribution_raw(raw_df, figures_dir=figures_dir),
        plot_price_outliers(raw_df, multiplier, figures_dir=figures_dir),
        plot_price_distribution_clean(clean_df, lower, upper, figures_dir=figures_dir),
        plot_price_by_room_type(clean_df, figures_dir=figures_dir),
        plot_price_by_property_type(clean_df, figures_dir=figures_dir),
        plot_listings_by_neighbourhood(clean_df, figures_dir=figures_dir),
        plot_location_map(clean_df, center=center, figures_dir=figures_dir),
        plot_correlation_heatmap(features_df, numeric_cols, figures_dir=figures_dir),
        plot_price_by_amenities(features_df, figures_dir=figures_dir),
        plot_numeric_outliers(features_df, figures_dir=figures_dir),
    ]
    if close_figures:
        for fig in figures:
            plt.close(fig)

    summary = build_summary(raw_df, clean_df, features_df, report, lower, upper, numeric_cols)
    summary_path = results_dir / "eda_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Saved EDA summary to %s", summary_path)
    return summary


def main():
    import matplotlib
    matplotlib.use("Agg")  # save figures without opening windows
    setup_logging()
    config = load_config()
    raw_df, source = load_raw_data(config)
    logger.info("Data source: %s", source)
    summary = run_eda(raw_df, config)
    print("\nEDA finished. Figures are in outputs/figures/ and numbers in outputs/eda_summary.json")
    print(json.dumps({k: summary[k] for k in ["raw_rows", "listings_after_iqr", "price_after_cleaning"]},
                     indent=2))


if __name__ == "__main__":
    main()
