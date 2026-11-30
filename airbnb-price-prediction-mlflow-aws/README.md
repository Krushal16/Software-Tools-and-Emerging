# Predicting Airbnb Listing Prices with MLflow and AWS S3

**Course:** Software Tools & Emerging Technologies - Assessment 3 (Lambton College)
**Student:** Krushal Sardhara - c0966419

An end-to-end machine learning project that predicts the nightly price of an Airbnb listing. The raw data is stored in **AWS S3**, the data is cleaned and prepared with a **Scikit-learn pipeline**, five regression models are compared, every experiment is tracked with **MLflow**, and the best model is registered in the **MLflow Model Registry**.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Statement](#2-problem-statement)
3. [Project Objectives](#3-project-objectives)
4. [Technologies Used](#4-technologies-used)
5. [Dataset](#5-dataset)
6. [AWS S3 Setup](#6-aws-s3-setup)
7. [Installation](#7-installation)
8. [Project Structure](#8-project-structure)
9. [Data Preprocessing Workflow](#9-data-preprocessing-workflow)
10. [Exploratory Data Analysis](#10-exploratory-data-analysis)
11. [Machine Learning Models](#11-machine-learning-models)
12. [Evaluation Metrics](#12-evaluation-metrics)
13. [MLflow Experiment Tracking](#13-mlflow-experiment-tracking)
14. [MLflow Model Registry](#14-mlflow-model-registry)
15. [How to Run the Project](#15-how-to-run-the-project)
16. [Results, Key Findings and Observations](#16-results-key-findings-and-observations)
17. [Screenshots](#17-screenshots)
18. [Troubleshooting](#18-troubleshooting)
19. [Limitations](#19-limitations)
20. [Conclusion](#20-conclusion)

---

## 1. Project Overview

I worked on this project as a member of the Data Science team at **StayWise**, a (fictional) global vacation rental platform. StayWise keeps its listing data in AWS S3 and uses MLflow to manage machine learning experiments. The business team wants a model that suggests a fair nightly price for a listing, so that hosts can set competitive prices.

The project follows the full workflow of a real data science task:

```
AWS S3 (raw listings.csv)
        │  boto3
        ▼
Load data ─► Clean ─► Feature engineering ─► Train/test split ─► Outlier removal (train bounds)
                                                                     │
                                  Scikit-learn Pipeline (impute, scale, encode + model)
                                                                     │
               Linear Regression · Ridge · Random Forest · Gradient Boosting · Extra Trees
                                                                     │
                     MLflow tracking (params, metrics, plots, model)  ─►  Best model by RMSE
                                                                     │
                                  MLflow Model Registry: AirbnbPriceModel @champion
```

## 2. Problem Statement

Prices on StayWise are very different even for listings that look similar. New hosts often guess their price, which can mean fewer bookings (too expensive) or lost income (too cheap). The raw data from S3 is also messy: prices are stored as text, many values are missing, there are extreme prices, and many columns are categorical.

The task is to build a **clean and reproducible pipeline** that:
- predicts the nightly price of a listing from features such as location, property details, amenities, host information and reviews, and
- tracks and compares all experiments with MLflow so the best model can be chosen and reused.

This is a **supervised regression** problem. The target variable is `price` (price per night).

## 3. Project Objectives

1. Store the raw Airbnb dataset in an AWS S3 bucket and read it from Python with **boto3**.
2. Clean the data: duplicates, missing values, price format, invalid prices and outliers.
3. Create useful new features (feature engineering).
4. Explore the data with clear visualizations (EDA).
5. Train and compare several regression models with a reproducible train/test split.
6. Evaluate them with **MAE, RMSE and R²**.
7. Log parameters, metrics, artifacts and models of every run with **MLflow**.
8. Register the best model in the **MLflow Model Registry** and load it again for predictions.
9. Present everything in a well-documented GitHub repository.

## 4. Technologies Used

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | Scikit-learn (Pipeline, ColumnTransformer, regression models) |
| Experiment tracking | MLflow 3 (tracking, artifacts, Model Registry) with a SQLite backend |
| Cloud storage | AWS S3 accessed with boto3 |
| Configuration | YAML config file, optional `.env` file (python-dotenv) |
| Notebooks | Jupyter Notebook |
| Version control | Git and GitHub |

I used **boto3** instead of s3fs because it is the official AWS SDK for Python and it gives clear error messages (for example missing credentials or a wrong bucket name), which made debugging easier.

## 5. Dataset

| Item | Details |
|---|---|
| Source | [Inside Airbnb](https://insideairbnb.com/get-the-data/) - public data about Airbnb listings |
| City | **Toronto, Ontario, Canada** |
| File | Detailed Listings data (`listings.csv.gz`), snapshot of **16 September 2026** |
| Licence | CC BY 4.0 (credit: Inside Airbnb) |
| Target | `price` - nightly price, stored as text (for example `"$1,250.00"`) |

I chose this dataset because it is real, public and has many useful features for price prediction: location (neighbourhood, latitude, longitude), property details (room type, property type, guests, bedrooms, bathrooms), a full list of amenities, host information, review scores and availability. It also has the problems described in the assignment, such as missing values, outliers and text columns, so it needs proper preprocessing.

Download instructions and a description of the columns are in [`data/README.md`](data/README.md). The raw file is not committed to GitHub because of its size.

## 6. AWS S3 Setup

The raw data for this project is stored in my own S3 bucket:

| Item | Value |
|---|---|
| Bucket | `staywise-airbnb-krushal-2026` |
| Region | US East (Ohio) `us-east-2` |
| Object | `s3://staywise-airbnb-krushal-2026/airbnb/raw_data/listings.csv` (60.3 MB) |
| Access | private (Block all public access on), default encryption SSE-S3 |

### 6.1 How I created the bucket

1. I signed in to the AWS Management Console and opened **S3**.
2. I clicked **Create bucket** and chose a **General purpose** bucket.
3. **Bucket name:** `staywise-airbnb-krushal-2026` (bucket names must be globally unique and lowercase).
4. **Region:** US East (Ohio) `us-east-2`. The same region is written in `config/config.yaml`.
5. I kept **Block all public access** turned **on**. The data does not need to be public, because the code uses credentials.
6. I left the other settings as default (versioning off, SSE-S3 encryption) and clicked **Create bucket**.

### 6.2 How I uploaded the raw dataset

I uploaded the file with the Python script in this project, which uses boto3 and checks that the object really exists after the upload:

```bash
python -m src.upload_to_s3
# Upload complete: s3://staywise-airbnb-krushal-2026/airbnb/raw_data/listings.csv (63.3 MB)
```

The same upload can also be done in the AWS console (bucket → **Create folder** `airbnb` → **Create folder** `raw_data` → **Upload**) or with the AWS CLI:

```bash
aws s3 cp data/raw/listings.csv s3://staywise-airbnb-krushal-2026/airbnb/raw_data/listings.csv
```

### 6.3 How the credentials are handled

**No AWS keys are written in the code or committed to GitHub.** boto3 finds the credentials by itself in this order: environment variables → the shared credentials file (`~/.aws/credentials`) → an IAM role.

For this project I created an **IAM user with S3 permissions** and an access key, and I saved the keys in a local `.env` file. `src/utils.py` loads this file with python-dotenv, and `.env` is listed in `.gitignore`, so it never goes to GitHub. The template is `.env.example`:

```
AWS_ACCESS_KEY_ID=<your access key>
AWS_SECRET_ACCESS_KEY=<your secret key>
```

Other ways that also work with the same code:
- run `aws configure` once (keys are saved in `~/.aws/credentials`, outside the project), or
- in AWS Academy Learner Lab, copy the temporary keys (including `AWS_SESSION_TOKEN`) from **AWS Details → AWS CLI** into `.env`.

The bucket name, key and region are in `config/config.yaml` (they are not secret). Environment variables such as `S3_BUCKET` can override them:

```yaml
data:
  source: s3
  s3:
    bucket: staywise-airbnb-krushal-2026
    key: airbnb/raw_data/listings.csv
    region: us-east-2
```

If you create your own IAM user, it only needs these permissions on the bucket:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::staywise-airbnb-krushal-2026/airbnb/*"
    },
    {
      "Effect": "Allow",
      "Action": ["s3:ListBucket"],
      "Resource": "arn:aws:s3:::staywise-airbnb-krushal-2026"
    }
  ]
}
```

### 6.4 Testing the connection

```bash
python -m src.data_loader --source s3 --no-fallback
# Loaded 22,050 rows and 90 columns from s3://staywise-airbnb-krushal-2026/airbnb/raw_data/listings.csv
```

The `--no-fallback` option makes the command fail if S3 cannot be used, so a successful run proves that the data really came from S3 (see screenshot 2).

### 6.5 Local fallback

If S3 cannot be used (no internet, expired credentials, missing permissions), the loader prints a warning with the reason and reads `data/raw/listings.csv` instead, so the project can still be tested locally. To use only the local file, set `source: local` in `config/config.yaml` or `DATA_SOURCE=local` in `.env`.

## 7. Installation

You need **Python 3.10 or newer** (3.11 or 3.12 recommended) and Git.

```bash
# 1. Get the code (the project is a folder inside my AML 3303 repository)
git clone https://github.com/Krushal16/Software-Tools-and-Emerging.git
cd Software-Tools-and-Emerging/airbnb-price-prediction-mlflow-aws

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell or CMD):
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install the packages
pip install --upgrade pip
pip install -r requirements.txt
```

To use the notebooks with this environment, select the `.venv` kernel in VS Code / Jupyter, or register it once:

```bash
python -m ipykernel install --user --name airbnb-mlflow --display-name "Python (airbnb-mlflow)"
```

## 8. Project Structure

```
airbnb-price-prediction-mlflow-aws/
│
├── README.md                     # project documentation (this file)
├── requirements.txt              # Python packages
├── .gitignore                    # files that must not go to GitHub (data, secrets, MLflow DB)
├── .env.example                  # template for local settings and credentials
│
├── config/
│   └── config.yaml               # all settings: S3 path, cleaning rules, features, models, MLflow names
│
├── notebooks/
│   ├── 01_data_exploration.ipynb       # data loading from S3, data quality checks and EDA
│   └── 02_model_training_mlflow.ipynb  # preprocessing, training, MLflow tracking and registry
│
├── src/
│   ├── utils.py                  # config loading, project paths, MLflow tracking URI
│   ├── data_loader.py            # read the dataset from S3 with boto3 (local fallback)
│   ├── upload_to_s3.py           # upload the raw file to S3
│   ├── preprocessing.py          # cleaning, feature engineering, split, outliers, ColumnTransformer
│   ├── eda.py                    # all EDA charts and the EDA summary
│   ├── plot_style.py             # shared chart colours
│   ├── train.py                  # train/evaluate models and log everything to MLflow
│   ├── register_model.py         # register the best model and load it back
│   └── predict.py                # predictions with the registered model (incl. a new listing)
│
├── data/
│   ├── README.md                 # where to download the data
│   └── raw/                      # local copy of listings.csv (ignored by git)
│
├── outputs/
│   ├── README.md
│   ├── figures/                  # EDA and model plots (created by the code)
│   ├── eda_summary.json          # key EDA numbers
│   └── model_comparison.csv/.md  # results table
│
└── screenshots/
    ├── README.md                 # which screenshots to take and how
    └── *.png                     # MLflow UI and S3 screenshots
```

**Workflow between the files:** `data_loader` → `preprocessing` → (`eda`) → `train` → `register_model` → `predict`. All scripts read the same `config/config.yaml`, so the notebooks and the scripts always use the same settings.

## 9. Data Preprocessing Workflow

The order of the steps matters, because anything that "learns" from the data must only see the **training** set. Otherwise information from the test set leaks into the model and the test score looks better than it really is.

| Step | What happens | Why |
|---|---|---|
| 1. Load | read `listings.csv` from S3 | single source of truth for the raw data |
| 2. Duplicates | drop exact duplicate rows and repeated listing `id`s | each listing should count once and must not appear in both train and test |
| 3. Price format | `"$1,250.00"` → `1250.0` | models need numbers |
| 4. Missing target | drop rows without a price | we cannot train or test on an unknown price |
| 5. Invalid prices | drop prices below **\$10** or above **\$10,000** (fixed rules in `config.yaml`) | removes \$0 and placeholder values; fixed rules do not use test data |
| 6. Feature engineering | distance to centre, amenity count and flags, bathroom details, host years, review recency, `t/f` → 1/0, `"95%"` → 95 | turns raw text into useful numbers (row by row, so no leakage) |
| 7. Feature selection | keep the features listed in `config.yaml`; drop IDs, URLs, free text and `estimated_revenue_l365d` | `estimated_revenue_l365d` is calculated from price, so it would leak the answer |
| 8. Train/test split | 80% train / 20% test, `random_state=42` | reproducible evaluation on unseen data |
| 9. Price outliers | IQR rule on `log(1 + price)`; bounds learned from the **training set**, then applied to both sets | prices are right-skewed, so the rule works much better on the log scale |
| 10. Imputation | median for numeric (+ missing-value flag), most frequent for binary, `"Unknown"` for categories | keeps rows instead of deleting them; the medians come from training data only |
| 11. Encoding | `OneHotEncoder` with `min_frequency=20` and `handle_unknown="infrequent_if_exist"` | rare property types / neighbourhoods are grouped, and new categories do not break predictions |
| 12. Scaling | `StandardScaler` on numeric features | needed for Linear and Ridge regression (it does not hurt tree models) |
| 13. Target transform | models learn `log(1 + price)` with `TransformedTargetRegressor`, predictions are converted back to dollars | reduces the effect of expensive listings on training |

Steps 10-13 are inside one **Scikit-learn `Pipeline` with a `ColumnTransformer`**, so they are fitted on the training data only, and the same steps are saved together with the model in MLflow.

A few other decisions:
- `reviews_per_month` is empty when a listing has no reviews, so it is filled with **0** (the true value), not with the median.
- Missing review scores get the median **plus a missing-value flag**, so the model can tell "no reviews yet" apart from "average reviews".
- `minimum_nights` is capped at 365 nights, because some listings use values like 1,000+. Listings with a minimum stay of 28+ nights (monthly rentals) are kept, because they are real listings.

## 10. Exploratory Data Analysis

The EDA is in [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) and can also be run with `python -m src.eda`. All charts are saved in `outputs/figures/`.

| # | Chart | What it shows |
|---|---|---|
| 1 | Missing values | percentage of missing values in the 20 worst columns |
| 2 | Price before cleaning | raw prices on a normal and a log scale - strong right skew |
| 3 | Outlier analysis | box plots of price and log(price) with the IQR bounds |
| 4 | Price after cleaning | distribution of price and log(price) after cleaning |
| 5 | Price by room type | box plots by room type (entire home, private room, ...) |
| 6 | Price by property type | box plots for the 10 most common property types |
| 7 | Listings by neighbourhood | neighbourhoods with the most listings and with the highest median price |
| 8 | Location map | each listing by latitude/longitude, coloured by price |
| 9 | Correlation heatmap | correlations between numeric features and log(price) |
| 10 | Price by amenities | price for groups of listings with more or fewer amenities |
| 11 | Numeric outliers | box plots of accommodates, bedrooms, minimum nights, reviews |

<p align="center">
  <img src="outputs/figures/05_price_by_room_type.png" width="48%" alt="Price by room type">
  <img src="outputs/figures/08_listings_map.png" width="48%" alt="Location map">
</p>

## 11. Machine Learning Models

All models use the same preprocessing pipeline and the same train/test split, so the comparison is fair.

| Model | Type | Why I included it |
|---|---|---|
| Linear Regression | linear | simple baseline that is easy to explain |
| Ridge Regression (`alpha=10`) | linear + L2 regularisation | handles correlated features (bedrooms, beds, accommodates) better than plain linear regression |
| Random Forest (300 trees) | tree ensemble (bagging) | captures non-linear effects and interactions such as location × room type |
| Gradient Boosting (400 trees, depth 4, lr 0.05) | tree ensemble (boosting) | builds trees one after another to fix the previous errors; usually strong on tabular data |
| Extra Trees (300 trees) | tree ensemble (random splits) | similar to Random Forest but more random, which can reduce overfitting and trains fast |

The hyperparameters are in `config/config.yaml`, so new experiments can be run without changing the code. I also run **5-fold cross-validation** on the training set for each model and log the mean and standard deviation of the RMSE, to check that the result is stable and not just lucky on one split.

## 12. Evaluation Metrics

All metrics are calculated on the **test set** and in **dollars per night** (the predictions are converted back from the log scale first).

| Metric | Meaning for StayWise |
|---|---|
| **MAE** - Mean Absolute Error | the average size of the error. An MAE of \$40 means the suggested price is about \$40 away from the real price on average. It is the easiest metric to explain to a host. |
| **RMSE** - Root Mean Squared Error | also in dollars, but large errors count much more because they are squared before averaging. If RMSE is much bigger than MAE, the model makes some big mistakes (usually on expensive listings). **I use RMSE to choose the best model**, because one very wrong suggestion is worse for a host than a few small errors. |
| **R²** - coefficient of determination | the share of the price variation the model explains. 1.0 = perfect, 0 = no better than always predicting the average price. |

I also log the training scores (`train_mae`, `train_rmse`, `train_r2`). A training error that is much lower than the test error is a sign of **overfitting**.

## 13. MLflow Experiment Tracking

MLflow uses a local **SQLite database** (`mlflow.db` in the project root) as the backend store, and the folder `mlruns/` for artifacts. A database backend is needed because the MLflow Model Registry does not work with the plain file store. The settings are in `config.yaml`:

```yaml
mlflow:
  tracking_uri: sqlite:///mlflow.db
  experiment_name: Airbnb_Price_Prediction
  registered_model_name: AirbnbPriceModel
  model_alias: champion
  selection_metric: rmse
```

`src/train.py` creates **one run per model** in the experiment `Airbnb_Price_Prediction` and logs:

| Type | What is logged |
|---|---|
| **Parameters** | `model_name`, all hyperparameters of the model, `test_size`, `split_random_state`, `cv_folds`, number of train/test rows, number of features, outlier bounds, `min_category_frequency` |
| **Metrics** | `mae`, `rmse`, `r2` (test), `train_mae`, `train_rmse`, `train_r2`, `cv_rmse_mean`, `cv_rmse_std`, `cv_mae_mean`, `cv_r2_mean`, `training_time_sec`, `n_features_after_encoding` |
| **Tags** | model family, data source (S3 path), target transform, model URI |
| **Artifacts** | `plots/actual_vs_predicted.png`, `plots/residuals.png`, `plots/feature_importance.png`, `features/feature_importance.csv`, `features/feature_lists.json`, `pipeline/pipeline.html` (diagram of the preprocessing pipeline), `predictions/sample_predictions.csv`, `data/data_report.json`, `config/config.yaml` |
| **Model** | the complete pipeline (preprocessing + model) logged with `mlflow.sklearn.log_model`, including the input **signature** and an **input example** |

### Open the MLflow UI

Run this **from the project root** (where `mlflow.db` is):

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Then open **http://127.0.0.1:5000** in a browser:

1. Click the experiment **`Airbnb_Price_Prediction`** - every row is one model run.
2. Use **Columns** to show `mae`, `rmse` and `r2`, and click the `rmse` header to sort.
3. Tick all runs and click **Compare** to see the runs side by side.
4. Click a run to see its parameters, metrics and the **Artifacts** tab with the plots.
5. Click **Models** in the main navigation to see the Model Registry.

## 14. MLflow Model Registry

`src/register_model.py` does the registration in four steps:

1. **Find the best run:** search all finished runs of the experiment and sort them by test **RMSE** (lowest first).
2. **Register the model:** `mlflow.register_model()` registers the model of the best run under the name **`AirbnbPriceModel`**. Each registration creates a new **version** (1, 2, 3, ...), so older models are kept.
3. **Set an alias and description:** the version gets the alias **`champion`**, a description with its test metrics, and a tag with the source run ID. Aliases are the current MLflow way to mark the model to use (the old "Staging/Production" stages are deprecated).
4. **Load it back:** the model is loaded with `mlflow.pyfunc.load_model("models:/AirbnbPriceModel@champion")` and used to predict prices for some test listings.

```python
import mlflow
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.pyfunc.load_model("models:/AirbnbPriceModel@champion")
predictions = model.predict(X_new)   # X_new = feature table from src/preprocessing.py
```

If a better model is trained later, running `python -m src.register_model` again creates a new version and moves the `champion` alias to it. Any code that loads `@champion` gets the new model without changes.

`python -m src.predict` also shows the main business use case: a price suggestion for a **new listing with no reviews yet**.

## 15. How to Run the Project

Run all commands from the **project root folder** with the virtual environment activated. Use `python -m src.<module>` (not `python src/<file>.py`), so that Python can find the `src` package.

| Step | Command | Result |
|---|---|---|
| 0 | follow [Installation](#7-installation) | packages installed |
| 1 | download the Toronto data → `data/raw/listings.csv` ([data/README.md](data/README.md)) | local copy of the data |
| 2 | create the S3 bucket and set up the AWS credentials in `.env` ([section 6](#6-aws-s3-setup)) | bucket ready |
| 3 | check the bucket name and region in `config/config.yaml` | config ready |
| 4 | `python -m src.upload_to_s3` (or upload in the AWS console) | data in S3 |
| 5 | `python -m src.data_loader --source s3 --no-fallback` | confirms that S3 access works |
| 6 | `python -m src.eda` **or** run `notebooks/01_data_exploration.ipynb` | EDA charts + `outputs/eda_summary.json` |
| 7 | `python -m src.train` **or** run notebook `02_model_training_mlflow.ipynb` (sections 1-4) | 5 MLflow runs + `outputs/model_comparison.csv` (a few minutes) |
| 8 | `python -m src.register_model` (or notebook 02 sections 6-7) | `AirbnbPriceModel` version with alias `@champion` |
| 9 | `python -m src.predict` | predictions from the registered model |
| 10 | `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000` | MLflow UI at http://127.0.0.1:5000 for the screenshots |

Useful options:

```bash
python -m src.train --models ridge random_forest   # train only some models
python -m src.train --cv-folds 0                    # skip cross-validation (faster)
python -m src.data_loader --source local            # use the local file only
```

> I produced the final results with the scripts (steps 4-9). Use **either** the scripts **or** notebook 02 for training. Running both creates duplicate runs in MLflow (this is not an error, but the UI looks messy). To start again from zero, delete `mlflow.db` and the `mlruns/` folder.

## 16. Results, Key Findings and Observations

All numbers below come from my own run on the Toronto snapshot (16 September 2026). They are also saved in `outputs/eda_summary.json`, `outputs/data_report.json` and `outputs/model_comparison.md`.

### Data cleaning summary

| Step | Rows |
|---|---|
| Raw listings (90 columns) | 22,050 |
| Duplicates removed | 0 |
| Missing price removed | 5,290 (24.0% of the raw data) |
| Invalid price removed (< \$10 or > \$10,000) | 0 |
| Price outliers removed (IQR bounds \$13 - \$2,005, from the training set) | 47 train + 11 test |
| Final training / test rows | 13,361 / 3,341 |
| Input features used | 49 (before one-hot encoding) |

### Model comparison (test set)

| Model | MAE (\$) | RMSE (\$) | R² | Train RMSE (\$) | CV RMSE (\$) | Training time (s) |
|---|---|---|---|---|---|---|
| **Gradient Boosting** | **53.55** | **109.69** | **0.705** | 97.35 | 113.67 | 36.9 |
| Random Forest | 53.76 | 113.63 | 0.684 | 69.60 | 117.14 | 7.9 |
| Extra Trees | 55.21 | 116.18 | 0.670 | 47.94 | 119.48 | 11.7 |
| Ridge Regression | 70.72 | 129.04 | 0.592 | 131.90 | 133.52 | 0.1 |
| Linear Regression | 70.90 | 129.19 | 0.591 | 131.71 | 133.61 | 0.3 |

<p align="center">
  <img src="outputs/figures/12_model_comparison.png" width="90%" alt="Model comparison">
</p>

**Best model:** Gradient Boosting - registered as `AirbnbPriceModel` version 1 with alias `@champion`.

### Key findings

- **Missing prices:** 24% of the listings had no price at all, so they could not be used. This is the biggest data loss in the project.
- **Price distribution:** before cleaning, the median price was \$161 but the mean was \$239.53 and the maximum was \$9,049.10, so the data was strongly right-skewed. After cleaning, the median was \$160.47 and the middle 50% of listings cost between \$89.76 and \$308 per night. This is why I trained the models on log(price).
- **Room type:** entire homes (11,281 listings) had a median price of \$229, almost three times the median of private rooms (\$81, 5,339 listings). Hotel rooms had the highest median (\$405.64) and shared rooms \$99, but these groups are very small (58 and 23 listings), so they are less reliable.
- **Location:** Waterfront Communities-The Island had by far the most listings (2,936, about 18% of the cleaned data), followed by Niagara (627) and the Annex (543). `distance_to_center_km` had a correlation of -0.376 with log(price), so listings further from downtown are usually cheaper. Latitude (-0.318) shows the same pattern: listings further north are cheaper.
- **Size:** `accommodates` had the strongest correlation with log(price) (0.626), followed by `beds` (0.539), `bedrooms` (0.493) and `bathrooms` (0.414).
- **Minimum stay:** `minimum_nights` had a negative correlation (-0.387). Listings that require long stays (for example 28+ nights) have a lower nightly price.
- **Amenities and activity:** `amenities_count` (0.359) and `reviews_per_month` (0.31) also had positive correlations with price.
- **Data quality:** in this snapshot, the host columns are completely empty (for example `host_since`, `host_response_rate`, `host_acceptance_rate`, `host_total_listings_count`), and so is `instant_bookable`. The pipeline detected this and dropped those features automatically, so the models could not use any host information.
- **Models:** the three tree models were clearly better than the linear models. Gradient Boosting reduced the RMSE from \$129.04 (Ridge) to \$109.69, about 15% lower, and the MAE from \$70.72 to \$53.55. R² improved from 0.592 to 0.705. Ridge and plain Linear Regression gave almost the same result, so regularisation did not help much here.
- **Overfitting check:** Extra Trees (train RMSE \$47.94 vs test \$116.18) and Random Forest (\$69.60 vs \$113.63) fit the training data much better than the test data, which means they partly memorise it. Gradient Boosting has a much smaller gap (\$97.35 vs \$109.69), and its cross-validation RMSE (\$113.67, standard deviation \$2.21) is close to the test RMSE, so its result is stable.
- **Size of the errors:** the RMSE (\$109.69) is about twice the MAE (\$53.55), which means most errors are moderate but some are large. The residual plot shows that the errors are centred around \$0, but they spread out more as the predicted price goes up. Most of the very large errors are positive, which means the model **under-predicts some expensive listings** (for example, a few listings priced above \$1,000 were predicted at \$200 - \$500).
- **Most important features of the best model:** `minimum_nights` (importance 0.31) and `accommodates` (0.24) were by far the most important, followed by room type (entire home and private room, about 0.07 each), `distance_to_center_km` (0.06) and `bathrooms` (0.05). This matches the EDA: the size of the place, whether it is a short or long stay, the room type and the location decide most of the price. Some engineered features such as `is_shared_bathroom`, `has_dishwasher` and `has_elevator` were also in the top 12.

<p align="center">
  <img src="outputs/figures/models/gradient_boosting_feature_importance.png" width="48%" alt="Feature importance">
  <img src="outputs/figures/models/gradient_boosting_actual_vs_predicted.png" width="40%" alt="Actual vs predicted">
</p>

## 17. Screenshots

All screenshots were taken from my own run. The steps to reproduce them are in [`screenshots/README.md`](screenshots/README.md).

**Raw data in AWS S3**
![S3 bucket with listings.csv](screenshots/01_s3_bucket.png)

**Loading the data from S3 with boto3**
![Data loaded from S3](screenshots/02_s3_data_loading.png)

**MLflow experiment with all model runs**
![MLflow experiment runs](screenshots/03_mlflow_experiment_runs.png)

**Comparing the runs**
![MLflow compare runs](screenshots/04_mlflow_compare_runs.png)

**Parameters and metrics of the best run**
![MLflow run parameters and metrics](screenshots/05_mlflow_run_params_metrics.png)

**Logged artifacts (evaluation plots)**
![MLflow run artifacts](screenshots/06_mlflow_run_artifacts.png)

**Logged model (pipeline + signature)**
![MLflow logged model](screenshots/07_mlflow_logged_model.png)

**Model Registry: AirbnbPriceModel with the @champion alias**
![MLflow Model Registry](screenshots/08_mlflow_model_registry.png)

**Registered model version details**
![MLflow model version](screenshots/09_mlflow_model_version.png)

## 18. Troubleshooting

| Problem | Solution |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run from the project root with `python -m src.train`, not `python src/train.py`. |
| `ModuleNotFoundError: No module named 'mlflow'` (or boto3) | Activate the virtual environment and run `pip install -r requirements.txt`. In Jupyter, choose the `.venv` kernel. |
| Warning "Could not load data from S3 ... Falling back to the local file" | Read the reason in the message. The data was loaded from `data/raw/` instead. Fix the reason below and try `python -m src.data_loader --source s3 --no-fallback`. |
| `no AWS credentials found` | Run `aws configure`, or add the keys to `.env` (see section 6.3). |
| `ExpiredToken` | AWS Academy credentials expire with the lab session. Start the lab again and copy the new keys. |
| `AccessDenied` / `403` | The IAM user or role has no permission for the bucket. Check the policy in section 6.3. |
| `NoSuchBucket` / `NoSuchKey` | Check the bucket name, the key `airbnb/raw_data/listings.csv` (case matters) and the region in `config.yaml`. |
| MLflow UI shows no runs | Start `mlflow ui --backend-store-uri sqlite:///mlflow.db` **from the project root**. Started elsewhere, it opens a different (empty) database. |
| Port 5000 already in use (common on macOS) | Use another port: `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001`. |
| `database is locked` | Close other notebooks or scripts that use MLflow and run again. Avoid keeping the project inside a OneDrive-synced folder. |
| Registry error about the file store | The tracking URI must be `sqlite:///mlflow.db` (check `config.yaml` and that `MLFLOW_TRACKING_URI` is not set to something else). |
| Training is slow | Use `python -m src.train --cv-folds 0`, or reduce `n_estimators` in `config.yaml`. |
| Warning that some configured features are not in the data | A newer or older Inside Airbnb file may have slightly different columns. The missing features are skipped automatically. |

## 19. Limitations

- **One city and one snapshot:** the model only knows Toronto listings at one date. It does not know about seasons, holidays or events, which strongly affect real prices.
- **Listed price, not booked price:** Inside Airbnb shows the price that is listed on the website, not the price guests actually paid, and many listings have no price at all.
- **Outliers removed:** very cheap or very expensive listings outside the IQR bounds were removed, so the model is not suitable for luxury listings.
- **Unused information:** listing titles, descriptions and photos are not used, although they probably influence the price.
- **No host information:** the host columns are empty in this snapshot, so host experience, response rate and superhost-style signals could not be used properly.
- **Manual hyperparameters:** the hyperparameters were chosen by hand, not with a full search.
- **Local MLflow:** the tracking server runs on one computer with SQLite. A team would use a shared tracking server with a database such as PostgreSQL and artifacts stored in S3.

## 20. Conclusion

In this project I built a complete and reproducible machine learning workflow for predicting Airbnb nightly prices. The raw data is read from AWS S3 with boto3 without any credentials in the code, cleaned with fixed rules, and prepared with a Scikit-learn pipeline that avoids data leakage. Five regression models were trained and compared, and every experiment was tracked with MLflow, including parameters, metrics, plots and the full pipeline. The best model was registered in the MLflow Model Registry with the alias `champion`, so it can be loaded and reused by name.

The best model was **Gradient Boosting**, with a test MAE of **\$53.55**, an RMSE of **\$109.69** and an R² of **0.705**. This means the model explains about 70% of the variation in nightly prices, and a suggested price is about \$54 away from the real price on average. That is useful as a starting point for a new host, especially for normal homes and private rooms, but the host should still check the suggestion for very large or luxury listings, where the errors are bigger.

In the future, the model could be improved with hyperparameter tuning, text features from the listing descriptions, data from several snapshots to capture seasonality, and a shared MLflow server with an S3 artifact store so the whole team can use the same experiments.

---

_Data: Inside Airbnb (CC BY 4.0). StayWise is a fictional company used for this assignment._
