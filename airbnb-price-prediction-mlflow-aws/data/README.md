# Data

The dataset is **not stored in this repository** because the raw file is large (tens of MB) and it can be downloaded for free. The code reads it from **AWS S3**, and it can also use a local copy in this folder as a backup.

## Dataset used

| Item | Details |
|---|---|
| Source | [Inside Airbnb - Get the Data](https://insideairbnb.com/get-the-data/) |
| City | Toronto, Ontario, Canada |
| File | `listings.csv.gz` - **Detailed Listings data** (not the small summary `listings.csv`) |
| Snapshot used | 16 September 2026 → `https://data.insideairbnb.com/canada/on/toronto/2026-09-16/data/listings.csv.gz` |
| Licence | Creative Commons Attribution 4.0 (CC BY 4.0) - credit: Inside Airbnb |
| Size | one row per listing, 90 columns (22,050 listings in the 16 Sep 2026 Toronto file) (location, property, amenities, host, reviews, availability, price) |

> Inside Airbnb replaces old snapshots with new ones from time to time. If the link above stops working, download the newest Toronto **Detailed Listings** file from the Get the Data page and write the new date here.

The detailed file is needed because the summary file has no amenities, bathrooms, bedrooms or review score columns.

## How to get the file

1. Download `listings.csv.gz` for Toronto from the link above.
2. Unzip it to `data/raw/listings.csv`.
   - Windows 11 cannot open `.gz` files by default. Use 7-Zip, or run this from the project root:
     ```bash
     python -c "import pandas as pd; pd.read_csv('data/raw/listings.csv.gz', low_memory=False).to_csv('data/raw/listings.csv', index=False)"
     ```
3. Upload the file to S3 (see the AWS S3 section in the main README):
   ```bash
   python -m src.upload_to_s3
   ```

After this, the folder should look like this (the `raw/` files are ignored by git):

```
data/
├── README.md
└── raw/
    ├── .gitkeep
    └── listings.csv      <- local backup copy (not committed)
```

## Main columns used

| Group | Columns |
|---|---|
| Target | `price` (text like `"$150.00"`, converted to a number) |
| Location | `neighbourhood_cleansed`, `latitude`, `longitude` |
| Property | `property_type`, `room_type`, `accommodates`, `bedrooms`, `beds`, `bathrooms`, `bathrooms_text`, `amenities` |
| Booking rules | `minimum_nights`, `availability_30`, `availability_90`, `availability_365`, `instant_bookable` |
| Reviews | `number_of_reviews`, `number_of_reviews_ltm`, `reviews_per_month`, `review_scores_*`, `last_review` |
| Host | `host_since`, `host_response_time`, `host_response_rate`, `host_acceptance_rate`, `host_is_superhost`, `host_identity_verified`, `host_has_profile_pic`, `host_total_listings_count`, `calculated_host_listings_count` |

`estimated_revenue_l365d` is deliberately **not used**: Inside Airbnb calculates it from the price, so using it would leak the answer into the model.
