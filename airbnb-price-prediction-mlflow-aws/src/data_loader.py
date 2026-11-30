"""
Load the raw Airbnb listings data, either from AWS S3 or from a local file.

S3 access uses boto3. Credentials are NEVER written in this code. boto3 finds them
by itself in this order (the "default credential chain"):
  1. Environment variables: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY (+ AWS_SESSION_TOKEN)
  2. The shared credentials file created by `aws configure` (~/.aws/credentials)
  3. A named profile, if AWS_PROFILE is set
  4. An IAM role, if the code runs on AWS (for example EC2 or SageMaker)

Usage from the terminal (run from the project root):
    python -m src.data_loader                 # use the source in config.yaml
    python -m src.data_loader --source s3 --no-fallback   # test the S3 connection only
    python -m src.data_loader --source local
"""
import argparse
import io
import logging
import os

import pandas as pd

from src.utils import load_config, load_env_file, project_path, setup_logging

logger = logging.getLogger(__name__)

PLACEHOLDER_BUCKET = "your-bucket-name"


def get_s3_settings(config):
    """Read S3 settings from config.yaml, letting environment variables override them."""
    s3_cfg = config["data"].get("s3", {})
    return {
        "bucket": os.getenv("S3_BUCKET") or s3_cfg.get("bucket"),
        "key": os.getenv("S3_KEY") or s3_cfg.get("key"),
        "region": os.getenv("AWS_DEFAULT_REGION") or os.getenv("AWS_REGION") or s3_cfg.get("region"),
        "profile": os.getenv("AWS_PROFILE") or s3_cfg.get("profile"),
    }


def s3_uri(bucket, key):
    return f"s3://{bucket}/{key}"


def create_s3_client(region=None, profile=None):
    """Create a boto3 S3 client. boto3 looks up the credentials itself."""
    import boto3

    session = boto3.session.Session(profile_name=profile, region_name=region)
    return session.client("s3")


def read_csv_from_s3(bucket, key, region=None, profile=None, client=None):
    """Download a CSV (or .csv.gz) file from S3 and return it as a DataFrame."""
    client = client or create_s3_client(region=region, profile=profile)
    logger.info("Downloading %s ...", s3_uri(bucket, key))
    response = client.get_object(Bucket=bucket, Key=key)
    raw_bytes = response["Body"].read()
    size_mb = len(raw_bytes) / 1_000_000
    logger.info("Downloaded %.1f MB from S3", size_mb)
    compression = "gzip" if key.endswith(".gz") else None
    return pd.read_csv(io.BytesIO(raw_bytes), compression=compression, low_memory=False)


def read_csv_local(path):
    """Read the local copy of the dataset."""
    path = project_path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Local dataset not found at '{path}'. Download listings.csv from Inside Airbnb "
            "and place it in data/raw/ (see data/README.md)."
        )
    logger.info("Reading local file %s", path)
    return pd.read_csv(path, low_memory=False)


def load_raw_data(config=None, source=None, allow_fallback=None):
    """Load the raw listings data.

    Args:
        config: config dictionary (loaded from config.yaml if not given)
        source: "s3" or "local" (default: value in config.yaml)
        allow_fallback: if True, use the local file when S3 fails (default: config value)

    Returns:
        (DataFrame, description of where the data came from)
    """
    load_env_file()
    config = config or load_config()
    source = (source or os.getenv("DATA_SOURCE") or config["data"]["source"]).lower()
    if allow_fallback is None:
        allow_fallback = config["data"].get("fallback_to_local", True)
    local_path = config["data"]["local_path"]

    if source == "local":
        df = read_csv_local(local_path)
        return df, f"local:{local_path}"

    if source != "s3":
        raise ValueError(f"Unknown data source '{source}'. Use 's3' or 'local'.")

    settings = get_s3_settings(config)
    try:
        if not settings["bucket"] or settings["bucket"] == PLACEHOLDER_BUCKET:
            raise ValueError(
                "S3 bucket is not set. Put your bucket name in config/config.yaml "
                "or set the S3_BUCKET environment variable."
            )
        df = read_csv_from_s3(
            settings["bucket"], settings["key"], region=settings["region"], profile=settings["profile"]
        )
        return df, s3_uri(settings["bucket"], settings["key"])
    except Exception as error:  # boto3 errors, missing boto3, missing bucket name, etc.
        reason = _explain_s3_error(error)
        if not allow_fallback:
            logger.error("Could not load data from S3: %s", reason)
            raise
        logger.warning("Could not load data from S3 (%s). Falling back to the local file.", reason)
        df = read_csv_local(local_path)
        return df, f"local:{local_path} (fallback)"


def _explain_s3_error(error):
    """Turn common boto3 errors into a short, readable message."""
    name = type(error).__name__
    if isinstance(error, ImportError):
        return "boto3 is not installed (pip install -r requirements.txt)"
    if name == "NoCredentialsError":
        return "no AWS credentials found - run 'aws configure' or set the AWS_* environment variables"
    if name == "PartialCredentialsError":
        return "AWS credentials are incomplete"
    if name == "ProfileNotFound":
        return f"AWS profile not found: {error}"
    if name == "EndpointConnectionError":
        return "cannot reach AWS - check your internet connection and region"
    if name == "ClientError":
        code = getattr(error, "response", {}).get("Error", {}).get("Code", "Unknown")
        hints = {
            "NoSuchBucket": "the bucket does not exist",
            "NoSuchKey": "the file was not found at this key",
            "404": "the file was not found",
            "AccessDenied": "access denied - check the IAM permissions for this bucket",
            "403": "access denied - check the IAM permissions for this bucket",
            "ExpiredToken": "your temporary credentials have expired (AWS Academy sessions expire)",
            "InvalidAccessKeyId": "the access key ID is not valid",
            "SignatureDoesNotMatch": "the secret access key is not valid",
        }
        return f"{code}: {hints.get(code, str(error))}"
    return f"{name}: {error}"


def main():
    setup_logging()
    parser = argparse.ArgumentParser(description="Load the Airbnb dataset from S3 or a local file.")
    parser.add_argument("--source", choices=["s3", "local"], help="override the source in config.yaml")
    parser.add_argument("--no-fallback", action="store_true", help="fail instead of using the local file")
    args = parser.parse_args()

    df, where = load_raw_data(source=args.source, allow_fallback=False if args.no_fallback else None)
    print(f"\nLoaded {len(df):,} rows and {df.shape[1]} columns from {where}")
    preview_cols = [c for c in ["id", "neighbourhood_cleansed", "room_type", "accommodates", "price"]
                    if c in df.columns]
    print(df[preview_cols].head().to_string(index=False))


if __name__ == "__main__":
    main()
