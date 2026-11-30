"""
Upload the raw dataset to your S3 bucket with boto3.

You can also upload the file in the AWS console or with the AWS CLI - this script
just makes the step repeatable and checks that the upload worked.

Usage (from the project root):
    python -m src.upload_to_s3
    python -m src.upload_to_s3 --file data/raw/listings.csv --bucket my-bucket --key airbnb/raw_data/listings.csv
"""
import argparse
import logging

from src.data_loader import PLACEHOLDER_BUCKET, _explain_s3_error, create_s3_client, get_s3_settings, s3_uri
from src.utils import load_config, load_env_file, project_path, setup_logging

logger = logging.getLogger(__name__)


def upload_file_to_s3(file_path, bucket, key, region=None, profile=None, client=None):
    """Upload one file to S3 and return its S3 URI and size in bytes."""
    file_path = project_path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    client = client or create_s3_client(region=region, profile=profile)
    logger.info("Uploading %s to %s ...", file_path.name, s3_uri(bucket, key))
    client.upload_file(str(file_path), bucket, key)
    # Check that the object is really there
    head = client.head_object(Bucket=bucket, Key=key)
    return s3_uri(bucket, key), head["ContentLength"]


def main():
    setup_logging()
    load_env_file()
    config = load_config()
    settings = get_s3_settings(config)

    parser = argparse.ArgumentParser(description="Upload the raw Airbnb dataset to S3.")
    parser.add_argument("--file", default=config["data"]["local_path"], help="local file to upload")
    parser.add_argument("--bucket", default=settings["bucket"], help="S3 bucket name")
    parser.add_argument("--key", default=settings["key"], help="object key (path inside the bucket)")
    args = parser.parse_args()

    if not args.bucket or args.bucket == PLACEHOLDER_BUCKET:
        parser.error("Set your bucket name in config/config.yaml, in S3_BUCKET, or with --bucket.")

    try:
        uri, size = upload_file_to_s3(args.file, args.bucket, args.key,
                                      region=settings["region"], profile=settings["profile"])
    except Exception as error:
        logger.error("Upload failed: %s", _explain_s3_error(error))
        raise SystemExit(1)
    print(f"\nUpload complete: {uri} ({size / 1_000_000:.1f} MB)")


if __name__ == "__main__":
    main()
