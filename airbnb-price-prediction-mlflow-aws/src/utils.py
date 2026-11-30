"""
Small helper functions that the other modules share:
loading the config file, building paths, logging and the MLflow tracking URI.
"""
import logging
import os
from pathlib import Path

import yaml

# The project root is the folder above "src". Building paths from here means the
# scripts work no matter which folder you run them from (also from notebooks/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def load_env_file():
    """Load variables from a .env file in the project root, if python-dotenv is installed.

    The .env file is optional and is ignored by git, so secrets never end up on GitHub.
    """
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return False
    try:
        from dotenv import load_dotenv
    except ImportError:
        logging.getLogger(__name__).warning(
            "Found a .env file but python-dotenv is not installed, so it was not loaded."
        )
        return False
    load_dotenv(env_path, override=False)
    return True


def load_config(config_path=None):
    """Read the YAML config file and return it as a dictionary."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_config_path"] = str(path)
    return config


def project_path(relative_path):
    """Turn a path from the config file into an absolute path inside the project."""
    path = Path(relative_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get_tracking_uri(config):
    """Return the MLflow tracking URI.

    A relative SQLite path like "sqlite:///mlflow.db" is changed to an absolute path
    in the project root. Without this, running from the notebooks folder would create
    a second, empty database there.
    The MLFLOW_TRACKING_URI environment variable can override the config value.
    """
    uri = os.getenv("MLFLOW_TRACKING_URI") or config["mlflow"]["tracking_uri"]
    prefix = "sqlite:///"
    if uri.startswith(prefix):
        db_path = Path(uri[len(prefix):])
        if not db_path.is_absolute():
            db_path = PROJECT_ROOT / db_path
        uri = prefix + db_path.as_posix()
    return uri


def get_artifact_location(config):
    """Folder (as a file:// URI) where MLflow saves run artifacts."""
    folder = project_path(config["mlflow"].get("artifact_location", "mlruns"))
    folder.mkdir(parents=True, exist_ok=True)
    return folder.resolve().as_uri()


def ensure_dir(path):
    """Create a folder if it does not exist and return it as a Path."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def setup_logging(level=logging.INFO):
    """Simple logging format used by all scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    # MLflow and botocore can be very chatty, so keep them quieter
    for noisy in ("botocore", "boto3", "urllib3", "alembic", "mlflow.store"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
