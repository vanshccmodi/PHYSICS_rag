import os
import sys
import yaml
import logging
import uuid
import mlflow
from typing import Text, Dict, Any
from pathlib import Path

# --- Constants ---
ROOT_DIR = Path(__file__).parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "params.yaml"

# --- Logger ---
def get_logger(name: str):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Check if handlers already exist to avoid duplicates
    if not logger.handlers:
        # Console Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.INFO)
        console_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        console_handler.setFormatter(console_format)
        
        # File Handler
        log_dir = ROOT_DIR / "logs"
        log_dir.mkdir(exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "pipeline.log")
        file_handler.setLevel(logging.INFO)
        file_handler.setFormatter(console_format)

        logger.addHandler(console_handler)
        logger.addHandler(file_handler)
        
    return logger

logger = get_logger("PHYSICS")

# --- Config Loader ---
def parse_config(path: Text = CONFIG_PATH) -> Dict[Text, Any]:
    with open(path) as f:
        config = yaml.safe_load(f)
    return config

# --- MLflow Setup ---
def setup_mlflow():
    config = parse_config()
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "file:./mlruns"))
    mlflow.set_experiment(config["base"]["project"])
    return config

# --- Folder Setup ---
def ensure_directories(config: Dict[Text, Any]):
    os.makedirs(config["ingestion"]["raw_data_dir"], exist_ok=True)
    os.makedirs(config["ingestion"]["processed_dir"], exist_ok=True)
    os.makedirs(config["ingestion"]["images_dir"], exist_ok=True)
    os.makedirs("logs", exist_ok=True)
