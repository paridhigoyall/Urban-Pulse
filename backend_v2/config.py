"""
Urban Pulse v2
Configuration Loader

Loads all application settings from config/config.yaml
and exposes them as a single Config object.

Author: Urban Pulse v2
"""

from pathlib import Path
import yaml


# ------------------------------------------------------------------
# Project Paths
# ------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIG_DIR = PROJECT_ROOT / "config"
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
SAMPLES_DIR = PROJECT_ROOT / "samples"

CONFIG_FILE = CONFIG_DIR / "config.yaml"


# ------------------------------------------------------------------
# Config Loader
# ------------------------------------------------------------------

class Config:

    def __init__(self):

        if not CONFIG_FILE.exists():
            raise FileNotFoundError(
                f"Configuration file not found:\n{CONFIG_FILE}"
            )

        with open(CONFIG_FILE, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)

        # -------------------------------
        # Project Paths
        # -------------------------------

        self.PROJECT_ROOT = PROJECT_ROOT
        self.MODELS_DIR = MODELS_DIR
        self.DATA_DIR = DATA_DIR
        self.OUTPUT_DIR = OUTPUT_DIR

        # -------------------------------
        # Project
        # -------------------------------

        self.PROJECT_NAME = cfg["project"]["name"]
        self.VERSION = cfg["project"]["version"]

        # -------------------------------
        # Detection
        # -------------------------------

        self.MODEL_PATH = MODELS_DIR / cfg["detection"]["model"]

        self.CONFIDENCE = cfg["detection"]["confidence"]

        self.IOU = cfg["detection"]["iou"]

        self.IMAGE_SIZE = cfg["detection"]["image_size"]

        self.DEVICE = cfg["detection"]["device"]

        self.CLASSES = cfg["detection"]["classes"]

        # -------------------------------
        # Tracking
        # -------------------------------

        self.ENABLE_TRACKING = cfg["tracking"]["enabled"]

        # -------------------------------
        # Density
        # -------------------------------

        self.ZONE_AREA = cfg["density"]["zone_area"]

        self.LOW_THRESHOLD = cfg["density"]["low"]

        self.MEDIUM_THRESHOLD = cfg["density"]["medium"]

        self.HIGH_THRESHOLD = cfg["density"]["high"]

        # -------------------------------
        # Signal Controller
        # -------------------------------

        self.GREEN_MIN = cfg["signal"]["green_min"]

        self.GREEN_MAX = cfg["signal"]["green_max"]

        self.BASE_GREEN = cfg["signal"]["base_green"]

        self.ALPHA = cfg["signal"]["alpha"]

        # -------------------------------
        # ANPR
        # -------------------------------

        self.ENABLE_ANPR = cfg["anpr"]["enabled"]

        self.OCR_CONFIDENCE = cfg["anpr"]["confidence"]

        # -------------------------------
        # Dashboard
        # -------------------------------

        self.DASHBOARD_TITLE = cfg["dashboard"]["title"]

        self.THEME = cfg["dashboard"]["theme"]

        # -------------------------------
        # Paths
        # -------------------------------

        self.TRAFFIC_LOG = DATA_DIR / cfg["paths"]["traffic_log"]

        self.SESSION_LOG = DATA_DIR / cfg["paths"]["session_log"]

        self.PROCESSED_IMAGES = OUTPUT_DIR / "processed_images"

        self.PROCESSED_VIDEOS = OUTPUT_DIR / "processed_videos"

        self.LOG_FOLDER = OUTPUT_DIR / "logs"

        self.REPORT_FOLDER = OUTPUT_DIR / "reports"

        # Create folders automatically

        self.PROCESSED_IMAGES.mkdir(parents=True, exist_ok=True)

        self.PROCESSED_VIDEOS.mkdir(parents=True, exist_ok=True)

        self.LOG_FOLDER.mkdir(parents=True, exist_ok=True)

        self.REPORT_FOLDER.mkdir(parents=True, exist_ok=True)


config = Config()