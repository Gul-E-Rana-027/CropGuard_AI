# ============================================================
# config.py — Central configuration for the entire project
# All settings, paths, and constants live here.
# ============================================================

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()

# ── Project Root ─────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent

# ── Directory Paths ───────────────────────────────────────────
MODEL_DIR    = BASE_DIR / "model"
DATA_DIR     = BASE_DIR / "data"
ASSETS_DIR   = BASE_DIR / "assets"
LOGS_DIR     = BASE_DIR / "logs"
UPLOAD_DIR   = BASE_DIR / "uploads"          # Temp storage for uploaded images

# Create directories if they don't exist
for d in [MODEL_DIR, DATA_DIR, ASSETS_DIR, LOGS_DIR, UPLOAD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Model Configuration ───────────────────────────────────────
MODEL_CONFIG = {
    "architecture": "efficientnet_b3",       # Backbone: EfficientNet-B3
    "num_classes": 38,                        # PlantVillage has 38 disease classes
    "input_size": (224, 224),                 # Image input dimensions
    "pretrained": True,                       # Use ImageNet pre-trained weights
    "model_path": MODEL_DIR / "crop_disease_model.pth",
    "class_names_path": DATA_DIR / "class_names.json",
    "confidence_threshold": 0.50,            # Minimum confidence to show result
}

# ── API Configuration ─────────────────────────────────────────
API_CONFIG = {
    "host": os.getenv("API_HOST", "0.0.0.0"),
    "port": int(os.getenv("API_PORT", 8000)),
    "title": "🌿 Crop Disease Detection API",
    "description": "AI-powered crop disease detection and treatment recommendation system.",
    "version": "1.0.0",
    "max_upload_size_mb": 10,
}

# ── App Configuration ─────────────────────────────────────────
APP_CONFIG = {
    "title": "CropGuard AI",
    "subtitle": "Intelligent Crop Disease Detection & Treatment Advisor",
    "api_base_url": os.getenv("API_BASE_URL", "http://localhost:8000"),
    "supported_languages": {
        "English":  "en",
        "Urdu":     "ur",
        "Hindi":    "hi",
        "Arabic":   "ar",
        "Spanish":  "es",
        "French":   "fr",
    },
}

# ── Training Configuration ────────────────────────────────────
TRAIN_CONFIG = {
    "dataset_url": "https://www.kaggle.com/datasets/emmarex/plantdisease",
    "epochs": 20,
    "batch_size": 32,
    "learning_rate": 1e-4,
    "weight_decay": 1e-5,
    "val_split": 0.2,
    "num_workers": 4,
    "seed": 42,
    "early_stopping_patience": 5,
    "scheduler": "cosine",                   # LR scheduler type
}

# ── Supported Crop Types (for UI display) ─────────────────────
SUPPORTED_CROPS = [
    "Apple", "Blueberry", "Cherry", "Corn (Maize)", "Grape",
    "Orange", "Peach", "Bell Pepper", "Potato", "Raspberry",
    "Soybean", "Squash", "Strawberry", "Tomato"
]

# ── Logging ───────────────────────────────────────────────────
LOG_CONFIG = {
    "path": LOGS_DIR / "app.log",
    "level": "INFO",
    "rotation": "10 MB",
    "retention": "7 days",
}
