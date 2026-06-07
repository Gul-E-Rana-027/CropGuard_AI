# ============================================================
# model/model.py
# Model definition, loading, and inference pipeline.
# Uses EfficientNet-B3 — excellent accuracy vs speed tradeoff.
# ============================================================

import json
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import timm
from pathlib import Path
from loguru import logger

# Import project modules
import sys
sys.path.append(str(Path(__file__).parent.parent))
from config import MODEL_CONFIG


# ── Class Names (PlantVillage Dataset — 38 classes) ──────────
DEFAULT_CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


# ── Image Preprocessing Pipeline ─────────────────────────────
def get_inference_transform():
    """
    Returns the image transformation pipeline for inference.
    Matches the preprocessing used during training.
    """
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


# ── Model Architecture ───────────────────────────────────────
class CropDiseaseClassifier(nn.Module):
    """
    EfficientNet-B3 fine-tuned for crop disease classification.
    """

    def __init__(self, num_classes: int = 38, dropout_rate: float = 0.3):
        super(CropDiseaseClassifier, self).__init__()

        # EfficientNet backbone
        self.backbone = timm.create_model(
            "efficientnet_b3",
            pretrained=MODEL_CONFIG["pretrained"],
            num_classes=0,
            global_pool="avg",
        )

        # Number of features
        num_features = self.backbone.num_features

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        output = self.classifier(features)
        return output


# ── Model Manager (Singleton) ────────────────────────────────
class ModelManager:

    _instance = None
    _model = None
    _class_names = None
    _transform = None
    _device = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def initialize(self):

        if self._model is not None:
            return

        logger.info("Initializing CropGuard AI model...")

        # Device selection
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if torch.backends.mps.is_available() else
            "cpu"
        )

        logger.info(f"Using device: {self._device}")

        # Load class names
        self._class_names = self._load_class_names()

        # Build model
        self._model = CropDiseaseClassifier(
            num_classes=len(self._class_names)
        ).to(self._device)

        # Load trained weights
        model_path = MODEL_CONFIG["model_path"]

        if model_path.exists():
            self._load_weights(model_path)
        else:
            logger.warning(
                f"No trained weights found at {model_path}"
            )

        self._model.eval()

        # Transform
        self._transform = get_inference_transform()

        logger.info("✅ Model initialized successfully.")

    def _load_class_names(self) -> list:

        path = MODEL_CONFIG["class_names_path"]

        if path.exists():
            with open(path, "r") as f:
                return json.load(f)

        logger.warning(
            "class_names.json not found — using default class list."
        )

        return DEFAULT_CLASS_NAMES

    # ✅ FIXED WEIGHT LOADING FUNCTION
    def _load_weights(self, path: Path):

        try:

            checkpoint = torch.load(
                path,
                map_location=self._device,
                weights_only=False
            )

            # Checkpoint format
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:

                self._model.load_state_dict(
                    checkpoint["model_state_dict"]
                )

            else:
                self._model.load_state_dict(checkpoint)

            logger.info(f"✅ Weights loaded from {path}")

        except Exception as e:

            logger.error(f"Failed to load weights: {e}")

    # ── Prediction ────────────────────────────────────────────
    def predict(self, image: Image.Image) -> dict:

        if self._model is None:
            raise RuntimeError(
                "Model not initialized. Call initialize() first."
            )

        # Ensure RGB
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Transform image
        tensor = self._transform(image).unsqueeze(0).to(self._device)

        # Inference
        with torch.no_grad():

            logits = self._model(tensor)

            probabilities = torch.softmax(logits, dim=1)[0]

        # Top predictions
        top5_probs, top5_indices = torch.topk(probabilities, k=5)

        top_predictions = []

        for prob, idx in zip(top5_probs, top5_indices):

            top_predictions.append({
                "class_name": self._class_names[idx.item()],
                "confidence": round(prob.item(), 4),
                "confidence_pct": f"{prob.item() * 100:.1f}%"
            })

        # Best prediction
        best = top_predictions[0]

        predicted_class = best["class_name"]

        confidence = best["confidence"]

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_pct": best["confidence_pct"],
            "top_predictions": top_predictions,
            "is_healthy": "healthy" in predicted_class.lower(),
            "meets_threshold":
                confidence >= MODEL_CONFIG["confidence_threshold"],
        }

    @property
    def class_names(self):

        return self._class_names

    @property
    def device(self):

        return self._device


# ── Global Singleton Instance ────────────────────────────────
model_manager = ModelManager()