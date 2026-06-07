# ============================================================
# api/main.py
# FastAPI backend — REST API for crop disease detection.
#
# HOW TO RUN:
#   uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
#
# ENDPOINTS:
#   GET  /              → Health check & API info
#   GET  /health        → Detailed health status
#   POST /predict       → Upload image → get disease prediction
#   POST /predict/base64 → Send base64 image → get prediction
#   GET  /diseases      → List all known diseases in the database
#   GET  /diseases/{class_name} → Get detailed info for one disease
#   GET  /docs          → Auto-generated Swagger UI documentation
# ============================================================

import io
import sys
import time
import uuid
from pathlib import Path
from datetime import datetime

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from loguru import logger

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from config import API_CONFIG, MODEL_CONFIG
from model.model import model_manager
from data.disease_knowledge_base import get_disease_info, DISEASE_DATABASE, get_severity_color
from utils.image_utils import load_image, validate_image_bytes, enhance_image_for_analysis
from utils.translator import translate_disease_info, SUPPORTED_LANGUAGES


# ── Initialize FastAPI App ────────────────────────────────────
app = FastAPI(
    title=API_CONFIG["title"],
    description=API_CONFIG["description"],
    version=API_CONFIG["version"],
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS Middleware ───────────────────────────────────────────
# Allows the Streamlit app (running on a different port) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # In production, restrict to your domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Track startup time for uptime calculation ─────────────────
startup_time = time.time()


# ── Pydantic Response Models (for Swagger docs) ───────────────
class PredictionResult(BaseModel):
    request_id: str = Field(..., description="Unique identifier for this request")
    timestamp: str = Field(..., description="ISO timestamp of the prediction")
    predicted_class: str = Field(..., description="Full class name (e.g. Tomato___Late_blight)")
    display_name: str = Field(..., description="Human-readable disease name")
    crop: str = Field(..., description="Affected crop name")
    confidence: float = Field(..., description="Model confidence (0.0 - 1.0)")
    confidence_pct: str = Field(..., description="Confidence as percentage string")
    is_healthy: bool = Field(..., description="True if no disease detected")
    severity: str = Field(..., description="Disease severity level")
    severity_color: str = Field(..., description="HEX color for severity indicator")
    symptoms: list[str] = Field(..., description="List of observed symptoms")
    causes: list[str] = Field(..., description="List of disease causes")
    organic_treatment: list[str] = Field(..., description="Organic/natural treatment methods")
    chemical_treatment: list[str] = Field(..., description="Chemical treatment options")
    prevention: list[str] = Field(..., description="Prevention strategies")
    estimated_yield_loss: str = Field(..., description="Estimated yield loss if untreated")
    top_predictions: list[dict] = Field(..., description="Top-5 class predictions with confidence")
    meets_threshold: bool = Field(..., description="Whether confidence meets minimum threshold")
    model_version: str = Field(..., description="Model version string")


class Base64ImageRequest(BaseModel):
    image_base64: str = Field(
        ...,
        description="Base64-encoded image string (JPEG, PNG, or WebP)"
    )
    language: str = Field(
        default="en",
        description="Language code for response translation (en, ur, hi, ar, es, fr)"
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    num_classes: int
    uptime_seconds: float
    version: str


# ── Startup Event ─────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    """Load the model when the API server starts."""
    logger.info("Starting CropGuard AI API server...")
    model_manager.initialize()
    logger.info("✅ API server ready.")


# ── Helper: Build full prediction response ────────────────────
def build_prediction_response(
    prediction: dict,
    language: str = "en"
) -> dict:
    """
    Combine model prediction with disease knowledge base info.
    Translate if needed.
    """
    predicted_class = prediction["predicted_class"]
    disease_info = get_disease_info(predicted_class)

    # Translate disease info if needed
    if language != "en":
        disease_info = translate_disease_info(disease_info, language)

    return {
        "request_id": str(uuid.uuid4()),
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "predicted_class": predicted_class,
        "display_name": disease_info["display_name"],
        "crop": disease_info["crop"],
        "confidence": prediction["confidence"],
        "confidence_pct": prediction["confidence_pct"],
        "is_healthy": prediction["is_healthy"],
        "severity": disease_info["severity"],
        "severity_color": get_severity_color(disease_info["severity"]),
        "symptoms": disease_info["symptoms"],
        "causes": disease_info["causes"],
        "organic_treatment": disease_info["organic_treatment"],
        "chemical_treatment": disease_info["chemical_treatment"],
        "prevention": disease_info["prevention"],
        "estimated_yield_loss": disease_info["estimated_yield_loss"],
        "top_predictions": prediction["top_predictions"],
        "meets_threshold": prediction["meets_threshold"],
        "model_version": API_CONFIG["version"],
    }


# ── ROUTES ────────────────────────────────────────────────────

@app.get("/", tags=["General"])
async def root():
    """API welcome page with basic info."""
    return {
        "name": "CropGuard AI — Crop Disease Detection API",
        "version": API_CONFIG["version"],
        "status": "operational",
        "endpoints": {
            "predict_upload": "POST /predict",
            "predict_base64": "POST /predict/base64",
            "list_diseases": "GET /diseases",
            "disease_detail": "GET /diseases/{class_name}",
            "health": "GET /health",
            "docs": "GET /docs",
        },
        "supported_crops": [
            "Apple", "Blueberry", "Cherry", "Corn", "Grape",
            "Orange", "Peach", "Bell Pepper", "Potato",
            "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato"
        ],
    }


@app.get("/health", response_model=HealthResponse, tags=["General"])
async def health_check():
    """Detailed health status — use for monitoring."""
    return {
        "status": "healthy",
        "model_loaded": model_manager._model is not None,
        "device": str(model_manager.device) if model_manager._model else "N/A",
        "num_classes": len(model_manager.class_names) if model_manager._model else 0,
        "uptime_seconds": round(time.time() - startup_time, 1),
        "version": API_CONFIG["version"],
    }


@app.post("/predict", response_model=PredictionResult, tags=["Prediction"])
async def predict_from_upload(
    file: UploadFile = File(..., description="Leaf image file (JPG, PNG, WebP)"),
    language: str = Query(default="en", description="Response language code"),
):
    """
    **Main prediction endpoint.**

    Upload a leaf image and receive:
    - Disease identification with confidence score
    - Detailed symptoms and causes
    - Organic & chemical treatment recommendations
    - Prevention strategies
    - Estimated yield impact

    Supports multi-language response via `language` parameter.
    """
    # Read uploaded file
    image_bytes = await file.read()

    # Validate image
    is_valid, error_msg = validate_image_bytes(image_bytes)
    if not is_valid:
        raise HTTPException(status_code=400, detail=f"Invalid image: {error_msg}")

    try:
        # Load and preprocess image
        image = load_image(image_bytes)
        image = enhance_image_for_analysis(image)

        # Run model inference
        prediction = model_manager.predict(image)

        # Check confidence threshold
        if not prediction["meets_threshold"]:
            logger.warning(
                f"Low confidence prediction: {prediction['confidence']:.2f} "
                f"for {prediction['predicted_class']}"
            )

        # Build full response
        response = build_prediction_response(prediction, language)

        logger.info(
            f"Prediction: {prediction['predicted_class']} | "
            f"Confidence: {prediction['confidence_pct']} | "
            f"File: {file.filename}"
        )

        return JSONResponse(content=response)

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@app.post("/predict/base64", response_model=PredictionResult, tags=["Prediction"])
async def predict_from_base64(request: Base64ImageRequest):
    """
    **Predict from base64-encoded image.**

    Useful for mobile apps or when you can't send multipart/form-data.
    Send the image as a base64 string in the request body.
    """
    import base64

    try:
        # Decode base64 image
        # Handle 'data:image/jpeg;base64,...' format from browsers
        b64_data = request.image_base64
        if "," in b64_data:
            b64_data = b64_data.split(",")[1]

        image_bytes = base64.b64decode(b64_data)

    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data.")

    # Validate
    is_valid, error_msg = validate_image_bytes(image_bytes)
    if not is_valid:
        raise HTTPException(status_code=400, detail=f"Invalid image: {error_msg}")

    try:
        image = load_image(image_bytes)
        image = enhance_image_for_analysis(image)
        prediction = model_manager.predict(image)
        response = build_prediction_response(prediction, request.language)
        return JSONResponse(content=response)

    except Exception as e:
        logger.error(f"Base64 prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.get("/diseases", tags=["Disease Database"])
async def list_diseases(
    crop: str = Query(default=None, description="Filter by crop name (e.g. 'Tomato')"),
    severity: str = Query(default=None, description="Filter by severity (Low, Medium, High, Critical)"),
):
    """
    List all diseases in the knowledge base.
    Optional filters: crop name or severity level.
    """
    diseases = []
    for class_name, info in DISEASE_DATABASE.items():
        # Apply filters
        if crop and info["crop"].lower() != crop.lower():
            continue
        if severity and info["severity"].lower() != severity.lower():
            continue

        diseases.append({
            "class_name": class_name,
            "display_name": info["display_name"],
            "crop": info["crop"],
            "severity": info["severity"],
            "severity_color": get_severity_color(info["severity"]),
            "is_healthy": info["severity"] == "None",
        })

    return {
        "total": len(diseases),
        "diseases": diseases,
    }


@app.get("/diseases/{class_name}", tags=["Disease Database"])
async def get_disease_details(
    class_name: str,
    language: str = Query(default="en", description="Language code for translation"),
):
    """
    Get full details for a specific disease class.

    Example: GET /diseases/Tomato___Late_blight
    """
    # URL decode (handles spaces encoded as %20)
    import urllib.parse
    class_name = urllib.parse.unquote(class_name)

    if class_name not in DISEASE_DATABASE:
        # Try case-insensitive match
        match = next(
            (k for k in DISEASE_DATABASE if k.lower() == class_name.lower()),
            None
        )
        if not match:
            raise HTTPException(
                status_code=404,
                detail=f"Disease '{class_name}' not found. Use GET /diseases to list all."
            )
        class_name = match

    info = get_disease_info(class_name)

    if language != "en":
        info = translate_disease_info(info, language)

    return {
        "class_name": class_name,
        **info,
        "severity_color": get_severity_color(info["severity"]),
    }


@app.get("/languages", tags=["General"])
async def list_supported_languages():
    """List all supported response languages."""
    return {"languages": SUPPORTED_LANGUAGES}
