# ============================================================
# tests/test_api.py
# API and model unit tests.
#
# HOW TO RUN:
#   pytest tests/ -v
#   pytest tests/ -v --tb=short    (compact error output)
# ============================================================

import sys
import io
import json
import pytest
from pathlib import Path
from PIL import Image

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from fastapi.testclient import TestClient
from api.main import app
from data.disease_knowledge_base import (
    get_disease_info,
    get_all_class_names,
    get_severity_color,
    DISEASE_DATABASE,
)
from utils.image_utils import (
    validate_image_bytes,
    load_image,
    image_to_base64,
    get_image_info,
)


# ── Test Client ───────────────────────────────────────────────
client = TestClient(app)


# ── Helper: Create a dummy leaf image ─────────────────────────
def create_dummy_image(width=224, height=224, color=(34, 139, 34)) -> bytes:
    """Create a simple green test image as JPEG bytes."""
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


# ─────────────────────────────────────────────────────────────
# API TESTS
# ─────────────────────────────────────────────────────────────

class TestAPIGeneral:
    """Tests for general API endpoints."""

    def test_root_endpoint(self):
        """Root endpoint should return 200 and basic info."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "endpoints" in data

    def test_health_endpoint(self):
        """Health endpoint should return model status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "healthy"
        assert "uptime_seconds" in data

    def test_diseases_list(self):
        """Diseases list should return all diseases in the database."""
        response = client.get("/diseases")
        assert response.status_code == 200
        data = response.json()
        assert "total" in data
        assert "diseases" in data
        assert data["total"] > 0

    def test_diseases_filter_by_crop(self):
        """Filter diseases by crop name."""
        response = client.get("/diseases?crop=Tomato")
        assert response.status_code == 200
        data = response.json()
        assert all(d["crop"].lower() == "tomato" for d in data["diseases"])

    def test_diseases_filter_by_severity(self):
        """Filter diseases by severity level."""
        response = client.get("/diseases?severity=Critical")
        assert response.status_code == 200
        data = response.json()
        assert all(d["severity"] == "Critical" for d in data["diseases"])

    def test_disease_detail_valid(self):
        """Valid disease class name should return full info."""
        response = client.get("/diseases/Tomato___Late_blight")
        assert response.status_code == 200
        data = response.json()
        assert data["display_name"] == "Tomato Late Blight"
        assert "symptoms" in data
        assert "organic_treatment" in data
        assert "chemical_treatment" in data

    def test_disease_detail_not_found(self):
        """Invalid disease name should return 404."""
        response = client.get("/diseases/NotAReal___Disease")
        assert response.status_code == 404

    def test_languages_endpoint(self):
        """Languages endpoint should return supported languages."""
        response = client.get("/languages")
        assert response.status_code == 200
        data = response.json()
        assert "languages" in data
        assert "en" in data["languages"].values()


class TestPredictionEndpoint:
    """Tests for the /predict endpoint."""

    def test_predict_with_valid_image(self):
        """Valid image upload should return prediction response."""
        image_bytes = create_dummy_image()
        response = client.post(
            "/predict",
            files={"file": ("test_leaf.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()

        # Check all required fields are present
        required_fields = [
            "predicted_class", "display_name", "crop", "confidence",
            "is_healthy", "severity", "symptoms", "organic_treatment",
            "chemical_treatment", "prevention", "top_predictions",
            "request_id", "timestamp"
        ]
        for field in required_fields:
            assert field in data, f"Missing field: {field}"

    def test_predict_confidence_range(self):
        """Confidence should be between 0 and 1."""
        image_bytes = create_dummy_image()
        response = client.post(
            "/predict",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_top_predictions_count(self):
        """Should return exactly 5 top predictions."""
        image_bytes = create_dummy_image()
        response = client.post(
            "/predict",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["top_predictions"]) == 5

    def test_predict_with_language_parameter(self):
        """Prediction should accept language parameter without error."""
        image_bytes = create_dummy_image()
        response = client.post(
            "/predict?language=en",
            files={"file": ("test.jpg", image_bytes, "image/jpeg")},
        )
        assert response.status_code == 200

    def test_predict_invalid_file_type(self):
        """Non-image file should be rejected."""
        fake_pdf = b"%PDF-1.4 fake content"
        response = client.post(
            "/predict",
            files={"file": ("document.pdf", fake_pdf, "application/pdf")},
        )
        # Should fail validation
        assert response.status_code in [400, 422, 500]

    def test_predict_no_file(self):
        """Missing file should return 422 (validation error)."""
        response = client.post("/predict")
        assert response.status_code == 422

    def test_predict_base64_endpoint(self):
        """Base64 prediction endpoint should work."""
        import base64
        image_bytes = create_dummy_image()
        b64_str = base64.b64encode(image_bytes).decode("utf-8")

        response = client.post(
            "/predict/base64",
            json={"image_base64": b64_str, "language": "en"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "predicted_class" in data


# ─────────────────────────────────────────────────────────────
# DISEASE DATABASE TESTS
# ─────────────────────────────────────────────────────────────

class TestDiseaseDatabase:
    """Tests for the disease knowledge base."""

    def test_all_classes_have_required_fields(self):
        """Every disease entry must have all required fields."""
        required_keys = [
            "display_name", "crop", "severity", "symptoms",
            "causes", "organic_treatment", "chemical_treatment",
            "prevention", "estimated_yield_loss"
        ]
        for class_name, info in DISEASE_DATABASE.items():
            for key in required_keys:
                assert key in info, f"Missing '{key}' in {class_name}"

    def test_severity_values_are_valid(self):
        """All severity values must be from the allowed set."""
        valid_severities = {"None", "Low", "Medium", "High", "Critical", "Unknown"}
        for class_name, info in DISEASE_DATABASE.items():
            assert info["severity"] in valid_severities, \
                f"Invalid severity '{info['severity']}' in {class_name}"

    def test_healthy_classes_have_no_severity(self):
        """All 'healthy' classes should have severity 'None'."""
        for class_name, info in DISEASE_DATABASE.items():
            if "healthy" in class_name.lower():
                assert info["severity"] == "None", \
                    f"Healthy class {class_name} should have severity 'None'"

    def test_get_disease_info_known_class(self):
        """Known class should return correct info."""
        info = get_disease_info("Tomato___Late_blight")
        assert info["display_name"] == "Tomato Late Blight"
        assert info["severity"] == "Critical"
        assert len(info["symptoms"]) > 0

    def test_get_disease_info_unknown_class(self):
        """Unknown class should return fallback dict (not raise an error)."""
        info = get_disease_info("Unknown___Unknown_disease")
        assert isinstance(info, dict)
        assert "display_name" in info

    def test_get_all_class_names(self):
        """Should return a non-empty list of class names."""
        names = get_all_class_names()
        assert isinstance(names, list)
        assert len(names) > 0

    def test_severity_color_returns_hex(self):
        """Severity color should return a valid hex color string."""
        for severity in ["None", "Low", "Medium", "High", "Critical", "Unknown"]:
            color = get_severity_color(severity)
            assert color.startswith("#"), f"Color '{color}' is not a hex string"
            assert len(color) == 7, f"Color '{color}' is not a valid 6-digit hex"


# ─────────────────────────────────────────────────────────────
# IMAGE UTILITY TESTS
# ─────────────────────────────────────────────────────────────

class TestImageUtils:
    """Tests for image utility functions."""

    def test_validate_valid_jpeg(self):
        """Valid JPEG bytes should pass validation."""
        jpeg_bytes = create_dummy_image()
        is_valid, error = validate_image_bytes(jpeg_bytes)
        assert is_valid is True
        assert error == ""

    def test_validate_empty_bytes(self):
        """Empty bytes should fail validation."""
        is_valid, error = validate_image_bytes(b"")
        assert is_valid is False

    def test_validate_corrupted_data(self):
        """Random bytes should fail validation."""
        is_valid, error = validate_image_bytes(b"not_an_image_xyz_123")
        assert is_valid is False

    def test_load_image_from_bytes(self):
        """Should load PIL image from bytes."""
        jpeg_bytes = create_dummy_image()
        img = load_image(jpeg_bytes)
        assert isinstance(img, Image.Image)
        assert img.mode == "RGB"

    def test_load_image_converts_to_rgb(self):
        """RGBA images should be converted to RGB."""
        rgba_img = Image.new("RGBA", (100, 100), (0, 255, 0, 128))
        buf = io.BytesIO()
        rgba_img.save(buf, format="PNG")
        buf.seek(0)

        loaded = load_image(buf)
        assert loaded.mode == "RGB"

    def test_image_to_base64_returns_string(self):
        """image_to_base64 should return a non-empty string."""
        img = Image.new("RGB", (100, 100), (0, 128, 0))
        b64 = image_to_base64(img)
        assert isinstance(b64, str)
        assert len(b64) > 0

    def test_get_image_info(self):
        """Should return correct image dimensions."""
        img = Image.new("RGB", (320, 240))
        info = get_image_info(img)
        assert info["width"] == 320
        assert info["height"] == 240
        assert info["mode"] == "RGB"


# ─────────────────────────────────────────────────────────────
# RUN TESTS
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
