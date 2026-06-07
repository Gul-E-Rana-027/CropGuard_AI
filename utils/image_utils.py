# ============================================================
# utils/image_utils.py
# Image validation, preprocessing, and helper utilities.
# ============================================================

import io
import base64
from pathlib import Path
from PIL import Image, ImageOps, ImageEnhance
import numpy as np
from loguru import logger


# ── Allowed file extensions ───────────────────────────────────
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff"}
MAX_FILE_SIZE_MB = 10


def validate_image_file(file_path: str) -> tuple[bool, str]:
    """
    Validate that a file is an acceptable image.

    Returns:
        (is_valid: bool, error_message: str)
    """
    path = Path(file_path)

    # Check extension
    if path.suffix.lower() not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported format '{path.suffix}'. Use: {', '.join(ALLOWED_EXTENSIONS)}"

    # Check file size
    size_mb = path.stat().st_size / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({size_mb:.1f} MB). Maximum is {MAX_FILE_SIZE_MB} MB."

    # Try opening with PIL
    try:
        with Image.open(file_path) as img:
            img.verify()   # Checks for corruption
    except Exception as e:
        return False, f"Cannot open image: {str(e)}"

    return True, ""


def validate_image_bytes(image_bytes: bytes) -> tuple[bool, str]:
    """
    Validate image from raw bytes (for API uploads).

    Returns:
        (is_valid: bool, error_message: str)
    """
    # Check size
    size_mb = len(image_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"File too large ({size_mb:.1f} MB). Maximum is {MAX_FILE_SIZE_MB} MB."

    # Try opening
    try:
        img = Image.open(io.BytesIO(image_bytes))
        img.verify()
    except Exception as e:
        return False, f"Invalid image data: {str(e)}"

    return True, ""


def load_image(source) -> Image.Image:
    """
    Load a PIL Image from a file path, bytes, or BytesIO object.
    Always returns an RGB image.
    """
    if isinstance(source, (str, Path)):
        img = Image.open(source)
    elif isinstance(source, bytes):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, io.BytesIO):
        img = Image.open(source)
    elif isinstance(source, Image.Image):
        img = source
    else:
        raise TypeError(f"Unsupported source type: {type(source)}")

    # Convert to RGB (handles RGBA, grayscale, palette modes)
    if img.mode != "RGB":
        img = img.convert("RGB")

    return img


def preprocess_for_display(image: Image.Image, max_size: int = 512) -> Image.Image:
    """
    Resize image for display in UI without affecting model input.
    Maintains aspect ratio.
    """
    image.thumbnail((max_size, max_size), Image.LANCZOS)
    return image


def image_to_base64(image: Image.Image, format: str = "JPEG") -> str:
    """Convert PIL Image to base64 string (for API responses or embedding in HTML)."""
    buffer = io.BytesIO()
    if format == "JPEG" and image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format=format, quality=85)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def base64_to_image(b64_string: str) -> Image.Image:
    """Convert base64 string back to PIL Image."""
    image_bytes = base64.b64decode(b64_string)
    return Image.open(io.BytesIO(image_bytes))


def get_image_info(image: Image.Image) -> dict:
    """Return basic metadata about an image."""
    return {
        "width": image.width,
        "height": image.height,
        "mode": image.mode,
        "format": getattr(image, "format", "Unknown"),
        "size_pixels": image.width * image.height,
    }


def enhance_image_for_analysis(image: Image.Image) -> Image.Image:
    """
    Apply mild enhancement to improve model accuracy on low-quality images.
    Enhances sharpness and contrast slightly.
    """
    # Auto-orient based on EXIF data (for phone photos)
    image = ImageOps.exif_transpose(image)

    # Mild contrast enhancement
    contrast_enhancer = ImageEnhance.Contrast(image)
    image = contrast_enhancer.enhance(1.1)  # 10% boost

    # Mild sharpness enhancement
    sharpness_enhancer = ImageEnhance.Sharpness(image)
    image = sharpness_enhancer.enhance(1.2)  # 20% boost

    return image
