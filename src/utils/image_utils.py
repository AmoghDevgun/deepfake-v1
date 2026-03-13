"""Image loading and preprocessing utilities."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as BGR numpy array (OpenCV convention).

    Raises FileNotFoundError or ValueError on bad input.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image format '{p.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    img = cv2.imread(str(p))
    if img is None:
        raise ValueError(f"Failed to decode image: {p}")
    return img


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Convert BGR image to RGB."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize(img: np.ndarray, size: int) -> np.ndarray:
    """Resize image so that the shorter side equals *size*, preserving aspect ratio."""
    h, w = img.shape[:2]
    if h < w:
        new_h, new_w = size, int(w * size / h)
    else:
        new_w, new_h = size, int(h * size / w)
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def center_crop(img: np.ndarray, size: int) -> np.ndarray:
    """Center-crop to (size, size)."""
    h, w = img.shape[:2]
    y = max(0, (h - size) // 2)
    x = max(0, (w - size) // 2)
    return img[y : y + size, x : x + size]


def min_dimension(img: np.ndarray) -> int:
    """Return the smallest spatial dimension of the image."""
    return min(img.shape[:2])
