"""Faceswap detection — identifies face-replacement manipulations.

Four complementary methods:
  1. Xception classifier on face crop (FaceForensics++ standard model)
  2. Blending boundary analysis (gradient discontinuity at face seam)
  3. Color consistency (face vs surrounding skin LAB ΔE)
  4. Resolution consistency (frequency content face vs background)

Methods 2-4 are purely algorithmic and work without training.
Method 1 requires fine-tuned weights for best accuracy.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms

_xception_model = None
_xception_transform = None
_device = torch.device("cpu")
_xception_loaded = False
_xception_out_dim = 1
_xception_load_info: dict | None = None


# ── Helpers ──────────────────────────────────────────────────────

def _create_face_mask(
    img_shape: tuple, bbox: list[float], shrink: float = 0.05
) -> np.ndarray:
    """Create an elliptical mask approximating the face region."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    ax = int(w * (0.5 - shrink))
    ay = int(h * (0.5 - shrink))
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    cv2.ellipse(mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
    return mask


# ── 1. Xception on face crop ────────────────────────────────────

class _XceptionFaceswapClassifier(nn.Module):
    """Xception backbone (FaceForensics++ standard) + linear head.

    Xception's depth-wise separable convolutions are particularly
    sensitive to the subtle blending artifacts left by face-swap
    pipelines.
    """

    def __init__(self, out_dim: int = 1) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "xception", pretrained=True, num_classes=0
        )
        feature_dim = self.backbone.num_features
        self.out_dim = out_dim
        self.head = nn.Linear(feature_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        logits = self.head(features)
        return logits.squeeze(-1) if self.out_dim == 1 else logits


def _get_xception(weights_path: str | None = None, input_size: int = 299):
    """Lazy-load the Xception faceswap classifier."""
    global _xception_model, _xception_transform, _xception_loaded, _xception_out_dim, _xception_load_info

    def _safe_torch_load(path: str):
        try:
            return torch.load(path, map_location=_device, weights_only=True)
        except TypeError:
            return torch.load(path, map_location=_device)
        except Exception:
            return torch.load(path, map_location=_device)

    def _normalise_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        cleaned: dict[str, torch.Tensor] = {}
        for key, value in state.items():
            k = key
            for prefix in ("module.", "model.", "net.", "classifier.", "head."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
            cleaned[k] = value
        return cleaned

    def _infer_out_dim(state: dict[str, torch.Tensor], feature_dim: int) -> int:
        for value in state.values():
            if value.ndim == 2 and value.shape[1] == feature_dim and value.shape[0] in (1, 2):
                return int(value.shape[0])
        return 1

    def _load_state(model: nn.Module, state: dict[str, torch.Tensor]) -> int:
        model_state = model.state_dict()
        matched = {
            k: v
            for k, v in state.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        if matched:
            model_state.update(matched)
            model.load_state_dict(model_state, strict=False)
        return len(matched)

    if _xception_model is None:
        _xception_transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize(input_size),
                transforms.CenterCrop(input_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.5, 0.5, 0.5],
                    std=[0.5, 0.5, 0.5],
                ),
            ]
        )

        # Build a temp backbone to get feature dim for head inference
        temp_model = _XceptionFaceswapClassifier(out_dim=1)
        feature_dim = temp_model.backbone.num_features

        state = None
        if weights_path and Path(weights_path).exists():
            loaded = _safe_torch_load(weights_path)
            if isinstance(loaded, dict) and "state_dict" in loaded:
                loaded = loaded["state_dict"]
            if isinstance(loaded, dict):
                state = _normalise_state_dict(loaded)

        out_dim = _infer_out_dim(state, feature_dim) if state else 1
        _xception_out_dim = out_dim
        _xception_model = _XceptionFaceswapClassifier(out_dim=out_dim)

        if state:
            matched = _load_state(_xception_model, state)
            _xception_loaded = matched > 0
            _xception_load_info = {
                "loaded": _xception_loaded,
                "matched_keys": matched,
                "total_keys": len(state),
                "out_dim": out_dim,
            }
        else:
            _xception_loaded = False
            _xception_load_info = {
                "loaded": False,
                "matched_keys": 0,
                "total_keys": 0,
                "out_dim": out_dim,
            }

        _xception_model.eval()
    return _xception_model, _xception_transform


def _xception_face_score(
    face_crop_bgr: np.ndarray,
    weights_path: str | None = None,
) -> float:
    """Run the Xception model on a face crop → fake probability."""
    model, tf = _get_xception(weights_path)
    face_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = tf(face_rgb).unsqueeze(0).to(_device)
    with torch.no_grad():
        logits = model(tensor)
        if _xception_out_dim == 1:
            return float(torch.sigmoid(logits).item())
        if _xception_out_dim == 2:
            probs = torch.softmax(logits, dim=-1)
            return float(probs[0, 1].item())
        # Unknown head shape
        return 0.5


# ── 2. Blending boundary analysis ───────────────────────────────

def blending_boundary_score(img_bgr: np.ndarray, bbox: list[float]) -> float:
    """Detect gradient discontinuities at the face-background boundary.

    Faceswaps paste a new face onto the original image — the blending
    seam often shows abrupt gradient changes absent in natural photos.

    Returns a score in [0, 1] where higher = more likely faceswap.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    face_mask = _create_face_mask(img_bgr.shape, bbox)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    outer = cv2.dilate(face_mask, kernel, iterations=1)
    inner = cv2.erode(face_mask, kernel, iterations=1)
    boundary_band = cv2.subtract(outer, inner)

    if boundary_band.sum() == 0:
        return 0.5

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_mag = np.abs(laplacian)

    boundary_mask = boundary_band > 0
    boundary_lap = lap_mag[boundary_mask].mean() if boundary_mask.any() else 0.0

    face_inner_mask = inner > 0
    face_outer_mask = (outer == 0)
    inner_lap = lap_mag[face_inner_mask].mean() if face_inner_mask.any() else 0.0
    outer_lap = lap_mag[face_outer_mask].mean() if face_outer_mask.any() else 0.0

    avg_interior = (inner_lap + outer_lap) / 2.0 if (inner_lap + outer_lap) > 0 else 1e-6
    ratio = boundary_lap / max(avg_interior, 1e-6)

    # Natural: ratio ≈ 0.8-1.2, faceswaps: ≈ 1.5-3.0+
    return float(np.clip((ratio - 1.0) / 1.5, 0.0, 1.0))


# ── 3. Color consistency ────────────────────────────────────────

def color_consistency_score(img_bgr: np.ndarray, bbox: list[float]) -> float:
    """Compare color/lighting between face and surrounding skin.

    Returns a score in [0, 1] where higher = more likely faceswap.
    """
    face_mask = _create_face_mask(img_bgr.shape, bbox)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    expanded = cv2.dilate(face_mask, kernel, iterations=2)
    surround_mask = cv2.subtract(expanded, face_mask)

    if surround_mask.sum() == 0 or face_mask.sum() == 0:
        return 0.5

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float64)
    face_pixels = lab[face_mask > 0]
    surround_pixels = lab[surround_mask > 0]

    if len(face_pixels) < 10 or len(surround_pixels) < 10:
        return 0.5

    face_mean = face_pixels.mean(axis=0)
    surround_mean = surround_pixels.mean(axis=0)

    # Delta E (CIE76)
    delta_e = np.sqrt(np.sum((face_mean - surround_mean) ** 2))

    # Lighting consistency (L channel std ratio)
    face_std = face_pixels[:, 0].std()
    surround_std = surround_pixels[:, 0].std()
    std_ratio = abs(face_std - surround_std) / max(face_std, surround_std, 1e-6)

    color_sc = float(np.clip((delta_e - 10.0) / 20.0, 0.0, 1.0))
    std_sc = float(np.clip((std_ratio - 0.2) / 0.4, 0.0, 1.0))

    return 0.6 * color_sc + 0.4 * std_sc


# ── 4. Resolution consistency ───────────────────────────────────

def resolution_consistency_score(img_bgr: np.ndarray, bbox: list[float]) -> float:
    """Compare frequency content inside the face vs the background.

    Returns a score in [0, 1] where higher = more likely faceswap.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    face_mask = _create_face_mask(img_bgr.shape, bbox)
    bg_mask = cv2.bitwise_not(face_mask)

    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    lap_sq = laplacian ** 2

    face_region = face_mask > 0
    bg_region = bg_mask > 0

    if not face_region.any() or not bg_region.any():
        return 0.5

    face_hf = lap_sq[face_region].mean()
    bg_hf = lap_sq[bg_region].mean()

    if max(face_hf, bg_hf) < 1e-6:
        return 0.5

    ratio = face_hf / max(bg_hf, 1e-6)
    deviation = abs(np.log(max(ratio, 1e-6)))

    # Natural: deviation ≈ 0.0-0.4, faceswaps: ≈ 0.5-2.0+
    return float(np.clip((deviation - 0.3) / 0.8, 0.0, 1.0))


# ── Public API ───────────────────────────────────────────────────

def detect_faceswap(
    img_bgr: np.ndarray,
    face_bbox: list[float],
    xception_weights_path: str | None = None,
) -> dict:
    """Run all faceswap detection methods on an image with a known face bbox.

    Parameters
    ----------
    img_bgr              : input image in BGR
    face_bbox            : [x1, y1, x2, y2] from face detection
    xception_weights_path: path to fine-tuned Xception weights (optional)

    Returns
    -------
    dict with:
      faceswap_score          – combined score [0, 1]
      xception_score          – Xception face-crop score
      blending_boundary       – boundary gradient score
      color_consistency       – color mismatch score
      resolution_consistency  – resolution mismatch score
      method                  – description
    """
    x1, y1, x2, y2 = [int(v) for v in face_bbox]
    h, w = img_bgr.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    face_w, face_h = x2 - x1, y2 - y1

    if face_w < 30 or face_h < 30:
        return {
            "faceswap_score": 0.5,
            "warning": "Face too small for reliable faceswap analysis",
            "method": "none",
        }

    # Xception on face crop
    face_crop = img_bgr[y1:y2, x1:x2]
    try:
        xception_sc = _xception_face_score(face_crop, xception_weights_path)
    except Exception:
        xception_sc = 0.5

    # Algorithmic checks
    blend_sc = blending_boundary_score(img_bgr, face_bbox)
    color_sc = color_consistency_score(img_bgr, face_bbox)
    resol_sc = resolution_consistency_score(img_bgr, face_bbox)

    # Fusion
    has_weights = _xception_loaded
    if has_weights:
        # Trained Xception — trust it most
        final = 0.40 * xception_sc + 0.25 * blend_sc + 0.20 * color_sc + 0.15 * resol_sc
    else:
        # Untrained Xception head — algorithmic checks get more weight
        final = 0.10 * xception_sc + 0.35 * blend_sc + 0.35 * color_sc + 0.20 * resol_sc

    return {
        "faceswap_score": round(float(final), 4),
        "xception_score": round(float(xception_sc), 4),
        "blending_boundary": round(float(blend_sc), 4),
        "color_consistency": round(float(color_sc), 4),
        "resolution_consistency": round(float(resol_sc), 4),
        "xception_loaded": has_weights,
        "xception_load_info": _xception_load_info,
        "method": "xception+blend+color+resolution",
    }
