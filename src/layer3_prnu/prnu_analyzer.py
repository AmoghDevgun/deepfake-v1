"""PRNU consistency analysis and camera fingerprint matching.

Metrics:
  - PCE (Peak to Correlation Energy): standard PRNU matching metric.
    High PCE (>60) indicates the image came from a real, matched camera.
  - Noise uniformity score: AI-generated images lack sensor noise
    structure; their residual tends toward Gaussian white noise with
    abnormally uniform spatial statistics.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy.signal import fftconvolve

from src.layer3_prnu.prnu_extractor import extract_noise_residual, extract_prnu


# ── PCE (Peak-to-Correlation Energy) ────────────────────────────

def _crosscorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Normalised cross-correlation via FFT."""
    a = a - a.mean()
    b = b - b.mean()
    cc = fftconvolve(a, b[::-1, ::-1], mode="full")
    return cc


def compute_pce(noise: np.ndarray, fingerprint: np.ndarray) -> float:
    """Compute Peak-to-Correlation Energy between a noise residual and a
    camera fingerprint.

    Both arrays must be the same shape.  Returns a float where higher
    values indicate a stronger match (>60 is a typical positive threshold).
    """
    if noise.shape != fingerprint.shape:
        # Resize fingerprint to match (bilinear)
        fingerprint = cv2.resize(
            fingerprint,
            (noise.shape[1], noise.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )

    cc = _crosscorr(noise, fingerprint)
    peak = np.max(cc)
    # Exclude a small region around the peak for energy computation
    cy, cx = np.unravel_index(np.argmax(cc), cc.shape)
    margin = 11
    mask = np.ones_like(cc, dtype=bool)
    y_lo = max(0, cy - margin)
    y_hi = min(cc.shape[0], cy + margin + 1)
    x_lo = max(0, cx - margin)
    x_hi = min(cc.shape[1], cx + margin + 1)
    mask[y_lo:y_hi, x_lo:x_hi] = False

    energy = np.mean(cc[mask] ** 2)
    if energy < 1e-10:
        return 0.0
    return float(peak ** 2 / energy)


# ── Noise uniformity heuristic ──────────────────────────────────

def _noise_uniformity_score(noise: np.ndarray) -> float:
    """Score how 'natural' the noise pattern looks.

    Real camera PRNU has structured spatial variation tied to the
    sensor, while AI-generated noise residuals tend to be spatially
    uniform (or have periodic GAN artefacts).

    Returns a value in [0, 1] where 1 = likely authentic camera noise
    and 0 = likely synthetic.
    """
    h, w = noise.shape
    # Split into a grid of patches and check variance consistency
    patch_size = min(64, h // 2, w // 2)
    if patch_size < 16:
        return 0.5  # image too small

    variances = []
    for y in range(0, h - patch_size + 1, patch_size):
        for x in range(0, w - patch_size + 1, patch_size):
            patch = noise[y : y + patch_size, x : x + patch_size]
            variances.append(np.var(patch))

    if len(variances) < 4:
        return 0.5

    variances = np.array(variances)
    # Coefficient of variation of patch variances —
    # real cameras show more spatial variance than AI noise
    mean_var = variances.mean()
    if mean_var < 1e-10:
        return 0.0  # perfectly uniform = suspicious
    cv = variances.std() / mean_var

    # Map CV to authenticity score.  Empirically:
    #   real photos  → CV ≈ 0.3 – 0.8
    #   AI-generated → CV ≈ 0.0 – 0.15
    score = float(np.clip((cv - 0.05) / 0.50, 0.0, 1.0))
    return score


# ── public API ───────────────────────────────────────────────────

def analyse_prnu(
    img_bgr: np.ndarray,
    camera_fingerprints: list[dict] | None = None,
    wavelet: str = "db4",
    levels: int = 4,
    pce_threshold: float = 60.0,
    min_dimension: int = 256,
) -> dict:
    """Run Layer 3 PRNU analysis on an image.

    Parameters
    ----------
    img_bgr            : input image in BGR
    camera_fingerprints: list of {camera_name, fingerprint} dicts from DB
    wavelet, levels    : wavelet denoising parameters
    pce_threshold      : PCE value above which camera match is declared
    min_dimension      : warn if image is smaller

    Returns
    -------
    dict with keys:
      authenticity_score – float [0, 1]  (higher = more likely real camera)
      pce_best           – best PCE value against enrolled cameras (or None)
      matched_camera     – camera name if matched (or None)
      noise_uniformity   – uniformity sub-score
      warning            – optional quality warning
    """
    h, w = img_bgr.shape[:2]
    warning = None
    if min(h, w) < min_dimension:
        warning = f"Image dimension {min(h, w)}px is below {min_dimension}px — PRNU may be unreliable"

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    noise = extract_noise_residual(gray, wavelet, levels)

    # Uniformity heuristic (always available)
    uniformity = _noise_uniformity_score(noise)

    # Camera matching (if fingerprints enrolled)
    pce_best: float | None = None
    matched_camera: str | None = None

    if camera_fingerprints:
        for cam in camera_fingerprints:
            fp = cam["fingerprint"]
            pce = compute_pce(noise, fp)
            if pce_best is None or pce > pce_best:
                pce_best = pce
                if pce >= pce_threshold:
                    matched_camera = cam["camera_name"]

    # Combine scores
    if pce_best is not None and pce_best >= pce_threshold:
        # Strong camera match — high authenticity
        pce_norm = min(pce_best / (pce_threshold * 3), 1.0)
        authenticity = 0.6 * pce_norm + 0.4 * uniformity
    elif camera_fingerprints:
        # Cameras enrolled but none matched — uniformity is relevant
        authenticity = uniformity
    else:
        # No cameras enrolled at all — noise uniformity alone is unreliable,
        # return neutral score to avoid inflating fake probability
        authenticity = 0.5

    result: dict = {
        "authenticity_score": round(float(authenticity), 4),
        "noise_uniformity": round(float(uniformity), 4),
        "pce_best": round(float(pce_best), 2) if pce_best is not None else None,
        "matched_camera": matched_camera,
    }
    if warning:
        result["warning"] = warning
    return result
