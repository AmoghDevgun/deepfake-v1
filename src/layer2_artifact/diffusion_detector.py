"""Diffusion-model-specific artifact detection.

Diffusion models (Stable Diffusion, MidJourney, DALL-E) leave distinct
artifacts that differ from GAN outputs:

1. VAE decoder grid artifacts — the latent-space VAE decodes in 8×8
   blocks, leaving subtle grid-aligned discontinuities.
2. Characteristic frequency patterns — diffusion denoising produces
   specific spectral signatures, especially in mid-frequencies.
3. CLIP zero-shot with diffusion-specific prompts — leverages CLIP's
   understanding of "diffusion-style" imagery.

All methods are algorithmic or use pre-trained CLIP — no custom training
needed.
"""

from __future__ import annotations

import cv2
import numpy as np


# ── 1. VAE grid artifact detection ──────────────────────────────

def _vae_grid_score(img_bgr: np.ndarray) -> float:
    """Detect 8×8 grid artifacts from VAE decoders.

    Stable Diffusion and similar models use a VAE that processes the
    latent space in 8×8 pixel blocks.  The boundaries between blocks
    often have subtle intensity discontinuities invisible to the eye
    but measurable by gradient analysis.

    Returns a score in [0, 1] where higher = more grid artifacts found.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape

    if h < 64 or w < 64:
        return 0.5  # too small for grid analysis

    # Compute horizontal and vertical gradients
    grad_x = np.abs(np.diff(gray, axis=1))  # shape: (h, w-1)
    grad_y = np.abs(np.diff(gray, axis=0))  # shape: (h-1, w)

    # Measure gradient strength at 8-pixel boundaries vs non-boundaries
    # Horizontal boundaries (columns that are multiples of 8)
    boundary_cols = list(range(7, grad_x.shape[1], 8))
    non_boundary_cols = [c for c in range(grad_x.shape[1]) if c not in boundary_cols]

    if not boundary_cols or not non_boundary_cols:
        return 0.5

    boundary_grad_x = grad_x[:, boundary_cols].mean()
    non_boundary_grad_x = grad_x[:, non_boundary_cols].mean()

    # Vertical boundaries (rows that are multiples of 8)
    boundary_rows = list(range(7, grad_y.shape[0], 8))
    non_boundary_rows = [r for r in range(grad_y.shape[0]) if r not in boundary_rows]

    if not boundary_rows or not non_boundary_rows:
        return 0.5

    boundary_grad_y = grad_y[boundary_rows, :].mean()
    non_boundary_grad_y = grad_y[non_boundary_rows, :].mean()

    # Ratio: if grid artifacts exist, boundary gradients will be higher
    avg_non_boundary = (non_boundary_grad_x + non_boundary_grad_y) / 2.0
    avg_boundary = (boundary_grad_x + boundary_grad_y) / 2.0

    if avg_non_boundary < 1e-6:
        return 0.5

    ratio_8 = avg_boundary / avg_non_boundary

    # JPEG compression also uses 8×8 DCT blocks, producing the same
    # boundary gradient pattern.  The key difference: VAE artifacts are
    # SUBTLE (ratio 1.02–1.08) while JPEG artifacts are STRONG (>1.10).
    # Only score in the subtle range that's characteristic of VAE.
    if ratio_8 > 1.12:
        # Strong 8×8 signal — almost certainly JPEG, not VAE
        return 0.0
    if ratio_8 < 1.01:
        # No grid signal at all
        return 0.0

    # Subtle range: map 1.01–1.12 → 0.0–1.0
    score = float(np.clip((ratio_8 - 1.01) / 0.11, 0.0, 1.0))
    return score


# ── 2. Mid-frequency energy analysis ────────────────────────────

def _diffusion_frequency_score(img_bgr: np.ndarray) -> float:
    """Detect diffusion-specific frequency patterns.

    Diffusion models iteratively denoise from Gaussian noise.  This
    process tends to produce a characteristic mid-frequency energy
    profile that differs from both real photos and GAN outputs.

    Specifically, diffusion images often show:
    - Smoother high-frequency roll-off than GANs
    - Elevated energy in the mid-frequency band (due to denoising)
    - More uniform azimuthal distribution (less directional artifacts)

    Returns a score in [0, 1] where higher = more diffusion-like.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gray = cv2.resize(gray, (512, 512))

    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    power = np.abs(fshift) ** 2

    h, w = power.shape
    cy, cx = h // 2, w // 2

    Y, X = np.ogrid[:h, :w]
    r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
    max_r = min(cy, cx)

    # Compute radial power spectrum
    radial_power = np.zeros(max_r)
    for i in range(max_r):
        mask = r == i
        if mask.any():
            radial_power[i] = power[mask].mean()

    # Avoid log of zero
    radial_power = np.maximum(radial_power, 1e-10)
    log_power = np.log10(radial_power)

    # Define frequency bands
    low_end = max_r // 10       # ~10% radius
    mid_start = max_r // 4      # ~25% radius
    mid_end = max_r // 2        # ~50% radius
    high_start = int(max_r * 0.7)  # ~70% radius
    high_end = max_r - 5

    if high_end <= high_start or mid_end <= mid_start:
        return 0.5

    low_power = log_power[5:low_end].mean() if low_end > 5 else 0
    mid_power = log_power[mid_start:mid_end].mean()
    high_power = log_power[high_start:high_end].mean()

    # Diffusion signature: mid-frequency bump relative to smooth roll-off
    # Compute expected mid-power from linear interpolation of low→high
    if low_power > high_power:
        expected_mid = low_power + (high_power - low_power) * 0.4
        mid_excess = mid_power - expected_mid
    else:
        mid_excess = 0.0

    # Also check high-frequency roll-off smoothness
    # Diffusion models have smoother roll-off than GANs
    if high_end - mid_end > 10:
        rolloff_region = log_power[mid_end:high_end]
        # Fit linear trend
        x_vals = np.arange(len(rolloff_region))
        if len(x_vals) > 2:
            coeffs = np.polyfit(x_vals, rolloff_region, 1)
            residuals = rolloff_region - np.polyval(coeffs, x_vals)
            rolloff_smoothness = 1.0 / (1.0 + np.std(residuals))
        else:
            rolloff_smoothness = 0.5
    else:
        rolloff_smoothness = 0.5

    # Combine: mid-frequency excess + smooth roll-off → diffusion-like
    mid_score = float(np.clip(mid_excess / 0.5, 0.0, 1.0))
    smooth_score = float(np.clip((rolloff_smoothness - 0.3) / 0.5, 0.0, 1.0))

    return 0.6 * mid_score + 0.4 * smooth_score


# ── 3. CLIP zero-shot with diffusion-specific prompts ────────────

def _clip_diffusion_score(img_bgr: np.ndarray) -> float:
    """Use CLIP zero-shot to detect diffusion-generated imagery.

    Uses prompts specifically targeting diffusion model outputs
    (Stable Diffusion, MidJourney, DALL-E aesthetics).
    """
    from PIL import Image

    try:
        from src.layer2_artifact.gan_detector import _load_clip
    except ImportError:
        return 0.5

    model, preprocess, tokenizer = _load_clip()

    real_prompts = [
        "a real photograph from a digital camera",
        "a genuine unprocessed photo",
        "a natural photograph with camera noise",
    ]
    diffusion_prompts = [
        "an image generated by Stable Diffusion",
        "an AI art image created by a diffusion model",
        "a synthetic image with an overly smooth airbrushed look",
        "a computer-generated image with perfect lighting",
    ]

    import torch

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)
    image_tensor = preprocess(pil_img).unsqueeze(0)

    real_tokens = tokenizer(real_prompts)
    diff_tokens = tokenizer(diffusion_prompts)

    with torch.no_grad():
        image_features = model.encode_image(image_tensor)
        real_text_features = model.encode_text(real_tokens)
        diff_text_features = model.encode_text(diff_tokens)

        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        real_text_features = real_text_features / real_text_features.norm(dim=-1, keepdim=True)
        diff_text_features = diff_text_features / diff_text_features.norm(dim=-1, keepdim=True)

        real_sim = (image_features @ real_text_features.T).mean().item()
        diff_sim = (image_features @ diff_text_features.T).mean().item()

    temperature = 100.0
    real_logit = real_sim * temperature
    diff_logit = diff_sim * temperature

    max_logit = max(real_logit, diff_logit)
    exp_real = np.exp(real_logit - max_logit)
    exp_diff = np.exp(diff_logit - max_logit)
    diff_prob = exp_diff / (exp_real + exp_diff)

    return float(diff_prob)


# ── Public API ───────────────────────────────────────────────────

def detect_diffusion(img_bgr: np.ndarray) -> dict:
    """Detect diffusion-model-generated images.

    Returns:
      diffusion_score – float [0, 1] (higher = more likely diffusion-generated)
      vae_grid_score  – VAE 8×8 block artifact score
      frequency_score – mid-frequency pattern score
      clip_score      – CLIP zero-shot diffusion detection
      method          – description of methods used
    """
    vae_score = _vae_grid_score(img_bgr)
    freq_score = _diffusion_frequency_score(img_bgr)

    try:
        clip_score = _clip_diffusion_score(img_bgr)
        # CLIP available — lean heavily on CLIP since VAE grid and
        # frequency heuristics are noisy (JPEG 8×8 blocks cause FPs)
        final = 0.55 * clip_score + 0.25 * vae_score + 0.20 * freq_score
        method = "clip_diffusion+vae_grid+frequency"
    except Exception:
        # CLIP unavailable — algorithmic only
        clip_score = None
        final = 0.55 * vae_score + 0.45 * freq_score
        method = "vae_grid+frequency"

    return {
        "diffusion_score": round(float(final), 4),
        "vae_grid_score": round(float(vae_score), 4),
        "frequency_score": round(float(freq_score), 4),
        "clip_score": round(float(clip_score), 4) if clip_score is not None else None,
        "method": method,
    }
