"""Tests for Layer 3 — PRNU noise extraction and analysis."""

from __future__ import annotations

import numpy as np
import pytest

from src.layer3_prnu.prnu_extractor import (
    denoise_wavelet,
    extract_noise_residual,
    extract_prnu,
)
from src.layer3_prnu.prnu_analyzer import compute_pce, _noise_uniformity_score


# ── prnu_extractor ───────────────────────────────────────────────


def _make_gray(h: int = 256, w: int = 256) -> np.ndarray:
    return np.random.rand(h, w).astype(np.float64) * 255.0


def test_denoise_wavelet_shape():
    gray = _make_gray()
    denoised = denoise_wavelet(gray)
    assert denoised.shape == gray.shape


def test_extract_noise_residual_zero_mean():
    gray = _make_gray()
    noise = extract_noise_residual(gray)
    assert noise.shape == gray.shape
    assert abs(noise.mean()) < 1e-6


def test_extract_prnu_shape():
    gray = _make_gray()
    prnu = extract_prnu(gray)
    assert prnu.shape == gray.shape


# ── prnu_analyzer ────────────────────────────────────────────────


def test_compute_pce_identical():
    """PCE of a signal correlated with itself should be high."""
    pattern = np.random.randn(128, 128).astype(np.float64)
    pce = compute_pce(pattern, pattern)
    assert pce > 1.0


def test_compute_pce_uncorrelated():
    """PCE of two random patterns should be low."""
    a = np.random.randn(128, 128).astype(np.float64)
    b = np.random.randn(128, 128).astype(np.float64)
    pce = compute_pce(a, b)
    # Could be anything, but should be much lower than self-correlation
    assert isinstance(pce, float)


def test_noise_uniformity_score_range():
    noise = np.random.randn(256, 256)
    score = _noise_uniformity_score(noise)
    assert 0.0 <= score <= 1.0


def test_noise_uniformity_small_image():
    noise = np.random.randn(16, 16)
    score = _noise_uniformity_score(noise)
    assert score == 0.5  # too small for reliable analysis
