"""Tests for Layer 2 — AI artifact detection (GAN / diffusion / faceswap)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.layer2_artifact.faceswap_detector import (
    blending_boundary_score,
    color_consistency_score,
    resolution_consistency_score,
)
from src.layer2_artifact.diffusion_detector import (
    _vae_grid_score,
    _diffusion_frequency_score,
)


def _make_random_image(h: int = 256, w: int = 256) -> np.ndarray:
    """Generate a random BGR image."""
    return np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)


# ── faceswap: blending boundary ─────────────────────────────────


def test_blending_boundary_score_range():
    img = _make_random_image(512, 512)
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = blending_boundary_score(img, bbox)
    assert 0.0 <= score <= 1.0


def test_blending_boundary_small_face():
    img = _make_random_image(256, 256)
    bbox = [100.0, 100.0, 120.0, 120.0]  # small face
    score = blending_boundary_score(img, bbox)
    assert 0.0 <= score <= 1.0


# ── faceswap: color consistency ──────────────────────────────────


def test_color_consistency_score_range():
    img = _make_random_image(512, 512)
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = color_consistency_score(img, bbox)
    assert 0.0 <= score <= 1.0


def test_color_consistency_uniform():
    """Uniform image should show low mismatch."""
    img = np.full((512, 512, 3), 128, dtype=np.uint8)
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = color_consistency_score(img, bbox)
    assert 0.0 <= score <= 0.5  # should be low (no mismatch)


def test_color_consistency_high_mismatch():
    """Image with different color inside/outside face should score high."""
    img = np.full((512, 512, 3), 50, dtype=np.uint8)   # dark background
    # bright face region
    img[150:350, 150:350] = 220
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = color_consistency_score(img, bbox)
    assert score > 0.3  # should detect the mismatch


# ── faceswap: resolution consistency ─────────────────────────────


def test_resolution_consistency_score_range():
    img = _make_random_image(512, 512)
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = resolution_consistency_score(img, bbox)
    assert 0.0 <= score <= 1.0


def test_resolution_consistency_blurred_face():
    """Face blurrier than background should be flagged."""
    img = _make_random_image(512, 512)
    # Blur only the face region
    face = img[150:350, 150:350]
    img[150:350, 150:350] = cv2.GaussianBlur(face, (31, 31), 10)
    bbox = [150.0, 150.0, 350.0, 350.0]
    score = resolution_consistency_score(img, bbox)
    assert score > 0.0  # should detect some mismatch


# ── diffusion: algorithmic sub-scores (no CLIP needed) ───────────


def test_vae_grid_score_range():
    img = _make_random_image(256, 256)
    score = _vae_grid_score(img)
    assert 0.0 <= score <= 1.0


def test_vae_grid_score_small_image():
    img = _make_random_image(32, 32)
    score = _vae_grid_score(img)
    assert score == 0.5  # too small for grid analysis


def test_diffusion_frequency_score_range():
    img = _make_random_image(256, 256)
    score = _diffusion_frequency_score(img)
    assert 0.0 <= score <= 1.0


def test_diffusion_frequency_uniform_image():
    """Uniform image — no frequency content."""
    img = np.full((256, 256, 3), 128, dtype=np.uint8)
    score = _diffusion_frequency_score(img)
    assert 0.0 <= score <= 1.0


# ── orchestrator (mock CLIP and pretrained to avoid downloads) ───

def _mock_gan(img, **kw):
    return {"gan_score": 0.3, "zero_shot_score": 0.3, "probe_score": None, "method": "mock"}

def _mock_diffusion(img):
    return {"diffusion_score": 0.2, "vae_grid_score": 0.1, "frequency_score": 0.15, "clip_score": None, "method": "mock"}

def _mock_pretrained(img, model_id, face_bbox=None):
    return {"pretrained_score": 0.15, "model_id": model_id, "method": "mock"}


def test_orchestrator_no_face(monkeypatch):
    """Without face_bbox, faceswap is skipped."""
    monkeypatch.setattr("src.layer2_artifact.gan_detector.detect_gan", _mock_gan)
    monkeypatch.setattr("src.layer2_artifact.diffusion_detector.detect_diffusion", _mock_diffusion)

    from src.layer2_artifact.artifact_detector import detect_artifacts
    img = _make_random_image(256, 256)
    result = detect_artifacts(img)
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert result["faceswap_score"] is None
    assert result["pretrained_score"] is None  # no model_id passed
    assert "gan_score" in result
    assert "diffusion_score" in result


def test_orchestrator_with_face(monkeypatch):
    """With face_bbox, faceswap should also run."""
    monkeypatch.setattr("src.layer2_artifact.gan_detector.detect_gan", _mock_gan)
    monkeypatch.setattr("src.layer2_artifact.diffusion_detector.detect_diffusion", _mock_diffusion)

    from src.layer2_artifact.artifact_detector import detect_artifacts
    img = _make_random_image(512, 512)
    bbox = [150.0, 150.0, 350.0, 350.0]
    result = detect_artifacts(img, face_bbox=bbox)
    assert 0.0 <= result["fake_probability"] <= 1.0
    assert result["faceswap_score"] is not None
    assert "faceswap_details" in result


def test_orchestrator_with_pretrained(monkeypatch):
    """With pretrained model, it should dominate the fusion."""
    monkeypatch.setattr("src.layer2_artifact.gan_detector.detect_gan", _mock_gan)
    monkeypatch.setattr("src.layer2_artifact.diffusion_detector.detect_diffusion", _mock_diffusion)
    monkeypatch.setattr("src.layer2_artifact.pretrained_detector.detect_pretrained", _mock_pretrained)

    from src.layer2_artifact.artifact_detector import detect_artifacts
    img = _make_random_image(256, 256)
    result = detect_artifacts(img, pretrained_model_id="mock/model")
    assert result["pretrained_score"] == 0.15
    # Disagreement path: supp_max=0.3 < 0.5, so:
    # 0.40 * 0.15 + 0.60 * 0.3 = 0.06 + 0.18 = 0.24
    assert abs(result["fake_probability"] - 0.24) < 0.01
    assert "pretrained_details" in result
