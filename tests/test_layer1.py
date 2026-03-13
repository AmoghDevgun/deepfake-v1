"""Tests for Layer 1 — Identity detection."""

from __future__ import annotations

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.database.db import Database
from src.layer1_identity.face_encoder import average_embeddings, normalise
from src.layer1_identity.identity_matcher import cosine_similarity, match_celebrity


# ── face_encoder ─────────────────────────────────────────────────


def test_normalise_unit_vector():
    v = np.array([3.0, 4.0], dtype=np.float32)
    n = normalise(v)
    assert abs(np.linalg.norm(n) - 1.0) < 1e-5


def test_normalise_zero_vector():
    v = np.zeros(3, dtype=np.float32)
    n = normalise(v)
    np.testing.assert_array_equal(n, v)


def test_average_embeddings_single():
    e = np.random.randn(512).astype(np.float32)
    avg = average_embeddings([e])
    assert abs(np.linalg.norm(avg) - 1.0) < 1e-5


def test_average_embeddings_multiple():
    e1 = normalise(np.random.randn(512).astype(np.float32))
    e2 = normalise(np.random.randn(512).astype(np.float32))
    avg = average_embeddings([e1, e2])
    assert avg.shape == (512,)
    assert abs(np.linalg.norm(avg) - 1.0) < 1e-5


def test_average_embeddings_empty():
    with pytest.raises(ValueError):
        average_embeddings([])


# ── identity_matcher ─────────────────────────────────────────────


def test_cosine_similarity_identical():
    v = normalise(np.random.randn(512).astype(np.float32))
    assert cosine_similarity(v, v) == pytest.approx(1.0, abs=1e-5)


def test_cosine_similarity_orthogonal():
    a = np.zeros(512, dtype=np.float32)
    b = np.zeros(512, dtype=np.float32)
    a[0] = 1.0
    b[1] = 1.0
    assert cosine_similarity(a, b) == pytest.approx(0.0, abs=1e-5)


def test_match_celebrity_found():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        db = Database(tmp.name)
        emb = normalise(np.random.randn(512).astype(np.float32))
        db.add_celebrity("TestCeleb", emb)

        result = match_celebrity(emb, db, threshold=0.4)
        assert result is not None
        assert result["name"] == "TestCeleb"
        assert result["similarity"] > 0.99
        db.close()


def test_match_celebrity_not_found():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        db = Database(tmp.name)
        emb = normalise(np.random.randn(512).astype(np.float32))
        db.add_celebrity("TestCeleb", emb)

        # Query with a very different vector
        query = normalise(np.random.randn(512).astype(np.float32))
        # Force orthogonality
        query = normalise(query - np.dot(query, emb) * emb)
        result = match_celebrity(query, db, threshold=0.4)
        assert result is None
        db.close()


def test_match_celebrity_empty_db():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        db = Database(tmp.name)
        query = normalise(np.random.randn(512).astype(np.float32))
        result = match_celebrity(query, db, threshold=0.4)
        assert result is None
        db.close()
