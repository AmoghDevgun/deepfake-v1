"""Tests for the detection pipeline and database."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.database.db import Database
from src.utils.reporting import build_report, format_json, format_text


# ── Database ─────────────────────────────────────────────────────


def test_database_celebrity_roundtrip():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        with Database(tmp.name) as db:
            emb = np.random.randn(512).astype(np.float32)
            row_id = db.add_celebrity("Alice", emb)
            assert row_id >= 1

            celebs = db.get_all_celebrities()
            assert len(celebs) == 1
            assert celebs[0]["name"] == "Alice"
            np.testing.assert_allclose(celebs[0]["embedding"], emb, atol=1e-6)


def test_database_delete_celebrity():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        with Database(tmp.name) as db:
            emb = np.random.randn(512).astype(np.float32)
            db.add_celebrity("Bob", emb)
            deleted = db.delete_celebrity("Bob")
            assert deleted == 1
            assert db.get_all_celebrities() == []


def test_database_camera_roundtrip():
    with tempfile.NamedTemporaryFile(suffix=".db") as tmp:
        with Database(tmp.name) as db:
            fp = np.random.randn(480, 640).astype(np.float32)
            row_id = db.add_camera("Nikon D850", fp)
            assert row_id >= 1

            cams = db.get_all_cameras()
            assert len(cams) == 1
            assert cams[0]["camera_name"] == "Nikon D850"
            assert cams[0]["fingerprint"].shape == (480, 640)


# ── Reporting ────────────────────────────────────────────────────


def test_build_report():
    report = build_report(
        "test.jpg",
        {"layer2_artifact": {"fake_probability": 0.85, "method": "spectral"}},
        0.85,
        "LIKELY DEEPFAKE",
    )
    assert report["verdict"] == "LIKELY DEEPFAKE"
    assert report["final_score"] == 0.85


def test_format_text():
    report = build_report("test.jpg", {}, 0.3, "LIKELY AUTHENTIC")
    text = format_text(report)
    assert "LIKELY AUTHENTIC" in text
    assert "test.jpg" in text


def test_format_json():
    report = build_report("test.jpg", {}, 0.5, "SUSPICIOUS")
    j = format_json(report)
    assert '"verdict": "SUSPICIOUS"' in j
