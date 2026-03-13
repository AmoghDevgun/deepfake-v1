"""ArcFace embedding extraction via InsightFace.

InsightFace's FaceAnalysis already returns normalised 512-d embeddings
as part of face detection.  This module provides convenience wrappers
for working with raw embeddings.
"""

from __future__ import annotations

import numpy as np


def normalise(embedding: np.ndarray) -> np.ndarray:
    """L2-normalise an embedding vector."""
    norm = np.linalg.norm(embedding)
    if norm < 1e-10:
        return embedding
    return embedding / norm


def average_embeddings(embeddings: list[np.ndarray]) -> np.ndarray:
    """Compute the normalised average of multiple embeddings.

    Useful when enrolling a celebrity from several reference photos.
    """
    if not embeddings:
        raise ValueError("Need at least one embedding to average")
    stacked = np.stack(embeddings, axis=0)
    mean = stacked.mean(axis=0)
    return normalise(mean)
