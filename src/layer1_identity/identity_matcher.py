"""Match a face embedding against the enrolled celebrity database."""

from __future__ import annotations

import numpy as np

from src.database.db import Database


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors (assumes pre-normalised)."""
    return float(np.dot(a, b))


def match_celebrity(
    embedding: np.ndarray,
    db: Database,
    threshold: float = 0.4,
) -> dict | None:
    """Find the best celebrity match for the given embedding.

    Returns a dict with {name, similarity} if above threshold, else None.
    """
    celebrities = db.get_all_celebrities()
    if not celebrities:
        return None

    best_name: str | None = None
    best_sim = -1.0

    for celeb in celebrities:
        sim = cosine_similarity(embedding, celeb["embedding"])
        if sim > best_sim:
            best_sim = sim
            best_name = celeb["name"]

    if best_sim >= threshold and best_name is not None:
        return {"name": best_name, "similarity": round(best_sim, 4)}
    return None
