"""Enroll celebrities and cameras into the database."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.database.db import Database
from src.layer1_identity.face_detector import detect_faces
from src.layer1_identity.face_encoder import average_embeddings
from src.utils.image_utils import load_image


def enroll_celebrity(
    name: str,
    image_paths: list[str | Path],
    db: Database,
    model_name: str = "buffalo_l",
    det_size: tuple[int, int] = (640, 640),
) -> dict:
    """Enroll a celebrity from one or more reference images.

    Detects the most prominent face in each image, averages the
    embeddings, and stores the result in the database.

    Returns {name, num_images, embedding_dim, db_id}.
    Raises ValueError if no face is found in any image.
    """
    embeddings: list[np.ndarray] = []

    for path in image_paths:
        img = load_image(path)
        faces = detect_faces(img, model_name=model_name, det_size=det_size)
        if not faces:
            raise ValueError(f"No face detected in {path}")
        # take the highest-confidence face
        embeddings.append(faces[0]["embedding"])

    avg = average_embeddings(embeddings)
    db_id = db.add_celebrity(name, avg)

    return {
        "name": name,
        "num_images": len(image_paths),
        "embedding_dim": avg.shape[0],
        "db_id": db_id,
    }
