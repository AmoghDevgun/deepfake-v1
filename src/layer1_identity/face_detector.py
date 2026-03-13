"""Face detection using InsightFace RetinaFace."""

from __future__ import annotations

import numpy as np

_app = None


def _get_app(model_name: str = "buffalo_l", det_size: tuple[int, int] = (640, 640)):
    """Lazy-load the InsightFace FaceAnalysis app (downloads models on first call)."""
    global _app
    if _app is None:
        from insightface.app import FaceAnalysis

        _app = FaceAnalysis(
            name=model_name,
            providers=["CPUExecutionProvider"],
        )
        _app.prepare(ctx_id=-1, det_size=det_size)
    return _app


def detect_faces(
    img_bgr: np.ndarray,
    model_name: str = "buffalo_l",
    det_size: tuple[int, int] = (640, 640),
) -> list[dict]:
    """Detect faces in a BGR image.

    Returns a list of dicts, each containing:
      - bbox: [x1, y1, x2, y2]
      - score: detection confidence
      - embedding: 512-d ArcFace embedding (normalised)
      - aligned: aligned face crop (112×112 RGB ndarray)
    """
    app = _get_app(model_name, det_size)
    faces = app.get(img_bgr)

    results = []
    for face in faces:
        results.append(
            {
                "bbox": face.bbox.tolist(),
                "score": float(face.det_score),
                "embedding": face.normed_embedding,  # already unit-normalised
                "aligned": getattr(face, "aligned", None),
            }
        )
    # sort by detection confidence descending
    results.sort(key=lambda f: f["score"], reverse=True)
    return results
