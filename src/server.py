"""Flask REST API server for the deepfake detection pipeline.

Endpoints
---------
GET  /health                       — liveness check
POST /api/detect                   — run deepfake detection on an image (all layers)
POST /enroll/celebrity             — enroll a celebrity from one or more images
POST /enroll/camera                — enroll a camera PRNU fingerprint
DELETE /celebrities/<name>         — remove an enrolled celebrity
GET  /celebrities                  — list all enrolled celebrities
GET  /cameras                      — list all enrolled cameras

All endpoints return JSON.  Images are accepted as multipart/form-data file
uploads (field name ``image`` or ``images`` for multi-file endpoints).
"""

from __future__ import annotations

import base64
import os
import sys
import tempfile
from pathlib import Path

# Allow running as `python src/server.py` from the project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
import yaml
from flask import Flask, jsonify, request

from src.database.db import Database
from src.pipeline import DetectionPipeline

# ── Config ───────────────────────────────────────────────────────────────────

_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _ROOT / "config.yaml"


def _load_cfg() -> dict:
    if _CONFIG_PATH.exists():
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f) or {}
    return {}


_CFG = _load_cfg()
_DB_PATH: str = _CFG.get("database", {}).get("path", "deepfake_detector.db")

# ── App ──────────────────────────────────────────────────────────────────────

app = Flask(__name__)

# ── Helpers ──────────────────────────────────────────────────────────────────

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


def _save_upload(file_storage) -> Path:
    """Save a Werkzeug FileStorage object to a temp file; return the path."""
    suffix = Path(file_storage.filename).suffix.lower() if file_storage.filename else ".jpg"
    if suffix not in _ALLOWED_EXTENSIONS:
        raise ValueError(f"Unsupported image format: {suffix!r}")
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    file_storage.save(tmp.name)
    tmp.close()
    return Path(tmp.name)


def _save_base64(data: str) -> Path:
    """Decode a base64 image string (with or without data-URI prefix) to a temp file."""
    # Strip optional data-URI header: "data:image/jpeg;base64,<data>"
    if "," in data:
        header, data = data.split(",", 1)
        # Derive extension from MIME type if present (e.g. "data:image/png;base64")
        mime = header.split(":")[1].split(";")[0] if ":" in header else "image/jpeg"
        ext = "." + mime.split("/")[1].split("+")[0]  # image/svg+xml → .svg
    else:
        ext = ".jpg"

    if ext not in _ALLOWED_EXTENSIONS:
        ext = ".jpg"

    try:
        raw = base64.b64decode(data)
    except Exception:
        raise ValueError("Invalid base64 image data")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
    tmp.write(raw)
    tmp.close()
    return Path(tmp.name)


def _json_error(message: str, status: int = 400):
    return jsonify({"error": message}), status


# ── Routes ───────────────────────────────────────────────────────────────────


@app.get("/health")
def health():
    """Liveness check."""
    return jsonify({"status": "ok"})


@app.post("/api/detect")
def detect():
    """Run deepfake detection on an image (all layers always run).

    Accepts two input formats:

    1. JSON with base64-encoded image
       Content-Type: application/json
       Body: {"image_base64": "<base64 string or data-URI>"}

    2. Multipart form upload
       Content-Type: multipart/form-data
       Fields: image (file)

    Returns the full pipeline report as JSON.
    """
    # ── Parse input ──────────────────────────────────────────────
    if request.is_json:
        body = request.get_json(silent=True) or {}
        b64 = body.get("image_base64", "")
        if not b64:
            return _json_error("Missing 'image_base64' field in JSON body")
        use_base64 = True
    else:
        if "image" not in request.files:
            return _json_error("Missing 'image' file field (or send JSON with 'image_base64')")
        use_base64 = False

    tmp_path: Path | None = None
    try:
        tmp_path = _save_base64(b64) if use_base64 else _save_upload(request.files["image"])
        with DetectionPipeline(
            config_path=_CONFIG_PATH,
            db_path=_DB_PATH,
            layers={1, 2, 3},
        ) as pipe:
            report = pipe.analyse(tmp_path)
        return jsonify(report)
    except FileNotFoundError as exc:
        return _json_error(str(exc), 404)
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        return _json_error(f"Detection failed: {exc}", 500)
    finally:
        if tmp_path and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


@app.post("/enroll/celebrity")
def enroll_celebrity():
    """Enroll a celebrity from one or more reference images.

    Form fields
    -----------
    name    : (required) celebrity name string
    images  : (required) one or more image files (use the same field name
              multiple times for multi-image upload)

    Returns
    -------
    JSON: {name, num_images, embedding_dim, db_id}
    """
    name = request.form.get("name", "").strip()
    if not name:
        return _json_error("Missing 'name' field")

    uploaded = request.files.getlist("images")
    if not uploaded:
        return _json_error("No 'images' files provided")

    tmp_paths: list[Path] = []
    try:
        for fs in uploaded:
            tmp_paths.append(_save_upload(fs))

        from src.layer1_identity.enrollment import enroll_celebrity as _enroll

        l1_cfg = _CFG.get("layer1_identity", {})
        with Database(_DB_PATH) as db:
            result = _enroll(
                name,
                [str(p) for p in tmp_paths],
                db,
                model_name=l1_cfg.get("model_name", "buffalo_l"),
                det_size=tuple(l1_cfg.get("det_size", [640, 640])),
            )
        return jsonify(result), 201
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        return _json_error(f"Enrollment failed: {exc}", 500)
    finally:
        for p in tmp_paths:
            if p.exists():
                p.unlink(missing_ok=True)


@app.post("/enroll/camera")
def enroll_camera():
    """Enroll a camera PRNU fingerprint from flat-field reference images.

    Form fields
    -----------
    camera_name : (required) camera identifier string
    images      : (required) one or more flat-field image files

    Returns
    -------
    JSON: {camera_name, num_images, fingerprint_shape, db_id}
    """
    camera_name = request.form.get("camera_name", "").strip()
    if not camera_name:
        return _json_error("Missing 'camera_name' field")

    uploaded = request.files.getlist("images")
    if not uploaded:
        return _json_error("No 'images' files provided")

    tmp_paths: list[Path] = []
    try:
        for fs in uploaded:
            tmp_paths.append(_save_upload(fs))

        from src.layer3_prnu.prnu_extractor import extract_prnu
        from src.utils.image_utils import load_image

        l3_cfg = _CFG.get("layer3_prnu", {})
        fingerprints: list[np.ndarray] = []
        for p in tmp_paths:
            img = load_image(p)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float64)
            fp = extract_prnu(
                gray,
                wavelet=l3_cfg.get("wavelet", "db4"),
                levels=l3_cfg.get("levels", 4),
            )
            fingerprints.append(fp)

        avg_fp = np.mean(np.stack(fingerprints), axis=0)

        with Database(_DB_PATH) as db:
            db_id = db.add_camera(camera_name, avg_fp)

        return jsonify(
            {
                "camera_name": camera_name,
                "num_images": len(fingerprints),
                "fingerprint_shape": list(avg_fp.shape),
                "db_id": db_id,
            }
        ), 201
    except ValueError as exc:
        return _json_error(str(exc), 400)
    except Exception as exc:
        return _json_error(f"Camera enrollment failed: {exc}", 500)
    finally:
        for p in tmp_paths:
            if p.exists():
                p.unlink(missing_ok=True)


@app.delete("/celebrities/<name>")
def remove_celebrity(name: str):
    """Remove an enrolled celebrity by name.

    Returns
    -------
    JSON: {deleted, name}
    """
    try:
        with Database(_DB_PATH) as db:
            deleted = db.delete_celebrity(name)
        if deleted:
            return jsonify({"deleted": deleted, "name": name})
        return _json_error(f"No celebrity named '{name}' found", 404)
    except Exception as exc:
        return _json_error(str(exc), 500)


@app.get("/celebrities")
def list_celebrities():
    """List all enrolled celebrities.

    Returns
    -------
    JSON: {celebrities: [{id, name, embedding_dim}]}
    """
    try:
        with Database(_DB_PATH) as db:
            celebs = db.get_all_celebrities()
        return jsonify(
            {
                "celebrities": [
                    {"id": c["id"], "name": c["name"], "embedding_dim": int(c["embedding"].shape[0])}
                    for c in celebs
                ]
            }
        )
    except Exception as exc:
        return _json_error(str(exc), 500)


@app.get("/cameras")
def list_cameras():
    """List all enrolled camera fingerprints.

    Returns
    -------
    JSON: {cameras: [{id, camera_name, fingerprint_shape}]}
    """
    try:
        with Database(_DB_PATH) as db:
            cams = db.get_all_cameras()
        return jsonify(
            {
                "cameras": [
                    {
                        "id": c["id"],
                        "camera_name": c["camera_name"],
                        "fingerprint_shape": list(c["fingerprint"].shape),
                    }
                    for c in cams
                ]
            }
        )
    except Exception as exc:
        return _json_error(str(exc), 500)


# ── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("DEBUG", "0") == "1"
    print(f"Starting deepfake detection API on {host}:{port}")
    app.run(host=host, port=port, debug=debug)
