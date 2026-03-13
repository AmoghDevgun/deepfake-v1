from __future__ import annotations

from pathlib import Path
import base64
import binascii
from io import BytesIO
import re
import uuid
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename
from PIL import Image

from src.pipeline import DetectionPipeline
from src.utils.reporting import format_text


UPLOAD_DIR = REPO_ROOT / "data" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
API_UPLOAD_DIR = REPO_ROOT / "data" / "api_uploads"
API_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

_DATA_URL_RE = re.compile(r"^data:image/(?P<fmt>[a-zA-Z0-9+.-]+);base64,(?P<data>.+)$")
_EXT_TO_FORMAT = {
    "jpg": "JPEG",
    "jpeg": "JPEG",
    "png": "PNG",
    "bmp": "BMP",
    "tiff": "TIFF",
    "webp": "WEBP",
}


def _normalize_base64(data: str) -> str:
    compact = re.sub(r"\s+", "", data.strip())
    pad = (-len(compact)) % 4
    if pad:
        compact += "=" * pad
    return compact


def _decode_base64_image(data: str) -> Image.Image:
    if data.startswith("data:"):
        match = _DATA_URL_RE.match(data)
        if not match:
            raise ValueError("Invalid data URL. Expected data:image/...;base64,...")
        data = match.group("data")

    normalized = _normalize_base64(data)
    try:
        raw = base64.b64decode(normalized, validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid base64 image data.") from exc

    try:
        img = Image.open(BytesIO(raw))
        img.verify()
        img = Image.open(BytesIO(raw))
    except Exception as exc:  # noqa: BLE001
        raise ValueError("Unable to decode image bytes.") from exc

    return img


def _save_pil_image(img: Image.Image, out_dir: Path) -> Path:
    fmt = (img.format or "PNG").lower()
    ext = fmt if fmt in _EXT_TO_FORMAT else "png"
    filename = f"api_{uuid.uuid4().hex}.{ext}"
    path = out_dir / filename

    save_format = _EXT_TO_FORMAT.get(ext, "PNG")
    if save_format == "JPEG" and img.mode not in {"RGB", "L"}:
        img = img.convert("RGB")
    img.save(path, format=save_format)
    return path


@app.route("/", methods=["GET", "POST"])
def index():
    report_text = None
    error = None
    filename = None

    if request.method == "POST":
        file = request.files.get("image")
        if not file or not file.filename:
            error = "Please choose an image file to analyze."
        else:
            filename = secure_filename(file.filename)
            if not filename:
                error = "Invalid filename. Please rename the file and try again."
            else:
                save_path = UPLOAD_DIR / filename
                file.save(save_path)

                try:
                    config_path = REPO_ROOT / "config.yaml"
                    with DetectionPipeline(config_path=config_path) as pipeline:
                        report = pipeline.analyse(save_path)
                    report["image"] = filename
                    report_text = format_text(report)
                except Exception as exc:
                    error = f"Detection failed: {exc}"

    return render_template("index.html", report_text=report_text, error=error, filename=filename)


@app.route("/api/detect", methods=["POST"])
def api_detect():
    if not request.is_json:
        return jsonify({"error": "Expected JSON body with image_base64."}), 400

    payload = request.get_json(silent=True) or {}
    image_b64 = payload.get("image_base64") or payload.get("image")
    if not image_b64:
        return jsonify({"error": "Missing image_base64 field."}), 400
    if not isinstance(image_b64, str):
        return jsonify({"error": "image_base64 must be a string."}), 400

    save_path = None
    try:
        img = _decode_base64_image(image_b64)
        save_path = _save_pil_image(img, API_UPLOAD_DIR)

        config_path = REPO_ROOT / "config.yaml"
        with DetectionPipeline(config_path=config_path) as pipeline:
            report = pipeline.analyse(save_path)
        report["image"] = save_path.name

        return jsonify(report)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:  # noqa: BLE001
        return jsonify({"error": f"Detection failed: {exc}"}), 500
    finally:
        if save_path and save_path.exists():
            save_path.unlink(missing_ok=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
