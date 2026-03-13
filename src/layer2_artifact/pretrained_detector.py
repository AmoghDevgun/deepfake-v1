"""Pretrained deepfake detection using HuggingFace models.

Uses published deepfake detection models that have been fine-tuned on
large-scale face forensics datasets (FaceForensics++, Celeb-DF, DFDC,
etc.).  These models have seen millions of real-vs-fake face images
and provide much more reliable detection than zero-shot heuristics.

Supports any HuggingFace ``image-classification`` model — configure
the model ID in config.yaml and weights download automatically on
first run.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

_models: dict = {}
_processors: dict = {}
_fake_label_indices: dict = {}
_device = "cpu"


def _find_fake_index(id2label: dict) -> int:
    """Auto-detect which class index corresponds to 'fake'."""
    fake_keywords = {"fake", "deepfake", "manipulated", "synthetic", "generated"}
    for idx, label in id2label.items():
        if any(kw in label.lower() for kw in fake_keywords):
            return int(idx)
    # If not found by keyword, assume index 1 is fake (common convention)
    return 1


def _load_processor(model_id: str):
    """Load a processor with fallbacks for legacy ViTFeatureExtractor repos."""
    from transformers import (
        AutoConfig,
        AutoImageProcessor,
        AutoFeatureExtractor,
        AutoProcessor,
        ViTImageProcessor,
    )

    # 1) Preferred: AutoImageProcessor
    try:
        return AutoImageProcessor.from_pretrained(model_id)
    except Exception:
        pass

    # 2) Legacy: AutoFeatureExtractor (handles ViTFeatureExtractor)
    try:
        return AutoFeatureExtractor.from_pretrained(model_id)
    except Exception:
        pass

    # 3) Generic: AutoProcessor
    try:
        return AutoProcessor.from_pretrained(model_id)
    except Exception:
        pass

    # 4) Fallback: derive from base model if present
    try:
        cfg = AutoConfig.from_pretrained(model_id)
        base_name = getattr(cfg, "_name_or_path", None)
        if base_name and base_name != model_id:
            try:
                return AutoImageProcessor.from_pretrained(base_name)
            except Exception:
                try:
                    return AutoFeatureExtractor.from_pretrained(base_name)
                except Exception:
                    return ViTImageProcessor.from_pretrained(base_name)
    except Exception:
        pass

    # 5) Last resort: default ViT processor (common for Celeb-DF ViT models)
    try:
        return ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load image processor for model '{model_id}'."
        ) from exc


def _load_model(model_id: str):
    """Lazy-load a HuggingFace image-classification model."""
    global _models, _processors, _fake_label_indices

    if model_id not in _models:
        from transformers import AutoModelForImageClassification
        import torch

        processor = _load_processor(model_id)
        model = AutoModelForImageClassification.from_pretrained(model_id)
        model.eval()
        model.to(_device)

        # Figure out which output class means "fake"
        id2label = model.config.id2label
        fake_idx = _find_fake_index(id2label)
        
        # HACK: The buildborderless/CommunityForensics-DeepfakeDet-ViT processor
        # is improperly configured with 440x440 on HuggingFace Hub, which causes
        # a shape mismatch crash since the PyTorch model expects 384x384.
        if model_id == "buildborderless/CommunityForensics-DeepfakeDet-ViT":
            if hasattr(processor, "size") and isinstance(processor.size, dict):
                processor.size["height"] = 384
                processor.size["width"] = 384
            elif hasattr(processor, "crop_size") and isinstance(processor.crop_size, dict):
                processor.crop_size["height"] = 384
                processor.crop_size["width"] = 384
        
        _models[model_id] = model
        _processors[model_id] = processor
        _fake_label_indices[model_id] = fake_idx

    return _models[model_id], _processors[model_id], _fake_label_indices[model_id]


def detect_pretrained(
    img_bgr: np.ndarray,
    model_id: str,
    face_bbox: list[float] | None = None,
) -> dict:
    """Run a pretrained deepfake detection model.

    Parameters
    ----------
    img_bgr   : input image in BGR
    model_id  : HuggingFace model ID (e.g. "dima806/deepfake_vs_real_image_detection")
    face_bbox : optional [x1, y1, x2, y2] — if provided, runs on face crop

    Returns
    -------
    dict with:
      pretrained_score — float [0, 1] (probability of fake)
      model_id         — which model was used
      method           — description
    """
    import torch

    model, processor, fake_idx = _load_model(model_id)

    # If face bbox provided, crop to face region (deepfake models
    # typically work best on face crops)
    if face_bbox is not None:
        h, w = img_bgr.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in face_bbox]
        # Add 20% margin around the face
        fw, fh = x2 - x1, y2 - y1
        margin = 0.2
        x1 = max(0, int(x1 - fw * margin))
        y1 = max(0, int(y1 - fh * margin))
        x2 = min(w, int(x2 + fw * margin))
        y2 = min(h, int(y2 + fh * margin))
        if (x2 - x1) > 30 and (y2 - y1) > 30:
            img_bgr = img_bgr[y1:y2, x1:x2]

    # Convert BGR → RGB for HuggingFace processor
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    from PIL import Image
    pil_img = Image.fromarray(img_rgb)

    inputs = processor(images=pil_img, return_tensors="pt")
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1)
        fake_prob = float(probs[0, fake_idx].item())

    return {
        "pretrained_score": round(fake_prob, 4),
        "model_id": model_id,
        "method": "pretrained_hf",
    }
