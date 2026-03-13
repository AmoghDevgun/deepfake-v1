"""Layer 2 — AI artifact detection orchestrator.

Combines four specialised sub-detectors:

  0. Pretrained model  — HuggingFace deepfake classifier (trained on FF++/Celeb-DF/DFDC)
  1. GAN detector      — CLIP ViT-L/14 zero-shot + optional linear probe
  2. Diffusion detector — VAE grid artifacts, frequency analysis, CLIP prompts
  3. Faceswap detector  — Xception + blending/color/resolution checks

The pretrained model is the primary signal (actually trained on real
vs fake data).  The other detectors provide supplementary evidence.
"""

from __future__ import annotations

import numpy as np


def detect_artifacts(
    img_bgr: np.ndarray,
    face_bbox: list[float] | None = None,
    pretrained_model_id: str | list[str] | None = None,
    gan_probe_weights: str | None = None,
    xception_weights_path: str | None = None,
) -> dict:
    """Run all Layer 2 sub-detectors and fuse results.

    Parameters
    ----------
    img_bgr              : input image in BGR
    face_bbox            : [x1, y1, x2, y2] from Layer 1 (enables faceswap)
    pretrained_model_id  : HuggingFace model ID or list of model IDs
    gan_probe_weights    : path to CLIP linear probe weights (optional)
    xception_weights_path: path to Xception fine-tuned weights (optional)

    Returns
    -------
    dict with:
      fake_probability    – overall score [0, 1]
      pretrained_score    – pretrained model score (None if not configured)
      gan_score           – GAN detection score
      diffusion_score     – diffusion detection score
      faceswap_score      – faceswap score (None if no face bbox)
      pretrained_details  – pretrained model info
      gan_details         – per-method GAN breakdown
      diffusion_details   – per-method diffusion breakdown
      faceswap_details    – per-method faceswap breakdown (if applicable)
      method              – description of active methods
    """
    methods: list[str] = []

    # ── 0. Pretrained deepfake detector (primary signal) ─────────
    pretrained_score: float | None = None
    pretrained_details: dict | None = None

    model_ids: list[str] = []
    if isinstance(pretrained_model_id, str):
        model_ids = [pretrained_model_id]
    elif isinstance(pretrained_model_id, list):
        model_ids = [m for m in pretrained_model_id if isinstance(m, str) and m.strip()]

    if model_ids:
        from src.layer2_artifact.pretrained_detector import detect_pretrained

        scores: list[float] = []
        per_model: list[dict] = []
        errors: list[dict] = []
        for model_id in model_ids:
            try:
                pt_result = detect_pretrained(
                    img_bgr, model_id=model_id, face_bbox=face_bbox
                )
                scores.append(float(pt_result["pretrained_score"]))
                per_model.append({
                    "model_id": model_id,
                    "pretrained_score": pt_result["pretrained_score"],
                    "method": pt_result.get("method", "pretrained_hf"),
                })
            except Exception as exc:
                errors.append({"model_id": model_id, "error": str(exc)})

        if scores:
            pretrained_score = float(sum(scores) / len(scores))
            pretrained_details = {
                "ensemble_method": "mean",
                "num_models": len(scores),
                "models": per_model,
            }
            if errors:
                pretrained_details["errors"] = errors
            methods.append(f"pretrained_hf_ensemble(n={len(scores)})")
        elif errors:
            # Model download failed or not available — fall through
            pretrained_details = {"errors": errors}

    # ── 1. GAN detection ─────────────────────────────────────────
    from src.layer2_artifact.gan_detector import detect_gan

    gan_result = detect_gan(img_bgr, probe_weights_path=gan_probe_weights)
    gan_score = gan_result["gan_score"]
    methods.append(f"gan({gan_result['method']})")

    # ── 2. Diffusion detection ───────────────────────────────────
    from src.layer2_artifact.diffusion_detector import detect_diffusion

    diff_result = detect_diffusion(img_bgr)
    diffusion_score = diff_result["diffusion_score"]
    methods.append(f"diffusion({diff_result['method']})")

    # ── 3. Faceswap detection (if face bbox available) ───────────
    faceswap_score: float | None = None
    faceswap_details: dict | None = None

    if face_bbox is not None:
        from src.layer2_artifact.faceswap_detector import detect_faceswap

        fs_result = detect_faceswap(
            img_bgr, face_bbox, xception_weights_path=xception_weights_path
        )
        faceswap_score = fs_result["faceswap_score"]
        faceswap_details = {
            k: v
            for k, v in fs_result.items()
            if k not in ("faceswap_score", "method")
        }
        methods.append(f"faceswap({fs_result['method']})")

    # ── Fusion (consensus-based) ───────────────────────────────────
    supp_scores = [gan_score, diffusion_score]
    if faceswap_score is not None:
        supp_scores.append(faceswap_score)
    supp_max = max(supp_scores)

    if pretrained_score is not None:
        # Check if supplementary detectors agree with pretrained.
        # "agree" = supplementary max is also above 0.5 (suspicious).
        supp_agrees = supp_max >= 0.5

        if supp_agrees:
            # Consensus: pretrained + supplementary both say fake → trust it
            final = 0.60 * pretrained_score + 0.40 * supp_max
        else:
            # Disagreement: pretrained says fake but supplementary says real.
            if pretrained_score >= 0.8:
                # Overwhelming confidence from pretrained models. 
                # Trust the pretrained models mostly, but allow some dampening.
                final = 0.80 * pretrained_score + 0.20 * supp_max
            elif pretrained_score >= 0.6:
                # Moderate confidence from pretrained models. 
                # Give equal weight to both.
                final = 0.60 * pretrained_score + 0.40 * supp_max
            else:
                # Low confidence from pretrained models.
                # Heuristics strongly suggest real, so average heavily towards supp.
                final = 0.40 * pretrained_score + 0.60 * supp_max
    else:
        # No pretrained model — fall back to max of supplementary
        final = float(supp_max)

    result: dict = {
        "fake_probability": round(float(final), 4),
        "pretrained_score": round(pretrained_score, 4) if pretrained_score is not None else None,
        "gan_score": round(gan_score, 4),
        "diffusion_score": round(diffusion_score, 4),
        "faceswap_score": round(faceswap_score, 4) if faceswap_score is not None else None,
        "gan_details": {
            k: v for k, v in gan_result.items() if k not in ("gan_score", "method")
        },
        "diffusion_details": {
            k: v for k, v in diff_result.items() if k not in ("diffusion_score", "method")
        },
        "method": " | ".join(methods),
    }
    if pretrained_details:
        result["pretrained_details"] = pretrained_details
    if faceswap_details:
        result["faceswap_details"] = faceswap_details

    return result
