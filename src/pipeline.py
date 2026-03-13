"""Detection pipeline — orchestrates all three layers and fuses scores."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.database.db import Database
from src.utils.image_utils import load_image
from src.utils.reporting import build_report


def _load_config(config_path: str | Path) -> dict:
    p = Path(config_path)
    if p.exists():
        with open(p) as f:
            return yaml.safe_load(f) or {}
    return {}


def _verdict(score: float, thresholds: dict) -> str:
    if score >= thresholds.get("deepfake", 0.7):
        return "LIKELY DEEPFAKE"
    if score >= thresholds.get("suspicious", 0.4):
        return "SUSPICIOUS"
    return "LIKELY AUTHENTIC"


class DetectionPipeline:
    """Run the 3-layer detection pipeline on a single image."""

    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        db_path: str | Path | None = None,
        layers: set[int] | None = None,
    ) -> None:
        self.cfg = _load_config(config_path)
        _db_path = db_path or self.cfg.get("database", {}).get("path", "deepfake_detector.db")
        self.db = Database(_db_path)
        # Which layers to run (default: all)
        self.layers = layers or {1, 2, 3}

    # ── Layer runners ────────────────────────────────────────────

    def _run_layer1(self, img, cfg_l1: dict) -> dict[str, Any]:
        from src.layer1_identity.face_detector import detect_faces
        from src.layer1_identity.identity_matcher import match_celebrity

        model_name = cfg_l1.get("model_name", "buffalo_l")
        det_size = tuple(cfg_l1.get("det_size", [640, 640]))
        threshold = cfg_l1.get("similarity_threshold", 0.4)

        faces = detect_faces(img, model_name=model_name, det_size=det_size)
        if not faces:
            return {
                "status": "no_face_detected",
                "celebrity_match": None,
                "face_bbox": None,
                "score": 0.0,
            }

        # Use the top-confidence face
        best_face = faces[0]
        match = match_celebrity(best_face["embedding"], self.db, threshold=threshold)

        if match:
            return {
                "status": "celebrity_detected",
                "celebrity_match": match["name"],
                "similarity": match["similarity"],
                "num_faces": len(faces),
                "face_bbox": best_face["bbox"],
                "score": match["similarity"],
            }
        else:
            return {
                "status": "unknown_identity",
                "celebrity_match": None,
                "num_faces": len(faces),
                "face_bbox": best_face["bbox"],
                "score": 0.0,
            }

    def _run_layer2(
        self, img, cfg_l2: dict, face_bbox: list[float] | None = None
    ) -> dict[str, Any]:
        from src.layer2_artifact.artifact_detector import detect_artifacts

        result = detect_artifacts(
            img,
            face_bbox=face_bbox,
            pretrained_model_id=cfg_l2.get("pretrained_model_id"),
            gan_probe_weights=cfg_l2.get("gan_probe_weights"),
            xception_weights_path=cfg_l2.get("xception_weights_path"),
        )
        out: dict[str, Any] = {
            "fake_probability": result["fake_probability"],
            "gan_score": result["gan_score"],
            "diffusion_score": result["diffusion_score"],
            "method": result["method"],
            "score": result["fake_probability"],
        }
        if result.get("pretrained_score") is not None:
            out["pretrained_score"] = result["pretrained_score"]
        if result.get("faceswap_score") is not None:
            out["faceswap_score"] = result["faceswap_score"]
        if result.get("pretrained_details"):
            out["pretrained_details"] = result["pretrained_details"]
        if result.get("gan_details"):
            out["gan_details"] = result["gan_details"]
        if result.get("diffusion_details"):
            out["diffusion_details"] = result["diffusion_details"]
        if result.get("faceswap_details"):
            out["faceswap_details"] = result["faceswap_details"]
        return out

    def _run_layer3(self, img, cfg_l3: dict) -> dict[str, Any]:
        from src.layer3_prnu.prnu_analyzer import analyse_prnu

        cameras = self.db.get_all_cameras() or None
        result = analyse_prnu(
            img,
            camera_fingerprints=cameras,
            wavelet=cfg_l3.get("wavelet", "db4"),
            levels=cfg_l3.get("levels", 4),
            pce_threshold=cfg_l3.get("pce_threshold", 60.0),
            min_dimension=cfg_l3.get("min_dimension", 256),
        )
        # Invert: PRNU returns authenticity_score (1=real), we need
        # fakeness score (1=fake) for consistent fusion.
        prnu_fake = 1.0 - result["authenticity_score"]
        result["score"] = round(prnu_fake, 4)
        return result

    # ── Fusion ───────────────────────────────────────────────────

    def _fuse(self, layer_results: dict[str, dict], fusion_cfg: dict) -> float:
        """Fuse layer scores into a single fakeness score.

        Layer 1 (identity) is a **context gate**, not a fakeness signal:
        it tells us WHO is in the image but not whether the image is fake.
        Only Layer 2 (artifacts) and Layer 3 (PRNU) contribute numerically.
        """
        weights_cfg = fusion_cfg.get("weights", {"artifact": 0.7, "prnu": 0.3})

        total_weight = 0.0
        weighted_sum = 0.0

        # Layer 2 — artifact detection
        l2 = layer_results.get("layer2_artifact")
        if l2 and l2.get("score") is not None:
            w = weights_cfg.get("artifact", 0.7)
            total_weight += w
            weighted_sum += w * l2["score"]

        # Layer 3 — PRNU authenticity (only contribute if cameras are enrolled
        # and it produced a meaningful score, not a neutral 0.5 placeholder)
        l3 = layer_results.get("layer3_prnu")
        if l3 and l3.get("score") is not None and l3.get("pce_best") is not None:
            w = weights_cfg.get("prnu", 0.3)
            total_weight += w
            weighted_sum += w * l3["score"]

        if total_weight < 1e-6:
            return 0.0
        return weighted_sum / total_weight

    # ── Public API ───────────────────────────────────────────────

    def analyse(self, image_path: str | Path) -> dict:
        """Run the full pipeline on *image_path* and return a report dict."""
        img = load_image(image_path)
        layer_results: dict[str, dict] = {}

        cfg_l1 = self.cfg.get("layer1_identity", {})
        cfg_l2 = self.cfg.get("layer2_artifact", {})
        cfg_l3 = self.cfg.get("layer3_prnu", {})
        fusion_cfg = self.cfg.get("fusion", {})

        if 1 in self.layers:
            try:
                layer_results["layer1_identity"] = self._run_layer1(img, cfg_l1)
            except Exception as exc:
                layer_results["layer1_identity"] = {"status": "error", "error": str(exc), "score": 0.0}

        # Extract face bbox from Layer 1 (if it ran) to pass to Layer 2
        face_bbox = None
        l1 = layer_results.get("layer1_identity")
        if l1 and l1.get("face_bbox"):
            face_bbox = l1["face_bbox"]

        if 2 in self.layers:
            try:
                layer_results["layer2_artifact"] = self._run_layer2(
                    img, cfg_l2, face_bbox=face_bbox
                )
            except Exception as exc:
                layer_results["layer2_artifact"] = {"status": "error", "error": str(exc), "score": 0.0}

        if 3 in self.layers:
            try:
                layer_results["layer3_prnu"] = self._run_layer3(img, cfg_l3)
            except Exception as exc:
                layer_results["layer3_prnu"] = {"status": "error", "error": str(exc), "score": 0.0}

        thresholds = fusion_cfg.get("thresholds", {"deepfake": 0.7, "suspicious": 0.4})
        final_score = self._fuse(layer_results, fusion_cfg)
        verdict = _verdict(final_score, thresholds)

        # Strip internal keys from output — they were only for fusion/internal routing
        clean_layers: dict[str, Any] = {}
        internal_keys = {"score", "face_bbox"}
        for k, v in layer_results.items():
            clean = {ik: iv for ik, iv in v.items() if ik not in internal_keys}
            clean_layers[k] = clean

        report = build_report(str(image_path), clean_layers, final_score, verdict)

        # Add explainability findings
        from src.utils.explainability import explain
        report["findings"] = explain(report)

        return report

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "DetectionPipeline":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
