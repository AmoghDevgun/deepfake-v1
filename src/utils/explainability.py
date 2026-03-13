"""Explainability layer — produces human-readable findings from detection scores.

Analyses all sub-detector outputs and generates a prioritised list of
findings explaining exactly what was (or wasn't) detected and why.
"""

from __future__ import annotations

from typing import Any

# Score thresholds for generating findings
_HIGH = 0.65
_MEDIUM = 0.40
_LOW = 0.25


def _severity(score: float) -> str:
    if score >= _HIGH:
        return "HIGH"
    if score >= _MEDIUM:
        return "MEDIUM"
    return "LOW"


def _explain_identity(l1: dict) -> list[dict]:
    """Explain Layer 1 identity results."""
    findings: list[dict] = []
    status = l1.get("status")

    if status == "celebrity_detected":
        name = l1.get("celebrity_match", "unknown")
        sim = l1.get("similarity", 0)
        findings.append({
            "detector": "identity",
            "severity": "INFO",
            "finding": f"Face identified as {name} (similarity: {sim:.2f})",
            "detail": (
                "High similarity confirms identity match. "
                "If Layer 2 also flags artifacts, this suggests a targeted deepfake."
                if sim >= 0.6
                else "Moderate similarity — identity match is tentative."
            ),
        })
    elif status == "unknown_identity":
        findings.append({
            "detector": "identity",
            "severity": "INFO",
            "finding": "Face detected but does not match any enrolled celebrity",
            "detail": "The face is not in the database. Enroll the person to enable identity-based detection.",
        })
    elif status == "no_face_detected":
        findings.append({
            "detector": "identity",
            "severity": "INFO",
            "finding": "No face detected in the image",
            "detail": "Face-dependent detectors (faceswap, face-crop pretrained) were skipped.",
        })

    return findings


def _explain_artifacts(l2: dict) -> list[dict]:
    """Explain Layer 2 artifact detection results."""
    findings: list[dict] = []

    # ── Pretrained model ─────────────────────────────────────────
    pt = l2.get("pretrained_score")
    if pt is not None:
        if pt >= _HIGH:
            findings.append({
                "detector": "pretrained_model",
                "severity": _severity(pt),
                "score": pt,
                "finding": f"Pretrained deepfake classifier flagged image as fake ({pt:.0%} confidence)",
                "detail": "A neural network trained on 140K+ real/fake face images detected manipulation artifacts.",
            })
        elif pt >= _MEDIUM:
            findings.append({
                "detector": "pretrained_model",
                "severity": "MEDIUM",
                "score": pt,
                "finding": f"Pretrained classifier shows moderate suspicion ({pt:.0%})",
                "detail": "Some features resemble known deepfake patterns but confidence is not high.",
            })
        else:
            findings.append({
                "detector": "pretrained_model",
                "severity": "LOW",
                "score": pt,
                "finding": f"Pretrained classifier found no strong fake indicators ({pt:.0%})",
                "detail": "The image appears consistent with a real photograph to the trained model.",
            })

    # ── GAN detection ────────────────────────────────────────────
    gan = l2.get("gan_score")
    if gan is not None:
        gan_details = l2.get("gan_details", {})
        zs = gan_details.get("zero_shot_score")

        if gan >= _HIGH:
            findings.append({
                "detector": "gan_detector",
                "severity": _severity(gan),
                "score": gan,
                "finding": f"GAN/AI-generation signature detected ({gan:.0%})",
                "detail": "CLIP visual-language analysis found the image style matches AI-generated imagery more than real photography.",
            })
        elif gan >= _MEDIUM:
            findings.append({
                "detector": "gan_detector",
                "severity": "MEDIUM",
                "score": gan,
                "finding": f"Moderate GAN-like characteristics ({gan:.0%})",
                "detail": "Some visual features resemble AI-generated images. Could indicate generation or heavy post-processing.",
            })

    # ── Diffusion detection ──────────────────────────────────────
    diff = l2.get("diffusion_score")
    if diff is not None:
        diff_details = l2.get("diffusion_details", {})
        vae = diff_details.get("vae_grid_score", 0)
        freq = diff_details.get("frequency_score", 0)
        clip_d = diff_details.get("clip_score")

        triggered = []
        if vae >= _MEDIUM:
            triggered.append(f"VAE 8x8 grid artifacts ({vae:.0%})")
        if clip_d is not None and clip_d >= _MEDIUM:
            triggered.append(f"diffusion-style visual features ({clip_d:.0%})")

        if diff >= _MEDIUM and triggered:
            findings.append({
                "detector": "diffusion_detector",
                "severity": _severity(diff),
                "score": diff,
                "finding": f"Diffusion model artifacts detected ({diff:.0%})",
                "detail": "Detected: " + "; ".join(triggered) + ". These are characteristic of images from Stable Diffusion, MidJourney, or DALL-E.",
            })

    # ── Faceswap detection ───────────────────────────────────────
    fs = l2.get("faceswap_score")
    if fs is not None:
        fs_details = l2.get("faceswap_details", {})
        blend = fs_details.get("blending_boundary", 0)
        color = fs_details.get("color_consistency", 0)
        reso = fs_details.get("resolution_consistency", 0)

        triggered = []
        if color >= _MEDIUM:
            triggered.append(f"face-background color mismatch ({color:.0%})")
        if blend >= _MEDIUM:
            triggered.append(f"blending boundary artifacts ({blend:.0%})")
        if reso >= _MEDIUM:
            triggered.append(f"face-background resolution mismatch ({reso:.0%})")

        if fs >= _MEDIUM:
            findings.append({
                "detector": "faceswap_detector",
                "severity": _severity(fs),
                "score": fs,
                "finding": f"Faceswap indicators detected ({fs:.0%})",
                "detail": (
                    "Detected: " + "; ".join(triggered) + "."
                    if triggered
                    else "Multiple weak faceswap signals combined to reach this score."
                ),
            })
        elif triggered:
            # Individual signals fired but overall score is low
            findings.append({
                "detector": "faceswap_detector",
                "severity": "LOW",
                "score": fs,
                "finding": f"Minor faceswap indicators ({fs:.0%})",
                "detail": "Detected: " + "; ".join(triggered) + ". Individually weak — may be natural variation.",
            })

    return findings


def _explain_prnu(l3: dict) -> list[dict]:
    """Explain Layer 3 PRNU results."""
    findings: list[dict] = []

    auth = l3.get("authenticity_score", 0.5)
    camera = l3.get("matched_camera")
    pce = l3.get("pce_best")
    uniformity = l3.get("noise_uniformity", 0.5)

    if camera:
        findings.append({
            "detector": "prnu_camera",
            "severity": "LOW",
            "finding": f"Camera match: {camera} (PCE: {pce:.1f})",
            "detail": "The sensor noise pattern matches an enrolled camera, supporting authenticity.",
        })
    elif pce is not None:
        findings.append({
            "detector": "prnu_camera",
            "severity": "MEDIUM",
            "finding": f"No camera match (best PCE: {pce:.1f})",
            "detail": "The image does not match any enrolled camera fingerprint. This could mean the camera isn't enrolled or the image was processed.",
        })
    else:
        findings.append({
            "detector": "prnu_camera",
            "severity": "INFO",
            "finding": "No cameras enrolled for PRNU matching",
            "detail": "Enroll camera fingerprints (using photos from known cameras) to enable camera authenticity verification.",
        })

    return findings


def explain(report: dict) -> list[dict]:
    """Generate explainability findings from a detection report.

    Parameters
    ----------
    report : the output of DetectionPipeline.analyse()

    Returns
    -------
    list of finding dicts, sorted by severity (HIGH → MEDIUM → LOW → INFO),
    each with keys: detector, severity, finding, detail, and optionally score.
    """
    findings: list[dict] = []
    layers = report.get("layers", {})

    l1 = layers.get("layer1_identity")
    if l1:
        findings.extend(_explain_identity(l1))

    l2 = layers.get("layer2_artifact")
    if l2:
        findings.extend(_explain_artifacts(l2))

    l3 = layers.get("layer3_prnu")
    if l3:
        findings.extend(_explain_prnu(l3))

    # ── Overall summary finding ──────────────────────────────────
    verdict = report.get("verdict", "")
    score = report.get("final_score", 0)

    if verdict == "LIKELY DEEPFAKE":
        high_detectors = [f["detector"] for f in findings if f["severity"] == "HIGH"]
        findings.insert(0, {
            "detector": "summary",
            "severity": "HIGH",
            "finding": f"Image is likely a deepfake (score: {score:.0%})",
            "detail": (
                f"Strong signals from: {', '.join(high_detectors)}."
                if high_detectors
                else "Multiple moderate signals combined to indicate manipulation."
            ),
        })
    elif verdict == "SUSPICIOUS":
        findings.insert(0, {
            "detector": "summary",
            "severity": "MEDIUM",
            "finding": f"Image is suspicious (score: {score:.0%})",
            "detail": "Some indicators of manipulation detected but confidence is moderate. Manual review recommended.",
        })
    else:
        findings.insert(0, {
            "detector": "summary",
            "severity": "LOW",
            "finding": f"Image appears authentic (score: {score:.0%})",
            "detail": "No strong manipulation indicators detected across all analysis layers.",
        })

    # Sort: HIGH first, then MEDIUM, LOW, INFO
    severity_order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2, "INFO": 3}
    findings.sort(key=lambda f: severity_order.get(f["severity"], 4))

    return findings


def format_findings(findings: list[dict]) -> str:
    """Format findings as human-readable text for CLI output."""
    if not findings:
        return "  No findings."

    severity_icons = {
        "HIGH": "[!]",
        "MEDIUM": "[~]",
        "LOW": "[.]",
        "INFO": "[i]",
    }

    lines: list[str] = []
    for f in findings:
        icon = severity_icons.get(f["severity"], "[ ]")
        lines.append(f"  {icon} {f['severity']}: {f['finding']}")
        lines.append(f"      {f['detail']}")
        lines.append("")

    return "\n".join(lines)
