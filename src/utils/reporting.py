"""Structured reporting for detection results."""

from __future__ import annotations

import json
from typing import Any


def build_report(
    image_path: str,
    layer_results: dict[str, Any],
    final_score: float,
    verdict: str,
) -> dict:
    """Build a structured detection report dictionary."""
    return {
        "image": image_path,
        "verdict": verdict,
        "final_score": round(final_score, 4),
        "layers": layer_results,
    }


def format_text(report: dict) -> str:
    """Format report as human-readable text."""
    lines = [
        f"{'='*60}",
        f"  DEEPFAKE DETECTION REPORT",
        f"{'='*60}",
        f"  Image:   {report['image']}",
        f"  Verdict: {report['verdict']}",
        f"  Score:   {report['final_score']:.4f}",
        f"{'─'*60}",
    ]
    for layer_name, layer_data in report.get("layers", {}).items():
        lines.append(f"  [{layer_name}]")
        if isinstance(layer_data, dict):
            for k, v in layer_data.items():
                if isinstance(v, float):
                    lines.append(f"    {k}: {v:.4f}")
                else:
                    lines.append(f"    {k}: {v}")
        else:
            lines.append(f"    {layer_data}")
        lines.append("")
    lines.append(f"{'='*60}")

    # Explainability findings
    findings = report.get("findings")
    if findings:
        from src.utils.explainability import format_findings
        lines.append(f"  ANALYSIS FINDINGS")
        lines.append(f"{'─'*60}")
        lines.append(format_findings(findings))
        lines.append(f"{'='*60}")

    return "\n".join(lines)


def format_json(report: dict) -> str:
    """Format report as indented JSON."""
    return json.dumps(report, indent=2, default=str)
