# Celebrity Deepfake Detector

3-layer detection pipeline for identifying deepfake images of celebrities.

| Layer | Technique | What it detects |
|-------|-----------|-----------------|
| **L1 — Identity** | ArcFace face embeddings (InsightFace) | Whether the face matches a known celebrity |
| **L2 — Artifact** | ConvNeXt classifier + spectral analysis | GAN/diffusion generation artifacts |
| **L3 — PRNU** | Wavelet denoising + sensor noise fingerprint | Camera authenticity (real sensor vs synthetic) |

Each layer produces a score; a weighted fusion module combines them into a final verdict: **LIKELY AUTHENTIC**, **SUSPICIOUS**, or **LIKELY DEEPFAKE**.

## Installation

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install the project (editable)
pip install -e .
```

> **Note:** On first run, InsightFace will download the `buffalo_l` model pack (~300 MB). This is automatic and only happens once.

## Quick Start

### 1. Enroll a celebrity

```bash
deepfake-detect enroll "Tom Hanks" ref_tom1.jpg ref_tom2.jpg ref_tom3.jpg
```

### 2. Run detection on an image

```bash
# Full 3-layer analysis (text output)
deepfake-detect detect suspect.jpg

# JSON output
deepfake-detect detect suspect.jpg --output json

# Run only specific layers
deepfake-detect detect suspect.jpg --layers 2,3
```

### 2b. API (Base64)

Start the web app:

```bash
python webapp/app.py
```

POST a JSON body with `image_base64` (raw base64 or a `data:image/...;base64,...` URL) to `POST /api/detect`.

```bash
curl -X POST http://localhost:8000/api/detect \
  -H "Content-Type: application/json" \
  -d '{"image_base64":"<BASE64_IMAGE>"}'
```

The response is the same JSON report returned by the CLI (including `layers`, `final_score`, `verdict`, and `findings`).

### 3. Enroll a camera (optional, for PRNU matching)

```bash
deepfake-detect enroll-camera "iPhone 15 Pro" flat1.jpg flat2.jpg flat3.jpg
```

### 4. List enrolled data

```bash
deepfake-detect list-celebrities
deepfake-detect list-cameras
```

## Sample Output

```
============================================================
  DEEPFAKE DETECTION REPORT
============================================================
  Image:   suspect.jpg
  Verdict: LIKELY DEEPFAKE
  Score:   0.7823
────────────────────────────────────────────────────────────
  [layer1_identity]
    status: celebrity_detected
    celebrity_match: Tom Hanks
    similarity: 0.8234
    num_faces: 1

  [layer2_artifact]
    fake_probability: 0.8912
    method: pretrained_features+spectral

  [layer3_prnu]
    authenticity_score: 0.1234
    noise_uniformity: 0.0891
    pce_best: None
    matched_camera: None

============================================================
```

## Architecture

```
src/
├── cli.py                     # Click CLI entry point
├── pipeline.py                # Orchestrates layers + fusion
├── layer1_identity/
│   ├── face_detector.py       # InsightFace RetinaFace
│   ├── face_encoder.py        # ArcFace embedding utils
│   ├── identity_matcher.py    # Cosine similarity matching
│   └── enrollment.py          # Celebrity enrollment workflow
├── layer2_artifact/
│   └── artifact_detector.py   # ConvNeXt + spectral heuristic
├── layer3_prnu/
│   ├── prnu_extractor.py      # Wavelet denoising → noise residual
│   └── prnu_analyzer.py       # PCE metric + uniformity analysis
├── database/
│   └── db.py                  # SQLite storage
└── utils/
    ├── image_utils.py         # Image I/O
    └── reporting.py           # Report formatting
```

## Configuration

All tuneable parameters are in `config.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `layer1_identity.similarity_threshold` | 0.4 | Min cosine similarity for celebrity match |
| `layer2_artifact.model_name` | convnext_base_in22k | Backbone architecture |
| `layer3_prnu.pce_threshold` | 60.0 | PCE above this = real camera match |
| `layer3_prnu.min_dimension` | 256 | Warn if image smaller than this |
| `fusion.weights.identity` | 0.3 | Weight for Layer 1 in final score |
| `fusion.weights.artifact` | 0.5 | Weight for Layer 2 in final score |
| `fusion.weights.prnu` | 0.2 | Weight for Layer 3 in final score |
| `fusion.thresholds.deepfake` | 0.7 | Score above this → LIKELY DEEPFAKE |
| `fusion.thresholds.suspicious` | 0.4 | Score above this → SUSPICIOUS |

## Testing

```bash
pytest tests/ -v
```

## Improving Accuracy

### Layer 2 — Custom weights

The artifact detector ships with a pre-trained ConvNeXt backbone but an **untrained linear head**. To improve accuracy:

1. Collect a dataset of real + AI-generated celebrity faces
2. Train the linear head (freeze the backbone):
   ```python
   # The model architecture is in src/layer2_artifact/artifact_detector.py
   # Train only model.head parameters, freeze model.backbone
   ```
3. Save weights to `models/artifact_detector.pth`
4. Set `layer2_artifact.weights_path` in `config.yaml`

When custom weights are present, the system automatically uses 80% learned + 20% spectral heuristic for more reliable detection.

### Layer 3 — Camera enrollment

PRNU matching works best when you enroll camera fingerprints from 20+ flat-field (e.g. blue sky, white wall) photos taken by the same camera. This is optional — the noise-uniformity heuristic still works without enrolled cameras.
