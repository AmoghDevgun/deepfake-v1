#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
MODELS_DIR="$ROOT_DIR/models"
mkdir -p "$MODELS_DIR"

FFPP_URL="https://kaldir.vc.in.tum.de/FaceForensics/models/faceforensics++_models.zip"
ZIP_PATH="$MODELS_DIR/faceforensics++_models.zip"

echo "Downloading FaceForensics++ model bundle..."
curl -L -o "$ZIP_PATH" "$FFPP_URL"

echo "Locating Xception weights in zip..."
XCEPTION_PATH=$(unzip -Z1 "$ZIP_PATH" | grep -i -E "xception.*all_c23.*\\.p$" | head -n1 || true)

if [ -z "$XCEPTION_PATH" ]; then
  echo "Could not find an xception all_c23.p file in the zip."
  echo "Inspect the archive manually and copy the correct .p/.pth file to:"
  echo "  $MODELS_DIR/xception_faceswap.pth"
  exit 1
fi

echo "Extracting $XCEPTION_PATH ..."
unzip -o "$ZIP_PATH" "$XCEPTION_PATH" -d "$MODELS_DIR/ffpp_models"

SRC_PATH="$MODELS_DIR/ffpp_models/$XCEPTION_PATH"
cp "$SRC_PATH" "$MODELS_DIR/xception_faceswap.pth"

echo "Saved to $MODELS_DIR/xception_faceswap.pth"
