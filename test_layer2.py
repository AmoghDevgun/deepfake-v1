import cv2
import yaml
from src.layer2_artifact.artifact_detector import detect_artifacts

img = cv2.imread("emma_deepfake_nsfw.jpg")
if img is None:
    print("Image not found!")
    exit(1)

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

model_ids = cfg["layer2_artifact"]["pretrained_model_id"]
print("Running detect_artifacts with models:", model_ids)

# We will just test detect_pretrained to see exactly what exception is raised.
from src.layer2_artifact.pretrained_detector import detect_pretrained

for model_id in model_ids:
    print(f"Testing {model_id}...")
    try:
        res = detect_pretrained(img, model_id)
        print("Success:", res)
    except Exception as e:
        import traceback
        traceback.print_exc()
