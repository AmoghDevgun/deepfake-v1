import cv2
import torch
import warnings
warnings.filterwarnings('ignore')
from src.layer2_artifact.pretrained_detector import detect_pretrained

def test_single_model():
    img_fake = cv2.imread("emma_deepfake_nsfw.jpg")
    
    # Precomputed typical face bbox for the test image to avoid loading layer1
    # Example approx bbox for center face:
    h, w = img_fake.shape[:2]
    # rough 50% face box
    bbox_fake = [w*0.25, h*0.25, w*0.75, h*0.75]

    model_id = "dima806/deepfake_vs_real_image_detection"
    print(f"=== {model_id} ===")

    try:
        r = detect_pretrained(img_fake, model_id, face_bbox=bbox_fake)
        print(f"FAKE returned score: {r['pretrained_score']}")
        print(f"Method: {r['method']}")
    except Exception as e:
        print(f"Error on FAKE: {e}")

if __name__ == '__main__':
    test_single_model()
