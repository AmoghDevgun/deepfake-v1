import cv2
import torch
import yaml
import warnings
warnings.filterwarnings('ignore')

from transformers import AutoModelForImageClassification, AutoImageProcessor
from PIL import Image

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

model_ids = cfg["layer2_artifact"]["pretrained_model_id"]
img_fake = cv2.imread("emma_deepfake_nsfw.jpg")
img_real = cv2.imread("emma_test.jpg")

fake_pil = Image.fromarray(cv2.cvtColor(img_fake, cv2.COLOR_BGR2RGB))
real_pil = Image.fromarray(cv2.cvtColor(img_real, cv2.COLOR_BGR2RGB)) if img_real is not None else None

with open("inversion_test.txt", "w") as out:
    for mid in model_ids:
        out.write(f"--- {mid} ---\n")
        try:
            # Fallbacks as per pretrained_detector.py
            try:
                processor = AutoImageProcessor.from_pretrained(mid)
            except:
                from transformers import ViTImageProcessor
                processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224-in21k")
            
            model = AutoModelForImageClassification.from_pretrained(mid)
            
            inputs = processor(images=fake_pil, return_tensors="pt")
            with torch.no_grad():
                probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
                out.write(f"FAKE image: P(0)={probs[0]:.4f}, P(1)={probs[1]:.4f}\n")
                
            if real_pil is not None:
                inputs = processor(images=real_pil, return_tensors="pt")
                with torch.no_grad():
                    probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
                    out.write(f"REAL image: P(0)={probs[0]:.4f}, P(1)={probs[1]:.4f}\n")
        except Exception as e:
            out.write(f"Error: {e}\n")
