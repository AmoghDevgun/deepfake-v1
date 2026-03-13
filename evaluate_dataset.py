import argparse
import sys
from pathlib import Path
import cv2
import numpy as np
from datasets import load_dataset
from tqdm import tqdm
import yaml

# Import our Layer 2 detector
from src.layer2_artifact.artifact_detector import detect_artifacts

def load_config(config_path="config.yaml"):
    try:
        with open(config_path) as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"Error loading config: {e}")
        return {}

def evaluate_dataset(dataset_name="dappai/Deepfake-vs-Real-v2", split="train", num_samples=100):
    """
    Downloads and evaluates the Deepfake-vs-Real dataset on our Layer 2 pipeline.
    """
    print(f"Loading {dataset_name} (split: {split}, samples: {num_samples})...")
    
    try:
        # Load dataset with streaming to avoid downloading massive multi-GB chunks initially
        dataset = load_dataset(dataset_name, split=split, streaming=True)
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return
        
    config = load_config()
    l2_config = config.get("layer2_artifact", {})
    pretrained_model_ids = l2_config.get("pretrained_model_id", [])
    
    print("\n[Layer 2 Configuration]")
    print(f"Pretrained Models: {pretrained_model_ids}")
    
    results = {
        "true_positives": 0,  # Fake classified as Fake
        "true_negatives": 0,  # Real classified as Real
        "false_positives": 0, # Real classified as Fake
        "false_negatives": 0, # Fake classified as Real
        "errors": 0
    }
    
    threshold = 0.5
    
    # We will accumulate a specific number of samples from the streaming dataset
    # to evaluate. By default, the dataset yields features: image, label 
    # Label is often 0 for Real, 1 for Fake (or string representation). We check dynamically.
    
    evaluated = 0
    real_count = 0
    fake_count = 0
    target_each = num_samples // 2
    
    print("\nStarting evaluation...")
    
    # We don't know the exact length of the stream, so we use a while loop with an iterator
    dataset_iter = iter(dataset)
    
    with tqdm(total=num_samples) as pbar:
        while evaluated < num_samples:
            try:
                item = next(dataset_iter)
            except StopIteration:
                print("Dataset exhausted before reaching target samples.")
                break
                
            try:
                pil_image = item["image"]
                label = item["label"]
                
                is_true_fake = (label == 1 or str(label).lower() in ("fake", "1", "true"))
                
                # Balanced sampling
                if is_true_fake and fake_count >= target_each:
                    continue
                if not is_true_fake and real_count >= target_each:
                    continue
                
                if is_true_fake:
                    fake_count += 1
                else:
                    real_count += 1
                
                # Convert PIL to BGR numpy array for OpenCV compatibility
                img_bgr = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
                
                # Run inference
                result = detect_artifacts(
                    img_bgr,
                    pretrained_model_id=pretrained_model_ids
                )
                
                fake_prob = result["fake_probability"]
                predicted_fake = (fake_prob >= threshold)
                
                if is_true_fake and predicted_fake:
                    results["true_positives"] += 1
                elif not is_true_fake and not predicted_fake:
                    results["true_negatives"] += 1
                elif not is_true_fake and predicted_fake:
                    results["false_positives"] += 1
                elif is_true_fake and not predicted_fake:
                    results["false_negatives"] += 1
                    
                evaluated += 1
                pbar.update(1)
                    
            except Exception as e:
                results["errors"] += 1

    total_valid = evaluated - results["errors"]
    if total_valid == 0:
        print("No valid samples evaluated.")
        return
        
    accuracy = (results["true_positives"] + results["true_negatives"]) / total_valid
    
    print("\n" + "="*40)
    print("EVALUATION RESULTS")
    print("="*40)
    print(f"Dataset: {dataset_name} (n={evaluated})")
    print("-" * 40)
    print(f"Accuracy:        {accuracy:.2%}")
    print(f"True Positives  (Fake correctly found): {results['true_positives']}")
    print(f"True Negatives  (Real correctly found): {results['true_negatives']}")
    print(f"False Positives (Real marked fake)    : {results['false_positives']}")
    print(f"False Negatives (Fake marked real)    : {results['false_negatives']}")
    print(f"Errors: {results['errors']}")
    print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Layer 2 on HuggingFace Dataset")
    parser.add_argument("--num_samples", type=int, default=100, help="Number of samples to evaluate")
    parser.add_argument("--split", type=str, default="train", help="Dataset split (train/test/validation)")
    
    args = parser.parse_args()
    evaluate_dataset(num_samples=args.num_samples, split=args.split)
