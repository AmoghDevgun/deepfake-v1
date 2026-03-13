from transformers import AutoConfig
import yaml

with open("config.yaml") as f:
    cfg = yaml.safe_load(f)

model_ids = cfg["layer2_artifact"]["pretrained_model_id"]
with open("labels.txt", "w") as out:
    for mid in model_ids:
        try:
            config = AutoConfig.from_pretrained(mid)
            out.write(f"{mid}: {config.id2label}\n")
        except Exception as e:
            out.write(f"{mid}: Error: {e}\n")
