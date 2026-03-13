from transformers import AutoConfig
c = AutoConfig.from_pretrained('dima806/deepfake_vs_real_image_detection')
print('dima806 mapping:', c.id2label)
