import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

model_path = "models/clip-vit-base-patch32"

model = CLIPModel.from_pretrained(model_path)

processor = CLIPProcessor.from_pretrained(model_path)

model.eval()

print("model_weights_mean:",model.vision_model.embeddings.patch_embedding.weight.mean())

image1 = Image.open("tests/car1_image.jpg")
image2 = Image.open("tests/car2_image.jpg")

inputs = processor(images=[image1, image2], return_tensors="pt")

with torch.no_grad():
    output = model.get_image_features(**inputs)
    if hasattr(output, 'pooler_output'):
       features = output.pooler_output
    else:
        features = output

features = features / features.norm(dim=-1, keepdim=True)

sim = torch.matmul(features[0], features[1])

print("Similarity:", sim.item())
