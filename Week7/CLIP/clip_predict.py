from transformers import CLIPProcessor, CLIPModel
from PIL import Image
import torch

# ---------------------------------------
# Load CLIP
# ---------------------------------------

print("Loading CLIP model...")

model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
)

processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

# ---------------------------------------
# Image
# ---------------------------------------

image_path = "images/image1.jpg"

image = Image.open(image_path)

# ---------------------------------------
# Labels
# ---------------------------------------

labels = [

    " a person working",

    " doing work",

    "sittle idle",

    "writing code on a laptop",

    "mouse",

    "glacier"

]

# ---------------------------------------
# Process
# ---------------------------------------

inputs = processor(

    text=labels,

    images=image,

    return_tensors="pt",

    padding=True

)

# ---------------------------------------
# Prediction
# ---------------------------------------

with torch.no_grad():

    outputs = model(**inputs)

logits = outputs.logits_per_image

probabilities = logits.softmax(dim=1)

# ---------------------------------------
# Results
# ---------------------------------------

print("\nPredictions\n")

for label, score in zip(labels, probabilities[0]):

    print(f"{label:12s} : {score.item()*100:.2f}%")

best = probabilities.argmax()

print("\n------------------------")

print("Prediction :", labels[best])

print("------------------------")