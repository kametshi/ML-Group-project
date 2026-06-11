import io
import json

import torch
import torch.nn as nn
import torch.nn.functional as F
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import models, transforms


def build_model(num_classes: int = 7) -> nn.Module:
    model = models.mobilenet_v2(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cpu")

MODEL_PATH = "../ML/models/best_model.pth"
LABELS_PATH = "../ML/models/labels.json"

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

model = build_model(7)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

with open(LABELS_PATH, "r") as f:
    idx_to_class = {int(k): v for k, v in json.load(f).items()}


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": True
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    x = eval_transform(pil_image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

    prob_dict = {
        idx_to_class[i]: round(float(probs[i]), 4)
        for i in range(len(probs))
    }

    ranked = sorted(
        prob_dict.items(),
        key=lambda kv: kv[1],
        reverse=True
    )

    return {
        "label": ranked[0][0],
        "probs": prob_dict,
        "top3": [
            {"label": k, "prob": v}
            for k, v in ranked[:3]
        ]
    }