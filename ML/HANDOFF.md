# Handoff to Student 2 — Inference Contract

This document is everything Student 2 needs to load the trained model and serve
predictions (FastAPI + React). Student 1 owns data + training + evaluation; the
trained artifacts and the exact preprocessing are specified below.

---

## 1. Artifacts you receive

| File | What it is |
|------|------------|
| `models/best_model.pth` | Trained **MobileNetV2** weights (state_dict), 7 output classes |
| `models/labels.json` | `idx -> emotion name` mapping (e.g. `"3": "happy"`) |
| `reports/metrics.json` | Final accuracy/F1 etc. (for the slides) |
| `reports/figures/*.png` | Confusion matrix, curves (for the slides) |

> `best_model.pth` is **gitignored** (too large for git). Student 1 sends it
> directly (Drive / Telegram). Drop it into `models/`.

---

## 2. The model architecture (must match exactly to load weights)

The checkpoint is a `state_dict` for a torchvision **MobileNetV2** whose
classifier head was replaced for 7 classes. Rebuild the identical architecture
before `load_state_dict`:

```python
import torch
import torch.nn as nn
from torchvision import models

def build_model(num_classes: int = 7) -> nn.Module:
    model = models.mobilenet_v2(weights=None)  # no need to download ImageNet weights
    in_features = model.classifier[1].in_features  # 1280
    model.classifier = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(in_features, num_classes),
    )
    return model
```

---

## 3. The EXACT preprocessing (your API must apply the same transform)

The model was trained on **RGB** images, resized to **224×224**, normalized
with **ImageNet** mean/std. If you preprocess differently, predictions will be
wrong even with correct weights.

```python
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
```

Always convert the incoming image to RGB first: `image.convert("RGB")`.

---

## 4. Reference predict() — input/output contract

```python
import json
import torch
import torch.nn.functional as F
from PIL import Image

# --- load once at startup ---
device = torch.device("cpu")            # API serves on CPU
model = build_model(7)
model.load_state_dict(torch.load("models/best_model.pth", map_location=device))
model.eval()

with open("models/labels.json") as f:
    idx_to_class = {int(k): v for k, v in json.load(f).items()}

# --- call per request ---
@torch.no_grad()
def predict(pil_image: Image.Image) -> dict:
    """Input: a PIL image. Output: {label, probs, top3}."""
    pil_image = pil_image.convert("RGB")
    x = eval_transform(pil_image).unsqueeze(0).to(device)
    probs = F.softmax(model(x), dim=1).squeeze(0).cpu().numpy()

    prob_dict = {idx_to_class[i]: round(float(probs[i]), 4) for i in range(len(probs))}
    ranked = sorted(prob_dict.items(), key=lambda kv: kv[1], reverse=True)
    return {
        "label": ranked[0][0],
        "probs": prob_dict,                                  # {emotion: prob}, sums to 1
        "top3": [{"label": k, "prob": v} for k, v in ranked[:3]],
    }
```

**Output JSON shape your React frontend can rely on:**

```json
{
  "label": "happy",
  "probs": {"surprise":0.01,"fear":0.00,"disgust":0.00,"happy":0.95,"sad":0.02,"anger":0.01,"neutral":0.01},
  "top3": [{"label":"happy","prob":0.95},{"label":"sad","prob":0.02},{"label":"surprise","prob":0.01}]
}
```

The 7 emotion classes (in index order): `surprise, fear, disgust, happy, sad, anger, neutral`.

---

## 5. Suggested API surface (for your FastAPI)

- `GET /health` → `{"status": "ok", "model_loaded": true}`
- `POST /predict` (multipart image upload) → the JSON above
- Load the model **once** at startup (FastAPI lifespan), not per request.
- Enable CORS so the React dev server (e.g. `localhost:5173`) can call it.

---

## 6. Optional improvement (real-world photos)

RAF-DB faces are cropped/aligned. For arbitrary uploaded photos (with
background), accuracy improves a lot if you **detect + crop the face** before
`predict()` — e.g. OpenCV Haar cascade or `mediapipe`. Not required, but a nice
demo enhancement.
