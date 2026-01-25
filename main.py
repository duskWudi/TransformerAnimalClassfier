"""
Animal Identifier API - Upload an image to get the animal (breed) prediction.
Start: uvicorn main:app --reload
"""

import os
import json
import torch
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from torchvision import models, transforms
from PIL import Image
import io

# Paths
MODEL_DIR = Path("models")
MODEL_PATH = MODEL_DIR / "animal_classifier.pt"
CLASSES_PATH = MODEL_DIR / "classes.json"
STATIC_DIR = Path("static")

# Inference transform (must match training)
INFER_TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

app = FastAPI(title="Animal Identifier", description="Upload a pet photo to identify the breed (cat or dog).")

# Global model and classes (lazy load)
_model = None
_classes: list = []


def load_model():
    global _model, _classes
    if _model is not None:
        return
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Model not found. Run: python train.py"
        )
    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
    num_classes = ckpt["num_classes"]
    _classes = ckpt["classes"]
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    _model = model


@app.on_event("startup")
def startup():
    if MODEL_PATH.exists():
        load_model()


def predict(image: Image.Image) -> tuple[str, float]:
    """Return (class_name, confidence)."""
    load_model()
    x = INFER_TRANSFORM(image).unsqueeze(0)
    with torch.no_grad():
        logits = _model(x)
        probs = torch.softmax(logits, dim=1)
        conf, idx = probs.max(dim=1)
    return _classes[idx.item()], conf.item()


@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index.html")


@app.post("/predict")
async def predict_upload(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "File must be an image (e.g. image/jpeg, image/png)")
    try:
        raw = await file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Could not read image: {e}")
    label, confidence = predict(image)
    return {"animal": label, "confidence": round(confidence, 4)}


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


# Mount static files (CSS, JS)
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
