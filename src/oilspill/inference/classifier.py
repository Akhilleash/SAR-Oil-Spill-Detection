"""Load the trained patch classifier and classify single images.

Prediction uses exactly the validation/test transform (``build_transform(...,
train=False)``) with the image size stored in the model file.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from oilspill.data.patches import build_transform, open_patch
from oilspill.models.classification.resnet import build_resnet50


def load_classifier(model_path: str | Path, device: str | None = None):
    """Return ``(model, meta, device)``. The file is read with ``weights_only=True``."""
    import torch

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(model_path, map_location=dev, weights_only=True)
    meta = payload["meta"]
    model = build_resnet50(len(meta["classes"]), pretrained=False)
    model.load_state_dict(payload["model"])
    model.to(dev).eval()
    return model, meta, dev


def predict_image(model, meta: dict[str, Any], device, image) -> dict[str, Any]:
    """Classify one image (a path or a PIL image). Returns class, confidence and probabilities."""
    import torch
    from PIL import Image

    img = image.convert("L") if isinstance(image, Image.Image) else open_patch(image)
    x = build_transform(int(meta["image_size"]), train=False)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = torch.softmax(model(x).float(), dim=1)[0].tolist()
    classes = meta["classes"]
    k = max(range(len(prob)), key=prob.__getitem__)
    return {
        "predicted_class": classes[k],
        "confidence": prob[k],
        "probabilities": {c: p for c, p in zip(classes, prob)},
    }
