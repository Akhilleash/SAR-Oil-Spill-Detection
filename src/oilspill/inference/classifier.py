"""Load the trained patch classifier and classify single images.

Prediction uses exactly the validation/test transform (``build_transform(...,
train=False)``) with the image size stored in the model file.

Test-time augmentation (TTA), optional: the model also sees the patch
flipped and rotated by 90/180/270 degrees (8 views in total, the same kinds
of changes used as training augmentation) and the 8 probability vectors are
averaged. It costs 8x the computation and needs no retraining.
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


def predict_proba(model, x, tta: bool = False, amp: bool = False):
    """Class probabilities for a batch ``x`` (N, 3, H, W); averaged over 8 views if ``tta``."""
    import torch

    if tta:
        views = [torch.rot90(v, k, dims=(2, 3)) for v in (x, torch.flip(x, dims=(3,))) for k in range(4)]
    else:
        views = [x]
    total = None
    for v in views:
        with torch.autocast(device_type=x.device.type, enabled=amp):
            logits = model(v)
        p = torch.softmax(logits.float(), dim=1)
        total = p if total is None else total + p
    return total / len(views)


def predict_image(model, meta: dict[str, Any], device, image, tta: bool = False) -> dict[str, Any]:
    """Classify one image (a path or a PIL image). Returns class, confidence and probabilities."""
    import torch
    from PIL import Image

    img = image.convert("L") if isinstance(image, Image.Image) else open_patch(image)
    x = build_transform(int(meta["image_size"]), train=False)(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prob = predict_proba(model, x, tta=tta)[0].tolist()
    classes = meta["classes"]
    k = max(range(len(prob)), key=prob.__getitem__)
    return {
        "predicted_class": classes[k],
        "confidence": prob[k],
        "probabilities": {c: p for c, p in zip(classes, prob)},
        "tta": tta,
    }
