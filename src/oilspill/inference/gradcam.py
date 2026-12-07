"""Grad-CAM: where in the patch the classifier "looked" when it said oil.

The classifier only answers oil / no oil for a whole patch; it was never
trained to locate slicks. Grad-CAM (Selvaraju et al., 2017) explains a
decision after the fact:

1. Run the patch through ResNet-50 and keep the last convolutional feature
   maps (``layer4``: 2048 maps of 10 x 10 cells for a 320 px input).
2. Back-propagate the ``oil`` score to those maps. The average gradient of
   each map says how much that map pushed the decision towards oil.
3. Weight the maps by that importance, add them up and keep the positive
   part. The result is a coarse heatmap: high where evidence for oil was found.
4. Scale it up to the image size.

From the heatmap we also draw rectangles around every connected hot region
(heat >= ``threshold`` x maximum), hottest first. They are a visual aid for
"where the model saw oil", NOT measured outlines of slicks, and were not
trained on the DARTIS boxes. How often they hit the published oil boxes is
measured by ``scripts/evaluate_gradcam.py``.
"""

from __future__ import annotations

import threading
from typing import Any

import numpy as np

OIL = 1
# Grad-CAM attaches a temporary hook to the shared model and runs a backward
# pass; two threads doing that at once would read each other's feature maps
# (e.g. a web server handling two uploads). One image at a time.
_LOCK = threading.Lock()


def gradcam(model, x, target_class: int = OIL) -> tuple[np.ndarray, list[float]]:
    """Heatmap (h x w of the last conv layer, values 0..1) and class probabilities.

    ``x`` is one preprocessed image, shape (1, 3, H, W).
    """
    import torch

    store: dict[str, Any] = {}

    def keep(_module, _inputs, output):
        store["maps"] = output
        output.register_hook(lambda grad: store.__setitem__("grads", grad))

    with _LOCK:
        handle = model.layer4.register_forward_hook(keep)
        try:
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = model(x)
                logits[0, target_class].backward()
        finally:
            handle.remove()
            model.zero_grad(set_to_none=True)
    maps, grads = store["maps"][0].detach(), store["grads"][0].detach()  # (C, h, w)
    weights = grads.mean(dim=(1, 2))  # importance of each feature map
    cam = torch.relu((weights[:, None, None] * maps).sum(dim=0))
    peak = float(cam.max())
    cam = cam / peak if peak > 0 else cam
    probs = torch.softmax(logits.detach().float(), dim=1)[0].tolist()
    return cam.cpu().numpy().astype(np.float32), probs


def upscale(cam: np.ndarray, width: int, height: int) -> np.ndarray:
    import cv2

    return np.clip(cv2.resize(cam, (width, height), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)


def hot_region_boxes(cam_full: np.ndarray, threshold: float = 0.5) -> list[dict[str, Any]]:
    """Every connected region with heat >= threshold x max, hottest first.

    Each item: ``{"box": [xmin, ymin, xmax, ymax], "peak": 0..1}`` in pixel coords.
    """
    import cv2

    if cam_full.max() <= 0:
        return []
    mask = (cam_full >= threshold * cam_full.max()).astype(np.uint8)
    n, labels = cv2.connectedComponents(mask)
    regions = []
    for k in range(1, n):
        ys, xs = np.nonzero(labels == k)
        regions.append(
            {
                "box": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                "peak": float(cam_full[ys, xs].max()),
            }
        )
    return sorted(regions, key=lambda r: -r["peak"])


def overlay(
    gray: np.ndarray, cam_full: np.ndarray, boxes: list[list[int]], alpha: float = 0.45
) -> np.ndarray:
    """RGB image: the SAR patch with the heatmap blended on top and the regions drawn."""
    import cv2

    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    heat = cv2.applyColorMap((cam_full * 255).astype(np.uint8), cv2.COLORMAP_JET)
    out = cv2.addWeighted(heat, alpha, base, 1 - alpha, 0)
    t = max(2, round(min(gray.shape) / 160))
    for i, box in enumerate(boxes):
        cv2.rectangle(
            out,
            (box[0], box[1]),
            (box[2] - 1, box[3] - 1),
            (0, 255, 255),
            t if i == 0 else max(1, t // 2),
        )
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def explain_image(
    model, meta: dict[str, Any], device, image, threshold: float = 0.5
) -> dict[str, Any]:
    """Classify a PIL image and compute its oil heatmap at the image's own size.

    Returns probabilities, the full-size heatmap (H x W, 0..1), the hot
    regions (hottest first) in image pixels and the grayscale image (uint8).
    """
    from oilspill.data.patches import build_transform

    img = image.convert("L")
    x = build_transform(int(meta["image_size"]), train=False)(img).unsqueeze(0).to(device)
    cam, probs = gradcam(model, x, OIL)
    cam_full = upscale(cam, img.width, img.height)
    return {
        "probabilities": dict(zip(meta["classes"], probs)),
        "cam": cam_full,
        "regions": hot_region_boxes(cam_full, threshold),
        "gray": np.asarray(img, dtype=np.uint8),
    }
