"""Local demo website: classify many SAR patches at once and mark where the model saw oil.

    uv sync --extra cpu --extra backend
    uv run python scripts/demo_app.py --model <run folder>/best_model.pt
    # then open http://127.0.0.1:8000

Optional:
    --metrics <run folder>/metrics_test.json   show the model's real test scores
                                               (written by scripts/evaluate_classifier.py)
    --gallery <folder>                         show the images in a folder sorted by
                                               scripts/sort_folder.py (oil/, no_oil/)

* Upload single images, many images, or whole folders (button or drag & drop).
* Every image is classified as ``oil`` or ``no_oil`` and listed in its group.
* For images classified as oil, a Grad-CAM heatmap shows where the evidence
  for oil was found, with rectangles around the hot regions (see
  ``oilspill.inference.gradcam``: model attention, not a measured outline).
* Results can be downloaded as a CSV, or as a ZIP of the original files
  sorted into ``oil/`` and ``no_oil/`` folders (built in the browser).

The page itself is ``scripts/demo_page.html``. Every number it shows comes
from this server: dataset counts from the committed split file, scores from
the model file or ``--metrics``. Nothing is hard-coded in the page.

Runs only on this computer (127.0.0.1). Images go to the local server one at
a time as base64 JSON and are not stored.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import csv
import io
import json
import sys
from pathlib import Path

MAX_IMAGE_BYTES = 25 * 1024 * 1024
PREVIEW_SIDE = 512
PAGE_FILE = Path(__file__).with_name("demo_page.html")
DEFAULT_SPLIT_FILE = Path(__file__).resolve().parents[1] / "data" / "splits" / "dartis_seed42.json"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
GALLERY_CLASSES = ("oil", "no_oil")


def _png_b64(arr_or_img) -> str:
    return base64.b64encode(_png_bytes(arr_or_img)).decode()


def _png_bytes(arr_or_img) -> bytes:
    from PIL import Image

    img = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    img = img.copy()
    img.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE))
    if img.mode not in ("L", "RGB", "RGBA"):
        img = img.convert("L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def analyze(model, meta, device, raw: bytes) -> dict:
    """Classify one encoded image; add a Grad-CAM overlay if it is classified as oil."""
    from PIL import Image

    from oilspill.inference.gradcam import explain_image, overlay

    with Image.open(io.BytesIO(raw)) as im:
        im.load()
        res = explain_image(model, meta, device, im)
    probs = res["probabilities"]
    cls = max(probs, key=probs.get)
    h, w = res["gray"].shape
    out = {
        "predicted_class": cls,
        "confidence": probs[cls],
        "probabilities": probs,
        "width": w,
        "height": h,
        "preview_png": _png_b64(res["gray"]),
        "overlay_png": None,
        "regions": [],
    }
    if cls == "oil":
        out["regions"] = [g["box"] for g in res["regions"]]
        out["overlay_png"] = _png_b64(overlay(res["gray"], res["cam"], out["regions"]))
    return out


def dataset_counts(split_file: Path) -> dict | None:
    """Patch counts per label, summed over the splits recorded in the split file."""
    try:
        summary = json.loads(split_file.read_text(encoding="utf-8"))["summary"]
    except (OSError, ValueError, KeyError):
        return None
    labels: dict[str, int] = {}
    for part in summary.values():
        for name, n in part["labels"].items():
            labels[name] = labels.get(name, 0) + int(n)
    return {
        "patches": sum(labels.values()),
        "labels": labels,
        "splits": {k: int(v["samples"]) for k, v in summary.items()},
        "groups": {k: int(v["groups"]) for k, v in summary.items()},
        "source": split_file.name,
    }


def load_metrics(path: Path | None, meta: dict) -> dict | None:
    """Scores from a metrics_<split>.json, only if it belongs to the loaded model."""
    if path is None:
        return None
    report = json.loads(path.read_text(encoding="utf-8"))
    same_model = report.get("model_epoch") == meta.get("epoch") and (
        not meta.get("commit") or report.get("model_commit") in (None, meta.get("commit"))
    )
    if not same_model:
        print(f"WARNING: {path} was written for a different model; not showing it", file=sys.stderr)
        return None
    return {
        k: report.get(k)
        for k in ("split", "samples", "accuracy", "macro_f1", "roc_auc", "per_class")
    }


def scan_gallery(root: Path) -> dict:
    """Images in <root>/oil and <root>/no_oil, with scores from results.csv when present."""
    scores: dict[str, dict] = {}
    csv_path = root / "results.csv"
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                scores[row.get("file", "")] = row
    out: dict = {"folder": root.name}
    for cls in GALLERY_CLASSES:
        base = root / cls
        files = (
            sorted(p for p in base.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            if base.is_dir()
            else []
        )
        items = []
        for p in files:
            rel = p.relative_to(base).as_posix()
            row = scores.get(rel, {})
            heat = root / "heatmaps" / Path(rel).with_name(Path(rel).stem + "_heatmap.png")
            items.append(
                {
                    "path": rel,
                    "confidence": float(row["confidence"]) if row.get("confidence") else None,
                    "heatmap": heat.is_file(),
                }
            )
        out[cls] = items
    return out


def _inside(root: Path, rel: str) -> Path | None:
    """``root/rel`` if it is a file inside ``root`` (no ``..`` escapes), else None."""
    target = (root / rel).resolve()
    if root.resolve() in target.parents and target.is_file():
        return target
    return None


def build_app(
    model_path: Path,
    device: str | None = None,
    metrics_path: Path | None = None,
    gallery: Path | None = None,
    split_file: Path = DEFAULT_SPLIT_FILE,
):
    from fastapi import Body, FastAPI, HTTPException, Query
    from fastapi.responses import HTMLResponse, Response
    from PIL import Image, UnidentifiedImageError

    from oilspill.inference.classifier import load_classifier

    model, meta, dev = load_classifier(model_path, device)
    metrics = load_metrics(metrics_path, meta)
    dataset = dataset_counts(split_file)
    app = FastAPI(title="SAR oil spill classifier demo")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE_FILE.read_text(encoding="utf-8")

    @app.get("/info")
    def info() -> dict:
        out = {
            k: meta.get(k)
            for k in (
                "architecture",
                "pretrained_weights",
                "image_size",
                "epoch",
                "val_macro_f1",
                "val_f1_oil",
                "classes",
            )
        }
        out.update({"dataset": dataset, "metrics": metrics, "gallery": gallery is not None})
        return out

    @app.post("/analyze")
    def analyze_endpoint(payload: dict = Body(...)) -> dict:
        b64 = payload.get("image")
        if not isinstance(b64, str) or len(b64) > MAX_IMAGE_BYTES * 4 // 3 + 4:
            raise HTTPException(400, "send {'image': <base64>} up to 25 MB")
        try:
            return analyze(model, meta, dev, base64.b64decode(b64, validate=True))
        except (binascii.Error, UnidentifiedImageError, OSError, ValueError) as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from None

    @app.get("/gallery")
    def gallery_list() -> dict:
        if gallery is None:
            raise HTTPException(404, "start the server with --gallery <sorted folder>")
        return scan_gallery(gallery)

    @app.get("/gallery/image")
    def gallery_image(cls: str = Query(...), path: str = Query(...), heatmap: bool = False):
        if gallery is None or cls not in GALLERY_CLASSES:
            raise HTTPException(404, "not found")
        if heatmap:
            rel = Path(path).with_name(Path(path).stem + "_heatmap.png").as_posix()
            target = _inside(gallery / "heatmaps", rel)
        else:
            target = _inside(gallery / cls, path)
        if target is None or target.suffix.lower() not in IMAGE_EXTS:
            raise HTTPException(404, "not found")
        try:
            with Image.open(target) as im:  # always sent as PNG so TIFFs display too
                return Response(_png_bytes(im), media_type="image/png")
        except (UnidentifiedImageError, OSError) as e:
            raise HTTPException(400, f"cannot read image: {type(e).__name__}") from None

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--metrics", type=Path, help="metrics_<split>.json from evaluate_classifier.py")
    ap.add_argument("--gallery", type=Path, help="output folder of sort_folder.py")
    ap.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT_FILE)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device")
    a = ap.parse_args(argv)
    if a.gallery is not None and not a.gallery.is_dir():
        print(f"ERROR: gallery folder not found: {a.gallery}", file=sys.stderr)
        return 1
    import uvicorn

    app = build_app(a.model, a.device, a.metrics, a.gallery, a.split_file)
    print(json.dumps({"model": str(a.model), "url": f"http://127.0.0.1:{a.port}"}))
    uvicorn.run(app, host="127.0.0.1", port=a.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
