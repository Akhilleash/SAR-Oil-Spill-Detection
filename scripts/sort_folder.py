"""Classify every image in a folder and COPY them into oil/ and no_oil/ folders.

    python scripts/sort_folder.py --model <run>/best_model.pt --input <folder> --output <new folder>

* Looks for .jpg/.jpeg/.png/.tif/.tiff/.bmp files in --input and its subfolders.
* Copies each one to <output>/oil/... or <output>/no_oil/... keeping its
  relative path. The input folder is never changed.
* For images classified as oil, writes a Grad-CAM heatmap with the marked
  region to <output>/heatmaps/.
* Writes <output>/results.csv: file, class, confidence, P(oil) and the marked
  regions as "xmin ymin xmax ymax; ..." (pixels, hottest first).

Results are model classifications, not confirmed oil spills; the marked
region is model attention (Grad-CAM), not a measured outline.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device")
    a = ap.parse_args(argv)

    src, dst = a.input.resolve(), a.output.resolve()
    if not src.is_dir():
        print(f"ERROR: input folder not found: {src}", file=sys.stderr)
        return 1
    if dst == src or src in dst.parents:
        print("ERROR: --output must not be inside --input", file=sys.stderr)
        return 1
    if dst.exists() and any(dst.iterdir()):
        print(f"ERROR: output folder {dst} is not empty; choose a new one", file=sys.stderr)
        return 1
    images = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    if not images:
        print(f"ERROR: no images found in {src}", file=sys.stderr)
        return 1

    from PIL import Image, UnidentifiedImageError

    from oilspill.inference.classifier import load_classifier
    from oilspill.inference.gradcam import explain_image, overlay

    model, meta, device = load_classifier(a.model, a.device)
    print(f"{len(images)} images, model epoch {meta.get('epoch')}, device {device}")
    counts = {"oil": 0, "no_oil": 0, "unreadable": 0}
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / "results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "predicted_class", "confidence", "p_oil", "marked_regions"])
        for i, path in enumerate(images, 1):
            rel = path.relative_to(src)
            try:
                with Image.open(path) as im:
                    res = explain_image(model, meta, device, im)
            except (UnidentifiedImageError, OSError, ValueError) as e:
                counts["unreadable"] += 1
                w.writerow([rel.as_posix(), "unreadable", "", "", ""])
                print(f"  skip {rel}: {type(e).__name__}")
                continue
            p = res["probabilities"]
            cls = max(p, key=p.get)
            counts[cls] += 1
            target = dst / cls / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            boxes = [g["box"] for g in res["regions"]] if cls == "oil" else []
            if cls == "oil":
                heat = dst / "heatmaps" / rel.with_name(rel.stem + "_heatmap.png")
                heat.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(overlay(res["gray"], res["cam"], boxes)).save(heat)
            regions = "; ".join(" ".join(map(str, b)) for b in boxes)  # "xmin ymin xmax ymax; ..."
            w.writerow([rel.as_posix(), cls, f"{p[cls]:.6f}", f"{p['oil']:.6f}", regions])
            if i % 25 == 0 or i == len(images):
                print(f"  {i}/{len(images)}  oil {counts['oil']}  no_oil {counts['no_oil']}")
    print(f"done: {counts} -> {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
