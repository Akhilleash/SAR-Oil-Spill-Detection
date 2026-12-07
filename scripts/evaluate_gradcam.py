"""How well does the Grad-CAM mark land on real oil? Measured on DARTIS boxes.

    python scripts/evaluate_gradcam.py --dataset-dir <DARTIS folder> --model <run>/best_model.pt \
        --split val --out-dir <folder>

For every OIL patch of the split, the heatmap is compared with the published
Pascal VOC oil boxes of that patch (read only, used here for evaluation; the
classifier never saw them):

* pointing game: is the hottest pixel inside any oil box?
* chance level: share of the patch area covered by oil boxes, i.e. how often
  a randomly placed point would land on oil
* heat inside boxes: share of the heatmap's total heat that falls in the boxes
* marked regions (the rectangles shown to the user):
  - patch hit rate: at least one marked region overlaps an oil box
  - oil-box recall: share of published oil boxes overlapped by a marked region
  - region precision: share of marked regions that overlap an oil box

Writes gradcam_<split>.json and a few example images (yellow = marked regions,
green = published oil boxes) to --out-dir. No parameter is tuned here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def overlaps(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--split", default="val", choices=["train", "val", "test"])
    ap.add_argument("--split-file", type=Path, default=Path("data/splits/dartis_seed42.json"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--device")
    a = ap.parse_args(argv)

    import cv2
    from PIL import Image

    import oilspill.data.readers  # noqa: F401
    from oilspill.data.readers.dartis import DartisReader
    from oilspill.data.splits import load_splits
    from oilspill.data.voc import read_voc
    from oilspill.inference.classifier import load_classifier
    from oilspill.inference.gradcam import explain_image, overlay

    model, meta, device = load_classifier(a.model, a.device)
    records = DartisReader(a.dataset_dir).build_manifest()
    ids = set(load_splits(a.split_file, records)[a.split])
    oil = sorted(
        (r for r in records if r.sample_id in ids and r.label == "oil"), key=lambda r: r.sample_id
    )
    print(f"{a.split}: {len(oil)} oil patches with published boxes")
    a.out_dir.mkdir(parents=True, exist_ok=True)

    hits, heat_in, chance, pred_oil, patch_hit = [], [], [], [], []
    gt_found, gt_total, reg_good, reg_total = [], [], [], []
    for i, r in enumerate(oil):
        with Image.open(a.dataset_dir / r.image_path) as im:
            res = explain_image(model, meta, device, im)
        boxes = [
            [b.x_min, b.y_min, b.x_max, b.y_max]
            for b in read_voc(a.dataset_dir / r.annotation_path).boxes
        ]
        cam = res["cam"]
        h, w = cam.shape
        inside = np.zeros((h, w), dtype=bool)
        for x0, y0, x1, y1 in boxes:
            inside[
                max(0, int(y0)) : min(h, int(np.ceil(y1))),
                max(0, int(x0)) : min(w, int(np.ceil(x1))),
            ] = True
        py, px = np.unravel_index(int(np.argmax(cam)), cam.shape)
        hits.append(bool(inside[py, px]))
        heat_in.append(float(cam[inside].sum() / cam.sum()) if cam.sum() > 0 else 0.0)
        marked = [g["box"] for g in res["regions"]]
        gt_found.append(sum(any(overlaps(m, b) for m in marked) for b in boxes))
        gt_total.append(len(boxes))
        reg_good.append(sum(any(overlaps(m, b) for b in boxes) for m in marked))
        reg_total.append(len(marked))
        patch_hit.append(reg_good[-1] > 0)
        chance.append(float(inside.mean()))
        pred_oil.append(res["probabilities"]["oil"] >= 0.5)
        if i < a.examples:
            img = overlay(res["gray"], cam, marked)
            t = max(2, round(min(h, w) / 160))
            for x0, y0, x1, y1 in boxes:
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1) - 1, int(y1) - 1), (0, 220, 0), t)
            Image.fromarray(img).save(a.out_dir / f"gradcam_{a.split}_{r.sample_id}.png")
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(oil)}")

    def summary(mask: list[bool]) -> dict:
        idx = [k for k, m in enumerate(mask) if m]
        n = len(idx)
        return {
            "patches": n,
            "pointing_game_hit_rate": sum(hits[k] for k in idx) / n if n else None,
            "chance_hit_rate": float(np.mean([chance[k] for k in idx])) if n else None,
            "mean_heat_inside_boxes": float(np.mean([heat_in[k] for k in idx])) if n else None,
            "marked_patch_hit_rate": sum(patch_hit[k] for k in idx) / n if n else None,
            "oil_box_recall": sum(gt_found[k] for k in idx) / max(1, sum(gt_total[k] for k in idx)),
            "marked_region_precision": sum(reg_good[k] for k in idx)
            / max(1, sum(reg_total[k] for k in idx)),
            "mean_marked_regions_per_patch": float(np.mean([reg_total[k] for k in idx]))
            if n
            else None,
        }

    report = {
        "split": a.split,
        "model_epoch": meta.get("epoch"),
        "image_size": meta.get("image_size"),
        "box_threshold": 0.5,
        "all_oil_patches": summary([True] * len(oil)),
        "oil_patches_classified_as_oil": summary(pred_oil),
    }
    (a.out_dir / f"gradcam_{a.split}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    s = report["all_oil_patches"]
    print(
        f"pointing game: {s['pointing_game_hit_rate']:.3f} of peaks inside an oil box "
        f"(chance {s['chance_hit_rate']:.3f})"
    )
    print(f"heat inside boxes: {s['mean_heat_inside_boxes']:.3f}")
    print(
        f"marked regions: patch hit rate {s['marked_patch_hit_rate']:.3f}, oil-box recall "
        f"{s['oil_box_recall']:.3f}, region precision {s['marked_region_precision']:.3f}, "
        f"{s['mean_marked_regions_per_patch']:.2f} regions per patch"
    )
    print(f"wrote {a.out_dir / f'gradcam_{a.split}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
