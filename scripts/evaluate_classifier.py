"""Evaluate a trained classifier on one split (default: the untouched test split).

    python scripts/evaluate_classifier.py --dataset-dir <DARTIS folder> --run-dir <run folder>

Reads <run folder>/best_model.pt and writes, into the same folder:
  metrics_<split>.json          accuracy, per-class precision/recall/F1, macro F1, ROC-AUC
  confusion_matrix_<split>.png  counts and row percentages
  predictions_<split>.csv       sample_id, true class, predicted class, P(oil)
With --tta the names end in _tta (e.g. metrics_val_tta.json) and each
prediction averages 8 flipped/rotated views of the patch.
Every number comes from running the model on the real images.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from oilspill.data.patches import CLASSES, class_counts, load_split_patches
from oilspill.evaluation.classification import classification_report, save_confusion_matrix_png


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--split-file", type=Path, default=Path("data/splits/dartis_seed42.json"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device")
    ap.add_argument("--tta", action="store_true", help="average over 8 flipped/rotated views")
    a = ap.parse_args(argv)

    from oilspill.inference.classifier import load_classifier
    from oilspill.training.classifier import make_loader, run_model

    model, meta, device = load_classifier(a.run_dir / "best_model.pt", a.device)
    fingerprint = json.loads(a.split_file.read_text(encoding="utf-8"))["manifest_sha256"]
    if meta.get("data_fingerprint") != fingerprint:
        print("ERROR: the model was trained against a different manifest/split.", file=sys.stderr)
        return 1
    patches = load_split_patches(a.dataset_dir, a.split_file)[a.split]
    print(f"{a.split}: {len(patches)} patches {class_counts(patches)}; model from epoch {meta['epoch']}, "
          f"device {device}")

    loader = make_loader(patches, int(meta["image_size"]), False, a.batch_size, a.num_workers, 0,
                         device.type == "cuda")
    out = run_model(model, loader, device, amp=device.type == "cuda", tta=a.tta)
    report = classification_report(out["labels"], out["preds"], CLASSES, out["p_oil"])
    report.update({"split": a.split, "model_epoch": meta["epoch"], "threshold": "argmax (P(oil) >= 0.5)",
                   "tta": a.tta, "image_size": meta["image_size"],
                   "manifest_sha256": fingerprint, "model_commit": meta.get("commit")})

    tag = f"{a.split}_tta" if a.tta else a.split
    (a.run_dir / f"metrics_{tag}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    save_confusion_matrix_png(report["confusion_matrix"]["matrix"], CLASSES,
                              a.run_dir / f"confusion_matrix_{tag}.png",
                              title=f"DARTIS {a.split} split ({len(patches)} patches){' + TTA' if a.tta else ''}")
    with (a.run_dir / f"predictions_{tag}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "true", "pred", "p_oil"])
        for p, t, pr, po in zip(patches, out["labels"], out["preds"], out["p_oil"]):
            assert p.label == t  # loader keeps order
            w.writerow([p.sample_id, CLASSES[t], CLASSES[pr], f"{po:.6f}"])

    print(f"accuracy {report['accuracy']:.4f}  macro F1 {report['macro_f1']:.4f}  ROC-AUC {report['roc_auc']:.4f}")
    for name, c in report["per_class"].items():
        print(f"  {name:7s} precision {c['precision']:.4f}  recall {c['recall']:.4f}  F1 {c['f1']:.4f}  n={c['support']}")
    print("confusion matrix (rows true, cols pred):", report["confusion_matrix"]["matrix"])
    print(f"wrote metrics_{tag}.json, confusion_matrix_{tag}.png, predictions_{tag}.csv to {a.run_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
