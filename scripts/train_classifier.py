"""Train the ResNet-50 oil / no-oil classifier on DARTIS.

    python scripts/train_classifier.py --dataset-dir <DARTIS folder> --out-dir <run folder>

Smoke test (tiny, CPU is fine, no weight download):
    python scripts/train_classifier.py --dataset-dir <DARTIS folder> --out-dir runs/smoke \
        --limit 64 --epochs 1 --no-pretrained --num-workers 0

Before training it re-reads the dataset, checks it matches the committed
split, prints counts and class distribution, and checks one batch. It never
loads the test split. Re-running with the same --out-dir resumes from the
last checkpoint (use --no-resume to start over in a new folder instead).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from oilspill.data.patches import CLASSES, class_counts, load_split_patches
from oilspill.utils.config import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/experiment/dartis_resnet50.yaml"))
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--limit", type=int, help="smoke test: at most N patches per split, half per class")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--num-workers", type=int)
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (smoke tests only)")
    ap.add_argument("--no-resume", action="store_true")
    a = ap.parse_args(argv)

    import torch

    from oilspill.training.classifier import balanced_subset, make_loader, train_classifier

    cfg = load_config(a.config)
    for key, value in (("epochs", a.epochs), ("batch_size", a.batch_size),
                       ("num_workers", a.num_workers), ("device", a.device)):
        if value is not None:
            cfg["train"][key] = value
    if a.no_pretrained:
        cfg["model"]["pretrained"] = False
    if a.limit:
        cfg["data"]["limit_per_split"] = a.limit

    # 1. Data: re-read DARTIS and match it to the committed split.
    t0 = time.time()
    split_file = Path(cfg["data"]["split_file"])
    splits = load_split_patches(a.dataset_dir, split_file)
    fingerprint = json.loads(split_file.read_text(encoding="utf-8"))["manifest_sha256"]
    print(f"dataset OK in {time.time() - t0:.0f}s, matches {split_file} (manifest {fingerprint[:12]})")
    splits.pop("test")  # the test split is for the final evaluation only
    if a.limit:
        splits = {k: balanced_subset(v, a.limit, int(cfg["train"]["seed"])) for k, v in splits.items()}
        print(f"SMOKE TEST: using at most {a.limit} patches per split")
    for name, patches in splits.items():
        c = class_counts(patches)
        print(f"  {name:5s} {len(patches):5d} patches  " +
              "  ".join(f"{k}={v} ({100 * v / len(patches):.1f}%)" for k, v in c.items()))

    # 2. Environment and one batch.
    print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name}, {props.total_memory / 2**30:.1f} GiB")
    probe = make_loader(splits["train"], int(cfg["data"]["image_size"]), True,
                        int(cfg["train"]["batch_size"]), 0, 0, False)
    x, y = next(iter(probe))
    print(f"batch check: images {tuple(x.shape)} {x.dtype}, range [{x.min():.2f}, {x.max():.2f}], "
          f"labels {y.tolist()[:16]}{'...' if len(y) > 16 else ''} ({', '.join(f'{i}={c}' for i, c in enumerate(CLASSES))})")

    # 3. Train.
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "config_used.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    summary = train_classifier(cfg, splits, a.out_dir, fingerprint, resume=not a.no_resume)
    (a.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"best model: {a.out_dir / 'best_model.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
