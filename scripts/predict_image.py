"""Classify SAR patch images with a trained model.

    python scripts/predict_image.py --model <run folder>/best_model.pt image1.jpg [image2.jpg ...]

Prints one JSON object per image: predicted class, confidence and both class
probabilities. Uses exactly the validation/test preprocessing. The output is
a model classification, not a confirmed oil spill.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--device")
    ap.add_argument("--tta", action="store_true", help="average over 8 flipped/rotated views")
    ap.add_argument("images", type=Path, nargs="+")
    a = ap.parse_args(argv)

    from oilspill.inference.classifier import load_classifier, predict_image

    model, meta, device = load_classifier(a.model, a.device)
    status = 0
    for path in a.images:
        try:
            result = predict_image(model, meta, device, path, tta=a.tta)
        except (OSError, ValueError) as e:
            print(json.dumps({"image": str(path), "error": f"{type(e).__name__}: {e}"}))
            status = 1
            continue
        print(json.dumps({"image": str(path), **result}, indent=2))
    return status


if __name__ == "__main__":
    sys.exit(main())
