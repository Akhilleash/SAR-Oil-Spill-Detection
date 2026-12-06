"""Create leakage-safe, group-level splits from a manifest CSV.

Example:
    python scripts/make_splits.py --config configs/data/splits_default.yaml \
        --manifest data/interim/dartis/manifest.csv --dataset dartis

Writes data/splits/<dataset>_seed<seed>.json and refuses to overwrite an
existing split file unless --force is given.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oilspill.data.manifest import read_manifest
from oilspill.data.splits import make_splits, save_splits
from oilspill.utils.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/data/splits_default.yaml"))
    ap.add_argument("--seed", type=int, help="Overrides the config seed")
    ap.add_argument("--out", type=Path, help="Default: data/splits/<dataset>_seed<seed>.json")
    ap.add_argument("--force", action="store_true", help="Overwrite an existing split file")
    args = ap.parse_args()

    cfg = load_config(args.config)["splits"]
    seed = args.seed if args.seed is not None else int(cfg["seed"])
    records = read_manifest(args.manifest)
    result = make_splits(
        records,
        seed=seed,
        fractions=cfg.get("fractions"),
        stratify_by_label=bool(cfg.get("stratify_by_label", False)),
        use_official=bool(cfg.get("use_official", True)),
        group_size_bands=int(cfg.get("group_size_bands", 0) or 0),
    )
    out = args.out or Path("data/splits") / f"{args.dataset}_seed{seed}.json"
    save_splits(result, records, out, dataset=args.dataset, force=args.force)

    payload = json.loads(out.read_text(encoding="utf-8"))
    print(f"strategy={payload['strategy']} seed={seed} -> {out}")
    print(json.dumps(payload["summary"], indent=2))
    for w in payload["warnings"]:
        print(f"WARNING: {w}")


if __name__ == "__main__":
    main()
