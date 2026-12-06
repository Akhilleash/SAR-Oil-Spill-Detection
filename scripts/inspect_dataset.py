"""Inspect a raw dataset folder and write a facts-only format report.

Example:
    python scripts/inspect_dataset.py data/raw/dartis --name dartis --duplicates

Writes:
    docs/dataset_reports/<name>.md      (human-readable, commit this)
    docs/dataset_reports/<name>.json    (machine-readable)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from oilspill.data.inspection import inspect_dataset, report_to_markdown


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="Dataset folder, e.g. data/raw/dartis")
    ap.add_argument("--name", required=True, help="Report name, e.g. dartis")
    ap.add_argument("--out-dir", type=Path, default=Path("docs/dataset_reports"))
    ap.add_argument("--samples", type=int, default=5, help="Files sampled per (folder, [prefix,] extension)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duplicates", action="store_true", help="Hash images to find exact duplicates (slow)")
    ap.add_argument("--prefix-separator", default=None,
                    help='Also group files by the filename part before this string, e.g. "-" for DARTIS')
    args = ap.parse_args()

    report = inspect_dataset(args.root, args.samples, args.seed, args.duplicates, args.prefix_separator)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.name}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (args.out_dir / f"{args.name}.md").write_text(report_to_markdown(report), encoding="utf-8")
    print(f"{report['file_count']} files inspected -> {args.out_dir / (args.name + '.md')}")


if __name__ == "__main__":
    main()
