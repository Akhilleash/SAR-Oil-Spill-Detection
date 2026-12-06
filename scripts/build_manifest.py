"""Build a dataset's manifest CSV with its registered reader (reads only).

Example (DARTIS, extracted unchanged from the PANGAEA ZIP plus the .tab):
    uv run python scripts/build_manifest.py --dataset dartis --root C:/path/to/dartis

Writes data/interim/<dataset>/manifest.csv (gitignored) and prints the
reader's summary, the manifest fingerprint and any manifest warnings. If the
files do not match the published format, it lists every problem and exits
with status 1 without writing anything.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from oilspill.data.manifest import validate_manifest, write_manifest
from oilspill.data.readers.base import get_reader
from oilspill.data.splits import manifest_fingerprint


def main() -> int:
    import oilspill.data.readers  # noqa: F401  (registers the readers)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="Registered reader name, e.g. dartis")
    ap.add_argument("--root", type=Path, required=True, help="Dataset folder (read only)")
    ap.add_argument("--out", type=Path, help="Default: data/interim/<dataset>/manifest.csv")
    args = ap.parse_args()

    try:
        reader = get_reader(args.dataset)(args.root)
        records = reader.build_manifest()
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    warnings = validate_manifest(records)
    out = args.out or Path("data/interim") / args.dataset / "manifest.csv"
    write_manifest(records, out)

    print(json.dumps(getattr(reader, "summary", {}), indent=2))
    print(f"manifest_sha256={manifest_fingerprint(records)}")
    for w in warnings:
        print(f"WARNING: {w}")
    print(f"{len(records)} samples -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
