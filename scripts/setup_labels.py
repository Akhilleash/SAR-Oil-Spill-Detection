"""Create (or update) the GitHub labels used by the job queue. Run once.

    python scripts/setup_labels.py --repo Akhilleash/SAR-Oil-Spill-Detection

Requires the GitHub CLI (`gh`) signed in with access to the repository.
"""

from __future__ import annotations

import argparse
import subprocess

LABELS = {
    "job": ("1d76db", "GPU job for the Colab worker"),
    "pending-approval": ("fbca04", "Job waiting for approval"),
    "queued": ("0e8a16", "Approved; waiting for a worker"),
    "running": ("5319e7", "Claimed by a worker"),
    "succeeded": ("2ea44f", "Job finished successfully"),
    "failed": ("d73a4a", "Job failed or was rejected"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    args = ap.parse_args()
    for name, (color, desc) in LABELS.items():
        subprocess.run(["gh", "label", "create", name, "--repo", args.repo, "--color", color,
                        "--description", desc, "--force"], check=True)
        print(f"label ok: {name}")


if __name__ == "__main__":
    main()
