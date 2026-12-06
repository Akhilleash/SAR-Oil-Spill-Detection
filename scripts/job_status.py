"""List job issues and their states.

    python scripts/job_status.py [--state open|closed|all]
"""

from __future__ import annotations

import argparse
import json
import subprocess

from oilspill.jobs.states import STATE_LABELS
from oilspill.jobs.worker_config import load_worker_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--state", default="open", choices=["open", "closed", "all"])
    ap.add_argument("--worker-config", default="configs/worker/worker.yaml")
    args = ap.parse_args()
    repo = load_worker_config(args.worker_config).repo
    out = subprocess.run(
        ["gh", "issue", "list", "--repo", repo, "--label", "job", "--state", args.state,
         "--limit", "100", "--json", "number,title,labels,updatedAt"],
        check=True, capture_output=True, text=True,
    ).stdout
    issues = json.loads(out)
    if not issues:
        print("no job issues")
    for i in sorted(issues, key=lambda i: i["number"]):
        states = [lab["name"] for lab in i["labels"] if lab["name"] in STATE_LABELS]
        print(f"#{i['number']:<5} {','.join(states) or '?':<17} {i['updatedAt']}  {i['title']}")


if __name__ == "__main__":
    main()
