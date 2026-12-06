"""Submit a GPU job as a GitHub issue (state: pending-approval).

    python scripts/submit_job.py --type inspect_dataset --dataset dartis \
        --config configs/inspect/default.yaml

The job runs the code at --commit (default: the current tip of origin/main).
The script checks locally that the commit is on origin/main and that the
config exists at that commit, validates the spec with the same code the
worker uses, then opens the issue with `gh`.

It never approves the job: a human approver must change the label from
`pending-approval` to `queued`.
"""

from __future__ import annotations

import argparse
import re
import secrets
import subprocess
import sys
from datetime import datetime, timezone

from oilspill.jobs.approval import check_static_policy
from oilspill.jobs.spec import JOB_TYPES, JobSpecError, expected_output_dir, new_job_id, validate_spec
from oilspill.jobs.worker_config import load_worker_config


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", required=True, choices=JOB_TYPES)
    ap.add_argument("--config", required=True, help="path inside the repo, e.g. configs/inspect/default.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--commit", help="full SHA on origin/main (default: origin/main tip)")
    ap.add_argument("--resume", default="auto", help="auto | none | ckpt-000012.pt")
    ap.add_argument("--worker-config", default="configs/worker/worker.yaml")
    ap.add_argument("--dry-run", action="store_true", help="print the issue instead of creating it")
    args = ap.parse_args()

    cfg = load_worker_config(args.worker_config)
    if args.commit is not None and not re.fullmatch(r"[0-9a-f]{7,40}", args.commit):
        print("ERROR: --commit must be a hexadecimal commit SHA.", file=sys.stderr)
        return 1
    git("fetch", "-q", "origin", cfg.base_branch)
    base = f"origin/{cfg.base_branch}"
    commit = args.commit or git("rev-parse", base)
    commit = git("rev-parse", "--verify", f"{commit}^{{commit}}")
    if subprocess.run(["git", "merge-base", "--is-ancestor", commit, base]).returncode != 0:
        print(f"ERROR: {commit[:12]} is not on {base}. Merge the code first.", file=sys.stderr)
        return 1
    if subprocess.run(["git", "cat-file", "-e", f"{commit}:{args.config}"],
                      capture_output=True).returncode != 0:
        print(f"ERROR: {args.config} does not exist at {commit[:12]}.", file=sys.stderr)
        return 1

    now = datetime.now(timezone.utc).replace(microsecond=0)
    job_id = new_job_id(args.type, now, secrets.token_hex(3))
    try:
        spec = validate_spec({
            "job_id": job_id, "job_type": args.type, "commit": commit, "config": args.config,
            "dataset": args.dataset, "output_dir": expected_output_dir(job_id),
            "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "resume": args.resume,
        })
    except JobSpecError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    problems = check_static_policy(spec, cfg)  # same rules the worker applies
    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        return 1

    title = f"[job] {spec.job_type} {spec.dataset} ({spec.job_id})"
    body = "\n".join([
        f"Job `{spec.job_id}`: **{spec.job_type}** on dataset `{spec.dataset}` at commit "
        f"`{spec.commit[:12]}` with `{spec.config}`.",
        "",
        "To approve: replace the `pending-approval` label with `queued`. "
        "Editing this issue after approval revokes the approval.",
        "",
        spec.to_yaml_block(),
    ])
    if args.dry_run:
        print(title, body, sep="\n\n")
        return 0
    url = subprocess.run(
        ["gh", "issue", "create", "--repo", cfg.repo, "--title", title, "--body-file", "-",
         "--label", "job", "--label", "pending-approval"],
        input=body, check=True, capture_output=True, text=True,
    ).stdout.strip()
    print(f"Submitted {spec.job_id}: {url}")
    print("Waiting for approval (label `queued`).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
