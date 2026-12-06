"""Shared argument parsing and run bookkeeping for job entry points."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oilspill.training.checkpoint import file_sha256
from oilspill.utils.config import load_config

# Exit codes reported back to GitHub.
EXIT_OK = 0
EXIT_NOT_IMPLEMENTED = 2
EXIT_BAD_INPUT = 3


@dataclass(frozen=True)
class JobArgs:
    job_id: str
    commit: str
    attempt: int
    config: Path
    dataset_dir: Path
    run_dir: Path  # this attempt's folder
    checkpoint_dir: Path  # shared across attempts
    lease_file: Path
    resume: str


def parse_args(description: str, argv: list[str] | None = None) -> JobArgs:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--job-id", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--attempt", type=int, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--checkpoint-dir", type=Path, required=True)
    ap.add_argument("--lease-file", type=Path, required=True)
    ap.add_argument("--resume", default="auto")
    a = ap.parse_args(argv)
    return JobArgs(a.job_id, a.commit, a.attempt, a.config, a.dataset_dir, a.run_dir,
                   a.checkpoint_dir, a.lease_file, a.resume)


def environment_info() -> dict[str, Any]:
    info: dict[str, Any] = {"python": sys.version.split()[0], "platform": platform.platform()}
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        info["torch"] = None
    return info


def start_run(args: JobArgs, job_type: str) -> dict[str, Any]:
    """Load the config and write run_info.json. Raises on unreadable config."""
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = load_config(args.config)
    info = {
        "job_id": args.job_id,
        "job_type": job_type,
        "commit": args.commit,
        "attempt": args.attempt,
        "config_sha256": file_sha256(args.config),
        "resume": args.resume,
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment_info(),
    }
    (args.run_dir / "run_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: info[k] for k in ("job_id", "job_type", "attempt", "environment")}))
    return config


def write_metrics(args: JobArgs, metrics: dict[str, Any]) -> None:
    (args.run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def not_implemented(job_type: str, argv: list[str] | None = None) -> int:
    """Validate inputs and record the run, then stop: the job type has no implementation yet."""
    args = parse_args(f"{job_type} (not implemented yet)", argv)
    try:
        start_run(args, job_type)
    except Exception as e:  # bad/missing config
        print(f"ERROR: cannot read config {args.config.name}: {e}", file=sys.stderr)
        return EXIT_BAD_INPUT
    print(
        f"ERROR: job type '{job_type}' is not implemented yet. The worker infrastructure "
        "ran correctly; the training/evaluation code arrives in a later phase.",
        file=sys.stderr,
    )
    return EXIT_NOT_IMPLEMENTED
