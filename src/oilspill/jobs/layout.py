"""Google Drive folder layout and atomic file helpers.

All paths are derived from the Drive root and the validated job ID; nothing
here comes from an issue body directly::

    <drive_root>/
      datasets/<dataset_id>/            input data (read by jobs)
      runs/<job_id>/
        job.json                        validated spec + approval record
        lease.json                      current holder (worker, attempt, heartbeat)
        DONE.json                       written once when the job finishes
        checkpoints/ckpt-000001.pt      shared across attempts, for resuming
        attempts/<n>/logs/job.log       stdout/stderr of attempt n
        attempts/<n>/outputs/           outputs of attempt n
        attempts/<n>/metrics.json       metrics written by the entry point
      worker/STOP                       create this file to stop the worker
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from oilspill.jobs.spec import JOB_ID_RE, DATASET_RE


def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temporary file in the same folder, then rename over the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def read_json(path: Path) -> Any | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


@dataclass(frozen=True)
class DriveLayout:
    root: Path

    def dataset_dir(self, dataset_id: str) -> Path:
        if not DATASET_RE.fullmatch(dataset_id):
            raise ValueError(f"invalid dataset id {dataset_id!r}")
        return self.root / "datasets" / dataset_id

    def stop_file(self) -> Path:
        return self.root / "worker" / "STOP"

    def run(self, job_id: str) -> "RunLayout":
        if not JOB_ID_RE.fullmatch(job_id):
            raise ValueError(f"invalid job id {job_id!r}")
        return RunLayout(self.root / "runs" / job_id)


@dataclass(frozen=True)
class RunLayout:
    run_dir: Path

    @property
    def job_file(self) -> Path:
        return self.run_dir / "job.json"

    @property
    def lease_file(self) -> Path:
        return self.run_dir / "lease.json"

    @property
    def done_file(self) -> Path:
        return self.run_dir / "DONE.json"

    @property
    def checkpoint_dir(self) -> Path:
        return self.run_dir / "checkpoints"

    def attempt_dir(self, attempt: int) -> Path:
        if attempt < 1:
            raise ValueError("attempt numbers start at 1")
        return self.run_dir / "attempts" / str(attempt)

    def log_file(self, attempt: int) -> Path:
        return self.attempt_dir(attempt) / "logs" / "job.log"

    def metrics_file(self, attempt: int) -> Path:
        return self.attempt_dir(attempt) / "metrics.json"

    def is_done(self) -> bool:
        return self.done_file.exists()
