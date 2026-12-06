"""Worker configuration (``configs/worker/worker.yaml``).

The worker reads this file from its own checkout of the base branch, never
from a job's commit, so a job cannot widen its own permissions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from oilspill.jobs.spec import JOB_TYPES
from oilspill.utils.config import load_config

GPU_EXTRAS = ("auto", "cpu", "cu126", "cu130")
_LOGIN_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$", re.ASCII)
_BRANCH_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,99}$", re.ASCII)
_KEYS = frozenset({
    "repo", "base_branch", "submitters", "approvers", "datasets", "config_prefixes",
    "poll_seconds", "heartbeat_seconds", "stale_after_minutes", "max_attempts",
    "claim_settle_seconds", "max_runtime_hours", "log_tail_lines", "gpu_extra", "python_version",
})


def normalize_login(login: str) -> str:
    """GitHub logins are case-insensitive; compare them case-folded."""
    return login.casefold()


@dataclass(frozen=True)
class WorkerConfig:
    repo: str
    base_branch: str
    submitters: frozenset[str]
    approvers: frozenset[str]
    datasets: frozenset[str]
    config_prefixes: dict[str, tuple[str, ...]]
    poll_seconds: int = 60
    heartbeat_seconds: int = 120
    stale_after_minutes: int = 30
    max_attempts: int = 3
    claim_settle_seconds: int = 10
    max_runtime_hours: float = 11.5
    log_tail_lines: int = 40
    gpu_extra: str = "auto"
    python_version: str = "3.12"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.repo):
            raise ValueError(f"invalid repo {self.repo!r}")
        if not _BRANCH_RE.fullmatch(self.base_branch) or ".." in self.base_branch:
            raise ValueError(f"invalid base_branch {self.base_branch!r}")
        if not self.approvers:
            raise ValueError("at least one approver is required")
        if not self.submitters:
            raise ValueError("at least one submitter is required")
        for login in (*self.approvers, *self.submitters):
            if not isinstance(login, str) or not _LOGIN_RE.fullmatch(login):
                raise ValueError(f"invalid GitHub login {login!r}")
        # Stored case-folded; compare with normalize_login().
        object.__setattr__(self, "approvers", frozenset(map(normalize_login, self.approvers)))
        object.__setattr__(self, "submitters", frozenset(map(normalize_login, self.submitters)))
        for name in ("poll_seconds", "heartbeat_seconds", "stale_after_minutes",
                     "max_runtime_hours", "log_tail_lines"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if self.claim_settle_seconds < 0:
            raise ValueError("claim_settle_seconds must be >= 0")
        unknown = set(self.config_prefixes) - set(JOB_TYPES)
        missing = set(JOB_TYPES) - set(self.config_prefixes)
        if unknown or missing:
            raise ValueError(f"config_prefixes must cover exactly {JOB_TYPES}")
        for prefixes in self.config_prefixes.values():
            for p in prefixes:
                if not (p.startswith("configs/") and p.endswith("/")) or ".." in p:
                    raise ValueError(f"invalid config prefix {p!r}")
        if self.gpu_extra not in GPU_EXTRAS:
            raise ValueError(f"gpu_extra must be one of {GPU_EXTRAS}")
        if self.heartbeat_seconds * 3 > self.stale_after_minutes * 60:
            raise ValueError("stale_after_minutes must exceed three heartbeat intervals")
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be >= 1")


def load_worker_config(path: str | Path) -> WorkerConfig:
    raw = load_config(path)["worker"]
    unknown = set(raw) - _KEYS
    if unknown:  # a typo such as "approver:" must not be silently ignored
        raise ValueError(f"unknown worker config keys: {sorted(unknown)}")
    return WorkerConfig(
        repo=raw["repo"],
        base_branch=raw.get("base_branch", "main"),
        submitters=frozenset(raw["submitters"]),
        approvers=frozenset(raw["approvers"]),
        datasets=frozenset(raw["datasets"]),
        config_prefixes={k: tuple(v) for k, v in raw["config_prefixes"].items()},
        poll_seconds=int(raw.get("poll_seconds", 60)),
        heartbeat_seconds=int(raw.get("heartbeat_seconds", 120)),
        stale_after_minutes=int(raw.get("stale_after_minutes", 30)),
        max_attempts=int(raw.get("max_attempts", 3)),
        claim_settle_seconds=int(raw.get("claim_settle_seconds", 10)),
        max_runtime_hours=float(raw.get("max_runtime_hours", 11.5)),
        log_tail_lines=int(raw.get("log_tail_lines", 40)),
        gpu_extra=raw.get("gpu_extra", "auto"),
        python_version=str(raw.get("python_version", "3.12")),
    )
