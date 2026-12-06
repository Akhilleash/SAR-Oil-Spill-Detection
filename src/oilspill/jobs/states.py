"""Job states, represented on GitHub as issue labels.

Every job issue carries the ``job`` label plus exactly one state label::

    pending-approval --(approver)--> queued --(worker claim)--> running
          |                            |                         |  |  |
          v                            v                         v  |  v
        failed                       failed               succeeded | failed
                                                                    v
                                                    queued (stale-job recovery)

``succeeded`` and ``failed`` are terminal. A retry is a new job.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

JOB_LABEL = "job"


class JobState(str, Enum):
    PENDING_APPROVAL = "pending-approval"
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


STATE_LABELS = frozenset(s.value for s in JobState)
TERMINAL = frozenset({JobState.SUCCEEDED, JobState.FAILED})

TRANSITIONS: dict[JobState, frozenset[JobState]] = {
    JobState.PENDING_APPROVAL: frozenset({JobState.QUEUED, JobState.FAILED}),
    JobState.QUEUED: frozenset({JobState.RUNNING, JobState.FAILED}),
    # RUNNING -> QUEUED only for stale-job recovery.
    JobState.RUNNING: frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.QUEUED}),
    JobState.SUCCEEDED: frozenset(),
    JobState.FAILED: frozenset(),
}


class InvalidTransition(RuntimeError):
    pass


class AmbiguousState(RuntimeError):
    """An issue has zero or several state labels."""


def check_transition(current: JobState, target: JobState) -> None:
    if target not in TRANSITIONS[current]:
        raise InvalidTransition(f"cannot move a job from {current.value!r} to {target.value!r}")


def state_from_labels(labels: Iterable[str]) -> JobState:
    """Return the single state encoded in an issue's labels."""
    found = [lab for lab in labels if lab in STATE_LABELS]
    if len(found) != 1:
        raise AmbiguousState(f"expected exactly one state label, found {sorted(found)}")
    return JobState(found[0])
