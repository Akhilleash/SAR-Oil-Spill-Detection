"""Per-job lease on Google Drive, with a fencing token.

The lease records which worker runs which *attempt* of a job and when it last
sent a heartbeat. Attempt numbers only increase, so they act as a fencing
token: when a stale job is recovered and attempt ``n+1`` takes the lease, the
holder of attempt ``n`` (if it is somehow still alive) sees :class:`LeaseLost`
at its next heartbeat or checkpoint and stops.

Limitation: Google Drive is not a transactional store. Two workers acting at
the same instant could both believe they hold the lease. The GitHub claim
protocol in the worker narrows this window, and the supported setup is one
worker at a time (see docs/automation_design.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from oilspill.jobs.layout import atomic_write_json, read_json


class LeaseHeld(RuntimeError):
    """Another live holder (or a newer attempt) owns the lease."""


class LeaseLost(RuntimeError):
    """This holder no longer owns the lease; it must stop writing."""


class LeaseCorrupt(LeaseHeld):
    """The lease file exists but cannot be parsed. Treated as held (fail safe)."""


def _ts(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


@dataclass(frozen=True)
class Lease:
    job_id: str
    worker_id: str
    attempt: int
    acquired_utc: datetime
    heartbeat_utc: datetime

    def to_dict(self) -> dict:
        return {
            "job_id": self.job_id,
            "worker_id": self.worker_id,
            "attempt": self.attempt,
            "acquired_utc": _ts(self.acquired_utc),
            "heartbeat_utc": _ts(self.heartbeat_utc),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Lease":
        return cls(
            job_id=d["job_id"],
            worker_id=d["worker_id"],
            attempt=int(d["attempt"]),
            acquired_utc=_parse(d["acquired_utc"]),
            heartbeat_utc=_parse(d["heartbeat_utc"]),
        )

    def is_stale(self, now: datetime, stale_after: timedelta) -> bool:
        return now - self.heartbeat_utc > stale_after


def read_lease(path: Path) -> Lease | None:
    """The current lease, ``None`` if there is none; :class:`LeaseCorrupt` if unreadable."""
    try:
        data = read_json(path)
        return Lease.from_dict(data) if data is not None else None
    except (ValueError, KeyError, TypeError) as e:  # JSONDecodeError is a ValueError
        raise LeaseCorrupt(f"lease file {path.name} is unreadable: {type(e).__name__}") from None


def acquire(
    path: Path, job_id: str, worker_id: str, attempt: int, now: datetime, stale_after: timedelta
) -> Lease:
    """Take the lease for ``attempt``.

    Fails if an equal or newer attempt already holds it, or if an older attempt
    holds it and its heartbeat is still fresh.
    """
    current = read_lease(path)
    if current is not None:
        if current.job_id != job_id:
            raise LeaseHeld(f"lease file belongs to {current.job_id!r}")
        if current.attempt >= attempt:
            raise LeaseHeld(
                f"attempt {current.attempt} (worker {current.worker_id}) already holds this job"
            )
        if not current.is_stale(now, stale_after):
            raise LeaseHeld(
                f"attempt {current.attempt} is still alive (last heartbeat {_ts(current.heartbeat_utc)})"
            )
    lease = Lease(job_id, worker_id, attempt, now, now)
    atomic_write_json(path, lease.to_dict())
    # Read back: if another worker wrote at the same moment, only one of the
    # two renames survives and the other sees it here. (Narrows, does not
    # close, the window on a non-transactional store such as Drive.)
    back = read_lease(path)
    if back is None or (back.worker_id, back.attempt) != (worker_id, attempt):
        raise LeaseHeld("another worker wrote the lease at the same time")
    return lease


def assert_held(path: Path, lease: Lease) -> None:
    """Raise :class:`LeaseLost` unless ``lease`` is still the current holder."""
    try:
        current = read_lease(path)
    except LeaseCorrupt as e:  # cannot prove ownership: stop writing
        raise LeaseLost(str(e)) from None
    if current is None or (current.worker_id, current.attempt) != (lease.worker_id, lease.attempt):
        raise LeaseLost(
            f"lease for {lease.job_id} attempt {lease.attempt} was taken over"
            + (f" by attempt {current.attempt}" if current else "")
        )


def heartbeat(path: Path, lease: Lease, now: datetime) -> Lease:
    assert_held(path, lease)
    renewed = Lease(lease.job_id, lease.worker_id, lease.attempt, lease.acquired_utc, now)
    atomic_write_json(path, renewed.to_dict())
    return renewed
