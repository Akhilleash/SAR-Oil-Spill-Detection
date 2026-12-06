"""Shared fakes for job-queue tests: in-memory GitHub, controllable clock, fake executor.

No network, credentials or GPU are needed. Temporary folders stand in for Google Drive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pytest

from oilspill.jobs.github import Comment, Issue, LabelEvent
from oilspill.jobs.layout import DriveLayout
from oilspill.jobs.spec import JobSpec, expected_output_dir
from oilspill.jobs.worker import ClaimedJob, ExecResult, Worker
from oilspill.jobs.worker_config import WorkerConfig

T0 = datetime(2026, 12, 6, 10, 0, 0, tzinfo=timezone.utc)
COMMIT = "a" * 40
OWNER = "Akhilleash"


class FakeClock:
    def __init__(self, start: datetime = T0) -> None:
        self.t = start

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)

    def advance(self, **kw) -> None:
        self.t += timedelta(**kw)


@dataclass
class _IssueRec:
    number: int
    title: str
    body: str
    labels: list[str]
    author: str
    created_at: datetime
    state: str = "open"
    edited_at: datetime | None = None


class FakeGitHub:
    def __init__(self, clock: FakeClock, login: str = OWNER) -> None:
        self.clock = clock
        self.login = login
        self.issues: dict[int, _IssueRec] = {}
        self.events: dict[int, list[LabelEvent]] = {}
        self.comments: dict[int, list[Comment]] = {}
        self.branch_commits: set[str] = {COMMIT}
        self._next_comment = 1000
        #: optional hook called after create_comment (to simulate races)
        self.on_comment: Callable[[int, str], None] | None = None

    # -- test helpers --------------------------------------------------------
    def add_issue(self, number: int, body: str, labels: list[str], author: str = OWNER,
                  created_at: datetime | None = None) -> None:
        t = created_at or self.clock.now()
        self.issues[number] = _IssueRec(number, f"job {number}", body, list(labels), author, t)
        # Like GitHub: labels given at creation produce "labeled" events by the author.
        self.events[number] = [LabelEvent("labeled", lab, author, t) for lab in labels]
        self.comments[number] = []

    def label_event(self, number: int, label: str, actor: str, at: datetime | None = None,
                    action: str = "labeled") -> None:
        self.events[number].append(LabelEvent(action, label, actor, at or self.clock.now()))

    def relabel(self, number: int, remove: str, add: str, actor: str) -> None:
        """A person moves an issue from one state label to another."""
        if remove in self.issues[number].labels:
            self.issues[number].labels.remove(remove)
            self.label_event(number, remove, actor, action="unlabeled")
        if add not in self.issues[number].labels:
            self.issues[number].labels.append(add)
        self.label_event(number, add, actor)

    def edit_body(self, number: int, body: str) -> None:
        self.issues[number].body = body
        self.issues[number].edited_at = self.clock.now()

    def add_comment_as(self, number: int, author: str, body: str, at: datetime | None = None) -> Comment:
        self._next_comment += 1
        t = at or self.clock.now()
        c = Comment(self._next_comment, author, body, t, t)
        self.comments[number].append(c)
        return c

    def labels(self, number: int) -> list[str]:
        """Labels as ``["job", <others sorted>]`` for stable comparisons."""
        labels = self.issues[number].labels
        return (["job"] if "job" in labels else []) + sorted(lab for lab in labels if lab != "job")

    # -- GitHubAPI -----------------------------------------------------------
    def authenticated_login(self) -> str:
        return self.login

    def _issue(self, r: _IssueRec) -> Issue:
        return Issue(r.number, r.title, r.body, tuple(r.labels), r.author, r.created_at, r.state)

    def list_issues(self, labels: list[str], state: str = "open") -> list[Issue]:
        out = [r for r in self.issues.values()
               if all(lab in r.labels for lab in labels) and (state == "all" or r.state == state)]
        return [self._issue(r) for r in sorted(out, key=lambda r: (r.created_at, r.number))]

    def get_issue(self, number: int) -> Issue:
        return self._issue(self.issues[number])

    def list_label_events(self, number: int) -> list[LabelEvent]:
        return list(self.events[number])

    def body_last_edited_at(self, number: int) -> datetime | None:
        return self.issues[number].edited_at

    def list_comments(self, number: int) -> list[Comment]:
        return list(self.comments[number])

    def create_comment(self, number: int, body: str) -> Comment:
        c = self.add_comment_as(number, self.login, body)
        if self.on_comment:
            self.on_comment(number, body)
        return c

    def update_comment(self, comment_id: int, body: str) -> None:
        for lst in self.comments.values():
            for i, c in enumerate(lst):
                if c.id == comment_id:
                    lst[i] = Comment(c.id, c.author, body, c.created_at, self.clock.now())
                    return
        raise KeyError(comment_id)

    def add_labels(self, number: int, labels: list[str]) -> None:
        for lab in labels:
            if lab not in self.issues[number].labels:
                self.issues[number].labels.append(lab)
                self.label_event(number, lab, self.login)

    def remove_label(self, number: int, label: str) -> None:
        if label in self.issues[number].labels:
            self.issues[number].labels.remove(label)
            self.label_event(number, label, self.login, action="unlabeled")

    def commit_on_branch(self, commit: str, branch: str) -> bool:
        return commit in self.branch_commits


@dataclass
class FakeExecutor:
    result: ExecResult = field(default_factory=lambda: ExecResult(0, "ok", {"accuracy": 0.5}, 60.0))
    calls: list[ClaimedJob] = field(default_factory=list)
    beats: int = 0
    action: Callable[[ClaimedJob, Callable[[], None]], None] | None = None

    def execute(self, job: ClaimedJob, heartbeat: Callable[[], None]) -> ExecResult:
        self.calls.append(job)
        heartbeat()
        self.beats += 1
        if self.action:
            self.action(job, heartbeat)
        return self.result


def make_spec(job_id: str = "train-20261206T095900Z-abc123", **over) -> JobSpec:
    fields = dict(job_id=job_id, job_type="train", commit=COMMIT,
                  config="configs/experiment/baseline.yaml", dataset="dartis",
                  output_dir=expected_output_dir(job_id), created_utc="2026-12-06T09:59:00Z",
                  resume="auto")
    fields.update(over)
    return JobSpec(**fields)


def issue_body(spec: JobSpec) -> str:
    return f"Submitted job.\n\n{spec.to_yaml_block()}\n"


def make_cfg(**over) -> WorkerConfig:
    fields = dict(
        repo="Akhilleash/SAR-Oil-Spill-Detection", base_branch="main",
        submitters=frozenset({OWNER}), approvers=frozenset({OWNER}),
        datasets=frozenset({"dartis", "m4d"}),
        config_prefixes={"inspect_dataset": ("configs/inspect/",), "train": ("configs/experiment/",),
                         "evaluate": ("configs/experiment/",), "predict": ("configs/experiment/",)},
        poll_seconds=60, heartbeat_seconds=60, stale_after_minutes=30, max_attempts=2,
        claim_settle_seconds=5,
    )
    fields.update(over)
    return WorkerConfig(**fields)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


@pytest.fixture
def gh(clock: FakeClock) -> FakeGitHub:
    return FakeGitHub(clock)


@pytest.fixture
def drive(tmp_path: Path) -> DriveLayout:
    return DriveLayout(tmp_path / "drive")


@pytest.fixture
def executor() -> FakeExecutor:
    return FakeExecutor()


@pytest.fixture
def worker(gh: FakeGitHub, drive: DriveLayout, executor: FakeExecutor, clock: FakeClock) -> Worker:
    return Worker(gh, make_cfg(), drive, executor, "worker-A", OWNER, clock=clock,
                  log=lambda m: None, secrets=("ghp_" + "S" * 36,))


def queue_approved_job(gh: FakeGitHub, number: int = 1, spec: JobSpec | None = None,
                       approver: str = OWNER) -> JobSpec:
    """Add an issue that an approver has moved from pending-approval to queued."""
    spec = spec or make_spec()
    gh.add_issue(number, issue_body(spec), ["job", "pending-approval"])
    gh.clock.advance(minutes=1)
    gh.relabel(number, "pending-approval", "queued", approver)
    return spec
