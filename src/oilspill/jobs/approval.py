"""Authorisation checks that must all pass before a job may run.

A job is runnable only if:

1. the issue was opened by an allowlisted submitter;
2. it was approved: see :func:`find_approval` for the exact rule on label
   events (who, when, and that no later relabel by someone else overrides it);
3. the dataset ID is allowlisted;
4. the config path starts with a prefix allowed for that job type;
5. the commit exists in this repository and is reachable from the protected
   base branch (i.e. it went through code review).

Checking that the config file exists at that commit happens after checkout.
GitHub logins are compared case-insensitively (GitHub treats them that way).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from oilspill.jobs.github import GitHubAPI, Issue, LabelEvent
from oilspill.jobs.spec import JobSpec
from oilspill.jobs.states import JobState
from oilspill.jobs.worker_config import WorkerConfig, normalize_login


@dataclass(frozen=True)
class ApprovalResult:
    approved: bool
    reasons: tuple[str, ...]
    approver: str | None = None
    approved_at: datetime | None = None


def check_static_policy(spec: JobSpec, cfg: WorkerConfig) -> list[str]:
    """Policy checks that need neither GitHub nor the repository."""
    reasons = []
    if spec.dataset not in cfg.datasets:
        reasons.append(f"dataset {spec.dataset!r} is not in the worker allowlist")
    prefixes = cfg.config_prefixes[spec.job_type]
    if not any(spec.config.startswith(p) for p in prefixes):
        reasons.append(
            f"config {spec.config!r} is not under an allowed prefix for {spec.job_type}: {list(prefixes)}"
        )
    return reasons


def find_approval(
    events: list[LabelEvent],
    edited_at: datetime,
    approvers: frozenset[str],
    worker_login: str | None = None,
) -> tuple[LabelEvent | None, str | None]:
    """Return ``(approving event, None)`` or ``(None, reason)``.

    Rules, applied to the issue's label events in time order:

    * Only the **most recent** ``labeled queued`` event counts, so revoking an
      approval and having someone else re-add ``queued`` is not an approval.
      Events made by the worker's own account (stale-job re-queues) are
      skipped, unless that account is itself an approver: then GitHub cannot
      tell its events from the approver's, and the worker instead pins the
      spec of later attempts to the one recorded at the first claim.
    * Its actor must be an allowlisted approver.
    * It must be **strictly later** than the last edit of the issue body (or
      its creation), so editing an approved issue revokes the approval and an
      issue cannot be created already approved.
    * The job must have been labelled ``pending-approval`` before that, i.e.
      it went through the review state.
    """
    worker = normalize_login(worker_login) if worker_login else None
    ordered = sorted(enumerate(events), key=lambda ie: (ie[1].created_at, ie[0]))
    ordered_events = [e for _, e in ordered]
    candidates = [
        e for e in ordered_events
        if e.action == "labeled" and e.label == JobState.QUEUED.value
        and (worker is None or worker in approvers or normalize_login(e.actor) != worker)
    ]
    if not candidates:
        return None, "no approval: no 'queued' label was added by an allowed approver"
    latest = candidates[-1]
    if normalize_login(latest.actor) not in approvers:
        return None, (f"no approval: the latest 'queued' label was added by {latest.actor!r}, "
                      "who is not an allowed approver")
    if not latest.created_at > edited_at:
        return None, ("no approval: the issue body was edited at or after the approval; "
                      "an approver must re-approve the current text")
    if not any(e.action == "labeled" and e.label == JobState.PENDING_APPROVAL.value
               and e.created_at <= latest.created_at for e in ordered_events):
        return None, "no approval: the job was never in 'pending-approval' before being queued"
    return latest, None


def check_approval(
    client: GitHubAPI, issue: Issue, spec: JobSpec, cfg: WorkerConfig,
    worker_login: str | None = None,
) -> ApprovalResult:
    reasons = check_static_policy(spec, cfg)

    if normalize_login(issue.author) not in cfg.submitters:
        reasons.append(f"issue author {issue.author!r} is not an allowed submitter")

    edited_at = client.body_last_edited_at(issue.number) or issue.created_at
    event, why = find_approval(client.list_label_events(issue.number), edited_at,
                               cfg.approvers, worker_login)
    if why:
        reasons.append(why)

    if not client.commit_on_branch(spec.commit, cfg.base_branch):
        reasons.append(
            f"commit {spec.commit[:12]} is not in {cfg.repo} or not reachable from {cfg.base_branch!r}"
        )

    return ApprovalResult(
        not reasons, tuple(reasons),
        event.actor if event else None, event.created_at if event else None,
    )
