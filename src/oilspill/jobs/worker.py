"""The job worker: polls GitHub, runs approved jobs, reports back.

One iteration (:meth:`Worker.poll_once`):

1. **Recover stale jobs.** A ``running`` job whose last heartbeat (Drive lease
   or GitHub status comment) is older than ``stale_after_minutes`` is put
   back to ``queued`` for a new attempt (it resumes from its latest
   checkpoint), or marked ``failed`` after ``max_attempts``.
2. **Pick the oldest ``queued`` job**, then validate its spec, reject
   duplicate job IDs, honour an existing ``DONE`` marker and check approval
   (:mod:`oilspill.jobs.approval`).
3. **Claim it.** Post a claim comment, move it to ``running``, wait
   ``claim_settle_seconds``, and continue only if this worker's claim is the
   earliest for this attempt. Then take the Drive lease for the attempt.
4. **Execute** through the executor (fixed entry point; see
   :mod:`oilspill.jobs.runner`), sending heartbeats to the lease and the
   status comment.
5. **Report** the result, metrics or log tail, write ``DONE.json`` and set
   ``succeeded`` or ``failed``.

Only marker comments written by the worker's own GitHub account count; marker
text posted by anyone else is ignored.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

from oilspill.jobs import lease as lease_mod
from oilspill.jobs.approval import check_approval
from oilspill.jobs.github import Comment, GitHubAPI, GitHubError, Issue
from oilspill.jobs.layout import DriveLayout, RunLayout, atomic_write_json, read_json
from oilspill.jobs.runner import EXIT_LEASE_LOST, EXIT_TIMEOUT, redact, secret_forms
from oilspill.jobs.spec import JobSpec, JobSpecError, parse_issue_body
from oilspill.jobs.states import (
    JOB_LABEL,
    AmbiguousState,
    JobState,
    check_transition,
    state_from_labels,
)
from oilspill.jobs.worker_config import WorkerConfig, load_worker_config

CLAIM_TAG = "oilspill-claim"
STATUS_TAG = "oilspill-status"
_MARKER_RE = re.compile(r"<!-- (oilspill-claim|oilspill-status) (\{[^<>]{0,500}\}) -->")
_METRIC_KEY_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def ts(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def marker(tag: str, data: dict[str, Any]) -> str:
    return f"<!-- {tag} {json.dumps(data, sort_keys=True, separators=(',', ':'))} -->"


@dataclass(frozen=True)
class Marker:
    tag: str
    data: dict[str, Any]
    comment: Comment


def trusted_markers(comments: list[Comment], login: str, tag: str) -> list[Marker]:
    """Marker comments authored by the worker's own account only."""
    out = []
    for c in comments:
        if c.author != login:
            continue
        m = _MARKER_RE.search(c.body)
        if m and m.group(1) == tag:
            try:
                data = json.loads(m.group(2))
            except json.JSONDecodeError:
                continue
            if isinstance(data, dict) and isinstance(data.get("attempt"), int):
                out.append(Marker(tag, data, c))
    return out


@dataclass(frozen=True)
class ClaimedJob:
    issue: Issue
    spec: JobSpec
    attempt: int
    run: RunLayout
    lease: lease_mod.Lease
    status_comment_id: int


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    log_tail: str = ""
    metrics: dict[str, Any] | None = None
    duration_seconds: float = 0.0


class Executor(Protocol):
    def execute(self, job: ClaimedJob, heartbeat: Callable[[], None]) -> ExecResult: ...


class Clock(Protocol):
    def now(self) -> datetime: ...
    def sleep(self, seconds: float) -> None: ...


class SystemClock:
    def now(self) -> datetime:
        return utcnow()

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


def sanitize_metrics(metrics: Any, limit: int = 50) -> dict[str, Any]:
    if not isinstance(metrics, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in metrics.items():
        if len(out) >= limit:
            break
        if isinstance(k, str) and _METRIC_KEY_RE.fullmatch(k) and isinstance(v, (int, float, bool)):
            out[k] = v
    return out


def _fence_safe(text: str, max_chars: int = 6000) -> str:
    text = text.replace("```", "'''")
    return text[-max_chars:]


class Worker:
    def __init__(
        self,
        client: GitHubAPI,
        cfg: WorkerConfig,
        drive: DriveLayout,
        executor: Executor,
        worker_id: str,
        login: str,
        clock: Clock | None = None,
        log: Callable[[str], None] = print,
        secrets: tuple[str, ...] = (),
    ) -> None:
        self.gh = client
        self.cfg = cfg
        self.drive = drive
        self.executor = executor
        self.worker_id = worker_id
        self.login = login
        self.clock = clock or SystemClock()
        self.log = log
        self.secrets = secrets
        self.stale_after = timedelta(minutes=cfg.stale_after_minutes)

    # ------------------------------------------------------------------ labels
    def _set_state(self, issue: Issue, current: JobState, target: JobState) -> None:
        check_transition(current, target)
        self.gh.add_labels(issue.number, [target.value])
        self.gh.remove_label(issue.number, current.value)

    def _reconcile_with_done(self, issue: Issue, current: JobState, done: dict[str, Any]) -> None:
        """Make the label match DONE.json, the record of how the job actually ended.

        This is the one path that bypasses :data:`TRANSITIONS`: e.g. a job that
        finished but whose label update was lost, then got re-queued. It never
        starts work; it only records an outcome that already happened.
        """
        try:
            target = JobState(done.get("state"))
        except ValueError:
            self.log(f"#{issue.number}: DONE.json has an unknown state; leaving labels alone")
            return
        if target not in (JobState.SUCCEEDED, JobState.FAILED) or target is current:
            return
        self.log(f"#{issue.number}: label {current.value} -> {target.value} to match DONE.json")
        self.gh.create_comment(
            issue.number,
            f"Job already finished as **{target.value}** (attempt {done.get('attempt')}) according to "
            f"`DONE.json` on Drive; updating the label. It will not run again.",
        )
        self.gh.add_labels(issue.number, [target.value])
        self.gh.remove_label(issue.number, current.value)

    def _fail(self, issue: Issue, current: JobState, reason: str) -> None:
        self.log(f"#{issue.number}: rejected/failed: {reason}")
        self.gh.create_comment(issue.number, f"**Job failed** ({self.worker_id}):\n\n{redact(reason, self.secrets)}")
        self._set_state(issue, current, JobState.FAILED)

    # ----------------------------------------------------------- stale jobs
    def _read_lease_quietly(self, run: RunLayout) -> lease_mod.Lease | None:
        try:
            return lease_mod.read_lease(run.lease_file)
        except lease_mod.LeaseCorrupt as e:
            self.log(f"{run.run_dir.name}: {e}")
            return None

    def _last_heartbeat(self, issue: Issue, spec: JobSpec, comments: list[Comment]) -> datetime:
        """Most recent sign of life from *any* attempt.

        Deliberately not limited to the newest attempt number: a claim for
        attempt n+1 that lost the lease race must not make a healthy attempt n
        look dead.
        """
        times = [issue.created_at]
        times += [m.comment.created_at for m in trusted_markers(comments, self.login, CLAIM_TAG)]
        times += [m.comment.updated_at for m in trusted_markers(comments, self.login, STATUS_TAG)]
        lease = self._read_lease_quietly(self.drive.run(spec.job_id))
        if lease is not None:
            times.append(lease.heartbeat_utc)
        return max(times)

    def _read_done(self, run: RunLayout) -> dict[str, Any] | None:
        """DONE.json, or a placeholder if it exists but is unreadable (never re-run then)."""
        try:
            done = read_json(run.done_file)
        except ValueError:
            return {"state": "unknown"}
        if done is None:
            return None
        return done if isinstance(done, dict) else {"state": "unknown"}

    def recover_stale(self) -> list[str]:
        recovered = []
        now = self.clock.now()
        for issue in self.gh.list_issues([JOB_LABEL, JobState.RUNNING.value]):
            try:
                if state_from_labels(issue.labels) is not JobState.RUNNING:
                    continue
                spec = parse_issue_body(issue.body, now=now)
            except (AmbiguousState, JobSpecError) as e:
                self.log(f"#{issue.number}: skipping stale check: {e}")
                continue
            run = self.drive.run(spec.job_id)
            done = self._read_done(run)
            if done is not None:  # finished, but the label update was lost
                self._reconcile_with_done(issue, JobState.RUNNING, done)
                continue
            comments = self.gh.list_comments(issue.number)
            attempt = self._attempts_used(comments, run)
            last = self._last_heartbeat(issue, spec, comments)
            if now - last <= self.stale_after:
                continue
            age = int((now - last).total_seconds() // 60)
            if attempt >= self.cfg.max_attempts:
                self._fail(issue, JobState.RUNNING,
                           f"No heartbeat for {age} min and {attempt} attempt(s) used "
                           f"(max {self.cfg.max_attempts}). Submit a new job to retry.")
                atomic_write_json(run.done_file, {"state": "failed", "reason": "stale", "attempt": attempt,
                                                  "finished_utc": ts(now)})
            else:
                self.gh.create_comment(
                    issue.number,
                    f"**Stale job recovered** by `{self.worker_id}`: no heartbeat for {age} min "
                    f"(attempt {attempt}). Re-queued; the next attempt resumes from the latest "
                    "checkpoint if one exists.",
                )
                self._set_state(issue, JobState.RUNNING, JobState.QUEUED)
            recovered.append(spec.job_id)
        return recovered

    def _attempts_used(self, comments: list[Comment], run: RunLayout) -> int:
        claims = trusted_markers(comments, self.login, CLAIM_TAG)
        used = max((m.data["attempt"] for m in claims), default=0)
        lease = self._read_lease_quietly(run)
        return max(used, lease.attempt if lease else 0)

    def _spec_matches_first_claim(self, run: RunLayout, spec: JobSpec) -> str | None:
        """For a retried job: the spec must be exactly the one claimed the first time."""
        try:
            record = read_json(run.job_file)
        except ValueError:
            return "job.json on Drive is unreadable; refusing to retry"
        if record is None:
            return None
        if not isinstance(record, dict) or record.get("spec") != spec.to_dict():
            return ("the job spec differs from the one recorded when the job was first claimed "
                    "(job.json on Drive); submit a new job instead of editing this one")
        return None

    # ----------------------------------------------------------- selection
    def _job_ids_by_issue(self) -> dict[str, list[int]]:
        ids: dict[str, list[int]] = {}
        for issue in self.gh.list_issues([JOB_LABEL], state="all"):
            try:
                spec = parse_issue_body(issue.body, now=self.clock.now() + timedelta(days=1))
            except JobSpecError:
                continue
            ids.setdefault(spec.job_id, []).append(issue.number)
        return ids

    def next_job(self) -> tuple[Issue, JobSpec] | None:
        queued = self.gh.list_issues([JOB_LABEL, JobState.QUEUED.value])
        if not queued:
            return None
        id_map = self._job_ids_by_issue()
        for issue in sorted(queued, key=lambda i: (i.created_at, i.number)):
            try:
                state = state_from_labels(issue.labels)
            except AmbiguousState as e:
                self.log(f"#{issue.number}: skipped, {e}")
                continue
            if state is not JobState.QUEUED:
                continue
            try:
                spec = parse_issue_body(issue.body, now=self.clock.now())
            except JobSpecError as e:
                self._fail(issue, state, f"Invalid job spec: {e}")
                continue
            owners = sorted(id_map.get(spec.job_id, [issue.number]))
            if owners[0] != issue.number:
                self._fail(issue, state, f"Duplicate job_id {spec.job_id}: already used by issue #{owners[0]}.")
                continue
            run = self.drive.run(spec.job_id)
            done = self._read_done(run)
            if done is not None:
                self._reconcile_with_done(issue, state, done)
                continue
            changed = self._spec_matches_first_claim(run, spec)
            if changed:
                self._fail(issue, state, changed)
                continue
            approval = check_approval(self.gh, issue, spec, self.cfg, worker_login=self.login)
            if not approval.approved:
                self._fail(issue, state, "Not runnable:\n" + "\n".join(f"- {r}" for r in approval.reasons))
                continue
            return issue, spec
        return None

    # --------------------------------------------------------------- claim
    def claim(self, issue: Issue, spec: JobSpec) -> ClaimedJob | None:
        run = self.drive.run(spec.job_id)
        current = self._read_lease_quietly(run)
        if current is not None and not current.is_stale(self.clock.now(), self.stale_after):
            self.log(f"#{issue.number}: attempt {current.attempt} still has a fresh lease; not claiming")
            return None
        attempt = self._attempts_used(self.gh.list_comments(issue.number), run) + 1
        if attempt > self.cfg.max_attempts:
            self._fail(issue, JobState.QUEUED, f"Attempt limit reached ({self.cfg.max_attempts}).")
            return None
        nonce = uuid.uuid4().hex
        self.gh.create_comment(
            issue.number,
            marker(CLAIM_TAG, {"attempt": attempt, "worker": self.worker_id, "nonce": nonce})
            + f"\nClaimed by worker `{self.worker_id}` (attempt {attempt}).",
        )
        self._set_state(issue, JobState.QUEUED, JobState.RUNNING)
        self.clock.sleep(self.cfg.claim_settle_seconds)

        contenders = [m for m in trusted_markers(self.gh.list_comments(issue.number), self.login, CLAIM_TAG)
                      if m.data["attempt"] == attempt]
        winner = min(contenders, key=lambda m: m.comment.id) if contenders else None
        if winner is None or winner.data.get("nonce") != nonce:
            self.log(f"#{issue.number}: another worker won the claim for attempt {attempt}; backing off")
            return None

        now = self.clock.now()
        try:
            lease = lease_mod.acquire(run.lease_file, spec.job_id, self.worker_id, attempt, now, self.stale_after)
        except lease_mod.LeaseHeld as e:
            self.gh.create_comment(issue.number, f"Worker `{self.worker_id}` could not take the Drive lease: {e}")
            self.log(f"#{issue.number}: lease held ({e}); leaving it to stale recovery")
            return None
        atomic_write_json(run.job_file, {"spec": spec.to_dict(), "issue": issue.number,
                                         "attempt": attempt, "worker_id": self.worker_id,
                                         "claimed_utc": ts(now)})
        status = self.gh.create_comment(issue.number, self._status_body(spec, attempt, "starting", now))
        return ClaimedJob(issue, spec, attempt, run, lease, status.id)

    def _status_body(self, spec: JobSpec, attempt: int, phase: str, now: datetime) -> str:
        return (
            marker(STATUS_TAG, {"attempt": attempt, "phase": phase, "heartbeat_utc": ts(now)})
            + f"\n**Status:** {phase} — attempt {attempt}, worker `{self.worker_id}`, "
            f"commit `{spec.commit[:12]}`, last heartbeat {ts(now)}."
        )

    # ------------------------------------------------------------- execute
    def execute(self, job: ClaimedJob) -> ExecResult:
        state = {"lease": job.lease}

        def heartbeat() -> None:
            now = self.clock.now()
            try:
                state["lease"] = lease_mod.heartbeat(job.run.lease_file, state["lease"], now)
            except OSError as e:  # transient Drive I/O error: keep the job, retry next beat
                self.log(f"lease heartbeat failed ({type(e).__name__}); retrying next interval")
                return
            # LeaseLost propagates: a newer attempt owns the job and this one must stop.
            try:
                self.gh.update_comment(job.status_comment_id, self._status_body(job.spec, job.attempt, "running", now))
            except GitHubError as e:  # GitHub hiccups must not kill the job
                self.log(f"heartbeat comment update failed: {e}")

        try:
            return self.executor.execute(job, heartbeat)
        except lease_mod.LeaseLost as e:
            self.log(f"{job.spec.job_id}: {e}")
            return ExecResult(EXIT_LEASE_LOST, str(e))

    def report(self, job: ClaimedJob, result: ExecResult) -> JobState | None:
        spec, issue, now = job.spec, job.issue, self.clock.now()
        if result.exit_code == EXIT_LEASE_LOST:
            self.log(f"{spec.job_id}: lease lost; a newer attempt owns this job, not reporting")
            return None
        try:
            lease_mod.assert_held(job.run.lease_file, job.lease)
        except lease_mod.LeaseLost as e:
            self.log(f"{spec.job_id}: {e}; not reporting")
            return None

        succeeded = result.exit_code == 0
        target = JobState.SUCCEEDED if succeeded else JobState.FAILED
        metrics = sanitize_metrics(result.metrics)
        atomic_write_json(job.run.done_file, {
            "state": target.value, "attempt": job.attempt, "exit_code": result.exit_code,
            "finished_utc": ts(now), "worker_id": self.worker_id, "metrics": metrics,
        })
        where = f"`runs/{spec.job_id}/attempts/{job.attempt}/` on Google Drive"
        if succeeded:
            lines = [f"**Job succeeded** — `{spec.job_id}`, attempt {job.attempt}, "
                     f"{result.duration_seconds / 60:.1f} min. Outputs: {where}."]
            if metrics:
                lines += ["", "| metric | value |", "|---|---|"]
                lines += [f"| `{k}` | {v} |" for k, v in metrics.items()]
        else:
            reason = {EXIT_TIMEOUT: "timed out", 2: "job type not implemented yet",
                      3: "bad input (config or dataset)"}.get(result.exit_code, "error")
            lines = [f"**Job failed** — `{spec.job_id}`, attempt {job.attempt}, exit code "
                     f"{result.exit_code} ({reason}). Full log: {where}.", "",
                     "Last log lines:", "```text",
                     _fence_safe(redact(result.log_tail, self.secrets)), "```"]
        self.gh.update_comment(job.status_comment_id, self._status_body(spec, job.attempt, target.value, now))
        self.gh.create_comment(issue.number, "\n".join(lines))
        self._set_state(issue, JobState.RUNNING, target)
        return target

    # ---------------------------------------------------------------- loop
    def poll_once(self) -> str | None:
        self.recover_stale()
        picked = self.next_job()
        if picked is None:
            return None
        issue, spec = picked
        job = self.claim(issue, spec)
        if job is None:
            return None
        self.log(f"#{issue.number}: running {spec.job_id} (attempt {job.attempt})")
        result = self.execute(job)
        self.report(job, result)
        return spec.job_id

    def run(self, max_idle_minutes: float, max_jobs: int | None = None) -> int:
        """Poll until the STOP file appears, idle time runs out or max_jobs ran."""
        done, idle_since = 0, self.clock.now()
        self.log(f"worker {self.worker_id} polling {self.cfg.repo} as {self.login}")
        while True:
            if self.drive.stop_file().exists():
                self.log("STOP file found; stopping")
                break
            try:
                job_id = self.poll_once()
            except GitHubError as e:
                self.log(f"GitHub error: {e}; retrying after the poll interval")
                job_id = None
            if job_id:
                done += 1
                idle_since = self.clock.now()
                if max_jobs is not None and done >= max_jobs:
                    break
                continue
            if self.clock.now() - idle_since > timedelta(minutes=max_idle_minutes):
                self.log(f"idle for {max_idle_minutes} min; stopping")
                break
            self.clock.sleep(self.cfg.poll_seconds)
        return done


# --------------------------------------------------------------------------- #
# Real executor (Colab)
# --------------------------------------------------------------------------- #
class SubprocessExecutor:
    """Checks out the job commit, syncs its locked env and runs the entry point."""

    def __init__(self, cfg: WorkerConfig, drive: DriveLayout, sources: Any, extra: str, uv: str = "uv") -> None:
        self.cfg, self.drive, self.sources, self.extra, self.uv = cfg, drive, sources, extra, uv

    def execute(self, job: ClaimedJob, heartbeat: Callable[[], None]) -> ExecResult:
        from oilspill.jobs.runner import JobPaths, build_command, child_env, resolve_config, run_process, tail

        spec, run, start = job.spec, job.run, time.monotonic()
        log_file = run.log_file(job.attempt)
        try:
            src = self.sources.checkout(spec.commit)
            config = resolve_config(src, spec.config)
            heartbeat()
            venv = self.sources.sync(src, self.extra, log_file)
            heartbeat()
        except lease_mod.LeaseLost:
            raise
        except Exception as e:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as f:
                f.write(f"\nSETUP ERROR: {e}\n")
            return ExecResult(3, tail(log_file, self.cfg.log_tail_lines), None, time.monotonic() - start)

        paths = JobPaths(src, config, self.drive.dataset_dir(spec.dataset), run.attempt_dir(job.attempt),
                         run.checkpoint_dir, run.lease_file, log_file)
        argv = build_command(self.uv, spec, job.attempt, paths)
        env = child_env(os.environ, {"UV_PROJECT_ENVIRONMENT": str(venv), "UV_PYTHON": self.cfg.python_version})
        code = run_process(argv, cwd=src, env=env, log_file=log_file, heartbeat=heartbeat,
                           heartbeat_seconds=self.cfg.heartbeat_seconds,
                           timeout_seconds=self.cfg.max_runtime_hours * 3600)
        if code == EXIT_LEASE_LOST:
            raise lease_mod.LeaseLost("lease lost while running")
        metrics = read_json(run.metrics_file(job.attempt)) if code == 0 else None
        return ExecResult(code, tail(log_file, self.cfg.log_tail_lines), metrics, time.monotonic() - start)


def main(argv: list[str] | None = None) -> int:
    from oilspill.jobs.github import GitHubClient
    from oilspill.jobs.gpu import GpuUnavailable, choose_extra, detect_gpu
    from oilspill.jobs.runner import SourceManager

    ap = argparse.ArgumentParser(description="Run the Colab GPU job worker.")
    ap.add_argument("--worker-config", type=Path, default=Path("configs/worker/worker.yaml"))
    ap.add_argument("--drive-root", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, default=Path("/content/oilspill-worker"))
    ap.add_argument("--worker-id", default=f"colab-{socket.gethostname()[:12]}-{uuid.uuid4().hex[:6]}")
    ap.add_argument("--max-idle-minutes", type=float, default=60)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--allow-cpu", action="store_true", help="testing only: run jobs without a GPU")
    ap.add_argument("--token-stdin", action="store_true",
                    help="read the GitHub token from the first line of stdin (what the notebook does)")
    args = ap.parse_args(argv)

    # Prefer stdin: an environment variable stays readable in /proc/<pid>/environ
    # of this process (and of `uv run`) for its whole lifetime.
    if args.token_stdin:
        token = sys.stdin.readline().strip()
    else:
        token = os.environ.pop("OILSPILL_GITHUB_TOKEN", "")
    if not token:
        print("ERROR: no GitHub token (the notebook reads it from Colab Secrets and passes it "
              "on stdin with --token-stdin).", file=sys.stderr)
        return 2
    cfg = load_worker_config(args.worker_config)
    try:
        info = None if args.allow_cpu else detect_gpu()
        extra = "cpu" if args.allow_cpu else choose_extra(info, cfg.gpu_extra)
    except GpuUnavailable as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 3
    if info:
        print(f"GPU: {', '.join(info.names)} | driver {info.driver_version} | "
              f"max CUDA {info.max_cuda[0]}.{info.max_cuda[1]} | PyTorch extra: {extra}")

    client = GitHubClient(cfg.repo, token)
    login = client.authenticated_login()
    drive = DriveLayout(args.drive_root)
    sources = SourceManager(cfg.repo, args.workdir, token=token, python_version=cfg.python_version)
    worker = Worker(client, cfg, drive, SubprocessExecutor(cfg, drive, sources, extra), args.worker_id,
                    login, secrets=secret_forms(token))
    try:
        ran = worker.run(args.max_idle_minutes, args.max_jobs)
    except KeyboardInterrupt:
        print("Interrupted. A job left 'running' is recovered automatically after "
              f"{cfg.stale_after_minutes} min without heartbeat.")
        return 130
    print(f"worker stopped after {ran} job(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
