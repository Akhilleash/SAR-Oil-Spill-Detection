"""End-to-end worker behaviour against an in-memory GitHub and a temporary 'Drive'."""

from datetime import timedelta

from conftest import OWNER, FakeExecutor, issue_body, make_cfg, make_spec, queue_approved_job
from oilspill.jobs import lease as L
from oilspill.jobs.layout import atomic_write_json, read_json
from oilspill.jobs.worker import CLAIM_TAG, ExecResult, Worker, marker

TOKEN = "ghp_" + "S" * 36


def test_approved_job_runs_and_succeeds(worker, gh, executor, drive):
    spec = queue_approved_job(gh)
    assert worker.poll_once() == spec.job_id
    assert len(executor.calls) == 1 and executor.calls[0].attempt == 1
    assert gh.labels(1) == ["job", "succeeded"]
    done = read_json(drive.run(spec.job_id).done_file)
    assert done["state"] == "succeeded" and done["metrics"] == {"accuracy": 0.5}
    assert read_json(drive.run(spec.job_id).job_file)["spec"]["commit"] == spec.commit
    final = gh.comments[1][-1].body
    assert "Job succeeded" in final and "`accuracy` | 0.5" in final


def test_pending_approval_is_never_run(worker, gh, executor):
    gh.add_issue(1, issue_body(make_spec()), ["job", "pending-approval"])
    assert worker.poll_once() is None
    assert not executor.calls and gh.labels(1) == ["job", "pending-approval"]


def test_queued_without_valid_approval_is_rejected(worker, gh, executor):
    gh.add_issue(1, issue_body(make_spec()), ["job", "queued"])
    gh.label_event(1, "queued", "not-an-approver")
    assert worker.poll_once() is None
    assert not executor.calls
    assert gh.labels(1) == ["job", "failed"]
    assert "no approval" in gh.comments[1][-1].body


def test_invalid_spec_is_rejected(worker, gh, executor):
    gh.add_issue(1, "```oilspill-job\njob_type: shell\n```", ["job", "queued"])
    gh.label_event(1, "queued", OWNER)
    worker.poll_once()
    assert not executor.calls and gh.labels(1) == ["job", "failed"]
    assert "Invalid job spec" in gh.comments[1][-1].body


def test_duplicate_job_id_is_rejected(worker, gh, executor, clock):
    spec = make_spec()
    gh.add_issue(1, issue_body(spec), ["job", "succeeded"])
    clock.advance(minutes=5)
    queue_approved_job(gh, number=2, spec=spec)
    worker.poll_once()
    assert not executor.calls
    assert gh.labels(2) == ["job", "failed"] and "Duplicate job_id" in gh.comments[2][-1].body


def test_done_marker_prevents_rerun(worker, gh, executor, drive):
    spec = queue_approved_job(gh)
    atomic_write_json(drive.run(spec.job_id).done_file, {"state": "succeeded", "attempt": 1})
    worker.poll_once()
    assert not executor.calls and gh.labels(1) == ["job", "succeeded"]
    assert "will not run again" in gh.comments[1][-1].body


def test_running_job_with_done_marker_is_reconciled(worker, gh, executor, drive):
    spec = queue_approved_job(gh)
    gh.issues[1].labels.remove("queued")
    gh.issues[1].labels.append("running")
    atomic_write_json(drive.run(spec.job_id).done_file, {"state": "failed", "attempt": 1})
    worker.recover_stale()
    assert gh.labels(1) == ["job", "failed"] and not executor.calls


def test_oldest_queued_job_runs_first(worker, gh, executor, clock):
    a = queue_approved_job(gh, number=5, spec=make_spec("train-20261206T095000Z-aaaaaa"))
    clock.advance(minutes=1)
    queue_approved_job(gh, number=6, spec=make_spec("train-20261206T095100Z-bbbbbb"))
    assert worker.poll_once() == a.job_id


def test_losing_a_claim_race_backs_off(worker, gh, executor):
    queue_approved_job(gh)
    raced = {"done": False}

    def competitor(number, body):
        # Simulate another worker (same GitHub account) claiming attempt 1 first.
        if CLAIM_TAG in body and not raced["done"]:
            raced["done"] = True
            ours = gh.comments[number].pop()
            gh.add_comment_as(number, OWNER, marker(CLAIM_TAG, {"attempt": 1, "worker": "worker-B",
                                                                 "nonce": "other"}))
            gh.comments[number].append(ours.__class__(ours.id + 10, ours.author, ours.body,
                                                      ours.created_at, ours.updated_at))

    gh.on_comment = competitor
    assert worker.poll_once() is None
    assert not executor.calls


def test_forged_claim_markers_from_other_users_are_ignored(worker, gh, executor):
    queue_approved_job(gh)
    gh.add_comment_as(1, "attacker", marker(CLAIM_TAG, {"attempt": 99, "worker": "x", "nonce": "x"}))
    worker.poll_once()
    assert executor.calls and executor.calls[0].attempt == 1


def test_failure_reports_redacted_log_tail(gh, drive, clock):
    ex = FakeExecutor(result=ExecResult(1, f"Traceback...\nusing token {TOKEN}\n```boom```", None, 5))
    w = Worker(gh, make_cfg(), drive, ex, "worker-A", OWNER, clock=clock, log=lambda m: None,
               secrets=(TOKEN,))
    queue_approved_job(gh)
    w.poll_once()
    body = gh.comments[1][-1].body
    assert gh.labels(1) == ["job", "failed"]
    assert TOKEN not in body and "[REDACTED]" in body
    assert body.count("```") == 2  # log cannot break out of the code block


def test_stale_running_job_is_requeued_then_resumed(worker, gh, executor, clock, drive):
    spec = queue_approved_job(gh)
    # Attempt 1 claimed by a worker that then died: claim + lease, no heartbeats.
    gh.issues[1].labels.remove("queued")
    gh.issues[1].labels.append("running")
    gh.add_comment_as(1, OWNER, marker(CLAIM_TAG, {"attempt": 1, "worker": "dead", "nonce": "n"}))
    L.acquire(drive.run(spec.job_id).lease_file, spec.job_id, "dead", 1, clock.now(), timedelta(minutes=30))

    clock.advance(minutes=10)
    assert worker.recover_stale() == []          # still fresh: untouched
    assert gh.labels(1) == ["job", "running"]

    clock.advance(minutes=31)
    assert worker.recover_stale() == [spec.job_id]
    assert gh.labels(1) == ["job", "queued"]
    assert "Stale job recovered" in gh.comments[1][-1].body

    assert worker.poll_once() == spec.job_id     # attempt 2 runs and takes the lease
    assert executor.calls[-1].attempt == 2
    assert L.read_lease(drive.run(spec.job_id).lease_file).attempt == 2
    assert gh.labels(1) == ["job", "succeeded"]


def test_stale_job_fails_after_max_attempts(worker, gh, clock, drive, executor):
    spec = queue_approved_job(gh)
    gh.issues[1].labels.remove("queued")
    gh.issues[1].labels.append("running")
    for n in (1, 2):  # max_attempts=2 in make_cfg
        gh.add_comment_as(1, OWNER, marker(CLAIM_TAG, {"attempt": n, "worker": "dead", "nonce": str(n)}))
    clock.advance(hours=2)
    worker.recover_stale()
    assert gh.labels(1) == ["job", "failed"]
    assert read_json(drive.run(spec.job_id).done_file)["reason"] == "stale"
    assert not executor.calls


def test_lease_lost_during_run_does_not_report(gh, drive, clock):
    def takeover(job, heartbeat):
        # A newer attempt takes the lease while this one is running.
        atomic_write_json(job.run.lease_file, {
            "job_id": job.spec.job_id, "worker_id": "worker-B", "attempt": job.attempt + 1,
            "acquired_utc": "2026-12-06T11:00:00Z", "heartbeat_utc": "2026-12-06T11:00:00Z"})
        heartbeat()  # raises LeaseLost

    ex = FakeExecutor(action=takeover)
    w = Worker(gh, make_cfg(), drive, ex, "worker-A", OWNER, clock=clock, log=lambda m: None)
    spec = queue_approved_job(gh)
    w.poll_once()
    assert gh.labels(1) == ["job", "running"]          # untouched: attempt 2 owns it
    assert not drive.run(spec.job_id).done_file.exists()


def test_heartbeat_updates_lease_and_status_comment(worker, gh, executor, clock, drive):
    def beat_later(job, heartbeat):
        clock.advance(minutes=3)
        heartbeat()

    executor.action = beat_later
    spec = queue_approved_job(gh)
    worker.poll_once()
    lease = L.read_lease(drive.run(spec.job_id).lease_file)
    assert lease.heartbeat_utc > lease.acquired_utc
    status = [c for c in gh.comments[1] if "oilspill-status" in c.body]
    assert len(status) == 1 and status[0].updated_at > status[0].created_at


def test_run_loop_stops_on_stop_file_and_idle(worker, drive, clock):
    drive.stop_file().parent.mkdir(parents=True)
    drive.stop_file().touch()
    assert worker.run(max_idle_minutes=5) == 0
    drive.stop_file().unlink()
    start = clock.now()
    assert worker.run(max_idle_minutes=5) == 0
    assert clock.now() - start >= timedelta(minutes=5)


def test_metrics_are_sanitized(gh, drive, clock):
    ex = FakeExecutor(result=ExecResult(0, "", {"ok": 1.0, "bad key!": 2, "nested": {"a": 1},
                                               "text": "<script>"}, 1))
    w = Worker(gh, make_cfg(), drive, ex, "worker-A", OWNER, clock=clock, log=lambda m: None)
    spec = queue_approved_job(gh)
    w.poll_once()
    assert read_json(drive.run(spec.job_id).done_file)["metrics"] == {"ok": 1.0}
