"""Security and reliability regression tests added in the Phase 2 review.

Each test names the attack or failure it covers. No network, token or GPU.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from conftest import COMMIT, OWNER, issue_body, make_cfg, make_spec, queue_approved_job
from oilspill.jobs import lease as L
from oilspill.jobs.approval import check_approval, find_approval
from oilspill.jobs.github import LabelEvent
from oilspill.jobs.layout import atomic_write_json, atomic_write_text, read_json
from oilspill.jobs.runner import SourceManager, child_env, redact, run_process, secret_forms
from oilspill.jobs.spec import JobSpecError, parse_issue_body
from oilspill.jobs.worker import CLAIM_TAG, STATUS_TAG, marker
from oilspill.jobs.worker_config import load_worker_config

TOKEN = "ghp_" + "T" * 36
WORKER = "colab-bot"  # a separate worker account, for tests that need one


# --------------------------------------------------------------------------- spec
def test_crlf_issue_body_is_parsed():
    # The GitHub web editor saves CRLF line endings.
    from conftest import T0

    body = issue_body(make_spec()).replace("\n", "\r\n")
    assert "\r\n" in body
    assert parse_issue_body(body, now=T0).job_id == make_spec().job_id


def test_hidden_html_comment_spec_is_rejected():
    # GitHub hides <!-- --> when rendering: a reviewer would see only the decoy.
    real = make_spec(commit="b" * 40).to_yaml_block()
    decoy = "    " + make_spec().to_yaml_block().replace("\n", "\n    ")  # indented: not a fence
    with pytest.raises(JobSpecError, match="HTML comments"):
        parse_issue_body(f"Looks fine:\n{decoy}\n<!--\n{real}\n-->")


def test_duplicate_keys_are_rejected():
    block = make_spec().to_yaml_block().replace("resume: auto", f"resume: auto\ncommit: {'b' * 40}")
    with pytest.raises(JobSpecError, match="duplicate key"):
        parse_issue_body(block)


def test_non_ascii_digits_rejected_in_job_id():
    arabic = "٢٠٢٦١٢٠٦"  # "20261206" in Arabic-Indic digits
    job_id = f"train-{arabic}T095900Z-abc123"
    block = make_spec().to_yaml_block().replace(make_spec().job_id, job_id)
    with pytest.raises(JobSpecError, match="job_id"):
        parse_issue_body(block)


def test_yaml_anchor_expansion_is_rejected():
    block = make_spec().to_yaml_block().replace("resume: auto", "resume: &a [x, x, x]")
    with pytest.raises(JobSpecError, match="must be a string"):
        parse_issue_body(block)


# ----------------------------------------------------------------------- approval
def ev(label, actor, minutes, action="labeled"):
    from conftest import T0

    return LabelEvent(action, label, actor, T0 + timedelta(minutes=minutes))


APPROVERS = frozenset({OWNER.casefold()})


def test_revoked_approval_relabelled_by_non_approver_is_not_approval():
    events = [ev("pending-approval", OWNER, 0), ev("queued", OWNER, 1),
              ev("queued", OWNER, 2, "unlabeled"), ev("queued", "collaborator", 3)]
    approval, why = find_approval(events, events[0].created_at, APPROVERS, WORKER)
    assert approval is None and "collaborator" in why


def test_issue_created_already_queued_is_not_approved():
    # `gh issue create --label queued` by an account that is also an approver.
    events = [ev("job", OWNER, 0), ev("queued", OWNER, 0)]
    approval, why = find_approval(events, events[0].created_at, APPROVERS, WORKER)
    assert approval is None


def test_job_must_pass_through_pending_approval():
    events = [ev("job", OWNER, 0), ev("queued", OWNER, 5)]
    approval, why = find_approval(events, events[0].created_at, APPROVERS, WORKER)
    assert approval is None and "pending-approval" in why


def test_edit_in_the_same_second_as_approval_revokes_it():
    events = [ev("pending-approval", OWNER, 0), ev("queued", OWNER, 1)]
    approval, _ = find_approval(events, events[1].created_at, APPROVERS, WORKER)
    assert approval is None


def test_worker_requeue_does_not_count_or_hide_the_human_approval():
    events = [ev("pending-approval", OWNER, 0), ev("queued", OWNER, 1),
              ev("running", WORKER, 2), ev("queued", WORKER, 3, "unlabeled"),
              ev("queued", WORKER, 40)]  # stale-job re-queue by the worker account
    approval, why = find_approval(events, events[0].created_at, APPROVERS, WORKER)
    assert approval is not None and approval.actor == OWNER, why
    # ...and an edit while it was running revokes it.
    approval, _ = find_approval(events, events[2].created_at, APPROVERS, WORKER)
    assert approval is None


def test_worker_requeue_alone_is_never_an_approval():
    events = [ev("pending-approval", OWNER, 0), ev("queued", WORKER, 1)]
    approval, _ = find_approval(events, events[0].created_at, APPROVERS, WORKER)
    assert approval is None


def test_logins_compare_case_insensitively(gh, clock):
    cfg = make_cfg(approvers=frozenset({"akhilleash"}), submitters=frozenset({"AKHILLEASH"}))
    spec = queue_approved_job(gh)
    result = check_approval(gh, gh.get_issue(1), spec, cfg)
    assert result.approved, result.reasons


# ------------------------------------------------------------------- worker config
def write_cfg(tmp_path, extra=""):
    p = tmp_path / "w.yaml"
    p.write_text(
        "worker:\n  repo: o/r\n  submitters: [a]\n  approvers: [a]\n  datasets: [dartis]\n"
        "  config_prefixes: {inspect_dataset: [configs/inspect/], train: [configs/x/],"
        " evaluate: [configs/x/], predict: [configs/x/]}\n" + extra
    )
    return p


def test_worker_config_rejects_typos_and_bad_values(tmp_path):
    assert load_worker_config(write_cfg(tmp_path)).repo == "o/r"
    for extra in ("  approver: [b]\n", "  base_branch: '-main'\n", "  poll_seconds: 0\n",
                  "  max_runtime_hours: -1\n"):
        with pytest.raises(ValueError):
            load_worker_config(write_cfg(tmp_path, extra))
    with pytest.raises(ValueError, match="login"):
        make_cfg(approvers=frozenset({"evil user"}))


# -------------------------------------------------------------- worker reliability
def make_running(gh, spec, attempt_claims=(1,)):
    gh.issues[1].labels.remove("queued")
    gh.issues[1].labels.append("running")
    for n in attempt_claims:
        gh.add_comment_as(1, OWNER, marker(CLAIM_TAG, {"attempt": n, "worker": f"w{n}", "nonce": str(n)}))


def test_healthy_attempt_is_not_declared_stale_by_a_newer_losing_claim(worker, gh, clock, drive):
    # Worker A runs attempt 1 (fresh lease). Worker B posted a claim for
    # attempt 2 but lost the lease race. Attempt 1 must not be treated as dead.
    spec = queue_approved_job(gh)
    make_running(gh, spec, attempt_claims=(1,))
    run = drive.run(spec.job_id)
    lease = L.acquire(run.lease_file, spec.job_id, "worker-A", 1, clock.now(), timedelta(minutes=30))
    clock.advance(minutes=1)
    gh.add_comment_as(1, OWNER, marker(CLAIM_TAG, {"attempt": 2, "worker": "B", "nonce": "b"}))
    for _ in range(4):  # attempt 1 keeps heart-beating for 40 minutes
        clock.advance(minutes=10)
        lease = L.heartbeat(run.lease_file, lease, clock.now())
        assert worker.recover_stale() == []
    assert gh.labels(1) == ["job", "running"]
    assert not run.done_file.exists()


def test_no_claim_while_another_attempt_holds_a_fresh_lease(worker, gh, clock, drive, executor):
    spec = queue_approved_job(gh)
    L.acquire(drive.run(spec.job_id).lease_file, spec.job_id, "other", 1, clock.now(),
              timedelta(minutes=30))
    assert worker.poll_once() is None
    assert not executor.calls
    assert not [c for c in gh.comments[1] if CLAIM_TAG in c.body]  # attempt counter not burned


def test_retry_with_an_edited_spec_is_refused(worker, gh, clock, drive, executor):
    spec = queue_approved_job(gh)
    run = drive.run(spec.job_id)
    other = make_spec(config="configs/experiment/other.yaml")
    atomic_write_json(run.job_file, {"spec": other.to_dict(), "attempt": 1})
    worker.poll_once()
    assert not executor.calls and gh.labels(1) == ["job", "failed"]
    assert "differs from the one recorded" in gh.comments[1][-1].body


def test_unreadable_done_marker_blocks_rerun(worker, gh, drive, executor):
    spec = queue_approved_job(gh)
    atomic_write_text(drive.run(spec.job_id).done_file, "{not json")
    worker.poll_once()
    assert not executor.calls


def test_corrupt_lease_neither_crashes_nor_runs(worker, gh, clock, drive, executor):
    spec = queue_approved_job(gh)
    atomic_write_text(drive.run(spec.job_id).lease_file, "{garbage")
    assert worker.poll_once() is None
    assert not executor.calls
    assert "could not take the Drive lease" in gh.comments[1][-1].body
    with pytest.raises(L.LeaseLost):  # a holder can never "prove" a corrupt lease
        L.assert_held(drive.run(spec.job_id).lease_file,
                      L.Lease(spec.job_id, "w", 1, clock.now(), clock.now()))


def test_transient_drive_error_during_heartbeat_does_not_kill_the_job(worker, gh, executor,
                                                                      monkeypatch):
    calls = {"n": 0}
    real = L.heartbeat

    def flaky(path, lease, now):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("Transport endpoint is not connected")
        return real(path, lease, now)

    monkeypatch.setattr(L, "heartbeat", flaky)
    executor.action = lambda job, beat: (beat(), beat())
    queue_approved_job(gh)
    worker.poll_once()
    assert calls["n"] == 3 and gh.labels(1) == ["job", "succeeded"]


def test_status_markers_from_other_accounts_do_not_keep_a_dead_job_alive(worker, gh, clock):
    spec = queue_approved_job(gh)
    make_running(gh, spec)
    clock.advance(minutes=45)
    gh.add_comment_as(1, "attacker", marker(STATUS_TAG, {"attempt": 1, "phase": "running",
                                                         "heartbeat_utc": "x"}))
    assert worker.recover_stale() == [spec.job_id]


# -------------------------------------------------------------------- secrets / env
def test_token_never_reaches_child_or_git_command_line(tmp_path, monkeypatch):
    monkeypatch.setenv("OILSPILL_GITHUB_TOKEN", TOKEN)
    monkeypatch.setenv("GITHUB_TOKEN", TOKEN)
    assert TOKEN not in str(child_env(os.environ))
    env = SourceManager("o/r", tmp_path, token=TOKEN)._git_env()
    assert "OILSPILL_GITHUB_TOKEN" not in env and "GITHUB_TOKEN" not in env
    assert TOKEN not in env["GIT_CONFIG_VALUE_0"]  # only the encoded header form
    assert secret_forms(TOKEN)[1] in env["GIT_CONFIG_VALUE_0"]
    assert TOKEN not in repr(SourceManager("o/r", tmp_path, token=TOKEN))


def test_encoded_token_form_is_redacted():
    basic = secret_forms(TOKEN)[1]
    out = redact(f"fatal: header AUTHORIZATION: basic {basic}\nraw {basic}", secret_forms(TOKEN))
    assert basic not in out and TOKEN not in out


def test_worker_token_can_come_from_stdin_not_environment(monkeypatch, capsys):
    import io

    from oilspill.jobs import worker as W

    monkeypatch.delenv("OILSPILL_GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    assert W.main(["--drive-root", ".", "--token-stdin"]) == 2  # empty stdin: refuses
    assert "no GitHub token" in capsys.readouterr().err


# ------------------------------------------------------------------ source checkout
def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   cwd=cwd, check=True, capture_output=True)


def test_modified_checkout_is_not_reused(tmp_path):
    if not shutil_which("git"):
        pytest.skip("git not available")
    repo = tmp_path / "src" / "x"
    repo.mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("print(1)\n")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-q", "-m", "c")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True,
                         text=True).stdout.strip()
    sm = SourceManager("o/r", tmp_path)
    assert sm._is_pristine(repo, sha)
    assert not sm._is_pristine(repo, "0" * 40)
    (repo / "a.py").write_text("print('tampered')\n")
    assert not sm._is_pristine(repo, sha)
    _git(repo, "checkout", "-q", "--", "a.py")
    (repo / "extra.py").write_text("")
    assert not sm._is_pristine(repo, sha)


def shutil_which(name):
    import shutil

    return shutil.which(name)


# --------------------------------------------------------------- process groups
@pytest.mark.skipif(os.name != "posix", reason="process groups are POSIX-only")
def test_timeout_kills_the_whole_process_group(tmp_path):
    pidfile = tmp_path / "child.pid"
    code = (
        "import subprocess, sys, time\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
        "time.sleep(600)\n"
    )
    rc = run_process([sys.executable, "-c", code], cwd=tmp_path, env=dict(os.environ),
                     log_file=tmp_path / "log", heartbeat=lambda: None, heartbeat_seconds=999,
                     timeout_seconds=1.5, poll_seconds=0.1)
    assert rc < 0
    child = int(pidfile.read_text())
    import time

    for _ in range(50):
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            break
        # reap if it became our zombie (it should not: it is not our child)
        time.sleep(0.1)
    else:
        pytest.fail("grandchild process survived the timeout")


def test_atomic_json_never_leaves_partial_file(tmp_path, monkeypatch):
    target = tmp_path / "x.json"
    atomic_write_json(target, {"v": 1})

    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        atomic_write_json(target, {"v": 2})
    assert read_json(target) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["x.json"]


def test_commit_is_a_full_sha_everywhere():
    assert len(COMMIT) == 40
    sm = SourceManager("o/r", Path("."))
    for bad in ("HEAD", "a" * 39, "--upload-pack=evil", "A" * 40):
        with pytest.raises(ValueError):
            sm.checkout(bad)
