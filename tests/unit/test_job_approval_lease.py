"""Approval checks, worker config validation and Drive lease / fencing."""

from datetime import timedelta
from pathlib import Path

import pytest

from conftest import OWNER, issue_body, make_cfg, make_spec
from oilspill.jobs import lease as L
from oilspill.jobs.approval import check_approval
from oilspill.jobs.worker_config import load_worker_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def setup_issue(gh, spec=None, author=OWNER):
    """A submitted job (pending-approval), not yet approved."""
    spec = spec or make_spec()
    gh.add_issue(1, issue_body(spec), ["job", "pending-approval"], author=author)
    return spec


def test_approved_by_allowlisted_approver(gh, clock):
    spec = setup_issue(gh)
    clock.advance(minutes=1)
    gh.label_event(1, "queued", OWNER)
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert r.approved and r.approver == OWNER and not r.reasons


def test_label_by_non_approver_is_not_approval(gh, clock):
    spec = setup_issue(gh)
    gh.label_event(1, "queued", "someone-else")
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert not r.approved and any("no approval" in x for x in r.reasons)


def test_edit_after_approval_revokes_it(gh, clock):
    spec = setup_issue(gh)
    clock.advance(minutes=1)
    gh.label_event(1, "queued", OWNER)
    clock.advance(minutes=1)
    gh.edit_body(1, issue_body(spec))
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert not r.approved


def test_author_must_be_submitter(gh, clock):
    spec = setup_issue(gh, author="outsider")
    gh.label_event(1, "queued", OWNER)
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert any("submitter" in x for x in r.reasons)


def test_commit_must_be_on_base_branch(gh, clock):
    spec = setup_issue(gh, make_spec(commit="b" * 40))
    gh.label_event(1, "queued", OWNER)
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert any("not reachable" in x for x in r.reasons)


def test_dataset_and_config_prefix_policy(gh, clock):
    spec = setup_issue(gh, make_spec(dataset="other", config="configs/inspect/default.yaml"))
    gh.label_event(1, "queued", OWNER)
    r = check_approval(gh, gh.get_issue(1), spec, make_cfg())
    assert any("dataset" in x for x in r.reasons)
    assert any("allowed prefix" in x for x in r.reasons)


# --- worker config -------------------------------------------------------------
def test_repository_worker_config_is_valid():
    cfg = load_worker_config(REPO_ROOT / "configs/worker/worker.yaml")
    assert cfg.repo == "Akhilleash/SAR-Oil-Spill-Detection"
    assert cfg.approvers and cfg.base_branch == "main"


@pytest.mark.parametrize(
    "over",
    [
        {"approvers": frozenset()},
        {"config_prefixes": {"train": ("configs/experiment/",)}},
        {"config_prefixes": {t: ("../",) for t in ("inspect_dataset", "train", "evaluate", "predict")}},
        {"gpu_extra": "cu999"},
        {"heartbeat_seconds": 900, "stale_after_minutes": 30},
        {"repo": "not a repo"},
    ],
)
def test_invalid_worker_config_rejected(over):
    with pytest.raises(ValueError):
        make_cfg(**over)


# --- lease / fencing ----------------------------------------------------------
STALE = timedelta(minutes=30)


def test_lease_acquire_heartbeat_and_takeover(tmp_path, clock):
    path = tmp_path / "lease.json"
    a1 = L.acquire(path, "job-1", "worker-A", 1, clock.now(), STALE)
    # A fresh attempt 1 blocks attempt 2.
    with pytest.raises(L.LeaseHeld):
        L.acquire(path, "job-1", "worker-B", 2, clock.now() + timedelta(minutes=5), STALE)
    # Same or older attempt never wins.
    with pytest.raises(L.LeaseHeld):
        L.acquire(path, "job-1", "worker-B", 1, clock.now() + timedelta(hours=5), STALE)
    a1 = L.heartbeat(path, a1, clock.now() + timedelta(minutes=10))
    # After the heartbeat goes stale, attempt 2 takes over ...
    b2 = L.acquire(path, "job-1", "worker-B", 2, clock.now() + timedelta(minutes=41), STALE)
    assert L.read_lease(path).attempt == 2
    # ... and attempt 1 is fenced off.
    with pytest.raises(L.LeaseLost):
        L.heartbeat(path, a1, clock.now() + timedelta(minutes=42))
    with pytest.raises(L.LeaseLost):
        L.assert_held(path, a1)
    L.assert_held(path, b2)


def test_lease_for_other_job_rejected(tmp_path, clock):
    path = tmp_path / "lease.json"
    L.acquire(path, "job-1", "w", 1, clock.now(), STALE)
    with pytest.raises(L.LeaseHeld):
        L.acquire(path, "job-2", "w", 2, clock.now() + timedelta(days=1), STALE)


def test_lease_write_is_atomic(tmp_path, clock):
    path = tmp_path / "lease.json"
    L.acquire(path, "job-1", "w", 1, clock.now(), STALE)
    assert [p.name for p in tmp_path.iterdir()] == ["lease.json"]  # no temp files left
