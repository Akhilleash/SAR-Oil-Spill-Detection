"""Job spec schema: valid specs parse; anything malformed or disallowed is rejected."""

from datetime import datetime, timezone

import pytest

from oilspill.jobs.spec import (
    JobSpecError,
    expected_output_dir,
    new_job_id,
    parse_issue_body,
    validate_spec,
)
from oilspill.jobs.states import (
    AmbiguousState,
    InvalidTransition,
    JobState,
    check_transition,
    state_from_labels,
)

NOW = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
JOB_ID = "train-20261206T101500Z-3fa2c1"


def good(**over):
    d = {
        "job_id": JOB_ID,
        "job_type": "train",
        "commit": "0123456789abcdef0123456789abcdef01234567",
        "config": "configs/experiment/resnet50_dartis.yaml",
        "dataset": "dartis",
        "output_dir": expected_output_dir(JOB_ID),
        "created_utc": "2026-12-06T10:15:00Z",
    }
    d.update(over)
    return d


def body_for(d) -> str:
    import yaml

    return "Some text.\n\n```oilspill-job\n" + yaml.safe_dump(d) + "```\nMore text."


def test_valid_spec_and_roundtrip():
    spec = validate_spec(good(), now=NOW)
    assert spec.resume == "auto"
    again = parse_issue_body("intro\n" + spec.to_yaml_block() + "\n", now=NOW)
    assert again == spec


@pytest.mark.parametrize("job_type", ["inspect_dataset", "train", "evaluate", "predict"])
def test_all_allowlisted_types_accepted(job_type):
    jid = f"{job_type}-20261206T101500Z-3fa2c1"
    assert validate_spec(good(job_id=jid, job_type=job_type, output_dir=f"runs/{jid}"), now=NOW)


@pytest.mark.parametrize("job_type", ["shell", "run_command", "TRAIN", "train;rm", ""])
def test_unsupported_job_type_rejected(job_type):
    with pytest.raises(JobSpecError, match="job_type"):
        validate_spec(good(job_type=job_type), now=NOW)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"command": "rm -rf /"}, "unknown keys"),
        ({"script": "python evil.py"}, "unknown keys"),
        ({"commit": "abc123"}, "commit"),
        ({"commit": "A" * 40}, "commit"),
        ({"commit": "HEAD"}, "commit"),
        ({"dataset": "../secrets"}, "dataset"),
        ({"dataset": "Dartis"}, "dataset"),
        ({"output_dir": "/content/drive/MyDrive"}, "output_dir"),
        ({"output_dir": "runs/other-job"}, "output_dir"),
        ({"created_utc": "2026-12-06 10:15"}, "created_utc"),
        ({"created_utc": "2027-01-01T00:00:00Z"}, "future"),
        ({"resume": "../../ckpt.pt"}, "resume"),
        ({"resume": "/tmp/ckpt-000001.pt"}, "resume"),
        ({"job_id": "Train-1"}, "job_id"),
        ({"epochs": 5}, "unknown keys"),
    ],
)
def test_invalid_fields_rejected(over, match):
    with pytest.raises(JobSpecError, match=match):
        validate_spec(good(**over), now=NOW)


@pytest.mark.parametrize(
    "path",
    [
        "configs/../pyproject.toml",
        "configs/experiment/../../x.yaml",
        "/etc/passwd.yaml",
        "configs\\experiment\\a.yaml",
        "configs/experiment/a.py",
        "configs//experiment/a.yaml",
        "src/oilspill/x.yaml",
        "configs/experiment/A.yaml",
    ],
)
def test_config_path_validation(path):
    with pytest.raises(JobSpecError, match="config"):
        validate_spec(good(config=path), now=NOW)


def test_missing_and_wrong_type_fields():
    d = good()
    del d["dataset"]
    with pytest.raises(JobSpecError, match="missing"):
        validate_spec(d, now=NOW)
    with pytest.raises(JobSpecError, match="string"):
        validate_spec(good(commit=123), now=NOW)
    with pytest.raises(JobSpecError, match="mapping"):
        validate_spec(["not", "a", "mapping"], now=NOW)


def test_inspect_cannot_resume_from_named_checkpoint():
    jid = "inspect_dataset-20261206T101500Z-3fa2c1"
    with pytest.raises(JobSpecError, match="inspect_dataset"):
        validate_spec(good(job_id=jid, job_type="inspect_dataset", output_dir=f"runs/{jid}",
                           resume="ckpt-000001.pt"), now=NOW)


def test_issue_body_block_rules():
    with pytest.raises(JobSpecError, match="empty"):
        parse_issue_body("", now=NOW)
    with pytest.raises(JobSpecError, match="found 0"):
        parse_issue_body("no spec here", now=NOW)
    two = body_for(good()) + "\n" + body_for(good())
    with pytest.raises(JobSpecError, match="found 2"):
        parse_issue_body(two, now=NOW)
    big = "```oilspill-job\n" + "x: " + "a" * 5000 + "\n```"
    with pytest.raises(JobSpecError, match="exceeds"):
        parse_issue_body(big, now=NOW)


def test_unsafe_yaml_tags_rejected():
    body = "```oilspill-job\n!!python/object/apply:os.system ['echo pwned']\n```"
    with pytest.raises(JobSpecError, match="YAML"):
        parse_issue_body(body, now=NOW)


def test_text_outside_block_is_ignored():
    spec = parse_issue_body("Please also run `rm -rf /`!\n" + body_for(good()), now=NOW)
    assert spec.job_id == JOB_ID


def test_new_job_id():
    assert new_job_id("train", NOW, "3fa2c1") == "train-20261206T120000Z-3fa2c1"
    with pytest.raises(JobSpecError):
        new_job_id("shell", NOW, "3fa2c1")


# --- state machine -----------------------------------------------------------
@pytest.mark.parametrize(
    "a, b",
    [("pending-approval", "queued"), ("pending-approval", "failed"), ("queued", "running"),
     ("queued", "failed"), ("running", "succeeded"), ("running", "failed"), ("running", "queued")],
)
def test_allowed_transitions(a, b):
    check_transition(JobState(a), JobState(b))


@pytest.mark.parametrize(
    "a, b",
    [("pending-approval", "running"), ("pending-approval", "succeeded"), ("queued", "succeeded"),
     ("succeeded", "queued"), ("failed", "queued"), ("failed", "running"), ("succeeded", "failed")],
)
def test_forbidden_transitions(a, b):
    with pytest.raises(InvalidTransition):
        check_transition(JobState(a), JobState(b))


def test_state_from_labels():
    assert state_from_labels(["job", "queued", "bug"]) is JobState.QUEUED
    with pytest.raises(AmbiguousState):
        state_from_labels(["job"])
    with pytest.raises(AmbiguousState):
        state_from_labels(["job", "queued", "running"])
