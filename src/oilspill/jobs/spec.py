"""Job specification: schema, parsing from issue bodies and validation.

A job issue body contains exactly one fenced block tagged ``oilspill-job``::

    ```oilspill-job
    job_id: train-20261206T101500Z-3fa2c1
    job_type: train
    commit: 0123456789abcdef0123456789abcdef01234567
    config: configs/experiment/resnet50_dartis.yaml
    dataset: dartis
    output_dir: runs/train-20261206T101500Z-3fa2c1
    created_utc: "2026-12-06T10:15:00Z"
    resume: auto
    ```

Everything outside that block is ignored. Unknown keys, wrong types, path
tricks and oversized specs are rejected. Validation here is purely syntactic;
checks that need the repository or GitHub (commit reachability, config file
existence, approval) live in :mod:`oilspill.jobs.approval` and the worker.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import yaml

#: Allowlisted job types. The worker maps each to a fixed entry point.
JOB_TYPES = ("inspect_dataset", "train", "evaluate", "predict")

FENCE_TAG = "oilspill-job"
MAX_SPEC_BYTES = 4096

_FENCE_RE = re.compile(
    r"^```[ \t]*" + re.escape(FENCE_TAG) + r"[ \t]*\n(.*?)^```[ \t]*$",
    re.MULTILINE | re.DOTALL,
)
# re.ASCII: \d must not match non-ASCII digits (e.g. Arabic-Indic numerals).
JOB_ID_RE = re.compile(r"^[a-z][a-z0-9_]*-\d{8}T\d{6}Z-[0-9a-f]{6}$", re.ASCII)
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$", re.ASCII)
DATASET_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$", re.ASCII)
CONFIG_RE = re.compile(r"^configs/[a-z0-9_][a-z0-9_/-]{0,200}\.ya?ml$", re.ASCII)
CHECKPOINT_NAME_RE = re.compile(r"^ckpt-\d{6,9}\.pt$", re.ASCII)
TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", re.ASCII)

REQUIRED_KEYS = ("job_id", "job_type", "commit", "config", "dataset", "output_dir", "created_utc")
OPTIONAL_KEYS = ("resume",)
ALLOWED_KEYS = frozenset(REQUIRED_KEYS + OPTIONAL_KEYS)
MAX_CLOCK_SKEW = timedelta(minutes=10)


class JobSpecError(ValueError):
    """Raised for any malformed or disallowed job specification."""


@dataclass(frozen=True)
class JobSpec:
    job_id: str
    job_type: str
    commit: str
    config: str
    dataset: str
    output_dir: str
    created_utc: str
    #: "auto" (latest checkpoint of this job, if any), "none", or a checkpoint
    #: file name inside this job's own checkpoint folder, e.g. "ckpt-000012.pt".
    resume: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_yaml_block(self) -> str:
        body = yaml.safe_dump(self.to_dict(), sort_keys=False, default_flow_style=False)
        return f"```{FENCE_TAG}\n{body}```"


def expected_output_dir(job_id: str) -> str:
    """The only output location a job may use (relative to the Drive root)."""
    return f"runs/{job_id}"


def _validate_config_path(path: str) -> None:
    if not CONFIG_RE.fullmatch(path):
        raise JobSpecError(f"config must match {CONFIG_RE.pattern!r}, got {path!r}")
    parts = path.split("/")
    if any(p in ("", ".", "..") for p in parts) or "//" in path or "\\" in path:
        raise JobSpecError(f"config path contains disallowed segments: {path!r}")


def _parse_timestamp(value: str) -> datetime:
    if not TIMESTAMP_RE.fullmatch(value):
        raise JobSpecError(f"created_utc must be 'YYYY-MM-DDTHH:MM:SSZ', got {value!r}")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    except ValueError as e:
        raise JobSpecError(f"created_utc is not a valid time: {value!r}") from e


def validate_spec(data: Any, now: datetime | None = None) -> JobSpec:
    """Validate a parsed mapping and return a :class:`JobSpec`."""
    if not isinstance(data, dict):
        raise JobSpecError("job spec must be a YAML mapping")
    unknown = set(data) - ALLOWED_KEYS
    if unknown:
        raise JobSpecError(f"unknown keys: {sorted(map(str, unknown))}")
    missing = [k for k in REQUIRED_KEYS if k not in data]
    if missing:
        raise JobSpecError(f"missing keys: {missing}")
    for k, v in data.items():
        if not isinstance(v, str):
            raise JobSpecError(f"{k} must be a string, got {type(v).__name__}")

    job_id = data["job_id"]
    if not JOB_ID_RE.fullmatch(job_id):
        raise JobSpecError(f"job_id must match {JOB_ID_RE.pattern!r}, got {job_id!r}")

    job_type = data["job_type"]
    if job_type not in JOB_TYPES:
        raise JobSpecError(f"unsupported job_type {job_type!r}; allowed: {list(JOB_TYPES)}")

    commit = data["commit"]
    if not COMMIT_RE.fullmatch(commit):
        raise JobSpecError("commit must be a full 40-character lowercase hex SHA")

    _validate_config_path(data["config"])

    if not DATASET_RE.fullmatch(data["dataset"]):
        raise JobSpecError(f"dataset must match {DATASET_RE.pattern!r}")

    if data["output_dir"] != expected_output_dir(job_id):
        raise JobSpecError(
            f"output_dir must be exactly {expected_output_dir(job_id)!r}, got {data['output_dir']!r}"
        )

    created = _parse_timestamp(data["created_utc"])
    now = now or datetime.now(timezone.utc)
    if created > now + MAX_CLOCK_SKEW:
        raise JobSpecError(f"created_utc {data['created_utc']} is in the future")

    resume = data.get("resume", "auto")
    if resume not in ("auto", "none") and not CHECKPOINT_NAME_RE.fullmatch(resume):
        raise JobSpecError(
            f"resume must be 'auto', 'none' or a checkpoint name like 'ckpt-000012.pt', got {resume!r}"
        )
    if job_type == "inspect_dataset" and resume not in ("auto", "none"):
        raise JobSpecError("inspect_dataset jobs cannot resume from a checkpoint")

    return JobSpec(
        job_id=job_id,
        job_type=job_type,
        commit=commit,
        config=data["config"],
        dataset=data["dataset"],
        output_dir=data["output_dir"],
        created_utc=data["created_utc"],
        resume=resume,
    )


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe loader that rejects duplicate mapping keys.

    Plain PyYAML keeps the *last* duplicate silently, so a reviewer could read
    one ``commit:`` while the worker uses another.
    """


def _construct_unique_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False):
    seen = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise JobSpecError(f"duplicate key in job spec: {key!r}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_unique_mapping
)


def extract_spec_block(body: str | None) -> str:
    """Return the text of the single ``oilspill-job`` block in an issue body.

    Bodies edited in the GitHub web editor use CRLF line endings; they are
    normalised first. HTML comments are refused because GitHub hides them when
    rendering, so a reviewer could approve a different spec from the one the
    worker reads.
    """
    if not body:
        raise JobSpecError("issue body is empty")
    body = body.replace("\r\n", "\n").replace("\r", "\n")
    if "<!--" in body:
        raise JobSpecError("issue body must not contain HTML comments (hidden from reviewers)")
    blocks = _FENCE_RE.findall(body)
    if len(blocks) != 1:
        raise JobSpecError(f"expected exactly one ```{FENCE_TAG} block, found {len(blocks)}")
    block = blocks[0]
    if len(block.encode("utf-8")) > MAX_SPEC_BYTES:
        raise JobSpecError(f"job spec exceeds {MAX_SPEC_BYTES} bytes")
    return block


def parse_issue_body(body: str | None, now: datetime | None = None) -> JobSpec:
    """Extract, parse (safe YAML only) and validate the job spec in an issue body."""
    block = extract_spec_block(body)
    try:
        # _UniqueKeyLoader subclasses SafeLoader (no Python tags); it only adds
        # duplicate-key rejection. test_unsafe_yaml_tags_rejected covers this.
        data = yaml.load(block, Loader=_UniqueKeyLoader)  # noqa: S506
    except yaml.YAMLError as e:
        raise JobSpecError(f"job spec is not valid YAML: {e}") from e
    return validate_spec(data, now=now)


def new_job_id(job_type: str, now: datetime, suffix: str) -> str:
    """Build a job ID like ``train-20261206T101500Z-3fa2c1``."""
    if job_type not in JOB_TYPES:
        raise JobSpecError(f"unsupported job_type {job_type!r}")
    job_id = f"{job_type}-{now.strftime('%Y%m%dT%H%M%SZ')}-{suffix}"
    if not JOB_ID_RE.fullmatch(job_id):
        raise JobSpecError(f"generated job_id {job_id!r} is invalid")
    return job_id
