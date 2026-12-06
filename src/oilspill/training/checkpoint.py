"""Resumable training checkpoints.

A checkpoint stores everything needed to continue a run exactly where it
stopped:

* model, optimizer, LR scheduler and AMP grad-scaler state;
* epoch and global step;
* Python, NumPy, PyTorch CPU and CUDA random-number-generator states;
* metadata tying it to one run: job ID, git commit, SHA-256 of the config
  file and a fingerprint of the dataset split.

Saving is atomic: the file is written under a temporary name in the same
folder, flushed to disk and renamed into place, so an interruption never
leaves a half-written ``ckpt-*.pt``. Leftover temporary files are ignored by
discovery and can be removed with :func:`remove_stale_temp_files`. If the
newest checkpoint is nevertheless unreadable (e.g. damaged by a storage
sync), :func:`load_latest_checkpoint` falls back to the previous one. An optional ``guard`` callable runs just before the rename;
the worker passes one that raises if this attempt has lost its lease, so a
superseded attempt cannot overwrite a newer one's checkpoint.

Loading uses ``torch.load(weights_only=True)``, which refuses arbitrary
pickled objects, and validates the metadata and the presence of every
required state before touching the model.

``data_fingerprint`` should be the split file's ``manifest_sha256``
(:func:`oilspill.data.splits.manifest_fingerprint`), so a checkpoint is never
resumed against different data or a different split.

Resuming has been unit-tested on CPU with a small model; it has not yet been
exercised by a real training run on a GPU.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np

CHECKPOINT_FORMAT = 1
_NAME_RE = re.compile(r"^ckpt-(\d{6,9})\.pt$", re.ASCII)
_TMP_RE = re.compile(r"^\.ckpt-\d{6,9}\.pt\..*\.tmp$", re.ASCII)


class CheckpointMismatch(ValueError):
    """The checkpoint belongs to a different run, config or dataset."""


@dataclass(frozen=True)
class CheckpointMeta:
    job_id: str
    commit: str
    config_sha256: str
    data_fingerprint: str
    epoch: int
    global_step: int
    created_utc: str = ""
    format_version: int = CHECKPOINT_FORMAT

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExpectedRun:
    """What a checkpoint must match to be resumed by the current run."""

    job_id: str
    commit: str
    config_sha256: str
    data_fingerprint: str


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_name(index: int) -> str:
    """``ckpt-000012.pt``; ``index`` is usually the epoch number."""
    if index < 0:
        raise ValueError("checkpoint index must be >= 0")
    return f"ckpt-{index:06d}.pt"


def list_checkpoints(directory: str | Path) -> list[Path]:
    d = Path(directory)
    if not d.is_dir():
        return []
    found = [(int(m.group(1)), p) for p in d.iterdir() if (m := _NAME_RE.fullmatch(p.name))]
    return [p for _, p in sorted(found)]


def latest_checkpoint(directory: str | Path) -> Path | None:
    ckpts = list_checkpoints(directory)
    return ckpts[-1] if ckpts else None


def remove_stale_temp_files(directory: str | Path) -> list[Path]:
    """Delete temporary files left by interrupted saves. Call only while holding the lease."""
    d = Path(directory)
    removed = []
    if d.is_dir():
        for p in d.iterdir():
            if _TMP_RE.fullmatch(p.name):
                p.unlink(missing_ok=True)
                removed.append(p)
    return removed


def resolve_resume(resume: str, directory: str | Path) -> Path | None:
    """Map a job's ``resume`` field to a checkpoint path inside ``directory``."""
    if resume == "none":
        return None
    if resume == "auto":
        return latest_checkpoint(directory)
    if not _NAME_RE.fullmatch(resume):
        raise ValueError(f"invalid checkpoint name {resume!r}")
    path = Path(directory) / resume
    if not path.is_file():
        raise FileNotFoundError(f"requested checkpoint {resume} does not exist in {directory}")
    return path


def validate_meta(raw: Any, expected: ExpectedRun) -> CheckpointMeta:
    """Check checkpoint metadata against the current run; raise on any mismatch."""
    if not isinstance(raw, dict):
        raise CheckpointMismatch("checkpoint metadata missing or not a mapping")
    if raw.get("format_version") != CHECKPOINT_FORMAT:
        raise CheckpointMismatch(f"unsupported checkpoint format {raw.get('format_version')!r}")
    try:
        meta = CheckpointMeta(
            job_id=str(raw["job_id"]),
            commit=str(raw["commit"]),
            config_sha256=str(raw["config_sha256"]),
            data_fingerprint=str(raw["data_fingerprint"]),
            epoch=int(raw["epoch"]),
            global_step=int(raw["global_step"]),
            created_utc=str(raw.get("created_utc", "")),
            format_version=int(raw["format_version"]),
        )
    except (KeyError, TypeError, ValueError) as e:
        raise CheckpointMismatch(f"malformed checkpoint metadata: {e}") from e
    if meta.epoch < 0 or meta.global_step < 0:
        raise CheckpointMismatch("epoch and global_step must be non-negative")
    for field_name in ("job_id", "commit", "config_sha256", "data_fingerprint"):
        got, want = getattr(meta, field_name), getattr(expected, field_name)
        if got != want:
            raise CheckpointMismatch(
                f"checkpoint {field_name} {got[:16]!r} does not match this run ({want[:16]!r})"
            )
    return meta


# --------------------------------------------------------------------------- #
# RNG state (stored as tensors/lists so weights_only loading accepts it)
# --------------------------------------------------------------------------- #
def capture_rng_state() -> dict[str, Any]:
    import torch

    py_version, py_state, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_gauss = np.random.get_state()
    return {
        "python": [py_version, list(py_state), py_gauss],
        "numpy": {
            "name": np_name,
            "keys": torch.from_numpy(np.asarray(np_keys, dtype=np.int64)),
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_gauss),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> None:
    import torch

    v, s, g = state["python"]
    random.setstate((v, tuple(s), g))
    n = state["numpy"]
    np.random.set_state(
        (n["name"], n["keys"].numpy().astype(np.uint32), n["pos"], n["has_gauss"], n["cached_gaussian"])
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# --------------------------------------------------------------------------- #
# Save / load
# --------------------------------------------------------------------------- #
def save_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    meta: CheckpointMeta,
    scheduler: Any = None,
    scaler: Any = None,
    guard: Callable[[], None] | None = None,
) -> Path:
    """Atomically write a checkpoint. ``guard`` may raise to abort the rename."""
    import torch

    path = Path(path)
    if not _NAME_RE.fullmatch(path.name):
        raise ValueError(f"checkpoint file must be named like ckpt-000001.pt, got {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not meta.created_utc:
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        meta = CheckpointMeta(**{**meta.to_dict(), "created_utc": stamp})
    payload = {
        "meta": meta.to_dict(),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "rng": capture_rng_state(),
    }
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())  # data on disk before the rename makes it visible
        if guard is not None:
            guard()
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return path


class CheckpointUnreadable(RuntimeError):
    """The file could not be deserialised (truncated, damaged or not a checkpoint)."""


def read_checkpoint(path: str | Path, map_location: Any = "cpu") -> dict[str, Any]:
    """Deserialise a checkpoint with ``weights_only=True`` (no arbitrary objects).

    Any failure, including a pickle that tries to build a non-allowlisted
    object, raises :class:`CheckpointUnreadable`.
    """
    import torch

    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as e:  # torch raises various types for damaged/unsafe files
        raise CheckpointUnreadable(f"{Path(path).name}: {type(e).__name__}: {str(e)[:300]}") from e
    if not isinstance(payload, dict):
        raise CheckpointUnreadable(f"{Path(path).name}: not a checkpoint mapping")
    return payload


def apply_checkpoint(
    payload: dict[str, Any],
    *,
    model: Any,
    optimizer: Any,
    expected: ExpectedRun,
    scheduler: Any = None,
    scaler: Any = None,
    restore_rng: bool = True,
) -> CheckpointMeta:
    """Validate a loaded payload against this run, then restore all state."""
    meta = validate_meta(payload.get("meta"), expected)
    # Check everything needed is present before modifying any state.
    required = ["model", "optimizer"] + (["rng"] if restore_rng else [])
    missing = [k for k in required if payload.get(k) is None]
    if scheduler is not None and payload.get("scheduler") is None:
        missing.append("scheduler")
    if scaler is not None and payload.get("scaler") is None:
        missing.append("scaler")
    if missing:
        raise CheckpointMismatch(f"checkpoint has no {', '.join(missing)} state")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    if scaler is not None:
        scaler.load_state_dict(payload["scaler"])
    if restore_rng:
        restore_rng_state(payload["rng"])
    return meta


def load_checkpoint(
    path: str | Path,
    *,
    model: Any,
    optimizer: Any,
    expected: ExpectedRun,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: Any = "cpu",
    restore_rng: bool = True,
) -> CheckpointMeta:
    """Read, validate, then restore all state. Returns the checkpoint metadata.

    Training should continue from ``meta.epoch + 1`` / ``meta.global_step``.
    """
    return apply_checkpoint(
        read_checkpoint(path, map_location), model=model, optimizer=optimizer, expected=expected,
        scheduler=scheduler, scaler=scaler, restore_rng=restore_rng,
    )


def load_latest_checkpoint(
    directory: str | Path,
    *,
    model: Any,
    optimizer: Any,
    expected: ExpectedRun,
    scheduler: Any = None,
    scaler: Any = None,
    map_location: Any = "cpu",
    restore_rng: bool = True,
    log: Callable[[str], None] = print,
) -> tuple[Path, CheckpointMeta] | None:
    """Resume from the newest *readable* checkpoint in ``directory``.

    Only files that cannot be deserialised are skipped (with a message), and
    the previous one is tried. Once a file is read, any problem applying it,
    including :class:`CheckpointMismatch` for a different run, raises: that is
    a configuration error, not damage, and is never skipped silently.
    Returns ``None`` if there is no readable checkpoint.
    """
    for path in reversed(list_checkpoints(directory)):
        try:
            payload = read_checkpoint(path, map_location)
        except CheckpointUnreadable as e:
            log(f"skipping unreadable checkpoint {e}")
            continue
        meta = apply_checkpoint(payload, model=model, optimizer=optimizer, expected=expected,
                                scheduler=scheduler, scaler=scaler, restore_rng=restore_rng)
        return path, meta
    return None
