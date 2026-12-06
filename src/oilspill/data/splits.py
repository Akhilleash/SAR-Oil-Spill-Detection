"""Leakage-safe train/val/test splits.

Rules enforced here:

* Splits are made over **groups** (``SampleRecord.group_id``, e.g. the source
  scene), never over individual samples/tiles. A group lives in one split only.
* Assignment is deterministic for a given manifest + seed, independent of the
  order of rows in the manifest.
* If the dataset ships an official split, its test set is kept exactly as
  published; a validation set is carved out of the official train set by group
  if none is provided.
* Split files record the seed, strategy and a SHA-256 of the manifest, so a
  later change in the manifest is detected rather than silently reused.
* Existing split files are not overwritten unless explicitly forced.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from oilspill.data.manifest import VALID_SPLITS, SampleRecord, validate_manifest

SPLIT_FILE_VERSION = 1


class LeakageError(RuntimeError):
    """Raised when a split assignment shares samples or groups across splits."""


@dataclass
class SplitResult:
    splits: dict[str, list[str]]  # split name -> sorted sample_ids
    seed: int
    strategy: str
    fractions: dict[str, float] | None
    stratify_by_label: bool
    metadata: dict[str, Any] = field(default_factory=dict)
    group_size_bands: int = 0


# --------------------------------------------------------------------------- #
# Assignment
# --------------------------------------------------------------------------- #
def _group_index(records: list[SampleRecord]) -> dict[str, list[SampleRecord]]:
    groups: dict[str, list[SampleRecord]] = defaultdict(list)
    for r in records:
        groups[r.group_id].append(r)
    return groups


def _size_bands(sizes: dict[str, int], n_bands: int) -> dict[str, int]:
    """Band index per group: ``n_bands`` bands of increasing group size, each
    holding about the same number of *samples*. Groups of equal size always share
    a band. Deterministic (depends only on the sizes)."""
    order = sorted(sizes, key=lambda g: (sizes[g], g))
    total = sum(sizes.values())
    band_of: dict[str, int] = {}
    cum, band, last_size = 0, 0, None
    for g in order:
        # Move to the next band only between different sizes.
        if sizes[g] != last_size and cum >= total * (band + 1) / n_bands and band < n_bands - 1:
            band += 1
        band_of[g] = band
        cum += sizes[g]
        last_size = sizes[g]
    return band_of


def _assign_groups(
    records: list[SampleRecord],
    fractions: dict[str, float],
    seed: int,
    stratify_by_label: bool,
    group_size_bands: int = 0,
) -> dict[str, str]:
    """Greedy group assignment approximating ``fractions`` (per label if stratified).

    With ``group_size_bands`` > 1, the samples of each group-size band (per
    stratum) are balanced across splits, so large groups (e.g. busy scenes) do not all land
    in one split. The greedy order places large groups first, which without
    this puts every large group into the biggest split.

    Returns a mapping group_id -> split name.
    """
    if not records:
        return {}
    names = list(fractions)
    total_frac = sum(fractions.values())
    if not np.isclose(total_frac, 1.0) or any(v < 0 for v in fractions.values()):
        raise ValueError(f"Fractions must be non-negative and sum to 1, got {fractions}")

    groups = _group_index(records)
    stratum = (lambda r: r.label or "<unlabelled>") if stratify_by_label else (lambda r: "all")
    strata = sorted({stratum(r) for r in records})
    s_idx = {s: i for i, s in enumerate(strata)}

    if group_size_bands < 0:
        raise ValueError(f"group_size_bands must be >= 0, got {group_size_bands}")
    n_bands = group_size_bands if group_size_bands > 1 else 0
    band_of = _size_bands({g: len(rs) for g, rs in groups.items()}, n_bands) if n_bands else {}

    # Balancing vector per group: its sample count per (size band, stratum)
    # cell. Without bands there is one band, i.e. plain per-stratum counts.
    # Balancing every cell balances the strata overall too, and keeps large
    # groups from being outweighed by the many small ones.
    dims = len(strata) * max(n_bands, 1)
    totals = np.zeros(dims)
    group_counts: dict[str, np.ndarray] = {}
    for gid, rs in groups.items():
        c = np.zeros(dims)
        offset = band_of[gid] * len(strata) if n_bands else 0
        for r in rs:
            c[offset + s_idx[stratum(r)]] += 1
        group_counts[gid] = c
        totals += c
    targets = {n: totals * fractions[n] for n in names}

    # Sort first so the result does not depend on manifest row order, then
    # shuffle with the seed, then place large groups first for better balance.
    rng = np.random.default_rng(seed)
    order = sorted(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))  # stable: ties keep shuffled order

    current = {n: np.zeros(dims) for n in names}
    assignment: dict[str, str] = {}
    for gid in order:
        add = group_counts[gid]
        best, best_cost = None, None
        for n in names:
            if fractions[n] == 0:
                continue
            before = ((current[n] - targets[n]) ** 2).sum()
            after = ((current[n] + add - targets[n]) ** 2).sum()
            cost = after - before
            if best_cost is None or cost < best_cost - 1e-12:
                best, best_cost = n, cost
        assert best is not None
        assignment[gid] = best
        current[best] += add
    return assignment


def make_splits(
    records: list[SampleRecord],
    seed: int,
    fractions: dict[str, float] | None = None,
    stratify_by_label: bool = False,
    use_official: bool = True,
    group_size_bands: int = 0,
) -> SplitResult:
    """Create a group-level split.

    Args:
        records: Manifest rows.
        seed: RNG seed (recorded in the output).
        fractions: Target sample fractions per split, e.g.
            ``{"train": 0.7, "val": 0.15, "test": 0.15}``. When an official split is
            used, only the ``train``/``val`` ratio matters (for carving val).
        stratify_by_label: Balance ``label`` counts across splits (image-label data).
        use_official: Respect ``official_split`` when the manifest provides it.
        group_size_bands: If > 1, also balance samples across splits within this
            many group-size bands (see :func:`_assign_groups`). 0 = off.
    """
    warnings = validate_manifest(records)
    has_official = bool(records) and all(r.official_split for r in records)

    if use_official and has_official:
        strategy = "official"
        by_split: dict[str, list[SampleRecord]] = defaultdict(list)
        for r in records:
            by_split[r.official_split].append(r)
        split_of = {r.sample_id: r.official_split for r in records}
        if not by_split.get("val"):
            strategy = "official+carved_val"
            fr = fractions or {"train": 0.85, "val": 0.15}
            tv = fr.get("train", 0.0) + fr.get("val", 0.0)
            carve = {"train": fr["train"] / tv, "val": fr["val"] / tv}
            g_assign = _assign_groups(by_split["train"], carve, seed, stratify_by_label, group_size_bands)
            for r in by_split["train"]:
                split_of[r.sample_id] = g_assign[r.group_id]
    else:
        strategy = "grouped_random"
        fractions = fractions or {"train": 0.7, "val": 0.15, "test": 0.15}
        unknown = set(fractions) - set(VALID_SPLITS)
        if unknown:
            raise ValueError(f"Unknown split names: {sorted(unknown)}")
        g_assign = _assign_groups(records, fractions, seed, stratify_by_label, group_size_bands)
        split_of = {r.sample_id: g_assign[r.group_id] for r in records}

    splits: dict[str, list[str]] = {n: [] for n in VALID_SPLITS}
    for sid, s in split_of.items():
        splits[s].append(sid)
    splits = {k: sorted(v) for k, v in splits.items()}

    result = SplitResult(
        splits=splits,
        seed=seed,
        strategy=strategy,
        fractions=fractions,
        stratify_by_label=stratify_by_label,
        metadata={"manifest_warnings": warnings},
        group_size_bands=group_size_bands,
    )
    check_no_leakage(result.splits, records)
    return result


# --------------------------------------------------------------------------- #
# Leakage checks
# --------------------------------------------------------------------------- #
def check_no_leakage(splits: dict[str, list[str]], records: list[SampleRecord]) -> None:
    """Raise :class:`LeakageError` on shared samples, shared groups or gaps."""
    group_of = {r.sample_id: r.group_id for r in records}
    seen: dict[str, str] = {}
    group_split: dict[str, str] = {}
    for split, ids in splits.items():
        for sid in ids:
            if sid in seen:
                raise LeakageError(f"Sample {sid!r} in both {seen[sid]!r} and {split!r}")
            seen[sid] = split
            if sid not in group_of:
                raise LeakageError(f"Sample {sid!r} in split {split!r} is not in the manifest")
            g = group_of[sid]
            if group_split.setdefault(g, split) != split:
                raise LeakageError(
                    f"Group {g!r} appears in both {group_split[g]!r} and {split!r}"
                )
    missing = set(group_of) - set(seen)
    if missing:
        raise LeakageError(f"{len(missing)} manifest samples are not assigned to any split")


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def manifest_fingerprint(records: list[SampleRecord]) -> str:
    """Order-independent SHA-256 over the fields that affect splitting."""
    rows = sorted(
        f"{r.sample_id}\t{r.group_id}\t{r.label}\t{r.official_split}\t{r.annotation_type.value}"
        for r in records
    )
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


def summarize(result: SplitResult, records: list[SampleRecord]) -> dict[str, Any]:
    by_id = {r.sample_id: r for r in records}
    out: dict[str, Any] = {}
    for split, ids in result.splits.items():
        rs = [by_id[i] for i in ids]
        out[split] = {
            "samples": len(rs),
            "groups": len({r.group_id for r in rs}),
            "labels": dict(sorted(Counter(r.label for r in rs if r.label).items())),
        }
    return out


def save_splits(
    result: SplitResult,
    records: list[SampleRecord],
    path: str | Path,
    dataset: str,
    force: bool = False,
) -> Path:
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(
            f"{path} already exists. Splits are generated once; pass --force (CLI) or force=True only if "
            "you deliberately want new splits (this invalidates earlier experiments)."
        )
    payload = {
        "version": SPLIT_FILE_VERSION,
        "dataset": dataset,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": result.seed,
        "strategy": result.strategy,
        "fractions": result.fractions,
        "stratify_by_label": result.stratify_by_label,
        "group_size_bands": result.group_size_bands,
        "manifest_sha256": manifest_fingerprint(records),
        "summary": summarize(result, records),
        "warnings": result.metadata.get("manifest_warnings", []),
        "splits": result.splits,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def load_splits(
    path: str | Path, records: list[SampleRecord] | None = None
) -> dict[str, list[str]]:
    """Load a split file. If ``records`` is given, verify the manifest is unchanged
    and re-run the leakage check."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("version") != SPLIT_FILE_VERSION:
        raise ValueError(f"Unsupported split file version: {payload.get('version')}")
    splits = payload["splits"]
    if records is not None:
        fp = manifest_fingerprint(records)
        if fp != payload["manifest_sha256"]:
            raise ValueError(
                f"Manifest changed since {path} was created (fingerprint mismatch). "
                "Regenerate splits deliberately or restore the original manifest."
            )
        check_no_leakage(splits, records)
    return splits
