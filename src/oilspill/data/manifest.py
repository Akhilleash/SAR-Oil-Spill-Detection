"""Sample manifests: the hand-off between dataset readers and everything else.

A dataset reader turns a raw dataset (in its original format) into a manifest
CSV with one row per sample. Splitting, preprocessing and training work only
from manifests, so they never need to know a dataset's native layout.

Columns
-------
sample_id        unique ID within the dataset (required)
image_path       path to the image, relative to the dataset root (required)
annotation_path  path to the annotation file, relative to the dataset root
                 (may be empty for IMAGE_LABEL datasets that store labels inline)
annotation_type  one of ``mask`` / ``bbox`` / ``image_label`` (required)
group_id         leakage-grouping key, e.g. source scene / acquisition ID (required).
                 All samples sharing a group_id always land in the same split.
label            image-level class name for IMAGE_LABEL datasets (optional)
official_split   ``train`` / ``val`` / ``test`` if the dataset ships a split (optional)
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable

from oilspill.data.annotations import AnnotationType

VALID_SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    image_path: str
    annotation_path: str
    annotation_type: AnnotationType
    group_id: str
    label: str = ""
    official_split: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "annotation_type", AnnotationType(self.annotation_type))
        if not self.sample_id:
            raise ValueError("sample_id must be non-empty")
        if not self.image_path:
            raise ValueError(f"{self.sample_id}: image_path must be non-empty")
        if not self.group_id:
            raise ValueError(f"{self.sample_id}: group_id must be non-empty")
        if self.official_split and self.official_split not in VALID_SPLITS:
            raise ValueError(
                f"{self.sample_id}: official_split {self.official_split!r} not in {VALID_SPLITS}"
            )


COLUMNS = [f.name for f in fields(SampleRecord)]


def validate_manifest(records: list[SampleRecord]) -> list[str]:
    """Check cross-row consistency. Raises on hard errors, returns soft warnings."""
    seen: set[str] = set()
    for r in records:
        if r.sample_id in seen:
            raise ValueError(f"Duplicate sample_id {r.sample_id!r}")
        seen.add(r.sample_id)

    warnings: list[str] = []
    if records and all(r.group_id == r.sample_id for r in records):
        warnings.append(
            "Every group_id equals its sample_id: no grouping information. If samples are "
            "tiles/crops of shared scenes, splits may leak. Document why this is safe."
        )
    split_flags = {bool(r.official_split) for r in records}
    if len(split_flags) > 1:
        warnings.append("official_split is set for some samples but not others.")
    # An official split that puts one group in two splits is itself leaky.
    group_splits: dict[str, set[str]] = {}
    for r in records:
        if r.official_split:
            group_splits.setdefault(r.group_id, set()).add(r.official_split)
    leaky = sorted(g for g, s in group_splits.items() if len(s) > 1)
    if leaky:
        warnings.append(
            f"Official split places {len(leaky)} group(s) in several splits, e.g. {leaky[:5]}."
        )
    return warnings


def write_manifest(records: Iterable[SampleRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in records:
            row = asdict(r)
            row["annotation_type"] = r.annotation_type.value
            writer.writerow(row)


def read_manifest(path: str | Path) -> list[SampleRecord]:
    path = Path(path)
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"sample_id", "image_path", "annotation_type", "group_id"} - set(
            reader.fieldnames or []
        )
        if missing:
            raise ValueError(f"Manifest {path} is missing columns: {sorted(missing)}")
        records = [
            SampleRecord(**{k: (row.get(k) or "") for k in COLUMNS}) for row in reader
        ]
    validate_manifest(records)
    return records
