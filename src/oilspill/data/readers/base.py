"""Reader interface and registry.

One reader per source dataset. A reader:

1. parses the dataset in its ORIGINAL on-disk format (no modification of
   ``data/raw``), and
2. emits :class:`~oilspill.data.manifest.SampleRecord` rows.

Readers are written only after the dataset has been inspected with
``scripts/inspect_dataset.py`` and its format documented in
``docs/dataset_reports/``. They must not guess at undocumented structure.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from oilspill.data.annotations import AnnotationType
from oilspill.data.manifest import SampleRecord


class DatasetReader(ABC):
    #: Registry key, e.g. "dartis".
    name: str = ""
    #: Annotation type(s) this dataset provides, as published.
    annotation_types: frozenset[AnnotationType] = frozenset()

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

    @abstractmethod
    def build_manifest(self) -> list[SampleRecord]:
        """Scan ``self.root`` and return one record per sample."""


_REGISTRY: dict[str, type[DatasetReader]] = {}


def register_reader(cls: type[DatasetReader]) -> type[DatasetReader]:
    """Class decorator adding a reader to the registry under ``cls.name``."""
    if not cls.name:
        raise ValueError(f"{cls.__name__} must define a non-empty `name`")
    if cls.name in _REGISTRY:
        raise ValueError(f"Reader {cls.name!r} already registered")
    _REGISTRY[cls.name] = cls
    return cls


def get_reader(name: str) -> type[DatasetReader]:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"No reader registered for {name!r}. Available: {sorted(_REGISTRY) or 'none yet'}"
        ) from None


def available_readers() -> list[str]:
    return sorted(_REGISTRY)
