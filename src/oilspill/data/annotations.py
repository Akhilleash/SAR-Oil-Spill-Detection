"""Annotation types.

Each sample carries exactly one annotation *type*, taken from the source
dataset as published:

* ``MASK``        - pixel-level label raster (usable for segmentation)
* ``BBOX``        - bounding boxes (usable for detection / patch classification)
* ``IMAGE_LABEL`` - one class label per image/patch (usable for classification)

Project rule: a bounding box is NEVER a segmentation mask. This module offers
no box-to-mask conversion, and :func:`require_annotation_type` lets training
code refuse samples of the wrong type instead of silently coercing them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable


class AnnotationType(str, Enum):
    MASK = "mask"
    BBOX = "bbox"
    IMAGE_LABEL = "image_label"


class AnnotationTypeError(TypeError):
    """Raised when a sample's annotation type is not valid for the requested use."""


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned box in pixel coordinates of the source image (as published).

    Coordinates are kept exactly as the dataset provides them; readers must not
    clip, round or rescale them. ``label`` is the dataset's own class name.
    """

    x_min: float
    y_min: float
    x_max: float
    y_max: float
    label: str

    def __post_init__(self) -> None:
        if self.x_max < self.x_min or self.y_max < self.y_min:
            raise ValueError(f"Invalid box extents: {self}")


# Which model families may consume which annotation types.
ALLOWED_USES: dict[str, frozenset[AnnotationType]] = {
    "segmentation": frozenset({AnnotationType.MASK}),
    "detection": frozenset({AnnotationType.BBOX}),
    # Patch classification can use image labels directly, or crops around boxes
    # (crop label = box label). Masks may also yield patch labels, but that
    # derivation must be explicit and documented in the dataset's preparer.
    "classification": frozenset(
        {AnnotationType.IMAGE_LABEL, AnnotationType.BBOX, AnnotationType.MASK}
    ),
}


def require_annotation_type(
    actual: AnnotationType | str, use: str, sample_id: str = "?"
) -> None:
    """Raise :class:`AnnotationTypeError` if ``actual`` is not allowed for ``use``."""
    actual = AnnotationType(actual)
    try:
        allowed = ALLOWED_USES[use]
    except KeyError:
        raise ValueError(f"Unknown use {use!r}; expected one of {sorted(ALLOWED_USES)}")
    if actual not in allowed:
        raise AnnotationTypeError(
            f"Sample {sample_id!r} has {actual.value!r} annotations, which cannot be used "
            f"for {use!r} (allowed: {sorted(a.value for a in allowed)})."
        )


def require_all(types: Iterable[AnnotationType | str], use: str) -> None:
    """Check a collection of annotation types (e.g. a whole manifest) for one use."""
    for t in set(AnnotationType(t) for t in types):
        require_annotation_type(t, use)
