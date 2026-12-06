"""Pascal VOC XML annotations, read exactly as published.

Shared by the dataset inspector and the readers. Parsing is defensive: files
are size-capped and documents that declare a DTD or entities are refused, so
entity-expansion tricks are ruled out whatever the XML library version.

Boxes come back as :class:`~oilspill.data.annotations.BoundingBox` with the
coordinates as written in the file: not clipped, rounded, rescaled or
converted into anything else (in particular never into masks).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from oilspill.data.annotations import BoundingBox

MAX_XML_BYTES = 5 * 1024 * 1024
BOX_TAGS = ("xmin", "ymin", "xmax", "ymax")


class VocError(ValueError):
    """An annotation file is unreadable or not valid Pascal VOC."""


def parse_xml_safely(path: Path) -> tuple[ET.Element | None, str | None]:
    """Return ``(root_element, None)``, or ``(None, reason)`` if it was not parsed."""
    if path.stat().st_size > MAX_XML_BYTES:
        return None, f"larger than {MAX_XML_BYTES // (1024 * 1024)} MB; not parsed"
    data = path.read_bytes()
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        return None, "contains a DTD or entity declaration; not parsed"
    try:
        return ET.fromstring(data), None
    except ET.ParseError as e:
        return None, f"ParseError: {e}"


def _number(text: str | None) -> float | None:
    try:
        return float(text.strip())  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        return None


@dataclass(frozen=True)
class VocAnnotation:
    """One Pascal VOC file. ``width``/``height`` come from ``<size>`` (None if absent)."""

    filename: str | None
    width: float | None
    height: float | None
    boxes: tuple[BoundingBox, ...]


def read_voc(path: str | Path) -> VocAnnotation:
    """Read a Pascal VOC file. Raises :class:`VocError` if it is not valid VOC."""
    path = Path(path)
    root, err = parse_xml_safely(path)
    if root is None:
        raise VocError(f"{path.name}: {err}")
    if root.tag != "annotation":
        raise VocError(f"{path.name}: root element is <{root.tag}>, not <annotation>")
    boxes: list[BoundingBox] = []
    for i, obj in enumerate(root.findall("object"), start=1):
        name = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        values = [None if box is None else _number(box.findtext(t)) for t in BOX_TAGS]
        if not name or any(v is None for v in values):
            raise VocError(f"{path.name}: object {i} has no name or an incomplete <bndbox>")
        try:
            boxes.append(BoundingBox(*values, label=name))  # type: ignore[arg-type]
        except ValueError as e:
            raise VocError(f"{path.name}: object {i}: {e}") from None
    filename = root.findtext("filename")
    return VocAnnotation(
        filename=filename.strip() if filename is not None else None,
        width=_number(root.findtext("size/width")),
        height=_number(root.findtext("size/height")),
        boxes=tuple(boxes),
    )
