"""Reader for DARTIS (PANGAEA doi:10.1594/PANGAEA.980773).

Format, as published and as inspected (``docs/dataset_reports/dartis.md``):

* one folder of files named by tag: ``ow-0001.jpg`` / ``ow-0001.xml`` (oil
  set) and ``nw-0001-00-000001.jpg`` (no-oil set); the subset is the prefix;
* Pascal VOC XML bounding boxes for the oil set only, one class ``oil``;
* a PANGAEA tab-delimited data table (``*.tab``): one row per oil *object*
  in the oil set and one row per *patch* in the no-oil set, with the
  Sentinel-1 product ID(s) of each patch.

Output: one :class:`SampleRecord` per patch.

* Oil patches: ``annotation_type=bbox``, the XML as ``annotation_path``,
  ``label="oil"``.
* No-oil patches: ``annotation_type=image_label``, no annotation file,
  ``label="no_oil"``. They are image-level look-alikes, not "patches with
  zero boxes": using them as detection negatives must be an explicit choice.
* ``group_id``: the Sentinel-1 datatake (mission + datatake ID, e.g.
  ``S1A_02D183``). Products of one pass are delivered as several slices, and
  some patches span two slices, so grouping by product ID would let one pass
  leak across splits. Oil and no-oil patches of the same pass share a group.

The reader checks the published sources against each other and stops with a
:class:`DartisFormatError` listing every mismatch. It never corrects
anything. Annotations are paired with images by file stem, never by the
XML ``<filename>`` field (which holds the original patch name).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from oilspill.data.annotations import AnnotationType
from oilspill.data.manifest import SampleRecord
from oilspill.data.readers.base import DatasetReader, register_reader
from oilspill.data.voc import VocError, read_voc

OIL_LABEL = "oil"
NO_OIL_LABEL = "no_oil"
#: subset code -> (label, has_xml)
SUBSETS: dict[str, tuple[str, bool]] = {
    "ow": (OIL_LABEL, True),
    "oc": (OIL_LABEL, True),
    "nw": (NO_OIL_LABEL, False),
    "nc": (NO_OIL_LABEL, False),
}
#: Table columns used, by the short name PANGAEA puts in parentheses.
COLUMNS = (
    "subset", "jpg_file", "xml_file", "tag", "patch_name", "Sentinel_ID",
    "patch_width", "patch_height",
    "obj_patchloc_xmin", "obj_patchloc_ymin", "obj_patchloc_xmax", "obj_patchloc_ymax",
)
BOX_COLUMNS = COLUMNS[-4:]
# S1A_IW_GRDH_1SDV_20190112T035232_20190112T035259_025439_02D183_0BB2.SAFE
PRODUCT_RE = re.compile(
    r"^(?P<mission>S1[A-D])_[A-Z0-9]{2}_[A-Z0-9_]{4}_[A-Z0-9]{4}_\d{8}T\d{6}_\d{8}T\d{6}_"
    r"(?P<orbit>\d{6})_(?P<datatake>[0-9A-F]{6})_[0-9A-F]{4}\.SAFE$"
)
MAX_PROBLEMS_SHOWN = 50


class DartisFormatError(ValueError):
    """The files on disk do not match the published DARTIS format."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        shown = "\n".join(f"- {p}" for p in problems[:MAX_PROBLEMS_SHOWN])
        more = len(problems) - MAX_PROBLEMS_SHOWN
        super().__init__(
            f"{len(problems)} problem(s) in the DARTIS files:\n{shown}"
            + (f"\n... and {more} more" if more > 0 else "")
        )


def read_pangaea_table(path: Path) -> tuple[dict[str, int], list[list[str]]]:
    """Read a PANGAEA ``.tab``: skip the ``/* ... */`` header, map short column names.

    Returns ``(column index by short name, rows)``. Short names are the text in
    the first parentheses of each header cell, up to any ``;``
    (``"Image set (subset; oc : ...)"`` -> ``"subset"``).
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    start = 0
    if lines and lines[0].lstrip().startswith("/*"):
        start = next((i + 1 for i, line in enumerate(lines) if "*/" in line), None)  # type: ignore[assignment]
        if start is None:
            raise DartisFormatError([f"{path.name}: the /* header is never closed"])
    if start >= len(lines):
        raise DartisFormatError([f"{path.name}: no column header after the metadata header"])
    header = lines[start].split("\t")
    index: dict[str, int] = {}
    for i, cell in enumerate(header):
        m = re.search(r"\(([^;)]*)", cell)
        if m:
            index.setdefault(m.group(1).strip(), i)
    missing = [c for c in COLUMNS if c not in index]
    if missing:
        raise DartisFormatError([f"{path.name}: missing column(s) {missing}"])
    rows = [line.split("\t") for line in lines[start + 1:] if line.strip()]
    bad = [n for n, r in enumerate(rows, start=start + 2) if len(r) != len(header)]
    if bad:
        raise DartisFormatError(
            [f"{path.name}: {len(bad)} row(s) with {len(header)} expected columns differ, e.g. line {bad[0]}"]
        )
    return index, rows


def datatake_group(sentinel_ids: str) -> str:
    """``S1A_02D183`` for one or more ``;``-separated product IDs of one datatake."""
    keys = set()
    for pid in sentinel_ids.split(";"):
        m = PRODUCT_RE.match(pid.strip())
        if not m:
            raise ValueError(f"unrecognised Sentinel-1 product ID {pid.strip()!r}")
        keys.add(f"{m['mission']}_{m['datatake']}")
    if len(keys) != 1:
        raise ValueError(f"products from more than one datatake: {sorted(keys)}")
    return keys.pop()


def _int(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


@register_reader
class DartisReader(DatasetReader):
    name = "dartis"
    annotation_types = frozenset({AnnotationType.BBOX, AnnotationType.IMAGE_LABEL})

    def __init__(self, root: str | Path, table: str | Path | None = None) -> None:
        super().__init__(root)
        if table is None:
            tables = sorted(self.root.glob("*.tab"))
            if len(tables) != 1:
                raise DartisFormatError(
                    [f"expected exactly one .tab data table in {self.root}, found {len(tables)}"]
                )
            table = tables[0]
        self.table = Path(table)
        self.summary: dict[str, Any] = {}

    def build_manifest(self) -> list[SampleRecord]:
        col, rows = read_pangaea_table(self.table)
        problems: list[str] = []

        # Table rows -> patches (oil patches have one row per object).
        patches: dict[str, list[list[str]]] = defaultdict(list)
        for r in rows:
            patches[r[col["jpg_file"]]].append(r)

        # Files on disk (the dataset is flat; anything nested is not DARTIS as published).
        on_disk_jpg = {p.name for p in self.root.glob("*.jpg")}
        on_disk_xml = {p.name for p in self.root.glob("*.xml")}
        nested = [p for p in self.root.iterdir() if p.is_dir()]
        if nested:
            problems.append(f"unexpected subfolder(s): {sorted(p.name for p in nested)[:5]}")
        for name in sorted(on_disk_jpg - patches.keys()):
            problems.append(f"{name}: image on disk is not in the data table")
        table_xml = {r[0][col["xml_file"]] for r in patches.values() if r[0][col["xml_file"]]}
        for name in sorted(on_disk_xml - table_xml):
            problems.append(f"{name}: XML on disk is not in the data table")

        records: list[SampleRecord] = []
        stats: Counter = Counter()
        for jpg, prow in sorted(patches.items()):
            first = prow[0]

            def same(c: str) -> str | None:
                vals = {r[col[c]] for r in prow}
                if len(vals) != 1:
                    problems.append(f"{jpg}: rows disagree on {c}: {sorted(vals)[:3]}")
                    return None
                return vals.pop()

            subset = same("subset")
            xml = same("xml_file")
            sentinel = same("Sentinel_ID")
            width, height = _int(first[col["patch_width"]]), _int(first[col["patch_height"]])
            same("patch_width")
            same("patch_height")
            if subset is None or xml is None or sentinel is None:
                continue
            if subset not in SUBSETS:
                problems.append(f"{jpg}: unknown subset {subset!r}")
                continue
            label, has_xml = SUBSETS[subset]
            stem = Path(jpg).stem
            if jpg.split("-", 1)[0] != subset:
                problems.append(f"{jpg}: filename prefix does not match subset {subset!r}")
            for r in prow:
                if not r[col["tag"]].startswith(stem):
                    problems.append(f"{jpg}: tag {r[col['tag']]!r} does not start with the file stem")
            try:
                group = datatake_group(sentinel)
            except ValueError as e:
                problems.append(f"{jpg}: {e}")
                continue
            if jpg not in on_disk_jpg:
                problems.append(f"{jpg}: listed in the data table but missing on disk")
                continue

            # Image size: table == actual JPG (header only, no decoding).
            try:
                with Image.open(self.root / jpg) as im:
                    actual = im.size
            except OSError as e:  # includes PIL.UnidentifiedImageError
                problems.append(f"{jpg}: cannot read image header: {e}")
                continue
            if width is None or height is None:
                problems.append(f"{jpg}: non-integer patch size in the data table")
            elif actual != (width, height):
                problems.append(f"{jpg}: image is {actual[0]}x{actual[1]}, data table says {width}x{height}")

            table_boxes = [tuple(_int(r[col[c]]) if r[col[c]] else None for c in BOX_COLUMNS) for r in prow]
            if has_xml:
                if not xml:
                    problems.append(f"{jpg}: oil patch without an XML file in the data table")
                    continue
                if Path(xml).stem != stem:
                    problems.append(f"{jpg}: XML {xml!r} has a different stem")
                if xml not in on_disk_xml:
                    problems.append(f"{xml}: listed in the data table but missing on disk")
                    continue
                if any(v is None for b in table_boxes for v in b):
                    problems.append(f"{jpg}: object row with a missing or non-integer box")
                    continue
                try:
                    voc = read_voc(self.root / xml)
                except VocError as e:
                    problems.append(str(e))
                    continue
                if (voc.width, voc.height) != (width, height):
                    problems.append(f"{xml}: <size> {voc.width}x{voc.height} differs from the data table")
                names = {b.label for b in voc.boxes}
                if names - {OIL_LABEL}:
                    problems.append(f"{xml}: class name(s) other than {OIL_LABEL!r}: {sorted(names)}")
                xml_boxes = Counter((b.x_min, b.y_min, b.x_max, b.y_max) for b in voc.boxes)
                if xml_boxes != Counter(table_boxes):
                    problems.append(
                        f"{xml}: {len(voc.boxes)} box(es) do not match the data table's {len(table_boxes)}"
                    )
                for b in voc.boxes:
                    if b.x_min < 0 or b.y_min < 0 or b.x_max > actual[0] or b.y_max > actual[1]:
                        problems.append(f"{xml}: box {b} lies outside the {actual[0]}x{actual[1]} image")
                stats["objects"] += len(voc.boxes)
                annotation = AnnotationType.BBOX
            else:
                if xml:
                    problems.append(f"{jpg}: no-oil patch with an XML file {xml!r}")
                if (self.root / f"{stem}.xml").exists():
                    problems.append(f"{stem}.xml: XML on disk for a no-oil patch")
                if len(prow) != 1 or any(v is not None for b in table_boxes for v in b):
                    problems.append(f"{jpg}: no-oil patch with object rows in the data table")
                annotation = AnnotationType.IMAGE_LABEL
                xml = ""

            stats[f"patches_{subset}"] += 1
            if actual != (640, 640):
                stats["patches_not_640"] += 1
            records.append(SampleRecord(
                sample_id=stem, image_path=jpg, annotation_path=xml,
                annotation_type=annotation, group_id=group, label=label,
            ))

        if problems:
            raise DartisFormatError(problems)

        groups: dict[str, set[str]] = defaultdict(set)
        for r in records:
            groups[r.group_id].add(r.label)
        group_sizes = Counter(r.group_id for r in records)
        self.summary = {
            "table": self.table.name,
            "table_rows": len(rows),
            "patches": len(records),
            "by_label": dict(sorted(Counter(r.label for r in records).items())),
            "by_subset": {s: stats[f"patches_{s}"] for s in SUBSETS},
            "oil_objects": stats["objects"],
            "patches_not_640x640": stats["patches_not_640"],
            "groups": len(groups),
            "groups_with_oil_and_no_oil": sum(len(v) == 2 for v in groups.values()),
            "largest_group": max(group_sizes.values(), default=0),
        }
        return records
