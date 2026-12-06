"""Format discovery for a newly downloaded dataset.

Used in Phase 1 *before* writing a reader: it reports what is actually on
disk (folder layout, file types, image shapes/dtypes/CRS, value sets of
label-like rasters, structure of annotation text files, duplicate files)
without interpreting class meanings. Interpretation is done by a human
against the dataset's official documentation and recorded in
``docs/dataset_reports/``.

Besides sampling, two whole-dataset summaries are produced:

* **Filename prefixes** (optional, ``prefix_separator``): some datasets are
  published without folders and encode the subset in the filename (DARTIS:
  ``ow-0001.jpg``). Files are then counted and sampled per prefix as well as
  per folder, so every subset is represented.
* **Pascal VOC XML** (automatic when ``.xml`` files exist): counts of objects
  per class name, image sizes, bounding-box sanity checks against the
  ``<size>`` element, and XML/image pairing by file stem. Boxes are only
  counted and checked; they are never converted into anything (in particular
  not into masks).

Reads only; never modifies the dataset.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
# .tab: PANGAEA tab-delimited data tables (they start with a /* ... */ header).
TEXT_EXTS = {".json", ".geojson", ".xml", ".txt", ".csv", ".tab", ".yaml", ".yml"}
NUMPY_EXTS = {".npy"}
MAX_UNIQUE_REPORTED = 32
MAX_EXAMPLES = 10  # example paths listed per finding
MAX_XML_BYTES = 5 * 1024 * 1024  # annotation files larger than this are not parsed
NO_PREFIX = "<none>"


def _summarise_array(arr: np.ndarray) -> dict[str, Any]:
    info: dict[str, Any] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
    if arr.size == 0:
        return info
    finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.floating) else arr
    if finite.size:
        info["min"] = float(finite.min())
        info["max"] = float(finite.max())
    if np.issubdtype(arr.dtype, np.floating) and finite.size != arr.size:
        info["non_finite_count"] = int(arr.size - finite.size)
    # Unique values / colours, reported only when few (suggests a categorical raster).
    if arr.ndim == 3 and arr.shape[-1] in (3, 4) and not np.issubdtype(arr.dtype, np.floating):
        colours, counts = np.unique(arr.reshape(-1, arr.shape[-1]), axis=0, return_counts=True)
        if len(colours) <= MAX_UNIQUE_REPORTED:
            info["unique_colours"] = {
                str(tuple(int(v) for v in c)): int(n) for c, n in zip(colours, counts)
            }
        else:
            info["unique_colour_count_gt"] = MAX_UNIQUE_REPORTED
    elif not np.issubdtype(arr.dtype, np.floating):
        vals, counts = np.unique(arr, return_counts=True)
        if len(vals) <= MAX_UNIQUE_REPORTED:
            info["unique_values"] = {str(int(v)): int(n) for v, n in zip(vals, counts)}
        else:
            info["unique_value_count_gt"] = MAX_UNIQUE_REPORTED
    return info


def _read_raster(path: Path) -> dict[str, Any]:
    """Prefer Rasterio (keeps georeferencing); fall back to Pillow."""
    rio_err: str | None = None
    try:
        import rasterio  # type: ignore
    except ImportError:
        rasterio = None
    if rasterio is not None:
        try:
            with rasterio.open(path) as src:
                arr = src.read()  # (bands, H, W)
                arr = np.moveaxis(arr, 0, -1) if arr.shape[0] in (3, 4) else arr.squeeze()
                info = _summarise_array(arr)
                info.update(
                    {
                        "reader": "rasterio",
                        "band_count": src.count,
                        "crs": str(src.crs) if src.crs else None,
                        "transform": list(src.transform)[:6] if src.transform else None,
                        "nodata": src.nodata,
                        "band_descriptions": list(src.descriptions),
                    }
                )
                return info
        except Exception as e:  # e.g. plain PNG/JPEG Rasterio cannot open
            rio_err = f"{type(e).__name__}: {e}"

    from PIL import Image

    with Image.open(path) as im:
        info = _summarise_array(np.asarray(im))
        info.update({"reader": "pillow", "mode": im.mode})
    if rio_err:
        info["rasterio_error"] = rio_err
    return info


def _read_text(path: Path, max_lines: int = 15) -> dict[str, Any]:
    info: dict[str, Any] = {}
    if path.suffix.lower() in {".json", ".geojson"}:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            info["json_type"] = type(data).__name__
            if isinstance(data, dict):
                info["top_level_keys"] = list(data)[:50]
            elif isinstance(data, list):
                info["length"] = len(data)
                if data and isinstance(data[0], dict):
                    info["first_item_keys"] = list(data[0])[:50]
            return info
        except Exception as e:
            info["json_error"] = f"{type(e).__name__}: {e}"
    with path.open("r", encoding="utf-8", errors="replace") as f:
        first = f.readline()
        lines = itertools.chain([first], f)
        if path.suffix.lower() == ".tab" and first.lstrip().startswith("/*"):
            # PANGAEA tables open with a /* ... */ metadata block; show the
            # table itself (column header and first rows) instead.
            header, line = 1, first
            while "*/" not in line:
                line = f.readline()
                if not line:
                    break
                header += 1
            info["comment_header_lines"] = header
            lines = f
        info["head"] = [line.rstrip("\n")[:300] for _, line in zip(range(max_lines), lines)]
    return info


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def _prefix(path: Path, separator: str | None) -> str:
    """Filename part before the first ``separator`` (``ow-0001.jpg`` -> ``ow``)."""
    if separator is None:
        return ""
    head, sep, _ = path.name.partition(separator)
    return head if sep and head else NO_PREFIX


def _number(text: str | None) -> float | None:
    try:
        return float(text.strip())  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        return None


def _fmt(v: float) -> str:
    return str(int(v)) if v == int(v) else str(v)


def _parse_xml(path: Path) -> tuple[ET.Element | None, str | None]:
    """Parse an annotation file defensively: size-capped and without DTDs."""
    if path.stat().st_size > MAX_XML_BYTES:
        return None, f"larger than {MAX_XML_BYTES // (1024 * 1024)} MB; not parsed"
    data = path.read_bytes()
    # Annotation files have no reason to declare a DTD; refusing them rules out
    # entity-expansion tricks regardless of the XML library version.
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        return None, "contains a DTD or entity declaration; not parsed"
    try:
        return ET.fromstring(data), None
    except ET.ParseError as e:
        return None, f"ParseError: {e}"


def summarise_pascal_voc(
    root: Path, files: list[Path], prefix_separator: str | None = None
) -> dict[str, Any] | None:
    """Whole-dataset facts about Pascal VOC XML files under ``root``.

    Returns ``None`` when there are no ``.xml`` files. XML files whose root
    element is not ``<annotation>`` are counted as other XML and skipped.
    An XML file and an image are paired when they share folder and stem.
    """
    xmls = [p for p in files if p.suffix.lower() == ".xml"]
    if not xmls:
        return None
    images = [p for p in files if p.suffix.lower() in RASTER_EXTS]
    image_keys = {(p.parent, p.stem) for p in images}
    xml_keys = {(p.parent, p.stem) for p in xmls}

    classes: Counter = Counter()
    sizes: Counter = Counter()
    objects_per_file: Counter = Counter()
    coordinate_kinds: Counter = Counter()
    issue_counts: Counter = Counter()
    issue_examples: dict[str, list[str]] = defaultdict(list)
    voc = other = unreadable = objects = 0

    def note(kind: str, rel: str, detail: str = "") -> None:
        issue_counts[kind] += 1
        if len(issue_examples[kind]) < MAX_EXAMPLES:
            issue_examples[kind].append(f"{rel} ({detail})" if detail else rel)

    for p in xmls:
        rel = p.relative_to(root).as_posix()
        node, err = _parse_xml(p)
        if node is None:
            unreadable += 1
            note("unreadable_xml", rel, err or "")
            continue
        if node.tag != "annotation":
            other += 1
            continue
        voc += 1
        if (p.parent, p.stem) not in image_keys:
            note("xml_without_image", rel)
        width = _number(node.findtext("size/width"))
        height = _number(node.findtext("size/height"))
        if width is None or height is None:
            note("missing_size", rel)
        else:
            sizes[f"{_fmt(width)}x{_fmt(height)}"] += 1
        filename = node.findtext("filename")
        if filename is not None and Path(filename.strip()).stem != p.stem:
            note("filename_field_differs", rel, filename.strip()[:100])
        objs = node.findall("object")
        objects_per_file[len(objs)] += 1
        for obj in objs:
            objects += 1
            classes[(obj.findtext("name") or "").strip() or "<missing>"] += 1
            box = obj.find("bndbox")
            raw = [None if box is None else box.findtext(k) for k in ("xmin", "ymin", "xmax", "ymax")]
            if any(v is None for v in raw):
                note("missing_bndbox_values", rel)
                continue
            nums = [_number(v) for v in raw]
            if any(n is None for n in nums):
                note("non_numeric_bndbox", rel)
                continue
            coordinate_kinds["integer" if all(n == int(n) for n in nums) else "decimal"] += 1  # type: ignore[arg-type]
            x0, y0, x1, y1 = nums  # type: ignore[misc]
            if x1 < x0 or y1 < y0:
                note("inverted_bndbox", rel)
            elif width is not None and height is not None and (
                x0 < 0 or y0 < 0 or x1 > width or y1 > height
            ):
                note("bndbox_outside_size", rel)

    unpaired_images = sorted(p for p in images if (p.parent, p.stem) not in xml_keys)
    summary: dict[str, Any] = {
        "xml_files": len(xmls),
        "pascal_voc_files": voc,
        "other_xml_files": other,
        "unreadable_xml_files": unreadable,
        "object_count": objects,
        "objects_per_file": {str(k): v for k, v in sorted(objects_per_file.items())},
        "class_counts": dict(classes.most_common()),
        "image_sizes": dict(sizes.most_common(MAX_UNIQUE_REPORTED)),
        "bndbox_coordinates": dict(coordinate_kinds),
        "images_without_xml": len(unpaired_images),
        "images_without_xml_examples": [p.relative_to(root).as_posix() for p in unpaired_images[:MAX_EXAMPLES]],
        "issues": {k: {"count": n, "examples": issue_examples[k]} for k, n in sorted(issue_counts.items())},
    }
    if prefix_separator is not None:
        summary["images_without_xml_by_prefix"] = dict(
            sorted(Counter(_prefix(p, prefix_separator) for p in unpaired_images).items())
        )
    return summary


def inspect_dataset(
    root: str | Path,
    samples_per_type: int = 5,
    seed: int = 0,
    find_duplicates: bool = False,
    prefix_separator: str | None = None,
) -> dict[str, Any]:
    """Inspect a dataset directory and return a JSON-serialisable report.

    ``prefix_separator`` (e.g. ``"-"``) additionally groups files by the
    filename part before it, for datasets that encode subsets in filenames.
    """
    if prefix_separator is not None and (not isinstance(prefix_separator, str) or not prefix_separator):
        raise ValueError("prefix_separator must be a non-empty string or None")
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())

    ext_counts = Counter(p.suffix.lower() or "<none>" for p in files)
    dir_counts: dict[str, Counter] = defaultdict(Counter)
    for p in files:
        dir_counts[p.parent.relative_to(root).as_posix() or "."][p.suffix.lower() or "<none>"] += 1

    # Deterministic sample per (directory, [prefix,] extension) so every
    # sub-folder (and every filename prefix, if requested) is represented.
    rng = np.random.default_rng(seed)
    by_key: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    for p in files:
        key = (p.parent.relative_to(root).as_posix(), _prefix(p, prefix_separator), p.suffix.lower())
        by_key[key].append(p)

    samples: list[dict[str, Any]] = []
    for (_, _, ext), paths in sorted(by_key.items()):
        if ext not in RASTER_EXTS | TEXT_EXTS | NUMPY_EXTS:
            continue
        k = min(samples_per_type, len(paths))
        idx = sorted(rng.choice(len(paths), size=k, replace=False).tolist())
        for i in idx:
            p = paths[i]
            entry: dict[str, Any] = {"path": p.relative_to(root).as_posix(), "bytes": p.stat().st_size}
            try:
                if ext in RASTER_EXTS:
                    entry.update(_read_raster(p))
                elif ext in NUMPY_EXTS:
                    entry.update(_summarise_array(np.load(p, allow_pickle=False)))
                else:
                    entry.update(_read_text(p))
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"
            samples.append(entry)

    report: dict[str, Any] = {
        "root": root.name,
        "file_count": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
        "extensions": dict(ext_counts.most_common()),
        "directories": {d: dict(c) for d, c in sorted(dir_counts.items())},
        "samples": samples,
    }

    if prefix_separator is not None:
        prefix_counts: dict[str, Counter] = defaultdict(Counter)
        for p in files:
            prefix_counts[_prefix(p, prefix_separator)][p.suffix.lower() or "<none>"] += 1
        report["prefix_separator"] = prefix_separator
        report["prefixes"] = {k: dict(c) for k, c in sorted(prefix_counts.items())}

    voc = summarise_pascal_voc(root, files, prefix_separator)
    if voc is not None:
        report["pascal_voc"] = voc

    if find_duplicates:
        hashes: dict[str, list[str]] = defaultdict(list)
        for p in files:
            if p.suffix.lower() in RASTER_EXTS | NUMPY_EXTS:
                hashes[_sha256(p)].append(p.relative_to(root).as_posix())
        report["exact_duplicate_groups"] = [v for v in hashes.values() if len(v) > 1]
    return report


def _voc_markdown(voc: dict[str, Any]) -> list[str]:
    def table(title: str, mapping: dict[str, Any]) -> list[str]:
        if not mapping:
            return [f"- {title}: none"]
        return ["", f"| {title} | Count |", "|---|---|", *[f"| `{k}` | {v} |" for k, v in mapping.items()], ""]

    lines = [
        "",
        "## Pascal VOC annotations",
        "",
        "_Counts over every `.xml` file. Boxes are reported as found; nothing is converted._",
        "",
        f"- XML files: {voc['xml_files']} (Pascal VOC: {voc['pascal_voc_files']}, "
        f"other XML: {voc['other_xml_files']}, unreadable: {voc['unreadable_xml_files']})",
        f"- Objects: {voc['object_count']}",
        f"- Box coordinates: {', '.join(f'{k}: {v}' for k, v in voc['bndbox_coordinates'].items()) or 'none'}",
        f"- Images without an XML file of the same name: {voc['images_without_xml']}",
    ]
    if "images_without_xml_by_prefix" in voc:
        by_prefix = voc["images_without_xml_by_prefix"]
        lines.append(f"  - by prefix: {', '.join(f'`{k}`: {v}' for k, v in by_prefix.items()) or 'none'}")
    lines += table("Class name", voc["class_counts"])
    lines += table("Objects per file", voc["objects_per_file"])
    lines += table("Image size in `<size>`", voc["image_sizes"])
    lines += ["", "### Findings", ""]
    if not voc["issues"]:
        lines.append("None.")
    for kind, info in voc["issues"].items():
        lines.append(f"- `{kind}`: {info['count']}")
        lines += [f"  - `{e}`" for e in info["examples"]]
    return lines


def report_to_markdown(report: dict[str, Any]) -> str:
    """Render an inspection report as Markdown (facts only, no interpretation)."""
    lines = [
        f"# Inspection report: `{report['root']}`",
        "",
        "_Auto-generated by `scripts/inspect_dataset.py`. Facts only; class meanings must be "
        "taken from the dataset's official documentation._",
        "",
        f"- Files: {report['file_count']}",
        f"- Size: {report['total_bytes'] / 1e6:.1f} MB",
        "",
        "## File types",
        "",
        "| Extension | Count |",
        "|---|---|",
        *[f"| `{e}` | {n} |" for e, n in report["extensions"].items()],
        "",
        "## Directories",
        "",
        "| Directory | Files by extension |",
        "|---|---|",
        *[
            f"| `{d}` | {', '.join(f'{e}: {n}' for e, n in c.items())} |"
            for d, c in report["directories"].items()
        ],
    ]
    if "prefixes" in report:
        lines += [
            "",
            f"## Filename prefixes (text before the first `{report['prefix_separator']}`, all folders)",
            "",
            "| Prefix | Files by extension |",
            "|---|---|",
            *[
                f"| `{k}` | {', '.join(f'{e}: {n}' for e, n in c.items())} |"
                for k, c in report["prefixes"].items()
            ],
        ]
    if "pascal_voc" in report:
        lines += _voc_markdown(report["pascal_voc"])
    lines += ["", "## Sampled files", ""]
    for s in report["samples"]:
        lines.append(f"### `{s['path']}`")
        lines.append("```json")
        lines.append(json.dumps({k: v for k, v in s.items() if k != "path"}, indent=2, default=str))
        lines.append("```")
    if "exact_duplicate_groups" in report:
        dups = report["exact_duplicate_groups"]
        lines += ["", "## Exact duplicates", "", f"{len(dups)} group(s) of byte-identical files."]
        lines += [f"- {', '.join(f'`{p}`' for p in g)}" for g in dups[:50]]
    return "\n".join(lines) + "\n"
