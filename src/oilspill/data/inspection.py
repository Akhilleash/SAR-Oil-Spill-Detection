"""Format discovery for a newly downloaded dataset.

Used in Phase 1 *before* writing a reader: it reports what is actually on
disk (folder layout, file types, image shapes/dtypes/CRS, value sets of
label-like rasters, structure of annotation text files, duplicate files)
without interpreting class meanings. Interpretation is done by a human
against the dataset's official documentation and recorded in
``docs/dataset_reports/``.

Reads only; never modifies the dataset.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

RASTER_EXTS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
TEXT_EXTS = {".json", ".geojson", ".xml", ".txt", ".csv", ".yaml", ".yml"}
NUMPY_EXTS = {".npy"}
MAX_UNIQUE_REPORTED = 32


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
        info["head"] = [line.rstrip("\n")[:300] for _, line in zip(range(max_lines), f)]
    return info


def _sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def inspect_dataset(
    root: str | Path,
    samples_per_type: int = 5,
    seed: int = 0,
    find_duplicates: bool = False,
) -> dict[str, Any]:
    """Inspect a dataset directory and return a JSON-serialisable report."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    files = sorted(p for p in root.rglob("*") if p.is_file())

    ext_counts = Counter(p.suffix.lower() or "<none>" for p in files)
    dir_counts: dict[str, Counter] = defaultdict(Counter)
    for p in files:
        dir_counts[p.parent.relative_to(root).as_posix() or "."][p.suffix.lower() or "<none>"] += 1

    # Deterministic sample per (directory, extension) so every sub-folder is represented.
    rng = np.random.default_rng(seed)
    by_key: dict[tuple[str, str], list[Path]] = defaultdict(list)
    for p in files:
        by_key[(p.parent.relative_to(root).as_posix(), p.suffix.lower())].append(p)

    samples: list[dict[str, Any]] = []
    for (_, ext), paths in sorted(by_key.items()):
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

    if find_duplicates:
        hashes: dict[str, list[str]] = defaultdict(list)
        for p in files:
            if p.suffix.lower() in RASTER_EXTS | NUMPY_EXTS:
                hashes[_sha256(p)].append(p.relative_to(root).as_posix())
        report["exact_duplicate_groups"] = [v for v in hashes.values() if len(v) > 1]
    return report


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
        "",
        "## Sampled files",
        "",
    ]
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
