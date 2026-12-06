"""Inspector support for flat, prefix-named datasets with Pascal VOC XML (e.g. DARTIS).

All files here are tiny synthetic fixtures created only to exercise the
inspector; none of them is, or stands for, real dataset content.
"""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oilspill.data.inspection import inspect_dataset, report_to_markdown

REPO = Path(__file__).resolve().parents[2]


def _jpg(path: Path, size=(8, 8)) -> None:
    Image.fromarray(np.zeros(size, dtype=np.uint8)).save(path)


def _voc(path: Path, boxes, size=(8, 8), filename=None, name="oil") -> None:
    objs = "".join(
        f"<object><name>{name}</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
        f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>"
        for b in boxes
    )
    fn = filename if filename is not None else path.stem + ".jpg"
    path.write_text(
        f"<annotation><filename>{fn}</filename><size><width>{size[1]}</width>"
        f"<height>{size[0]}</height><depth>1</depth></size>{objs}</annotation>"
    )


@pytest.fixture
def flat_dataset(tmp_path):
    root = tmp_path / "flat"
    root.mkdir()
    for tag in ("ow-0001", "ow-0002", "oc-0001", "nw-0001", "nw-0002", "nc-0001"):
        _jpg(root / f"{tag}.jpg")
    _voc(root / "ow-0001.xml", [(1, 1, 3, 4), (2, 2, 6, 7)])
    _voc(root / "ow-0002.xml", [(0, 0, 8, 8)])
    _voc(root / "oc-0001.xml", [(1, 1, 2, 2)])
    (root / "TABLE.tab").write_text("/* synthetic header\nline 2\n*/\ncol_a\tcol_b\n1\t2\n")
    return root


def test_prefix_sampling_covers_every_prefix(flat_dataset):
    rep = inspect_dataset(flat_dataset, samples_per_type=1, prefix_separator="-")
    sampled_jpg_prefixes = {s["path"].split("-")[0] for s in rep["samples"] if s["path"].endswith(".jpg")}
    assert sampled_jpg_prefixes == {"ow", "oc", "nw", "nc"}
    assert rep["prefixes"]["ow"] == {".jpg": 2, ".xml": 2}
    assert rep["prefixes"]["<none>"] == {".tab": 1}

    # Without a separator, one folder means one JPG sample: the old behaviour.
    plain = inspect_dataset(flat_dataset, samples_per_type=1)
    assert sum(s["path"].endswith(".jpg") for s in plain["samples"]) == 1
    assert "prefixes" not in plain


def test_default_sampling_unchanged_by_new_key_shape(tmp_path):
    # The (folder, prefix, ext) key with no separator must sample exactly as before.
    for i in range(10):
        _jpg(tmp_path / f"img{i}.png")
    rep = inspect_dataset(tmp_path, samples_per_type=3, seed=0)
    rng = np.random.default_rng(0)
    expected = sorted(rng.choice(10, size=3, replace=False).tolist())
    assert [s["path"] for s in rep["samples"]] == [f"img{i}.png" for i in expected]


def test_pangaea_tab_header_is_skipped(flat_dataset):
    rep = inspect_dataset(flat_dataset, prefix_separator="-")
    tab = next(s for s in rep["samples"] if s["path"] == "TABLE.tab")
    assert tab["comment_header_lines"] == 3
    assert tab["head"] == ["col_a\tcol_b", "1\t2"]


def test_voc_summary_counts_and_pairing(flat_dataset):
    voc = inspect_dataset(flat_dataset, prefix_separator="-")["pascal_voc"]
    assert voc["xml_files"] == voc["pascal_voc_files"] == 3
    assert voc["object_count"] == 4
    assert voc["class_counts"] == {"oil": 4}
    assert voc["objects_per_file"] == {"1": 2, "2": 1}
    assert voc["image_sizes"] == {"8x8": 3}
    assert voc["bndbox_coordinates"] == {"integer": 4}
    assert voc["images_without_xml"] == 3
    assert voc["images_without_xml_by_prefix"] == {"nc": 1, "nw": 2}
    assert voc["issues"] == {}


def test_voc_findings_are_reported_not_fixed(tmp_path):
    _jpg(tmp_path / "a.jpg")
    _voc(tmp_path / "a.xml", [(5, 5, 2, 2), (0, 0, 9, 3), (1.5, 1, 2, 2)], filename="other.jpg")
    _voc(tmp_path / "orphan.xml", [(1, 1, 2, 2)])
    (tmp_path / "nobox.xml").write_text("<annotation><object><name>oil</name></object></annotation>")
    (tmp_path / "broken.xml").write_text("<annotation>")
    (tmp_path / "other.xml").write_text("<config><a>1</a></config>")
    (tmp_path / "dtd.xml").write_text(
        '<?xml version="1.0"?><!DOCTYPE a [<!ENTITY e "x">]><annotation>&e;</annotation>'
    )
    voc = inspect_dataset(tmp_path)["pascal_voc"]
    issues = voc["issues"]
    assert issues["inverted_bndbox"]["count"] == 1
    assert issues["bndbox_outside_size"]["count"] == 1
    assert issues["filename_field_differs"]["examples"] == ["a.xml (other.jpg)"]
    assert issues["xml_without_image"]["count"] == 2  # orphan.xml and nobox.xml
    assert issues["missing_size"]["count"] == 1
    assert issues["missing_bndbox_values"]["count"] == 1
    assert issues["unreadable_xml"]["count"] == 2
    assert any("DTD" in e for e in issues["unreadable_xml"]["examples"])
    assert voc["other_xml_files"] == 1
    assert voc["bndbox_coordinates"] == {"integer": 3, "decimal": 1}  # 2 in a.xml + orphan.xml
    md = report_to_markdown(inspect_dataset(tmp_path))
    assert "## Pascal VOC annotations" in md and "`inverted_bndbox`: 1" in md


def test_no_xml_means_no_voc_section(tmp_path):
    _jpg(tmp_path / "a.png")
    rep = inspect_dataset(tmp_path)
    assert "pascal_voc" not in rep
    assert "Pascal VOC" not in report_to_markdown(rep)


def test_inspector_never_modifies_the_dataset(flat_dataset):
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in flat_dataset.rglob("*")}
    inspect_dataset(flat_dataset, prefix_separator="-", find_duplicates=True)
    after = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in flat_dataset.rglob("*")}
    assert before == after


@pytest.mark.parametrize("bad", ["", 5])
def test_bad_prefix_separator_rejected(tmp_path, bad):
    with pytest.raises(ValueError):
        inspect_dataset(tmp_path, prefix_separator=bad)


def _args(tmp_path, config, dataset):
    return ["--job-id", "inspect_dataset-20261206T101500Z-3fa2c1", "--commit", "a" * 40,
            "--attempt", "1", "--config", str(config), "--dataset-dir", str(dataset),
            "--run-dir", str(tmp_path / "attempt"), "--checkpoint-dir", str(tmp_path / "ck"),
            "--lease-file", str(tmp_path / "lease.json")]


def test_dartis_config_through_entry_point(tmp_path, flat_dataset):
    from oilspill.cli import inspect_dataset as cli

    assert cli.main(_args(tmp_path, REPO / "configs/inspect/dartis.yaml", flat_dataset)) == 0
    metrics = json.loads((tmp_path / "attempt" / "metrics.json").read_text())
    assert metrics["pascal_voc_objects"] == 4
    assert metrics["pascal_voc_class_names"] == 1
    assert metrics["pascal_voc_findings"] == 0
    md = (tmp_path / "attempt" / "outputs" / "inspection.md").read_text(encoding="utf-8")
    assert "## Filename prefixes" in md


def test_entry_point_rejects_bad_separator(tmp_path, flat_dataset):
    from oilspill.cli import inspect_dataset as cli

    cfg = tmp_path / "bad.yaml"
    cfg.write_text("inspect:\n  prefix_separator: 3\n")
    assert cli.main(_args(tmp_path, cfg, flat_dataset)) == 3


def test_dartis_config_is_allowed_by_worker_policy():
    from oilspill.jobs.worker_config import load_worker_config

    cfg = load_worker_config(REPO / "configs/worker/worker.yaml")
    assert "dartis" in cfg.datasets
    assert any("configs/inspect/dartis.yaml".startswith(p) for p in cfg.config_prefixes["inspect_dataset"])
