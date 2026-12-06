"""DARTIS reader on tiny synthetic fixtures in the published format.

Nothing here is, or stands for, real DARTIS content: images are blank,
product IDs are made up in the Sentinel-1 naming pattern, and boxes are
arbitrary. Only the structure (table columns, file naming, VOC layout)
follows the published format.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from oilspill.data.annotations import AnnotationType
from oilspill.data.manifest import read_manifest, validate_manifest, write_manifest
from oilspill.data.readers.base import get_reader
from oilspill.data.readers.dartis import DartisFormatError, DartisReader, datatake_group
from oilspill.data.splits import make_splits

REPO = Path(__file__).resolve().parents[2]

HEADER = [
    "Image set (subset; oc : oil/coast; ow : oil/water; nc : no_oil/coast; nw : no_oil/water)",
    "IMAGE (jpg_file)", "Binary (xml_file)", "ID (tag)", "ID (patch_name)",
    "Date/Time (start_time)", "Date/Time (end_time)", "ID (Sentinel_ID)",
    "Width [pixel] (patch_width)", "Height [pixel] (patch_height)",
    *[f"{a} ({p}_{c}_{x})" for p in ("patch", "obj") for c in ("ul", "ur", "br", "bl")
      for a, x in (("Longitude", "lon"), ("Latitude", "lat"))],
    "Pos X [pixel] (obj_patchloc_xmin)", "Pos Y [pixel] (obj_patchloc_ymin)",
    "Pos X [pixel] (obj_patchloc_xmax)", "Pos Y [pixel] (obj_patchloc_ymax)",
    "Size [pixel] (label_size)",
]


def pid(mission="S1A", datatake="0AAAAA", slice_="0001", t="20190101T000000"):
    return f"{mission}_IW_GRDH_1SDV_{t}_{t}_012345_{datatake}_{slice_}.SAFE"


# Pass A is delivered in two slices; one patch spans both.
PASS_A1, PASS_A2 = pid(slice_="0001"), pid(slice_="0002")
PASS_B = pid(mission="S1B", datatake="0BBBBB")

PATCHES = [
    # tag, subset, sentinel_id, size, boxes (oil only)
    ("ow-0001", "ow", PASS_A1, 64, [(1, 2, 10, 12), (20, 20, 30, 40)]),
    ("oc-0001", "oc", f"{PASS_A1};{PASS_A2}", 80, [(5, 5, 9, 9)]),
    ("ow-0002", "ow", PASS_B, 64, [(0, 0, 64, 64)]),
    ("nw-0001-00-000001", "nw", PASS_A2, 64, []),
    ("nc-0001-03-000001", "nc", PASS_B, 64, []),
]


def write_dataset(root: Path, patches=PATCHES, table_edit=None, xml_edit=None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, subset, sid, size, boxes in patches:
        Image.fromarray(np.zeros((size, size), dtype=np.uint8)).save(root / f"{tag}.jpg")
        xml = f"{tag}.xml" if subset.startswith("o") else ""
        base = [subset, f"{tag}.jpg", xml, tag, "S1_20190101_000000_000000_VV_1",
                "2019-01-01T00:00:00", "2019-01-01T00:00:01", sid, str(size), str(size)] + [""] * 16
        if xml:
            objs = "".join(
                f"<object><name>oil</name><bndbox><xmin>{b[0]}</xmin><ymin>{b[1]}</ymin>"
                f"<xmax>{b[2]}</xmax><ymax>{b[3]}</ymax></bndbox></object>" for b in boxes)
            text = (f"<annotation><filename>S1_20190101_000000_000000_VV_1.jpg</filename><size>"
                    f"<width>{size}</width><height>{size}</height><depth>1</depth></size>{objs}</annotation>")
            (root / xml).write_text(xml_edit(tag, text) if xml_edit else text)
            for i, b in enumerate(boxes, start=1):
                row = list(base)
                row[3] = f"{tag}-{i:02d}-{i:06d}"
                rows.append(row + [str(v) for v in b] + ["1"])
        else:
            rows.append(base + ["", "", "", "", ""])
    if table_edit:
        rows = table_edit(rows)
    body = "\n".join("\t".join(r) for r in [HEADER] + rows)
    (root / "DARTIS_2019.tab").write_text("/* DATA DESCRIPTION:\nCitation:\tsynthetic\n*/\n" + body + "\n")
    return root


def problems_of(root: Path) -> list[str]:
    with pytest.raises(DartisFormatError) as exc:
        DartisReader(root).build_manifest()
    return exc.value.problems


def test_manifest_from_published_format(tmp_path):
    reader = DartisReader(write_dataset(tmp_path / "d"))
    recs = reader.build_manifest()
    by_id = {r.sample_id: r for r in recs}
    assert [r.sample_id for r in recs] == sorted(by_id)
    assert by_id["ow-0001"].annotation_type is AnnotationType.BBOX
    assert by_id["ow-0001"].annotation_path == "ow-0001.xml"
    assert by_id["ow-0001"].label == "oil"
    nw = by_id["nw-0001-00-000001"]
    assert (nw.annotation_type, nw.annotation_path, nw.label) == (AnnotationType.IMAGE_LABEL, "", "no_oil")
    # One pass = one group, across slices and across the oil / no-oil sets.
    assert {by_id[s].group_id for s in ("ow-0001", "oc-0001", "nw-0001-00-000001")} == {"S1A_0AAAAA"}
    assert by_id["ow-0002"].group_id == by_id["nc-0001-03-000001"].group_id == "S1B_0BBBBB"
    assert validate_manifest(recs) == []
    s = reader.summary
    assert s["patches"] == 5 and s["oil_objects"] == 4 and s["table_rows"] == 6  # 4 object rows + 2 no-oil rows
    assert s["by_label"] == {"no_oil": 2, "oil": 3}
    assert s["groups"] == 2 and s["groups_with_oil_and_no_oil"] == 2
    assert s["patches_not_640x640"] == 5


def test_reader_is_registered_and_read_only(tmp_path):
    import oilspill.data.readers  # noqa: F401

    root = write_dataset(tmp_path / "d")
    before = {p: p.read_bytes() for p in root.iterdir()}
    assert get_reader("dartis") is DartisReader
    get_reader("dartis")(root).build_manifest()
    assert {p: p.read_bytes() for p in root.iterdir()} == before


def test_datatake_group():
    assert datatake_group(f"{PASS_A1};{PASS_A2}") == "S1A_0AAAAA"
    with pytest.raises(ValueError, match="more than one datatake"):
        datatake_group(f"{PASS_A1};{PASS_B}")
    with pytest.raises(ValueError, match="unrecognised"):
        datatake_group("not-a-product")


def test_patch_spanning_two_passes_is_rejected(tmp_path):
    patches = list(PATCHES)
    patches[0] = ("ow-0001", "ow", f"{PASS_A1};{PASS_B}", 64, [(1, 2, 10, 12)])
    assert any("more than one datatake" in p for p in problems_of(write_dataset(tmp_path / "d", patches)))


def test_box_mismatch_between_xml_and_table(tmp_path):
    root = write_dataset(tmp_path / "d", xml_edit=lambda tag, t: t.replace("<xmax>10</xmax>", "<xmax>11</xmax>"))
    assert any("ow-0001.xml" in p and "do not match" in p for p in problems_of(root))


def test_size_mismatches(tmp_path):
    root = write_dataset(tmp_path / "d", xml_edit=lambda tag, t: t.replace("<width>80</width>", "<width>81</width>"))
    assert any("oc-0001.xml: <size>" in p for p in problems_of(root))

    root2 = write_dataset(tmp_path / "e")
    Image.fromarray(np.zeros((65, 64), dtype=np.uint8)).save(root2 / "ow-0002.jpg")
    assert any("ow-0002.jpg: image is 64x65" in p for p in problems_of(root2))


def test_other_class_name_and_box_outside(tmp_path):
    root = write_dataset(tmp_path / "d", xml_edit=lambda tag, t: t.replace("<name>oil</name>", "<name>ship</name>")
                         if tag == "ow-0002" else t)
    assert any("ow-0002.xml: class name" in p for p in problems_of(root))

    patches = list(PATCHES)
    patches[2] = ("ow-0002", "ow", PASS_B, 64, [(0, 0, 65, 64)])
    assert any("lies outside" in p for p in problems_of(write_dataset(tmp_path / "e", patches)))


def test_missing_and_extra_files(tmp_path):
    root = write_dataset(tmp_path / "d")
    (root / "ow-0001.xml").unlink()
    assert any("ow-0001.xml: listed in the data table but missing" in p for p in problems_of(root))

    root = write_dataset(tmp_path / "e")
    (root / "nw-0001-00-000001.jpg").unlink()
    assert any("nw-0001-00-000001.jpg: listed in the data table but missing" in p for p in problems_of(root))

    root = write_dataset(tmp_path / "f")
    Image.fromarray(np.zeros((8, 8), dtype=np.uint8)).save(root / "ow-0099.jpg")
    (root / "nw-0001-00-000001.xml").write_text("<annotation/>")
    probs = problems_of(root)
    assert any("ow-0099.jpg: image on disk is not in the data table" in p for p in probs)
    assert any("nw-0001-00-000001.xml" in p for p in probs)

    root = write_dataset(tmp_path / "g")
    (root / "nested").mkdir()
    assert any("unexpected subfolder" in p for p in problems_of(root))


def test_no_oil_patch_must_not_carry_annotations(tmp_path):
    def give_xml(rows):
        for r in rows:
            if r[0] == "nw":
                r[2] = "nw-0001-00-000001.xml"
        return rows

    assert any("no-oil patch with an XML" in p for p in problems_of(write_dataset(tmp_path / "d", table_edit=give_xml)))


def test_subset_prefix_and_table_problems(tmp_path):
    def relabel(rows):
        for r in rows:
            if r[1] == "ow-0002.jpg":
                r[0] = "oc"
        return rows

    assert any("prefix does not match" in p for p in problems_of(write_dataset(tmp_path / "d", table_edit=relabel)))

    root = write_dataset(tmp_path / "e")
    (root / "extra.tab").write_text("x")
    with pytest.raises(DartisFormatError, match="exactly one .tab"):
        DartisReader(root)

    root = write_dataset(tmp_path / "f")
    tab = root / "DARTIS_2019.tab"
    tab.write_text(tab.read_text().replace("(Sentinel_ID)", "(Other)"))
    with pytest.raises(DartisFormatError, match="missing column"):
        DartisReader(root).build_manifest()


def test_repeated_patch_names_are_allowed(tmp_path):
    # Every synthetic patch shares one patch_name; DARTIS documents such repeats.
    assert len(DartisReader(write_dataset(tmp_path / "d")).build_manifest()) == 5


def test_split_keeps_each_pass_together(tmp_path):
    many = [(f"ow-{i:04d}", "ow", pid(datatake=f"0{i % 7:05X}"), 64, [(1, 1, 2, 2)]) for i in range(1, 41)]
    many += [(f"nw-{i:04d}-00-{i:06d}", "nw", pid(datatake=f"0{i % 7:05X}"), 64, []) for i in range(1, 41)]
    recs = DartisReader(write_dataset(tmp_path / "d", many)).build_manifest()
    result = make_splits(recs, seed=42, fractions={"train": 0.7, "val": 0.15, "test": 0.15},
                         stratify_by_label=True)
    group_of = {r.sample_id: r.group_id for r in recs}
    split_groups = {name: {group_of[s] for s in ids} for name, ids in result.splits.items()}
    names = list(split_groups)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not split_groups[a] & split_groups[b]


def test_build_manifest_script(tmp_path):
    root = write_dataset(tmp_path / "d")
    out = tmp_path / "manifest.csv"
    res = subprocess.run([sys.executable, str(REPO / "scripts/build_manifest.py"), "--dataset", "dartis",
                          "--root", str(root), "--out", str(out)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "manifest_sha256=" in res.stdout
    assert len(read_manifest(out)) == 5

    (root / "ow-0001.xml").unlink()
    bad = subprocess.run([sys.executable, str(REPO / "scripts/build_manifest.py"), "--dataset", "dartis",
                          "--root", str(root), "--out", str(tmp_path / "m2.csv")], capture_output=True, text=True)
    assert bad.returncode == 1 and "ow-0001.xml" in bad.stderr
    assert not (tmp_path / "m2.csv").exists()

    missing = subprocess.run([sys.executable, str(REPO / "scripts/build_manifest.py"), "--dataset", "dartis",
                              "--root", str(tmp_path / "nope")], capture_output=True, text=True)
    assert missing.returncode == 1 and "Dataset root not found" in missing.stderr


def test_manifest_roundtrip(tmp_path):
    recs = DartisReader(write_dataset(tmp_path / "d")).build_manifest()
    write_manifest(recs, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == recs
