import pytest

from oilspill.data.annotations import (
    AnnotationTypeError,
    BoundingBox,
    require_all,
    require_annotation_type,
)
from oilspill.data.manifest import SampleRecord, read_manifest, validate_manifest, write_manifest


def test_bbox_cannot_be_used_for_segmentation():
    with pytest.raises(AnnotationTypeError):
        require_annotation_type("bbox", "segmentation", "x")
    require_annotation_type("mask", "segmentation")
    require_annotation_type("bbox", "classification")
    with pytest.raises(AnnotationTypeError):
        require_all(["mask", "bbox"], "segmentation")


def test_invalid_box():
    with pytest.raises(ValueError):
        BoundingBox(10, 0, 5, 5, "oil")


def rec(sid, gid="g", **kw):
    return SampleRecord(sid, f"{sid}.png", "", kw.pop("t", "image_label"), gid, **kw)


def test_manifest_roundtrip(tmp_path):
    recs = [rec("a", label="oil"), rec("b", gid="h", label="lookalike")]
    write_manifest(recs, tmp_path / "m.csv")
    assert read_manifest(tmp_path / "m.csv") == recs


def test_manifest_validation():
    with pytest.raises(ValueError):
        rec("a", gid="")
    with pytest.raises(ValueError):
        rec("a", official_split="holdout")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_manifest([rec("a"), rec("a")])
    warnings = validate_manifest([rec("a", gid="a"), rec("b", gid="b")])
    assert any("no grouping" in w for w in warnings)
    warnings = validate_manifest([rec("a", official_split="train"), rec("b", official_split="test")])
    assert any("several splits" in w for w in warnings)
