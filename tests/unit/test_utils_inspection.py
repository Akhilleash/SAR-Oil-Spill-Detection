import json

import numpy as np
from PIL import Image

from oilspill.data.inspection import inspect_dataset, report_to_markdown
from oilspill.utils.seed import seed_everything


def test_seed_reproducible():
    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    assert np.array_equal(a, np.random.rand(3))


def test_inspection_reports_facts(tmp_path):
    # Tiny synthetic files created only to exercise the inspector.
    (tmp_path / "labels").mkdir()
    lbl = np.zeros((4, 4), dtype=np.uint8)
    lbl[:2] = 3
    Image.fromarray(lbl).save(tmp_path / "labels" / "a.png")
    Image.fromarray(lbl).save(tmp_path / "labels" / "b.png")  # exact duplicate
    (tmp_path / "meta.json").write_text(json.dumps({"images": [], "categories": []}))

    rep = inspect_dataset(tmp_path, find_duplicates=True)
    assert rep["file_count"] == 3
    png = next(s for s in rep["samples"] if s["path"] == "labels/a.png")
    assert png["unique_values"] == {"0": 8, "3": 8}
    meta = next(s for s in rep["samples"] if s["path"] == "meta.json")
    assert meta["top_level_keys"] == ["images", "categories"]
    assert rep["exact_duplicate_groups"] == [["labels/a.png", "labels/b.png"]]
    assert "Inspection report" in report_to_markdown(rep)
