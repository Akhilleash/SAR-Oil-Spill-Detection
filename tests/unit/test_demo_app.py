"""Demo website helpers: real dataset counts, metrics checks and the sorted-folder gallery.

No model is loaded here; the files are small generated stand-ins.
"""

import importlib.util
import json
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def demo():
    spec = importlib.util.spec_from_file_location("demo_app", ROOT / "scripts" / "demo_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dataset_counts_come_from_the_committed_split(demo):
    counts = demo.dataset_counts(ROOT / "data" / "splits" / "dartis_seed42.json")
    summary = json.loads((ROOT / "data" / "splits" / "dartis_seed42.json").read_text())["summary"]
    assert counts["patches"] == sum(p["samples"] for p in summary.values())
    assert counts["labels"]["oil"] == sum(p["labels"]["oil"] for p in summary.values())
    assert counts["labels"]["oil"] + counts["labels"]["no_oil"] == counts["patches"]
    assert demo.dataset_counts(ROOT / "no_such_split.json") is None


def test_metrics_only_shown_for_the_loaded_model(demo, tmp_path):
    report = {
        "split": "test",
        "samples": 10,
        "accuracy": 0.9,
        "macro_f1": 0.88,
        "roc_auc": 0.95,
        "model_epoch": 11,
        "model_commit": "abc",
    }
    path = tmp_path / "metrics_test.json"
    path.write_text(json.dumps(report))
    shown = demo.load_metrics(path, {"epoch": 11, "commit": "abc"})
    assert shown["accuracy"] == 0.9 and shown["split"] == "test"
    assert demo.load_metrics(path, {"epoch": 12, "commit": "abc"}) is None
    assert demo.load_metrics(path, {"epoch": 11, "commit": "other"}) is None
    assert demo.load_metrics(None, {"epoch": 11}) is None


def test_gallery_lists_sorted_images_with_scores(demo, tmp_path):
    for rel in ("oil/a/x.png", "no_oil/y.jpg", "heatmaps/a/x_heatmap.png"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.new("L", (8, 8)).save(p)
    (tmp_path / "oil" / "notes.txt").write_text("ignored")
    (tmp_path / "results.csv").write_text(
        "file,predicted_class,confidence,p_oil,marked_regions\n"
        "a/x.png,oil,0.97,0.97,1 1 4 4\ny.jpg,no_oil,0.8,0.2,\n",
        encoding="utf-8",
    )
    g = demo.scan_gallery(tmp_path)
    assert g["oil"] == [{"path": "a/x.png", "confidence": 0.97, "heatmap": True}]
    assert g["no_oil"] == [{"path": "y.jpg", "confidence": 0.8, "heatmap": False}]


def test_gallery_paths_cannot_escape_the_folder(demo, tmp_path):
    root = tmp_path / "sorted" / "oil"
    root.mkdir(parents=True)
    Image.new("L", (8, 8)).save(root / "ok.png")
    Image.new("L", (8, 8)).save(tmp_path / "secret.png")
    assert demo._inside(root, "ok.png") == (root / "ok.png").resolve()
    assert demo._inside(root, "../../secret.png") is None
    assert demo._inside(root, str(tmp_path / "secret.png")) is None
    assert demo._inside(root, "missing.png") is None


def test_page_has_no_hard_coded_scores():
    page = (ROOT / "scripts" / "demo_page.html").read_text(encoding="utf-8")
    for number in (
        "3655",
        "3,655",
        "1365",
        "1,365",
        "2290",
        "2,290",
        "0.959",
        "95.9",
        "0.956",
        "95.6",
        "0.952",
    ):
        assert number not in page, f"{number} should come from the server, not the page"
