"""Grad-CAM marking and the folder sorter.

Images and models here are tiny generated arrays and untrained networks used
only to exercise the code; no result is derived from them.
"""

import csv
import importlib.util
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")

from oilspill.data.patches import CLASSES  # noqa: E402
from oilspill.inference.gradcam import explain_image, hot_region_boxes, overlay, upscale  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def _model_file(tmp_path):
    from oilspill.models.classification.resnet import build_resnet50

    torch.manual_seed(0)
    model = build_resnet50(2, pretrained=False)
    path = tmp_path / "best_model.pt"
    torch.save(
        {"model": model.state_dict(), "meta": {"classes": list(CLASSES), "image_size": 64}}, path
    )
    return path


def _noise(size=(80, 60), seed=0):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, size=(size[1], size[0]), dtype=np.uint8), mode="L")


def test_hot_regions_are_separate_and_hottest_first():
    cam = np.zeros((40, 50), dtype=np.float32)
    cam[5:10, 5:15] = 0.7  # weaker blob
    cam[20:30, 30:40] = 1.0  # hottest blob
    cam[0, 49] = 0.2  # below the 0.5 threshold: not marked
    regions = hot_region_boxes(cam, threshold=0.5)
    assert [r["box"] for r in regions] == [[30, 20, 40, 30], [5, 5, 15, 10]]
    assert regions[0]["peak"] == pytest.approx(1.0)
    assert hot_region_boxes(np.zeros((5, 5), dtype=np.float32)) == []


def test_upscale_and_overlay_shapes():
    cam = upscale(np.eye(4, dtype=np.float32), width=30, height=20)
    assert cam.shape == (20, 30) and cam.min() >= 0 and cam.max() <= 1
    img = overlay(np.zeros((20, 30), dtype=np.uint8), cam, [[2, 2, 10, 10], [15, 5, 25, 15]])
    assert img.shape == (20, 30, 3) and img.dtype == np.uint8


def test_explain_image_matches_plain_prediction(tmp_path):
    from oilspill.inference.classifier import load_classifier, predict_image

    model, meta, dev = load_classifier(_model_file(tmp_path), "cpu")
    im = _noise()
    res = explain_image(model, meta, dev, im)
    assert res["cam"].shape == (60, 80) and res["gray"].shape == (60, 80)
    assert 0.0 <= res["cam"].min() and res["cam"].max() <= 1.0
    plain = predict_image(model, meta, dev, im)["probabilities"]
    for c in CLASSES:
        assert res["probabilities"][c] == pytest.approx(plain[c], abs=1e-5)
    for r in res["regions"]:
        x0, y0, x1, y1 = r["box"]
        assert 0 <= x0 < x1 <= 80 and 0 <= y0 < y1 <= 60
    # no gradients or hooks left behind on the shared model
    assert all(p.grad is None for p in model.parameters())
    assert not model.layer4._forward_hooks


def test_explain_image_is_thread_safe(tmp_path):
    from oilspill.inference.classifier import load_classifier

    model, meta, dev = load_classifier(_model_file(tmp_path), "cpu")
    images = [_noise(seed=s) for s in range(4)]
    alone = [explain_image(model, meta, dev, im)["regions"] for im in images]
    together = [None] * len(images)

    def work(k):
        together[k] = explain_image(model, meta, dev, images[k])["regions"]

    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(images))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [[r["box"] for r in a] for a in alone] == [[r["box"] for r in b] for b in together]


def _sort_folder():
    spec = importlib.util.spec_from_file_location(
        "sort_folder", ROOT / "scripts" / "sort_folder.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sort_folder_copies_and_reports(tmp_path):
    src = tmp_path / "in"
    (src / "sub").mkdir(parents=True)
    _noise(seed=1).save(src / "a.png")
    _noise(seed=2).save(src / "sub" / "b.jpg")
    (src / "broken.png").write_bytes(b"not an image")
    (src / "notes.txt").write_text("ignored")
    before = sorted(p.relative_to(src) for p in src.rglob("*"))

    out = tmp_path / "out"
    assert (
        _sort_folder().main(
            [
                "--model",
                str(_model_file(tmp_path)),
                "--input",
                str(src),
                "--output",
                str(out),
                "--device",
                "cpu",
            ]
        )
        == 0
    )

    assert sorted(p.relative_to(src) for p in src.rglob("*")) == before  # input untouched
    with (out / "results.csv").open(encoding="utf-8") as f:
        rows = {r["file"]: r for r in csv.DictReader(f)}
    assert set(rows) == {"a.png", "sub/b.jpg", "broken.png"}
    assert rows["broken.png"]["predicted_class"] == "unreadable"
    for name in ("a.png", "sub/b.jpg"):
        cls = rows[name]["predicted_class"]
        assert cls in CLASSES and (out / cls / name).is_file()
        assert (
            out / "heatmaps" / Path(name).with_name(Path(name).stem + "_heatmap.png")
        ).is_file() == (cls == "oil")


def test_sort_folder_refuses_unsafe_output(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    _noise().save(src / "a.png")
    model = str(_model_file(tmp_path))
    sf = _sort_folder()
    assert sf.main(["--model", model, "--input", str(src), "--output", str(src / "out")]) == 1
    full = tmp_path / "full"
    full.mkdir()
    (full / "x").write_text("x")
    assert sf.main(["--model", model, "--input", str(src), "--output", str(full)]) == 1
