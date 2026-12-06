"""Patch classifier pipeline: metrics, transforms, model head, prediction.

Images here are tiny generated arrays used only to exercise the code; they
are not dataset samples and no result is derived from them.
"""

import numpy as np
import pytest
from PIL import Image

from oilspill.data.patches import CLASSES, Patch, PatchDataset, build_transform, class_counts
from oilspill.evaluation.classification import (
    classification_report,
    confusion_matrix,
    roc_auc,
    save_confusion_matrix_png,
)
from oilspill.training.classifier import balanced_subset

torch = pytest.importorskip("torch")


def test_confusion_matrix_rows_true_cols_pred():
    assert confusion_matrix([0, 0, 1, 1, 1], [0, 1, 1, 1, 0]) == [[1, 1], [1, 2]]


def test_report_values_by_hand():
    rep = classification_report([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], CLASSES, [0.1, 0.6, 0.9, 0.8, 0.4])
    assert rep["accuracy"] == pytest.approx(3 / 5)
    oil = rep["per_class"]["oil"]
    assert oil["precision"] == pytest.approx(2 / 3) and oil["recall"] == pytest.approx(2 / 3)
    no = rep["per_class"]["no_oil"]
    assert no["precision"] == pytest.approx(1 / 2) and no["recall"] == pytest.approx(1 / 2)
    assert rep["macro_f1"] == pytest.approx((2 / 3 + 1 / 2) / 2)
    # positives 0.9, 0.8, 0.4 vs negatives 0.1, 0.6: 5 of 6 pairs ranked correctly
    assert rep["roc_auc"] == pytest.approx(5 / 6)


def test_roc_auc_ties_and_single_class():
    assert roc_auc([0, 1], [0.5, 0.5]) == pytest.approx(0.5)
    assert roc_auc([1, 1], [0.2, 0.9]) is None


def test_confusion_png(tmp_path):
    p = save_confusion_matrix_png([[5, 1], [2, 7]], CLASSES, tmp_path / "cm.png")
    assert Image.open(p).size[0] > 300


def write_gray(path, size, value):
    Image.fromarray(np.full((size, size), value, dtype=np.uint8), mode="L").save(path)
    return path


def test_eval_transform_shape_and_determinism(tmp_path):
    p = write_gray(tmp_path / "a.jpg", 100, 128)
    ds = PatchDataset([Patch("a", p, 1)], build_transform(64, train=False))
    x1, y = ds[0]
    x2, _ = ds[0]
    assert tuple(x1.shape) == (3, 64, 64) and y == 1
    assert torch.equal(x1, x2)
    # uniform grey -> each channel constant, at that channel's ImageNet-normalised value
    for c, (mean, std) in enumerate(zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))):
        assert float(x1[c].std()) < 1e-5
        assert float(x1[c, 0, 0]) == pytest.approx((128 / 255 - mean) / std, abs=1e-4)


def test_balanced_subset_is_balanced_and_fixed(tmp_path):
    patches = [Patch(f"s{i:03d}", tmp_path / f"{i}.jpg", int(i % 3 == 0)) for i in range(60)]
    a = balanced_subset(patches, 10, seed=1)
    assert class_counts(a) == {"no_oil": 5, "oil": 5}
    assert a == balanced_subset(patches, 10, seed=1)


def test_predict_image_roundtrip(tmp_path):
    from oilspill.inference.classifier import load_classifier, predict_image
    from oilspill.models.classification.resnet import build_resnet50

    model = build_resnet50(2, pretrained=False)
    assert model.fc.out_features == 2
    torch.save({"model": model.state_dict(), "meta": {"classes": list(CLASSES), "image_size": 64}},
               tmp_path / "best_model.pt")
    m, meta, dev = load_classifier(tmp_path / "best_model.pt", "cpu")
    out = predict_image(m, meta, dev, write_gray(tmp_path / "x.jpg", 80, 90))
    assert out["predicted_class"] in CLASSES
    assert sum(out["probabilities"].values()) == pytest.approx(1.0)
    assert out["confidence"] == max(out["probabilities"].values())


def test_tta_averages_the_eight_views():
    from oilspill.inference.classifier import predict_proba

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, 2)).eval()
    x = torch.randn(2, 3, 8, 8)
    views = [torch.rot90(v, k, dims=(2, 3)) for v in (x, torch.flip(x, dims=(3,))) for k in range(4)]
    assert len({tuple(v.flatten().tolist()) for v in views}) == 8  # all distinct
    expected = torch.stack([torch.softmax(model(v), dim=1) for v in views]).mean(0)
    with torch.no_grad():
        got = predict_proba(model, x, tta=True)
        plain = predict_proba(model, x, tta=False)
    assert torch.allclose(got, expected, atol=1e-6)
    assert torch.allclose(plain, torch.softmax(model(x), dim=1), atol=1e-6)
    assert torch.allclose(got.sum(1), torch.ones(2))


def test_tta_on_symmetric_image_equals_plain(tmp_path):
    from oilspill.inference.classifier import load_classifier, predict_image
    from oilspill.models.classification.resnet import build_resnet50

    torch.save({"model": build_resnet50(2, pretrained=False).state_dict(),
                "meta": {"classes": list(CLASSES), "image_size": 64}}, tmp_path / "m.pt")
    m, meta, dev = load_classifier(tmp_path / "m.pt", "cpu")
    img = write_gray(tmp_path / "u.png", 64, 77)  # uniform: every view identical
    a = predict_image(m, meta, dev, img, tta=False)
    b = predict_image(m, meta, dev, img, tta=True)
    assert b["tta"] is True
    assert a["probabilities"]["oil"] == pytest.approx(b["probabilities"]["oil"], abs=1e-5)
