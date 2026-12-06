"""Binary classification metrics, computed from real predictions only.

Plain Python/NumPy so every number can be traced by hand:

* confusion matrix ``cm[true][pred]``;
* per class: precision, recall, F1 and support;
* accuracy, macro averages, and ROC-AUC for the positive class (oil).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], n_classes: int = 2) -> list[list[int]]:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm.tolist()


def roc_auc(y_true: Sequence[int], score: Sequence[float]) -> float | None:
    """Area under the ROC curve (probability a random positive outranks a random
    negative; ties count half). None if only one class is present."""
    y = np.asarray(y_true)
    s = np.asarray(score, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Rank-based (Mann-Whitney U) formula with average ranks for ties.
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    sorted_s = s[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    u = ranks[y == 1].sum() - len(pos) * (len(pos) + 1) / 2
    return float(u / (len(pos) * len(neg)))


def classification_report(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    positive_score: Sequence[float] | None = None,
) -> dict[str, Any]:
    n = len(class_names)
    cm = np.array(confusion_matrix(y_true, y_pred, n))
    per_class: dict[str, dict[str, float | int]] = {}
    for k, name in enumerate(class_names):
        tp = int(cm[k, k])
        fp = int(cm[:, k].sum() - tp)
        fn = int(cm[k, :].sum() - tp)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int(cm[k, :].sum())}
    total = int(cm.sum())
    report: dict[str, Any] = {
        "samples": total,
        "accuracy": float(np.trace(cm) / total) if total else 0.0,
        "macro_precision": float(np.mean([c["precision"] for c in per_class.values()])),
        "macro_recall": float(np.mean([c["recall"] for c in per_class.values()])),
        "macro_f1": float(np.mean([c["f1"] for c in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": {"rows_true_cols_pred": list(class_names), "matrix": cm.tolist()},
    }
    if positive_score is not None and n == 2:
        report["roc_auc"] = roc_auc(y_true, positive_score)
    return report


def save_confusion_matrix_png(cm: list[list[int]], class_names: Sequence[str], path: str | Path,
                              title: str = "Confusion matrix") -> Path:
    """Draw the confusion matrix (counts and row percentages) as a PNG with Pillow."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int):
        try:
            return ImageFont.load_default(size=size)
        except TypeError:  # very old Pillow
            return ImageFont.load_default()

    n = len(class_names)
    cell, left, top = 170, 190, 120
    w, h = left + n * cell + 40, top + n * cell + 90
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((w // 2, 30), title, fill="black", font=font(26), anchor="mm")
    d.text((left + n * cell // 2, top - 45), "Predicted", fill="black", font=font(20), anchor="mm")
    d.text((30, top + n * cell // 2), "True", fill="black", font=font(20), anchor="mm")
    arr = np.array(cm, dtype=float)
    for i in range(n):
        row_total = arr[i].sum()
        d.text((left - 15, top + i * cell + cell // 2), class_names[i], fill="black", font=font(18), anchor="rm")
        d.text((left + i * cell + cell // 2, top - 15), class_names[i], fill="black", font=font(18), anchor="mm")
        for j in range(n):
            frac = arr[i, j] / row_total if row_total else 0.0
            shade = int(255 - 180 * frac)
            color = (shade, shade, 255) if i == j else (255, shade, shade)
            x0, y0 = left + j * cell, top + i * cell
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=color, outline="black")
            d.text((x0 + cell // 2, y0 + cell // 2 - 14), str(int(arr[i, j])), fill="black", font=font(30), anchor="mm")
            d.text((x0 + cell // 2, y0 + cell // 2 + 22), f"{100 * frac:.1f}% of row", fill="black",
                   font=font(15), anchor="mm")
    d.text((w // 2, h - 30), "Rows: true class. Columns: predicted class.", fill="black", font=font(15), anchor="mm")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path
