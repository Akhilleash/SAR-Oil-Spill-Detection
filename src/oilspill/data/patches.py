"""Patch classification data: DARTIS patches as PyTorch tensors.

How a sample becomes a tensor
-----------------------------
1. The DARTIS reader re-reads the dataset folder and builds the manifest
   (one row per patch). Its fingerprint must match the committed split file,
   so training always uses exactly the published files and the fixed split.
2. Each patch's label is taken from the manifest: ``oil`` -> 1, ``no_oil`` -> 0.
   The oil bounding boxes are NOT used: this is a patch-level classifier.
3. The JPG (one band, 8-bit) is resized to ``image_size`` x ``image_size``,
   copied into 3 identical channels (ResNet-50 expects RGB input) and
   normalised with the ImageNet mean/std that the pretrained weights expect.
4. Training images also get random flips and 90-degree rotations. Validation,
   test and prediction use the same transform without any randomness.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from oilspill.data.manifest import SampleRecord
from oilspill.data.splits import load_splits

CLASSES = ("no_oil", "oil")  # index = class id
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# ImageNet statistics, required by the pretrained ResNet-50 weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Patch:
    sample_id: str
    path: Path
    label: int  # 0 = no_oil, 1 = oil


def load_split_patches(dataset_dir: str | Path, split_file: str | Path) -> dict[str, list[Patch]]:
    """Read DARTIS from ``dataset_dir`` and return the patches of each split.

    Raises if the files no longer match the manifest the split was made from.
    """
    import oilspill.data.readers  # noqa: F401  (registers the readers)
    from oilspill.data.readers.dartis import DartisReader

    dataset_dir = Path(dataset_dir)
    records: list[SampleRecord] = DartisReader(dataset_dir).build_manifest()
    splits = load_splits(split_file, records)  # checks fingerprint + no leakage
    by_id = {r.sample_id: r for r in records}
    out: dict[str, list[Patch]] = {}
    for name, ids in splits.items():
        out[name] = [
            Patch(sid, dataset_dir / by_id[sid].image_path, CLASS_TO_ID[by_id[sid].label])
            for sid in sorted(ids)
        ]
    return out


def class_counts(patches: list[Patch]) -> dict[str, int]:
    counts = {c: 0 for c in CLASSES}
    for p in patches:
        counts[CLASSES[p.label]] += 1
    return counts


def build_transform(image_size: int, train: bool):
    """The image transform. ``train=False`` is deterministic (val, test, predict)."""
    from torchvision import transforms as T

    steps = [T.Grayscale(num_output_channels=1), T.Resize((image_size, image_size))]
    if train:
        steps += [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        ]
    steps += [
        T.Grayscale(num_output_channels=3),  # same band in R, G and B
        T.ToTensor(),  # uint8 0..255 -> float 0..1
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(steps)


def open_patch(path: str | Path) -> Image.Image:
    """Open an image file read-only and decode it fully."""
    with Image.open(path) as im:
        return im.convert("L")


class PatchDataset:
    """``torch.utils.data.Dataset`` of (image tensor, label) pairs."""

    def __init__(self, patches: list[Patch], transform) -> None:
        self.patches = patches
        self.transform = transform

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, i: int):
        p = self.patches[i]
        return self.transform(open_patch(p.path)), p.label
