"""Group-size balancing in splits. Records are tiny in-memory fixtures, not dataset data."""

import json

import numpy as np
import pytest

from oilspill.data.manifest import SampleRecord
from oilspill.data.splits import _size_bands, check_no_leakage, load_splits, make_splits, save_splits

FRACTIONS = {"train": 0.7, "val": 0.15, "test": 0.15}


def skewed_records(seed=0):
    """A few large groups and many small ones, two labels mixed inside groups."""
    rng = np.random.default_rng(seed)
    sizes = [30, 28, 26, 25, 24, 22, 20, 18] + [int(s) for s in rng.integers(1, 6, size=120)]
    recs = []
    for g, n in enumerate(sizes):
        for i in range(n):
            recs.append(SampleRecord(
                sample_id=f"g{g:03d}_{i:02d}", image_path=f"g{g:03d}_{i:02d}.jpg", annotation_path="",
                annotation_type="image_label", group_id=f"pass{g:03d}",
                label="oil" if (g + i) % 3 == 0 else "no_oil",
            ))
    return recs


def group_sizes_per_split(result, records):
    size = {}
    for r in records:
        size[r.group_id] = size.get(r.group_id, 0) + 1
    gid = {r.sample_id: r.group_id for r in records}
    return {n: [size[g] for g in {gid[s] for s in ids}] for n, ids in result.splits.items()}


def test_without_bands_all_large_groups_go_to_train():
    recs = skewed_records()
    sizes = group_sizes_per_split(make_splits(recs, seed=42, fractions=FRACTIONS, stratify_by_label=True), recs)
    assert max(sizes["val"]) < 18 and max(sizes["test"]) < 18  # the problem being fixed


def test_bands_spread_large_groups_and_keep_balance():
    recs = skewed_records()
    res = make_splits(recs, seed=42, fractions=FRACTIONS, stratify_by_label=True, group_size_bands=4)
    check_no_leakage(res.splits, recs)
    sizes = group_sizes_per_split(res, recs)
    assert max(sizes["val"]) >= 18 and max(sizes["test"]) >= 18
    n = len(recs)
    for split, frac in FRACTIONS.items():
        got = len(res.splits[split]) / n
        assert abs(got - frac) < 0.05, (split, got)
        labels = [r.label for r in recs if r.sample_id in set(res.splits[split])]
        assert abs(labels.count("oil") / len(labels) - sum(r.label == "oil" for r in recs) / n) < 0.05


def test_bands_deterministic_and_order_independent():
    recs = skewed_records()
    a = make_splits(recs, seed=7, fractions=FRACTIONS, group_size_bands=4)
    b = make_splits(list(reversed(recs)), seed=7, fractions=FRACTIONS, group_size_bands=4)
    assert a.splits == b.splits


@pytest.mark.parametrize("bands", [0, 1])
def test_zero_or_one_band_is_the_old_behaviour(bands):
    recs = skewed_records()
    assert (make_splits(recs, seed=3, fractions=FRACTIONS, stratify_by_label=True, group_size_bands=bands).splits
            == make_splits(recs, seed=3, fractions=FRACTIONS, stratify_by_label=True).splits)


def test_negative_bands_rejected():
    with pytest.raises(ValueError):
        make_splits(skewed_records(), seed=0, fractions=FRACTIONS, group_size_bands=-1)


def test_size_bands_hold_similar_sample_counts_and_never_split_a_size():
    sizes = {f"g{i}": s for i, s in enumerate([1] * 40 + [2] * 20 + [5] * 8 + [10] * 4 + [40])}
    band = _size_bands(sizes, 4)
    assert sorted(set(band.values())) == [0, 1, 2, 3]
    for s in set(sizes.values()):
        assert len({band[g] for g, v in sizes.items() if v == s}) == 1
    # bands increase with size
    assert all(band[a] <= band[b] for a in sizes for b in sizes if sizes[a] < sizes[b])


def test_split_file_records_the_setting(tmp_path):
    recs = skewed_records()
    res = make_splits(recs, seed=1, fractions=FRACTIONS, group_size_bands=4)
    save_splits(res, recs, tmp_path / "s.json", dataset="toy")
    assert json.loads((tmp_path / "s.json").read_text())["group_size_bands"] == 4
    load_splits(tmp_path / "s.json", recs)
