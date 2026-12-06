"""Split tests. Records here are tiny in-memory test fixtures, not dataset data."""

import json

import pytest

from oilspill.data.manifest import SampleRecord
from oilspill.data.splits import (
    LeakageError,
    check_no_leakage,
    load_splits,
    make_splits,
    save_splits,
)


def toy_records(n_groups=20, per_group=5, labels=("a", "b"), official=None):
    recs = []
    for g in range(n_groups):
        for i in range(per_group):
            recs.append(
                SampleRecord(
                    sample_id=f"g{g}_t{i}",
                    image_path=f"img/g{g}_t{i}.png",
                    annotation_path="",
                    annotation_type="image_label",
                    group_id=f"scene{g}",
                    label=labels[g % len(labels)],
                    official_split=official(g) if official else "",
                )
            )
    return recs


def split_of_group(result, records):
    by_id = {r.sample_id: r for r in records}
    out = {}
    for split, ids in result.splits.items():
        for i in ids:
            out.setdefault(by_id[i].group_id, set()).add(split)
    return out


def test_groups_never_cross_splits():
    recs = toy_records()
    res = make_splits(recs, seed=1)
    assert all(len(s) == 1 for s in split_of_group(res, recs).values())
    assert sum(len(v) for v in res.splits.values()) == len(recs)


def test_deterministic_and_order_independent():
    recs = toy_records()
    a = make_splits(recs, seed=7).splits
    b = make_splits(list(reversed(recs)), seed=7).splits
    assert a == b


def test_seed_changes_assignment():
    recs = toy_records(n_groups=40)
    assert make_splits(recs, seed=1).splits != make_splits(recs, seed=2).splits


def test_fractions_approximate():
    recs = toy_records(n_groups=100, per_group=1)
    res = make_splits(recs, seed=0, fractions={"train": 0.7, "val": 0.15, "test": 0.15})
    assert [len(res.splits[s]) for s in ("train", "val", "test")] == [70, 15, 15]


def test_stratified_balances_labels():
    recs = toy_records(n_groups=40, per_group=1)
    res = make_splits(recs, seed=0, stratify_by_label=True,
                      fractions={"train": 0.5, "val": 0.25, "test": 0.25})
    by_id = {r.sample_id: r for r in recs}
    for split in ("train", "val", "test"):
        labels = [by_id[i].label for i in res.splits[split]]
        assert labels.count("a") == labels.count("b")


def test_official_test_preserved_and_val_carved_by_group():
    recs = toy_records(official=lambda g: "test" if g < 4 else "train")
    res = make_splits(recs, seed=3)
    assert res.strategy == "official+carved_val"
    official_test = sorted(r.sample_id for r in recs if r.official_split == "test")
    assert res.splits["test"] == official_test
    assert res.splits["val"]
    assert all(len(s) == 1 for s in split_of_group(res, recs).values())


def test_leakage_detected():
    recs = toy_records(n_groups=2, per_group=2)
    bad = {"train": ["g0_t0", "g1_t0", "g1_t1"], "val": ["g0_t1"], "test": []}
    with pytest.raises(LeakageError, match="Group"):
        check_no_leakage(bad, recs)
    with pytest.raises(LeakageError, match="not assigned"):
        check_no_leakage({"train": ["g0_t0", "g0_t1"], "val": [], "test": []}, recs)


def test_save_refuses_overwrite_and_load_detects_manifest_change(tmp_path):
    recs = toy_records()
    res = make_splits(recs, seed=0)
    path = save_splits(res, recs, tmp_path / "s.json", dataset="toy")
    with pytest.raises(FileExistsError):
        save_splits(res, recs, path, dataset="toy")
    assert load_splits(path, recs) == res.splits
    assert json.loads(path.read_text())["seed"] == 0
    with pytest.raises(ValueError, match="fingerprint"):
        load_splits(path, recs[:-1])
