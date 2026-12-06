"""Checkpoint reliability: exact resume, interrupted writes, damaged files, unsafe pickles."""

from __future__ import annotations

import random

import numpy as np
import pytest

from oilspill.training import checkpoint as C

torch = pytest.importorskip("torch")

EXP = C.ExpectedRun("job-1", "a" * 40, "c" * 64, "d" * 64)


def meta(epoch=0, **over):
    fields = dict(job_id="job-1", commit="a" * 40, config_sha256="c" * 64,
                  data_fingerprint="d" * 64, epoch=epoch, global_step=epoch * 10)
    fields.update(over)
    return C.CheckpointMeta(**fields)


def build():
    model = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Dropout(0.3), torch.nn.Linear(8, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.05)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.5)
    return model, opt, sched


def train_steps(model, opt, sched, n):
    """Uses all three RNGs, like real training (augmentation, sampling, dropout)."""
    model.train()
    for _ in range(n):
        x = torch.randn(16, 6) * (1 + random.random()) + float(np.random.rand())
        loss = model(x).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def test_resume_reproduces_an_uninterrupted_run_exactly(tmp_path):
    seed_all(0)
    m, o, s = build()
    train_steps(m, o, s, 6)
    reference = [p.detach().clone() for p in m.parameters()]
    ref_lr = o.param_groups[0]["lr"]

    seed_all(0)
    m1, o1, s1 = build()
    train_steps(m1, o1, s1, 3)
    path = C.save_checkpoint(tmp_path / C.checkpoint_name(3), model=m1, optimizer=o1, scheduler=s1,
                             meta=meta(3))
    del m1, o1, s1
    seed_all(999)  # a new process would start with different RNG state
    m2, o2, s2 = build()
    got = C.load_checkpoint(path, model=m2, optimizer=o2, scheduler=s2, expected=EXP)
    assert got.epoch == 3
    train_steps(m2, o2, s2, 3)

    for a, b in zip(reference, m2.parameters()):
        assert torch.equal(a, b), "resumed run diverged from the uninterrupted run"
    assert o2.param_groups[0]["lr"] == ref_lr


def test_interrupted_save_leaves_previous_checkpoint_and_no_partial_file(tmp_path, monkeypatch):
    m, o, s = build()
    C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=m, optimizer=o, meta=meta(1))
    real_save = torch.save

    def crash_midway(obj, f, *a, **k):
        f.write(b"PK\x03\x04partial")
        raise KeyboardInterrupt  # e.g. the Colab runtime is stopped during the write

    monkeypatch.setattr(torch, "save", crash_midway)
    with pytest.raises(KeyboardInterrupt):
        C.save_checkpoint(tmp_path / C.checkpoint_name(2), model=m, optimizer=o, meta=meta(2))
    monkeypatch.setattr(torch, "save", real_save)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["ckpt-000001.pt"]
    assert C.latest_checkpoint(tmp_path).name == "ckpt-000001.pt"


def test_temp_files_from_a_hard_kill_are_ignored_and_removable(tmp_path):
    m, o, _ = build()
    C.save_checkpoint(tmp_path / C.checkpoint_name(4), model=m, optimizer=o, meta=meta(4))
    leftover = tmp_path / ".ckpt-000005.pt.k2j3h4.tmp"
    leftover.write_bytes(b"half")
    assert [p.name for p in C.list_checkpoints(tmp_path)] == ["ckpt-000004.pt"]
    assert C.remove_stale_temp_files(tmp_path) == [leftover]
    assert not leftover.exists() and (tmp_path / "ckpt-000004.pt").exists()


def test_damaged_newest_checkpoint_falls_back_to_previous(tmp_path):
    m, o, s = build()
    C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=m, optimizer=o, scheduler=s, meta=meta(1))
    p2 = C.save_checkpoint(tmp_path / C.checkpoint_name(2), model=m, optimizer=o, scheduler=s,
                           meta=meta(2))
    p2.write_bytes(p2.read_bytes()[:100])  # truncated by a storage problem
    messages = []
    m2, o2, s2 = build()
    path, got = C.load_latest_checkpoint(tmp_path, model=m2, optimizer=o2, scheduler=s2,
                                         expected=EXP, log=messages.append)
    assert path.name == "ckpt-000001.pt" and got.epoch == 1
    assert messages and "ckpt-000002.pt" in messages[0]
    assert C.load_latest_checkpoint(tmp_path / "none", model=m2, optimizer=o2, expected=EXP) is None


def test_mismatched_run_is_never_skipped_silently(tmp_path):
    m, o, _ = build()
    C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=m, optimizer=o, meta=meta(1))
    C.save_checkpoint(tmp_path / C.checkpoint_name(2), model=m, optimizer=o,
                      meta=meta(2, data_fingerprint="e" * 64))
    with pytest.raises(C.CheckpointMismatch, match="data_fingerprint"):
        C.load_latest_checkpoint(tmp_path, model=m, optimizer=o, expected=EXP)


@pytest.mark.parametrize("field,value", [
    ("config_sha256", "0" * 64), ("data_fingerprint", "1" * 64), ("commit", "b" * 40),
    ("job_id", "job-2"),
])
def test_any_identity_mismatch_refuses_before_touching_the_model(tmp_path, field, value):
    m, o, _ = build()
    path = C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=m, optimizer=o,
                             meta=meta(1, **{field: value}))
    m2, o2, _ = build()
    before = [p.detach().clone() for p in m2.parameters()]
    with pytest.raises(C.CheckpointMismatch, match=field):
        C.load_checkpoint(path, model=m2, optimizer=o2, expected=EXP)
    assert all(torch.equal(a, b) for a, b in zip(before, m2.parameters()))


def test_config_hash_tracks_file_content(tmp_path):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("lr: 0.1\n")
    h1 = C.file_sha256(cfg)
    cfg.write_text("lr: 0.2\n")
    assert C.file_sha256(cfg) != h1


def test_missing_scheduler_or_scaler_state_is_an_error(tmp_path):
    m, o, s = build()
    path = C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=m, optimizer=o, meta=meta(1))
    with pytest.raises(C.CheckpointMismatch, match="scheduler"):
        C.load_checkpoint(path, model=m, optimizer=o, scheduler=s, expected=EXP)
    scaler = torch.amp.GradScaler("cpu", enabled=False) if hasattr(torch, "amp") else None
    if scaler is not None:
        with pytest.raises(C.CheckpointMismatch, match="scaler"):
            C.load_checkpoint(path, model=m, optimizer=o, scaler=scaler, expected=EXP)


EXECUTED = []


def _payload_side_effect():
    EXECUTED.append("ran")
    return "pwned"


class Evil:
    def __reduce__(self):
        return (_payload_side_effect, ())


def test_arbitrary_pickled_objects_are_refused(tmp_path):
    path = tmp_path / C.checkpoint_name(1)
    torch.save({"meta": meta(1).to_dict(), "model": Evil()}, path)
    m, o, _ = build()
    with pytest.raises(C.CheckpointUnreadable):
        C.load_checkpoint(path, model=m, optimizer=o, expected=EXP)
    assert EXECUTED == [], "a pickled callable was executed during loading"
    # The fallback loader treats it as unreadable too (and still runs nothing).
    assert C.load_latest_checkpoint(tmp_path, model=m, optimizer=o, expected=EXP,
                                    log=lambda _m: None) is None
    assert EXECUTED == []
