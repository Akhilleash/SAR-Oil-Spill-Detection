"""Runner safety (commands, env, redaction, config paths, processes), GPU selection, checkpoints."""

import os
import sys
from pathlib import Path

import pytest

from conftest import make_spec
from oilspill.jobs.gpu import GpuInfo, GpuUnavailable, choose_extra, parse_nvidia_smi
from oilspill.jobs.lease import LeaseLost
from oilspill.jobs.runner import (
    ENTRY_POINTS,
    EXIT_LEASE_LOST,
    EXIT_TIMEOUT,
    JobPaths,
    build_command,
    child_env,
    redact,
    resolve_config,
    run_process,
    tail,
)
from oilspill.training import checkpoint as C


# --- runner ---------------------------------------------------------------------
def paths(tmp_path):
    return JobPaths(tmp_path, tmp_path / "c.yaml", tmp_path / "ds", tmp_path / "a", tmp_path / "ck",
                    tmp_path / "lease.json", tmp_path / "log")


def test_command_uses_fixed_entry_point(tmp_path):
    argv = build_command("uv", make_spec(), 2, paths(tmp_path))
    assert argv[:7] == ["uv", "run", "--frozen", "--no-sync", "python", "-m", "oilspill.cli.train"]
    assert argv[argv.index("--attempt") + 1] == "2"
    assert set(ENTRY_POINTS) == {"inspect_dataset", "train", "evaluate", "predict"}


def test_unknown_job_type_has_no_entry_point(tmp_path):
    spec = make_spec()
    object.__setattr__(spec, "job_type", "shell")
    with pytest.raises(KeyError):
        build_command("uv", spec, 1, paths(tmp_path))


def test_child_env_drops_secrets():
    env = child_env({"PATH": "/bin", "OILSPILL_GITHUB_TOKEN": "x", "GITHUB_TOKEN": "y",
                     "AWS_SECRET_ACCESS_KEY": "z", "HOME": "/root"})
    assert env["PATH"] == "/bin" and env["HOME"] == "/root"
    assert not {"OILSPILL_GITHUB_TOKEN", "GITHUB_TOKEN", "AWS_SECRET_ACCESS_KEY"} & set(env)


def test_redact():
    tok = "github_pat_" + "A1" * 20
    text = f"token={tok} and ghp_{'b' * 36} Authorization: Bearer abc.def secret123"
    out = redact(text, secrets=("secret123",))
    assert tok not in out and "ghp_b" not in out and "abc.def" not in out and "secret123" not in out
    assert out.count("[REDACTED]") == 4


def test_resolve_config(tmp_path):
    (tmp_path / "configs" / "experiment").mkdir(parents=True)
    good = tmp_path / "configs" / "experiment" / "a.yaml"
    good.write_text("x: 1")
    assert resolve_config(tmp_path, "configs/experiment/a.yaml") == good.resolve()
    with pytest.raises(FileNotFoundError):
        resolve_config(tmp_path, "configs/experiment/missing.yaml")
    outside = tmp_path.parent / "outside.yaml"
    outside.write_text("x: 1")
    with pytest.raises(ValueError):
        resolve_config(tmp_path, "../outside.yaml")
    link = tmp_path / "configs" / "experiment" / "link.yaml"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted on this system")
    with pytest.raises(ValueError, match="symlink"):
        resolve_config(tmp_path, "configs/experiment/link.yaml")


def _py(code):
    return [sys.executable, "-c", code]


def test_run_process_exit_code_heartbeat_and_log(tmp_path):
    beats = []
    code = run_process(_py("import time; print('hello'); time.sleep(0.6)"), cwd=tmp_path,
                       env=child_env(os.environ), log_file=tmp_path / "log" / "job.log",
                       heartbeat=lambda: beats.append(1), heartbeat_seconds=0.1,
                       timeout_seconds=30, poll_seconds=0.05)
    assert code == 0 and beats
    assert "hello" in tail(tmp_path / "log" / "job.log", 5)
    assert run_process(_py("raise SystemExit(7)"), cwd=tmp_path, env=child_env(os.environ),
                       log_file=tmp_path / "l2", heartbeat=lambda: None, heartbeat_seconds=10,
                       timeout_seconds=30, poll_seconds=0.05) == 7


def test_run_process_stops_on_lease_loss_and_timeout(tmp_path):
    def lost():
        raise LeaseLost("taken over")

    long = _py("import time; time.sleep(60)")
    assert run_process(long, cwd=tmp_path, env=child_env(os.environ), log_file=tmp_path / "l",
                       heartbeat=lost, heartbeat_seconds=0.1, timeout_seconds=30,
                       poll_seconds=0.05) == EXIT_LEASE_LOST
    assert run_process(long, cwd=tmp_path, env=child_env(os.environ), log_file=tmp_path / "l",
                       heartbeat=lambda: None, heartbeat_seconds=10, timeout_seconds=0.3,
                       poll_seconds=0.05) == EXIT_TIMEOUT


# --- GPU selection ----------------------------------------------------------------
SMI = "| NVIDIA-SMI 580.82.07    Driver Version: 580.82.07    CUDA Version: 13.0 |"


def test_parse_nvidia_smi_and_choose_extra():
    info = parse_nvidia_smi(SMI, "Tesla T4\n")
    assert info == GpuInfo(("Tesla T4",), "580.82.07", (13, 0))
    assert choose_extra(info) == "cu130"
    assert choose_extra(GpuInfo(("T4",), "550.54", (12, 4))) == "cu126"
    with pytest.raises(GpuUnavailable):
        choose_extra(GpuInfo(("old",), "470", (11, 4)))
    with pytest.raises(GpuUnavailable):
        choose_extra(GpuInfo(("T4",), "550.54", (12, 4)), "cu130")
    with pytest.raises(GpuUnavailable):
        choose_extra(None)
    with pytest.raises(GpuUnavailable):
        parse_nvidia_smi("garbage", "")


# --- checkpoint metadata (no torch needed) ---------------------------------------
EXP = C.ExpectedRun("job-1", "a" * 40, "c" * 64, "d" * 64)


def meta(**over):
    m = C.CheckpointMeta("job-1", "a" * 40, "c" * 64, "d" * 64, epoch=3, global_step=300).to_dict()
    m.update(over)
    return m


def test_checkpoint_metadata_validation():
    assert C.validate_meta(meta(), EXP).epoch == 3
    for field, bad in [("job_id", "job-2"), ("commit", "b" * 40), ("config_sha256", "0" * 64),
                       ("data_fingerprint", "e" * 64)]:
        with pytest.raises(C.CheckpointMismatch, match=field):
            C.validate_meta(meta(**{field: bad}), EXP)
    with pytest.raises(C.CheckpointMismatch, match="format"):
        C.validate_meta(meta(format_version=99), EXP)
    with pytest.raises(C.CheckpointMismatch, match="non-negative"):
        C.validate_meta(meta(epoch=-1), EXP)
    with pytest.raises(C.CheckpointMismatch, match="malformed"):
        C.validate_meta({k: v for k, v in meta().items() if k != "epoch"}, EXP)
    with pytest.raises(C.CheckpointMismatch):
        C.validate_meta(None, EXP)


def test_checkpoint_discovery_and_resume_resolution(tmp_path):
    for n in (2, 10, 1):
        (tmp_path / C.checkpoint_name(n)).write_bytes(b"x")
    (tmp_path / ".ckpt-000011.pt.abc.tmp").write_bytes(b"partial")
    assert [p.name for p in C.list_checkpoints(tmp_path)] == ["ckpt-000001.pt", "ckpt-000002.pt", "ckpt-000010.pt"]
    assert C.resolve_resume("auto", tmp_path).name == "ckpt-000010.pt"
    assert C.resolve_resume("none", tmp_path) is None
    assert C.resolve_resume("ckpt-000002.pt", tmp_path).name == "ckpt-000002.pt"
    assert C.resolve_resume("auto", tmp_path / "empty") is None
    with pytest.raises(FileNotFoundError):
        C.resolve_resume("ckpt-000099.pt", tmp_path)
    with pytest.raises(ValueError):
        C.resolve_resume("../ckpt-000001.pt", tmp_path)


# --- checkpoint save/load (CPU torch) ---------------------------------------------
def _model_and_opt(torch):
    model = torch.nn.Linear(4, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    return model, opt, sched


def test_checkpoint_roundtrip_restores_state_and_rng(tmp_path):
    torch = pytest.importorskip("torch")
    import random

    import numpy as np

    torch.manual_seed(0)
    model, opt, sched = _model_and_opt(torch)
    loss = model(torch.randn(8, 4)).sum()
    loss.backward()
    opt.step()
    sched.step()
    m = C.CheckpointMeta(**{**meta(), "created_utc": ""})
    path = C.save_checkpoint(tmp_path / C.checkpoint_name(3), model=model, optimizer=opt,
                             scheduler=sched, meta=m)
    expected_next = (random.random(), float(np.random.rand()), float(torch.rand(1)))

    model2, opt2, sched2 = _model_and_opt(torch)
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    got = C.load_checkpoint(path, model=model2, optimizer=opt2, scheduler=sched2, expected=EXP)
    assert got.epoch == 3 and got.global_step == 300 and got.created_utc
    for a, b in zip(model.state_dict().values(), model2.state_dict().values()):
        assert torch.equal(a, b)
    assert opt2.state_dict()["state"][0]["momentum_buffer"].equal(opt.state_dict()["state"][0]["momentum_buffer"])
    assert sched2.state_dict()["last_epoch"] == sched.state_dict()["last_epoch"]
    assert (random.random(), float(np.random.rand()), float(torch.rand(1))) == expected_next


def test_checkpoint_wrong_run_is_refused(tmp_path):
    torch = pytest.importorskip("torch")
    model, opt, _ = _model_and_opt(torch)
    path = C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=model, optimizer=opt,
                             meta=C.CheckpointMeta(**meta()))
    other = C.ExpectedRun("job-1", "a" * 40, "c" * 64, "f" * 64)
    with pytest.raises(C.CheckpointMismatch, match="data_fingerprint"):
        C.load_checkpoint(path, model=model, optimizer=opt, expected=other)


def test_checkpoint_guard_failure_leaves_no_file(tmp_path):
    torch = pytest.importorskip("torch")
    model, opt, _ = _model_and_opt(torch)

    def guard():
        raise LeaseLost("superseded")

    with pytest.raises(LeaseLost):
        C.save_checkpoint(tmp_path / C.checkpoint_name(1), model=model, optimizer=opt,
                          meta=C.CheckpointMeta(**meta()), guard=guard)
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(ValueError):
        C.save_checkpoint(tmp_path / "model.pt", model=model, optimizer=opt, meta=C.CheckpointMeta(**meta()))


# --- entry points -----------------------------------------------------------------
def _args(tmp_path, config, dataset):
    return ["--job-id", "inspect_dataset-20261206T101500Z-3fa2c1", "--commit", "a" * 40,
            "--attempt", "1", "--config", str(config), "--dataset-dir", str(dataset),
            "--run-dir", str(tmp_path / "attempt"), "--checkpoint-dir", str(tmp_path / "ck"),
            "--lease-file", str(tmp_path / "lease.json")]


def test_inspect_entry_point(tmp_path):
    from oilspill.cli import inspect_dataset

    repo = Path(__file__).resolve().parents[2]
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "meta.json").write_text('{"a": 1}')
    assert inspect_dataset.main(_args(tmp_path, repo / "configs/inspect/default.yaml", ds)) == 0
    import json

    metrics = json.loads((tmp_path / "attempt" / "metrics.json").read_text())
    assert metrics["file_count"] == 1
    assert (tmp_path / "attempt" / "outputs" / "inspection.md").exists()
    assert (tmp_path / "attempt" / "run_info.json").exists()
    assert inspect_dataset.main(_args(tmp_path, repo / "configs/inspect/default.yaml", tmp_path / "nope")) == 3


def test_unimplemented_entry_points_exit_2(tmp_path):
    from oilspill.cli import evaluate, predict, train

    cfg = tmp_path / "c.yaml"
    cfg.write_text("model: {}\n")
    for mod in (train, evaluate, predict):
        assert mod.main(_args(tmp_path, cfg, tmp_path)) == 2
    assert train.main(_args(tmp_path, tmp_path / "missing.yaml", tmp_path)) == 3
