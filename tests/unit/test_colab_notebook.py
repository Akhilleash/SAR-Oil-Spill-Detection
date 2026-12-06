"""Structural checks of the Colab worker notebook (see scripts/check_notebook.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_notebook", ROOT / "scripts" / "check_notebook.py")
check_notebook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_notebook)


def test_worker_notebook_passes_static_checks():
    assert check_notebook.check() == []


def test_checker_catches_leaks_and_outputs(tmp_path):
    nb = json.loads((ROOT / "notebooks" / "colab_worker.ipynb").read_text(encoding="utf-8"))
    code = next(c for c in nb["cells"] if c["cell_type"] == "code")
    code["outputs"] = [{"output_type": "stream", "name": "stdout", "text": ["x"]}]
    code["source"] = ["# 1. Settings\n", "TOKEN = 'ghp_" + "x" * 36 + "'\n"]
    bad = tmp_path / "bad.ipynb"
    bad.write_text(json.dumps(nb), encoding="utf-8")
    problems = "\n".join(check_notebook.check(bad))
    assert "saved outputs" in problems and "looks like a GitHub token" in problems


def test_notebook_drive_layout_matches_worker_code():
    from oilspill.jobs.layout import DriveLayout

    d = DriveLayout(Path("/content/drive/MyDrive/oilspill"))
    assert d.stop_file().as_posix().endswith("oilspill/worker/STOP")
    assert d.dataset_dir("dartis").as_posix().endswith("oilspill/datasets/dartis")
    assert d.run("train-20261206T101500Z-3fa2c1").run_dir.as_posix().endswith(
        "oilspill/runs/train-20261206T101500Z-3fa2c1")
