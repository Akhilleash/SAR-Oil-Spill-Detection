"""Static checks for notebooks/colab_worker.ipynb (run in CI; no Colab needed).

    python scripts/check_notebook.py [path]

Checks that the notebook:

* is valid nbformat-4 JSON with the expected cell structure;
* has no saved outputs or execution counts (nothing from a past run, such as
  a printed token, can be committed);
* has numbered code cells in order (1, 2, 3, ...) and every code cell compiles;
* reads the token only from Colab Secrets, passes it to the worker on stdin,
  and contains nothing that looks like a GitHub token;
* uses the same Drive layout as ``oilspill.jobs.layout``;
* runs the GPU check before starting the worker.

It cannot show that the notebook works on a Colab GPU; only a real run can.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "notebooks" / "colab_worker.ipynb"
TOKEN_RE = re.compile(r"(github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")


def check(path: Path = DEFAULT) -> list[str]:
    problems: list[str] = []
    try:
        nb = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return [f"cannot read notebook: {e}"]

    if nb.get("nbformat") != 4 or not isinstance(nb.get("cells"), list):
        return ["not an nbformat-4 notebook"]
    if "kernelspec" not in nb.get("metadata", {}):
        problems.append("metadata.kernelspec missing")

    code: list[str] = []
    for i, cell in enumerate(nb["cells"]):
        kind = cell.get("cell_type")
        if kind not in ("code", "markdown"):
            problems.append(f"cell {i}: unexpected cell_type {kind!r}")
            continue
        if not isinstance(cell.get("source"), (list, str)) or "metadata" not in cell:
            problems.append(f"cell {i}: missing source/metadata")
            continue
        text = "".join(cell["source"])
        if TOKEN_RE.search(text):
            problems.append(f"cell {i}: contains something that looks like a GitHub token")
        if kind == "code":
            if cell.get("outputs"):
                problems.append(f"cell {i}: has saved outputs (clear them before committing)")
            if cell.get("execution_count") is not None:
                problems.append(f"cell {i}: has an execution count (clear outputs)")
            try:
                compile(text, f"<cell {i}>", "exec")
            except SyntaxError as e:
                problems.append(f"cell {i}: does not compile: {e}")
            code.append(text)

    numbers = [int(m.group(1)) for c in code if (m := re.match(r"# (\d+)\. ", c))]
    if numbers != list(range(1, len(code) + 1)):
        problems.append(f"code cells are not numbered 1..{len(code)} in order: {numbers}")

    all_code = "\n".join(code)
    required = {
        'userdata.get("GITHUB_TOKEN")': "token must come from Colab Secrets",
        "--token-stdin": "token must be passed to the worker on stdin",
        '"--frozen"': "dependencies must be installed from the lock (--frozen)",
        "oilspill.jobs.gpu": "the CUDA self-test must run",
        'DRIVE_ROOT = "/content/drive/MyDrive/oilspill"': "Drive root changed; update the docs too",
        '("datasets", "runs", "worker")': "Drive folders must match oilspill.jobs.layout",
        '"worker" / "STOP"': "STOP file path must match DriveLayout.stop_file()",
        # Colab does not display output a subprocess writes directly; the
        # self-test results are the evidence of a working GPU, so they must
        # be printed through show().
        'show(["uv", "run", "--frozen", "--no-sync", "python", "-m", "oilspill.jobs.gpu"]':
            "the CUDA self-test output must be shown in the cell (run it via show())",
    }
    for needle, why in required.items():
        if needle not in all_code:
            problems.append(f"missing {needle!r}: {why}")
    forbidden = {
        "OILSPILL_GITHUB_TOKEN=": "token must not be put in the worker's environment",
        "print(_token": "token must never be printed",
        "shell=True": "no shell commands",
    }
    for needle, why in forbidden.items():
        if needle in all_code:
            problems.append(f"found {needle!r}: {why}")
    gpu = all_code.find("oilspill.jobs.gpu")
    run = all_code.find("oilspill.jobs.worker")
    if gpu != -1 and run != -1 and gpu > run:
        problems.append("the GPU check must run before the worker starts")
    return problems


def main() -> int:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    problems = check(path)
    for p in problems:
        print(f"ERROR: {p}")
    if not problems:
        print(f"{path.name}: OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
