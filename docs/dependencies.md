# Dependencies

## Strategy

| Layer | File | Holds |
|-------|------|-------|
| Compatible ranges | `pyproject.toml` | What the code needs (`numpy>=1.26`, `torch>=2.14,<2.15`, …) |
| Exact versions | `uv.lock` | One resolved version + SHA-256 hashes for every package, all supported platforms |
| Tool | [uv](https://docs.astral.sh/uv/) 0.12.9 | Creates and installs from the lock (`required-version = ">=0.9"`) |

One lock file serves every environment:

- **Platforms:** Linux x86_64 (CI, Google Colab) and Windows x86_64 (local
  development), set by `[tool.uv] environments`. macOS is not locked.
- **Python:** `>=3.10,<3.13`. CI tests 3.10 (the minimum) and 3.12 (the Colab
  version). The cap keeps the lock from covering interpreters nobody tests.
- **One version per package:** `fork-strategy = "fewest"` makes uv pick, where
  possible, a single version that works on every supported Python, instead of
  the newest per Python. Currently every package has exactly one locked version
  (e.g. numpy 2.2.6, rasterio 1.4.4), so 3.10 and 3.12 runs use identical
  libraries. The only intended split is the PyTorch hardware build below.

### PyTorch: one release, two builds

PyTorch's wheel depends on the hardware, so it is chosen with an extra.
Exactly one must be selected; uv refuses both at once.

| Extra | Source index | Locked | Used by |
|-------|--------------|--------|---------|
| `cpu` | `download.pytorch.org/whl/cpu` | torch 2.14.1+cpu, torchvision 0.29.1+cpu | CI, laptops without NVIDIA GPU |
| `cu126` | `download.pytorch.org/whl/cu126` | torch 2.14.1+cu126, torchvision 0.29.1+cu126 | Google Colab, NVIDIA GPUs |

Why these versions (checked against the PyTorch wheel indexes on 2026-12-06):

- torch 2.15.0 has no Python 3.10 wheels and no CUDA 12.6 build. **2.14.1 is
  the newest release available for both Python 3.10 and 3.12 on CPU and CUDA 12.6.**
- CUDA 12.6 was chosen over 13.0 because CUDA 13 wheels need a newer NVIDIA
  driver (R580+). CUDA 12.x wheels run on any R525+ driver. *Not yet verified
  on a Colab GPU: check `nvidia-smi` and `torch.cuda.is_available()` on the
  first Colab run.*
- torchvision is pinned to `==0.29.1` because 0.29.2 exists only as a CPU
  build; the pin keeps CI and Colab on the same torchvision release.
- The PyTorch indexes are `explicit`: only torch and torchvision come from
  them, and everything else comes from PyPI.

## Installing

### Local development (Windows or Linux)

```bash
uv sync --extra cpu          # or --extra cu126 on a machine with an NVIDIA GPU
uv run pytest
```

`uv sync` creates `.venv/` (git-ignored), installs exactly the locked versions
plus the `dev` group (pytest, ruff), and installs `oilspill` in editable mode.
Use `--frozen` to install from the lock without re-resolving.

### Google Colab

Colab ships its own PyTorch and many other packages. To get the same versions
as everywhere else, install into a separate environment from the same lock and
run project code through `uv run`:

```python
!pip install -q uv==0.12.9
!git clone https://github.com/Akhilleash/SAR-Oil-Spill-Detection.git
%cd SAR-Oil-Spill-Detection
!uv sync --frozen --extra cu126 --no-dev
!uv run --frozen python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Training and evaluation scripts are then run as `!uv run --frozen python scripts/<script>.py ...`.
The planned Colab worker (`docs/automation_design.md`) runs jobs the same way.
The first install on a fresh runtime downloads roughly 3 GB of CUDA wheels.

### CI

See the README section *Continuous integration*. CI:

1. runs `uv lock --check`, which fails if `pyproject.toml` changed without relocking;
2. runs `uv sync --frozen --extra cpu`, which installs the exact locked versions
   into a venv outside the checkout;
3. runs `uv sync --frozen --check --inexact`, which fails if any installed
   dependency differs from the lock;
4. runs pytest.

## Updating dependencies

Always commit `pyproject.toml` and `uv.lock` together.

| Task | Command |
|------|---------|
| Add / change a dependency | edit `pyproject.toml`, then `uv lock` |
| Upgrade one package within its range | `uv lock --upgrade-package <name>` |
| Upgrade everything within ranges | `uv lock --upgrade` |
| Check lock is current (as CI does) | `uv lock --check` |

Before moving PyTorch to a new release line:

1. Check that the PyTorch indexes have wheels for that release for
   `cp310` and `cp312`, on both `manylinux_2_28_x86_64` and `win_amd64`, in both `cpu` and the
   CUDA index you use.
2. Update `torch` and the paired `torchvision` in **both** extras.
3. Run `uv lock`, then CI.
4. Verify on a Colab GPU.

To upgrade uv itself, change `UV_VERSION` in `.github/workflows/ci.yml`, run
`uv lock` with the new version and commit any lock changes.

Results from different lock-file versions are not directly comparable. Every
run records the git commit, and that commit identifies the lock file, so you
can tell which dependency set produced a result.
