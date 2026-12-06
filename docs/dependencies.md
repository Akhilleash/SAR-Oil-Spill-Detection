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
- **Python:** `>=3.10,<3.13`. CI tests 3.10 (the minimum) and 3.12. Colab's
  default Python is 3.13, so the Colab worker asks uv for 3.12 instead,
  matching CI. uv uses an installed 3.12 if one exists (Colab's Ubuntu 24.04
  ships 3.12.3, which is what the first validation used) and downloads one
  otherwise. The cap keeps the lock from covering interpreters nobody tests.
- **One version per package:** `fork-strategy = "fewest"` makes uv pick, where
  possible, a single version that works on every supported Python, instead of
  the newest per Python. Currently every package has exactly one locked version
  (e.g. numpy 2.2.6, rasterio 1.4.4), so 3.10 and 3.12 runs use identical
  libraries. The only intended split is the PyTorch hardware build below.

### PyTorch: one release, three builds

PyTorch's wheel depends on the hardware, so it is chosen with an extra.
Exactly one must be selected; uv refuses two at once.

| Extra | Source index | Locked | Used by |
|-------|--------------|--------|---------|
| `cpu` | `download.pytorch.org/whl/cpu` | torch 2.14.1+cpu, torchvision 0.29.1+cpu | CI, laptops without NVIDIA GPU |
| `cu130` | `download.pytorch.org/whl/cu130` | torch 2.14.1+cu130, torchvision 0.29.1+cu130 | Google Colab (driver supports CUDA 13), NVIDIA driver ≥ 580 |
| `cu126` | `download.pytorch.org/whl/cu126` | torch 2.14.1+cu126, torchvision 0.29.1+cu126 | NVIDIA drivers supporting CUDA 12.x (≥ 525) |

Why these versions (checked against the PyTorch wheel indexes on 2026-12-06):

- torch 2.15.0 has no Python 3.10 wheels and no CUDA 12.6 build. **2.14.1 is
  the newest release available for both Python 3.10 and 3.12 on CPU and CUDA 12.6.**
- **Colab** (per Google's published runtime list, `googlecolab/backend-info`,
  updated 2026-12-04): Ubuntu 24.04, Python 3.13, CUDA 13.0 toolkit, and its
  own preinstalled torch 2.14.1+cu130. So `cu130` is the matching build, with
  the same torch and torchvision releases as CI. The worker picks the extra
  at runtime from `nvidia-smi`: `cu130` if the driver supports CUDA ≥ 13.0,
  otherwise `cu126` if ≥ 12.0, otherwise it stops with a diagnostic.
  *Verified on a Colab Tesla T4 (driver 580.82.07, CUDA 13.0) on 2026-12-06:
  `cu130` chosen, torch 2.14.1+cu130, CUDA usable, GPU smoke test passed.
  Other GPU types are untested.*
- torchvision is pinned to `==0.29.1` because 0.29.2 exists only as a CPU
  build; the pin keeps CI and Colab on the same torchvision release.
- The PyTorch indexes are `explicit`: only torch and torchvision come from
  them, and everything else comes from PyPI.

## Installing

### Local development (Windows or Linux)

```bash
uv sync --extra cpu          # or --extra cu130 / cu126 on a machine with an NVIDIA GPU
uv run pytest
```

`uv sync` creates `.venv/` (git-ignored), installs exactly the locked versions
plus the `dev` group (pytest, ruff), and installs `oilspill` in editable mode.
Use `--frozen` to install from the lock without re-resolving.

### Google Colab

Use the worker notebook, `notebooks/colab_worker.ipynb` (see
`docs/colab_worker_setup.md`). It never uses Colab's preinstalled packages. It
installs the locked versions into separate environments with
`uv sync --frozen --no-dev --extra <cu130|cu126>` on Python 3.12 (found or downloaded by uv),
and runs everything through `uv run`. The lock file is never modified at
runtime. The first install on a fresh runtime downloads roughly 3 GB of CUDA
wheels.

**Differences between CPU CI and the GPU runtime:**
- the PyTorch build: `+cpu` vs `+cu130`/`+cu126`;
- NVIDIA runtime packages (`nvidia-*`, `cuda-toolkit`, `cuda-bindings`), which
  only the CUDA extras install;
- the Python patch version.

Every other package is the same locked version.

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
