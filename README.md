# Coastal Oil Spill Detection (Sentinel-1 SAR)

[![CI](https://github.com/Akhilleash/SAR-Oil-Spill-Detection/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Akhilleash/SAR-Oil-Spill-Detection/actions/workflows/ci.yml)

An AI system that finds candidate oil spills in Sentinel-1 SAR imagery, tells
real spills apart from look-alikes (low wind areas, biogenic films, rain cells
and similar), and shows the results on a web dashboard.

> **Status: Phase 4 (DARTIS classifier) done.** A ResNet-50 oil / no-oil patch
> classifier trained on a Colab T4 reaches **0.959 accuracy, 0.956 macro F1 and
> 0.991 ROC-AUC on the untouched DARTIS test split** (555 patches from 84
> Sentinel-1 passes; one run, seed 42). Details, limitations and how to run
> training, prediction and the local demo: [docs/classifier.md](docs/classifier.md).
> Underneath: CI with locked dependencies, a GitHub-issue job queue with a
> Colab GPU worker, and DARTIS read by a verified reader and split leak-free by
> Sentinel-1 pass ([`data/splits/dartis_seed42.json`](data/splits/dartis_seed42.json)).
> M4D has not been obtained, so there is no segmentation model. Every number in
> this project comes from a run you can reproduce; run outputs are kept on
> Google Drive, not in git.

---

## 1. Objectives

| # | Objective | Component |
|---|-----------|-----------|
| 1 | Detect candidate oil spill regions in SAR scenes | Stage 1: U-Net segmentation (when pixel masks exist) |
| 2 | Tell oil spill signatures apart from look-alikes | Stage 2: ResNet-50 candidate classifier |
| 3 | Reduce false positives | Stage 2 filters Stage 1 candidates |
| 4 | Show detections on a map | FastAPI + PostGIS backend, React + TypeScript dashboard |

## 2. Planned pipeline

```
Sentinel-1 scene (GeoTIFF)
   │  preprocessing/   calibration → dB → speckle filter → land mask → tiling
   ▼
Stage 1: candidate detection   (models/segmentation – U-Net)
   │  dark-spot / multi-class masks → connected components → candidate patches
   ▼
Stage 2: look-alike discrimination   (models/classification – ResNet-50)
   │  oil vs. look-alike probability per candidate
   ▼
geo/   mask → polygons (scene CRS) → GeoJSON
   ▼
backend (FastAPI) → PostGIS → frontend (React map dashboard)
```

Training and inference live in separate modules. Inference loads only saved
checkpoints and configs, never training code paths.

## 3. Folder structure

```
.
├── configs/                 # YAML configs, the only source of hyperparameters
│   ├── data/                #   per-dataset paths, tiling, normalisation
│   ├── model/               #   architecture definitions (U-Net, ResNet-50)
│   └── experiment/          #   full run = data + model + training + seed
├── data/                    # NOT committed (see data/README.md)
│   ├── raw/                 #   original downloads, read-only, original format
│   ├── external/            #   auxiliary data (coastlines, land masks)
│   ├── interim/             #   intermediate preprocessing outputs
│   ├── processed/           #   model-ready tiles/patches
│   └── splits/              #   versioned train/val/test ID lists (committed)
├── src/oilspill/            # Installable Python package (core library)
│   ├── data/                #   dataset readers, splits, PyTorch Datasets
│   │   └── readers/         #     one reader per source format (DARTIS, M4D)
│   ├── preprocessing/       #   SAR calibration, speckle filtering, tiling
│   ├── models/
│   │   ├── segmentation/    #     U-Net
│   │   └── classification/  #     ResNet-50
│   ├── training/            #   loops, losses, checkpointing
│   ├── inference/           #   end-to-end scene → detections pipeline
│   ├── evaluation/          #   metrics + reports from real predictions
│   ├── geo/                 #   Rasterio I/O, CRS, vectorisation
│   └── utils/               #   config, seeding, logging
├── scripts/                 # Thin CLI entry points (local and Colab)
├── notebooks/
│   ├── colab/               #   Colab launchers that call scripts/
│   └── exploration/         #   dataset inspection only
├── tests/                   # unit/ and integration/ tests for src/oilspill
├── backend/                 # FastAPI service
│   ├── app/{api,core,db,models,schemas,services}/
│   ├── migrations/          #   Alembic migrations (PostGIS schema)
│   └── tests/
├── frontend/                # React + TypeScript dashboard (Vite, later phase)
├── database/                # PostGIS init scripts
├── experiments/             # NOT committed: run outputs, logs, metrics
├── checkpoints/             # NOT committed: model weights
└── docs/                    # architecture, dataset and reproducibility notes
```

Why this layout:

- **`src/` package.** Training scripts, Colab notebooks, the backend and the
  tests all import the same `oilspill` code, so nothing gets copied between them.
- **Configs drive runs.** Each experiment is one YAML file plus a seed, which
  makes runs reproducible and easy to compare.
- **Backend and frontend are separate.** The backend calls
  `oilspill.inference` through its `services/` layer, so the ML code never
  depends on the web code.
- **Data and artifacts stay out of git.** Only the split lists in
  `data/splits/` are versioned, so splits stay fixed and auditable.

## 4. Datasets

| Dataset | Intended use | Status |
|---------|--------------|--------|
| DARTIS | Oil vs. look-alike discrimination (Stage 2) | Obtained (PANGAEA, CC BY 4.0) and inspected: 3655 patches, 1365 oil patches with Pascal VOC boxes (3225 objects), 2290 no-oil patches labelled by image only. Reader, manifest and seed-42 split done ([report](docs/dataset_reports/dartis.md)). Boxes only, so not used as segmentation masks. |
| M4D | Multi-class segmentation (Stage 1) | Not obtained; depends on access being granted. |

See [docs/datasets.md](docs/datasets.md) for the data handling rules.

## 5. Data integrity rules

1. **No fabricated data.** No synthetic labels, placeholder datasets or invented metrics.
2. **Keep original formats.** Files in `data/raw/` are never modified, and
   readers parse annotations in their native format.
3. **Boxes are not masks.** Bounding-box annotations are never rasterised and
   used as segmentation ground truth. Box-labelled data trains only box- or
   patch-level models.
4. **No leakage.** Splits are made at the scene/acquisition level, or by
   spatial or temporal groups where needed, never at the tile level. Tiles from
   one scene all go into the same split. Split files are generated once, saved
   and reused.
5. **Reproducibility.** Fixed seeds (Python, NumPy, PyTorch, CUDA), deterministic
   settings where practical, and every run logs its config, seed, git commit
   and package versions.

## 6. Environment

Requires Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/). Exact
dependency versions are locked in `uv.lock`, which is shared by Windows,
Linux CI and Google Colab. See [docs/dependencies.md](docs/dependencies.md).

```bash
uv sync --extra cpu        # or --extra cu126 with an NVIDIA GPU
uv run pytest              # unit tests
```

GPU work runs on Google Colab through the job queue below. Colab is not used
directly for ad-hoc training.

### Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push to
`main`, every pull request targeting `main`, and manually on any branch
(*Actions → CI → Run workflow*):

1. **Lock check** (one job): `uv lock --check` fails if `pyproject.toml`
   changed without regenerating `uv.lock`. It also checks, from the lock
   alone, that the `cpu` extra pulls no CUDA packages and that `cu126` and
   `cu130` each resolve to their own PyTorch build.
2. **Tests** on Python **3.10** (the minimum) and **3.12** (Colab), on Ubuntu:
   - installs the exact locked versions with `uv sync --frozen --extra cpu`
     (CPU-only PyTorch, because runners have no GPU) into a venv outside the
     checkout;
   - installs `oilspill` from a copy of the committed files outside the
     checkout, so setuptools' `build/` and `*.egg-info` never land in the
     repository;
   - verifies the environment matches the lock (`uv sync --check --inexact`);
   - runs `ruff check` (rule set pinned in `pyproject.toml`: correctness
     rules plus no shell, `eval`, pickle or unsafe YAML loaders);
   - checks the Colab worker notebook's structure (`scripts/check_notebook.py`:
     valid JSON, no saved outputs, cells compile, token only from Colab Secrets);
   - runs `pytest` with bytecode writing and the pytest cache turned off,
     including the job-queue security tests (fake GitHub, temporary "Drive",
     CPU PyTorch: no token, Drive, Colab or GPU);
   - fails if the run left any modified, untracked or ignored file in the
     checkout.

The workflow has read-only repository access (`permissions: contents: read`),
does not keep the checkout's Git credentials, and pins third-party actions to
commit SHAs. uv's download cache is kept outside the repository and keyed on
`uv.lock`.

To run the same checks locally (in a virtual environment outside the repo):

```bash
export PYTHONDONTWRITEBYTECODE=1 UV_PROJECT_ENVIRONMENT=../oilspill-venv
uv lock --check
uv sync --frozen --extra cpu
uv run --frozen ruff check --no-cache .
uv run --frozen python scripts/check_notebook.py
uv run --frozen python -m pytest -v -p no:cacheprovider
git status --porcelain --ignored --untracked-files=all   # should print nothing new
```

Note: that local `uv sync` installs `oilspill` in editable mode, which writes
`src/oilspill.egg-info/` (git-ignored). CI avoids this by installing from a copy.

CI does not run training or touch datasets, Colab or Google Drive.

## 7. Roadmap

### GPU jobs (GitHub Issues → Colab → Google Drive)

Training, evaluation, prediction and dataset inspection run as **jobs**:

1. `uv run python scripts/submit_job.py --type inspect_dataset --dataset dartis --config configs/inspect/dartis.yaml`
   opens an issue labelled `pending-approval`, pinned to a commit on `main`.
2. **You approve** by relabelling it `queued`.
3. A Colab worker that you start (`notebooks/colab_worker.ipynb`) claims the
   job. It runs a fixed entry point at that exact commit in the locked CUDA
   environment, writes everything to Google Drive (`oilspill/runs/<job_id>/`)
   and reports status, metrics or the log tail back on the issue.
4. Interrupted jobs are re-queued after 30 minutes without a heartbeat and
   resume from their newest checkpoint.

Colab is not always on: jobs wait in the queue until you start the worker.
Issue content is treated as untrusted data and never executed.

- Setup and operation: [docs/colab_worker_setup.md](docs/colab_worker_setup.md)
- Design and security model: [docs/automation_design.md](docs/automation_design.md)



| Phase | Scope |
|-------|-------|
| 0 | Scaffolding and README; CI and locked dependencies *(done)* |
| 1 | Dataset tooling: format inspection, reader registry, leakage-safe splits *(done)* |
| 2 | Colab GPU job queue: GitHub Issues → Colab worker → Drive *(done; validated on a Colab T4 GPU)* |
| 3 | DARTIS acquisition, inspection job, reader, manifest and split *(done)* |
| 4 | Stage 2: ResNet-50 oil vs. look-alike classifier on DARTIS: data pipeline, training, test evaluation, prediction script, local demo page *(done; test accuracy 0.959)* |
| 5 | Stage 1: U-Net segmentation (M4D, if access is granted), incl. SAR scene preprocessing and tiling |
| 6 | End-to-end inference pipeline and evaluation |
| 7 | FastAPI backend + PostGIS |
| 8 | React + TypeScript dashboard |
| 9 | Hardening: tests, documentation, deployment |
