# Architecture

## Layers
| Layer | Location | Depends on |
|-------|----------|------------|
| Core ML library | `src/oilspill` | PyTorch, OpenCV, Rasterio |
| CLI / Colab entry points | `scripts/`, `notebooks/colab/` | `oilspill` |
| API | `backend/app` | FastAPI, SQLAlchemy, GeoAlchemy2, `oilspill.inference` |
| Storage | PostgreSQL + PostGIS | – |
| UI | `frontend/` | React, TypeScript, backend API |

Dependencies point one way: `frontend → backend → oilspill`. `oilspill` must not
import anything from `backend` or `frontend`.

## Two-stage detection
1. **Candidate detection** (U-Net): produces candidate dark-formation regions
   (or multi-class masks where pixel labels exist).
2. **Discrimination** (ResNet-50): classifies each candidate patch as oil or
   look-alike to cut false positives.

Each stage is trained, versioned and evaluated on its own, then combined in
`oilspill.inference`. End-to-end evaluation is reported separately from
per-stage evaluation.
