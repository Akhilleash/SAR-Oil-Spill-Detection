# Datasets

No dataset files are in this repository. This page records **how** each
dataset will be handled. Facts about each dataset's format are added only after
checking them against the official release and its documentation.

## DARTIS
- **Role:** oil vs. look-alike discrimination (Stage 2 classifier).
- **Status:** not yet downloaded.
- **To record on acquisition:** source URL, version/date, licence, file layout,
  annotation type (image-level label, bounding box or pixel mask), class names,
  scene/acquisition identifiers available for grouping splits.

## M4D
- **Role:** multi-class segmentation (Stage 1), only if pixel masks are provided.
- **Status:** depends on access being granted.
- **To record on acquisition:** same fields as above, plus the class-to-colour/ID mapping
  exactly as published.

## Handling rules
1. `data/raw/<dataset>/` is read-only and holds the original archive contents.
2. Readers in `src/oilspill/data/readers/` parse the native format. Any derived
   format goes in `data/interim/` or `data/processed/`, produced by a script.
3. Annotation type decides model use: masks → segmentation; boxes → detection /
   patch classification only. Boxes are never converted into masks.
4. Splits: if a dataset ships an official split, use it. Otherwise group by
   scene/acquisition (and by location/date if needed), generate once with a
   fixed seed and commit the ID lists to `data/splits/`.
5. Normalisation statistics are computed on the training split only.

## Phase 1 workflow (per dataset)

1. **Acquire** the dataset from its official source. Unpack it unchanged into
   `data/raw/<dataset>/`. Record the source URL, version, download date and
   licence in this file.
2. **Inspect** what is on disk:
   ```bash
   python scripts/inspect_dataset.py data/raw/<dataset> --name <dataset> --duplicates
   ```
   This writes `docs/dataset_reports/<dataset>.md`, which lists file types, folder
   layout, image shapes/dtypes/CRS, the value sets of label rasters, the
   structure of annotation files and any exact duplicate files. It reports
   facts only.
3. **Document the format** in the report: map each observed value or colour to
   its class using the official documentation, note the annotation type
   (mask / bbox / image label), and say where the scene/acquisition ID can be
   found (for `group_id`).
4. **Write the reader** in `src/oilspill/data/readers/<dataset>.py`. It subclasses
   `DatasetReader`, uses `@register_reader`, and emits a manifest CSV to
   `data/interim/<dataset>/manifest.csv`.
5. **Split**:
   ```bash
   python scripts/make_splits.py --manifest data/interim/<dataset>/manifest.csv --dataset <dataset>
   ```
   Commit the resulting `data/splits/<dataset>_seed<seed>.json`.

## Manifest schema

Columns: `sample_id`, `image_path`, `annotation_path`, `annotation_type`
(`mask`/`bbox`/`image_label`), `group_id`, `label`, `official_split`.
See `src/oilspill/data/manifest.py` for the full definition.

`group_id` is the main defence against leakage. It must identify the source
scene/acquisition, so every tile or crop from one scene shares it. If a dataset
gives no such information, the manifest validator warns, and the dataset
report must say why splitting is still safe (or what proxy was used).

## Split guarantees (`src/oilspill/data/splits.py`)

- Assignment happens by group. No group, and no sample, appears in two splits
  (checked on every create and load).
- Results are deterministic for a given manifest and seed, whatever the row order.
- An official test split is kept exactly as published. If there is no official
  validation split, one is carved from the official train split by group.
- Optional label stratification (`stratify_by_label`) for image-label data
  such as oil vs. look-alike.
- Split files store the seed, strategy, a manifest SHA-256 and per-split counts.
  Loading a split against a changed manifest fails, and existing split files are
  never overwritten without `--force`.
