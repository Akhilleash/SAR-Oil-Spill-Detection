# Datasets

No dataset files are in this repository. This page records **how** each
dataset will be handled. Facts about each dataset's format are added only after
checking them against the official release and its documentation.

## DARTIS
- **Role:** oil vs. look-alike discrimination (Stage 2 classifier), and oil
  detection with bounding boxes. **Not usable for segmentation:** it has no
  pixel masks, and boxes are never turned into masks.
- **Status:** downloaded and on Drive (2026-12-06), and inspected. Facts about
  the files are in [dataset_reports/dartis.md](dataset_reports/dartis.md).
  The facts below come from the publisher's documentation (checked
  2026-12-06); the inspection agreed with every count.
- **Reader:** `src/oilspill/data/readers/dartis.py` (`DartisReader`). It
  produces one manifest row per patch:

  | Patches | `annotation_type` | `annotation_path` | `label` |
  |---|---|---|---|
  | `ow`, `oc` | `bbox` | the patch's XML | `oil` |
  | `nw`, `nc` | `image_label` | (none) | `no_oil` |

  - **No-oil patches** are image-level look-alikes, not "zero boxes". Using
    them as detection negatives must be an explicit choice.
  - **`group_id`** is the **Sentinel-1 datatake** (mission + datatake ID,
    e.g. `S1A_02D183`), read from the `.tab`. Not the product ID: one pass
    is delivered as several product slices, and some patches span two
    slices.
  - **Checks:** the reader cross-checks the files, the `.tab` and the XML,
    and stops with a list of mismatches instead of correcting anything.
  - **Run it** (read-only):
    `uv run python scripts/build_manifest.py --dataset dartis --root <folder>`
- **Splits:** `configs/data/splits_dartis.yaml` (seed 42, 70/15/15 by
  datatake, stratified by `oil`/`no_oil`, balanced by datatake size) gives
  `data/splits/dartis_seed42.json`. Per-split counts are in the
  [dataset report](dataset_reports/dartis.md#splits). No training yet.

### Source and licence
- **Dataset:** Yang, Y.-J. and Singha, S. (2025): *Oil slicks, look-alikes and
  other remarkable SAR signatures in Sentinel-1 imagery in the Eastern
  Mediterranean Sea in 2019.* PANGAEA, <https://doi.org/10.1594/PANGAEA.980773>
  (published 2025-12-02). "DARTIS" is the project that funded it
  (BMBF grant 03F0823B).
- **Data paper:** Yang, Singha, Goldman and Schütte (2025), *Earth Syst. Sci.
  Data* 17, 6807–6837, <https://doi.org/10.5194/essd-17-6807-2025>.
- **Licence:** CC BY 4.0. Cite both the dataset and the paper, and note that
  the images contain modified Copernicus Sentinel data (2019).
- **Authors' code:** `yi-jie-yang/dataset_DARTIS_2019` (Zenodo
  doi:10.5281/zenodo.17789853). The repository declares **no licence**, so its
  code is read for reference only, never copied here.

### Contents (as documented)
| Subset | Filename prefix | Patches | Annotation |
|---|---|---|---|
| oil / water | `ow-` | 1365 in the two oil subsets, with 3225 oil objects | Pascal VOC XML, bounding boxes, one class `oil` |
| oil / coast | `oc-` | (see above) | Pascal VOC XML, bounding boxes, one class `oil` |
| no-oil / water | `nw-` | 2290 in the two no-oil subsets | none; look-alikes or other phenomena, no oil |
| no-oil / coast | `nc-` | (see above) | none |

- **Images:** 8-bit JPG, normalised to 0–255, default 640×640 px (a few larger
  for big slicks). They are not georeferenced; corner coordinates (WGS84) are
  in the data table.
- **Layout:** no folders. Files are named by tag (`ow-0001.jpg`,
  `ow-0001.xml`); the subset is the prefix. `configs/inspect/dartis.yaml`
  samples per prefix for this reason.
- **Annotation `<filename>` field:** it holds the original patch name, not the
  file's name (all 1365 XML files). Pair annotations with images by file
  stem, never by `<filename>`.
- **Data table** (PANGAEA tab-delimited text, `DARTIS_2019.tab`):
  one row per oil object (oil set) or per patch (no-oil set). Columns include
  subset, JPG and XML file, tag, `patch_name`, product start and end time, the
  Sentinel-1 product ID(s), patch size, patch and object corner coordinates,
  and object pixel extents. Tags also carry the K-means cluster number for
  no-oil patches. The authors warn that a cluster is not a reliable label for
  the cause of a look-alike.
- **Labels:** oil objects are dark formations that two human interpreters
  agreed were oil. There is no ground truth, so some may be other chemical
  spills.
- **Splits:** there is no official split. The authors present the dataset
  mainly as a benchmark test set, and allow training on it.
- **Group ID for splits:** the Sentinel-1 product ID (or acquisition
  date/time) from the data table. Patches from one scene must stay in one
  split. A patch over two products lists both IDs.

### Acquisition (do once, by hand)
1. Create a free PANGAEA account and sign in. The bulk download requires it.
2. On the dataset page (HTML view), download **ZIP** (it saves as
   `DARTIS_2019_allfiles.zip`, with all JPG and XML files). Also download *the
   dataset as tab-delimited text* (UTF-8), which saves as `DARTIS_2019.tab`.
3. Check both SHA-256 values against the provenance table in
   [dataset_reports/dartis.md](dataset_reports/dartis.md)
   (`Get-FileHash <file> -Algorithm SHA256`).
4. Extract the ZIP without renaming or restructuring anything. Don't run the
   authors' `structure_dataset.py`, which renames files.
5. Upload the extracted files and the `.tab` unchanged into a Drive folder
   named exactly `dartis`: `MyDrive/oilspill/datasets/dartis/`. Windows
   extracts into `DARTIS_2019_allfiles` by default, and the worker won't find
   that name (this is why the first job, issue #8, failed). Never put the files
   in the repository.
6. Submit the inspection job:
   `uv run python scripts/submit_job.py --type inspect_dataset --dataset dartis --config configs/inspect/dartis.yaml`

**Recorded download (2026-12-06):** `DARTIS_2019_allfiles.zip` and
`DARTIS_2019.tab`. Sizes and SHA-256 are in the provenance table in
[dataset_reports/dartis.md](dataset_reports/dartis.md).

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
   `DatasetReader`, uses `@register_reader`, and is imported in
   `readers/__init__.py`. Build the manifest with
   ```bash
   python scripts/build_manifest.py --dataset <dataset> --root <dataset folder>
   ```
   which writes `data/interim/<dataset>/manifest.csv`.
5. **Split**:
   ```bash
   python scripts/make_splits.py --config configs/data/splits_<dataset>.yaml \
       --manifest data/interim/<dataset>/manifest.csv --dataset <dataset>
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
- Optional group-size balancing (`group_size_bands`, off by default): groups
  are put into that many size bands holding similar sample counts, and each
  band's samples (per label, if stratified) are spread by the target
  fractions. Without it the largest-first greedy assignment sends every large
  group to the biggest split. 0 or 1 gives exactly the unbanded assignment.
- Split files store the seed, strategy, a manifest SHA-256 and per-split counts.
  Loading a split against a changed manifest fails, and existing split files are
  never overwritten without `--force`.
