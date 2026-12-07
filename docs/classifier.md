# Oil / no-oil patch classifier (ResNet-50, DARTIS)

Stage 2 of the pipeline: given a SAR image patch, decide whether it shows an
oil slick (`oil`) or a look-alike / clean sea (`no_oil`).

## Data

- **Source:** DARTIS (PANGAEA, CC BY 4.0), 3655 Sentinel-1 patches. See
  [dataset_reports/dartis.md](dataset_reports/dartis.md).
- **Labels:** patch level. `oil` = 1 for the 1365 oil-set patches, `no_oil` = 0
  for the 2290 no-oil patches. The oil bounding boxes are not used: this model
  classifies whole patches and never treats boxes as masks.
- **Split:** the committed `data/splits/dartis_seed42.json`, grouped by
  Sentinel-1 pass so no pass is in two splits:

  | Split | Patches | no_oil | oil |
  |---|---|---|---|
  | train | 2554 | 1607 | 947 |
  | val | 546 | 334 | 212 |
  | test | 555 | 349 | 206 |

  Before training, the reader re-reads the files and the manifest fingerprint
  must equal the split file's, so the model always sees exactly these patches.
  Training uses train and val only; test is used once, for the final report.

## Preprocessing (`src/oilspill/data/patches.py`)

1. Read the JPG as one 8-bit band.
2. Resize to 320 × 320 (patches are 640 × 640; 74 are larger, square).
3. Training only: random horizontal/vertical flips and 90° rotations.
4. Copy the band into 3 channels and normalise with the ImageNet mean/std
   expected by the pretrained weights.

Validation, test and prediction use steps 1, 2 and 4 only (no randomness).

## Model and training (`src/oilspill/training/classifier.py`)

- torchvision ResNet-50 with ImageNet weights (`IMAGENET1K_V2`); the final
  1000-class layer is replaced by a 2-class layer. All layers are fine-tuned.
- Cross-entropy loss, AdamW (lr 1e-4, weight decay 1e-4), cosine LR decay,
  batch 32, mixed precision on GPU, seed 42.
- Validated after every epoch. The best epoch by **validation macro F1** is
  saved as `best_model.pt`; training stops after 5 epochs without improvement
  or at 20 epochs. Checkpoints after every epoch allow resuming.
- Settings: [`configs/experiment/dartis_resnet50.yaml`](../configs/experiment/dartis_resnet50.yaml).

## Running

On Colab (T4 GPU): open
[`notebooks/colab/train_dartis_resnet50.ipynb`](../notebooks/colab/train_dartis_resnet50.ipynb)
and run all cells. It smoke-tests, trains, evaluates on test and saves
everything to `MyDrive/oilspill/runs/dartis_resnet50_seed42/`.

Locally (any machine with the dataset):

```bash
uv run python scripts/train_classifier.py --dataset-dir <DARTIS folder> --out-dir <run folder>
uv run python scripts/evaluate_classifier.py --dataset-dir <DARTIS folder> --run-dir <run folder> --split test
uv run python scripts/predict_image.py --model <run folder>/best_model.pt patch.jpg
```

`predict_image.py` prints the predicted class, its confidence and both class
probabilities.

### Sorting many images: website and command line

Both use the trained `best_model.pt` (never committed) and only **copy** images;
the originals are never changed.

**Website** (`scripts/demo_app.py`, FastAPI, runs on your own PC):

```bash
uv run --extra cpu --extra backend python scripts/demo_app.py --model <run folder>/best_model.pt
```

The page (`scripts/demo_page.html`) opens with an explanation of the project
(why oil spills matter, why SAR, how the model works) and a model card. Every
number on it comes from the server: dataset counts from
`data/splits/dartis_seed42.json`, scores from the model file. Two optional flags
add more:

- `--metrics <run folder>/metrics_test.json` shows the real test scores written
  by `evaluate_classifier.py`. They are ignored, with a warning, if the file was
  written for a different model (epoch or commit). Without it the page shows
  the validation macro F1 stored in the model file, labelled as validation.
- `--gallery <folder>` shows the images in a `sort_folder.py` output folder
  under *Oil detected* and *No oil detected*, with their confidence and heatmaps.
  Only files inside that folder can be read.

Open http://127.0.0.1:8000 (or the `--port` you chose), then choose images, choose a folder or drag files
and folders onto the page. Every image is classified; the page shows tabs for
*Oil detected*, *No oil* and *Errors* (files that are not readable images),
and for each oil result a heatmap with the marked regions. *Download sorted
ZIP* gives `oil/`, `no_oil/`, `unreadable/`, `heatmaps/` and `results.csv`;
*Download results (CSV)* gives the table only. Images are sent only to the
local server.

**Command line** (`scripts/sort_folder.py`), the same for large folders:

```bash
uv run --extra cpu python scripts/sort_folder.py --model <run folder>/best_model.pt --input <folder> --output <new empty folder>
```

It copies each image to `<output>/oil/...` or `<output>/no_oil/...` (keeping
subfolders), writes heatmaps for oil images to `<output>/heatmaps/` and writes
`results.csv` (file, class, confidence, P(oil), marked regions as
`xmin ymin xmax ymax; ...`). It refuses an output folder that is inside the
input folder or not empty.

## Where the model saw oil: Grad-CAM (`src/oilspill/inference/gradcam.py`)

The classifier was trained only on whole-patch labels, so it cannot draw a
slick's outline. To show *where* it found evidence for oil we use Grad-CAM:
the `oil` score is back-propagated to the last ResNet-50 feature maps
(`layer4`, 10 x 10 cells for a 320 px patch); each map is weighted by its
average gradient, the weighted sum's positive part is the heatmap, and it is
scaled up to the image. Every connected region with heat >= 0.5 x the maximum
is marked with a yellow rectangle (thickest = hottest).

Because Grad-CAM attaches a temporary hook to the shared model, a lock makes
it run one image at a time; without it, two uploads processed together in
the website got each other's boxes.

**How good is the marking?** `scripts/evaluate_gradcam.py` compares it with
the oil boxes published with DARTIS (Pascal VOC), which were never used in
training. Validation split, run 1 model (epoch 11), all 212 oil patches:

| Measure | Value |
|---|---|
| Hottest point inside a published oil box (pointing game) | 0.283 |
| Same, for a randomly placed point (share of area covered by boxes) | 0.042 |
| Share of the heatmap's heat inside oil boxes | 0.208 |
| Patches where at least one marked region overlaps an oil box | 0.981 |
| Published oil boxes overlapped by a marked region (recall) | 0.618 |
| Marked regions that overlap an oil box (precision) | 0.918 |
| Marked regions per patch | 1.38 |

So the marked regions almost always touch real oil (92 % of them do) and
cover about 6 in 10 of the published oil boxes, but they are coarse: the
hottest point lands on oil only 28 % of the time (about 7x chance) and the
rectangles are larger or smaller than the slicks. Treat them as a hint of
where to look, not as an outline or a measured location. "Overlap" means any
shared area, which is a lenient test. The test split was not used for this.

To reproduce:

```bash
uv run --extra cpu python scripts/evaluate_gradcam.py --dataset-dir <DARTIS folder> --model <run folder>/best_model.pt --split val --out-dir <folder>
```

## Results (Colab Tesla T4, 2026-12-06)

One training run, seed 42, code at commit `8a7386c`. All numbers below were
printed by `scripts/train_classifier.py` and `scripts/evaluate_classifier.py`
in that run; the outputs are in `MyDrive/oilspill/runs/dartis_resnet50_seed42/`
(`history.json`, `metrics_test.json`, `metrics_val.json`,
`confusion_matrix_test.png`, `predictions_test.csv`).

**Training.** Early stopping ended the run after 16 of 20 epochs (about 31 s
per epoch, at most 3.1 GiB of GPU memory). The best validation epoch was
**11** (validation macro F1 0.952, validation loss 0.138), and that model was
used for everything below. Training accuracy reached 0.99, about 4 points
above validation, so the model fits the training set more closely than new
data, as expected for 2554 training patches.

| Epoch | Train loss | Val loss | Val acc | Val macro F1 |
|---|---|---|---|---|
| 1 | 0.373 | 0.246 | 0.901 | 0.895 |
| 3 | 0.136 | 0.169 | 0.947 | 0.944 |
| 6 | 0.071 | 0.157 | 0.949 | 0.946 |
| 9 | 0.041 | 0.146 | 0.951 | 0.948 |
| **11** | **0.030** | **0.138** | **0.954** | **0.952** |
| 16 | 0.013 | 0.159 | 0.954 | 0.952 |

**Test split** (555 patches from 84 Sentinel-1 datatakes never seen in training or
model selection; evaluated once, after training):

| Metric | Value |
|---|---|
| Accuracy | **0.959** (532 / 555; 95% Wilson interval 0.939 – 0.972) |
| Macro F1 | 0.956 |
| ROC-AUC (oil) | 0.991 |

| Class | Precision | Recall | F1 | Patches |
|---|---|---|---|---|
| no_oil | 0.966 | 0.968 | 0.967 | 349 |
| oil | 0.946 | 0.942 | 0.944 | 206 |

Confusion matrix (rows: true, columns: predicted):

| | pred no_oil | pred oil |
|---|---|---|
| **no_oil** | 338 | 11 (false alarms) |
| **oil** | 12 (missed slicks) | 194 |

Validation (546 patches, used for choosing the epoch, so slightly optimistic):
accuracy 0.954, macro F1 0.952, ROC-AUC 0.991; oil precision 0.927, recall
0.958.

**What this means.** On held-out Sentinel-1 passes, about 1 in 17 oil patches
is missed (recall 0.942) and about 1 in 32 look-alike / clean patches is
flagged as oil (3.2 % false-alarm rate). Test and validation agree within
about half a point, which suggests the epoch choice did not overfit
validation. With 206 oil test patches the uncertainty is a few points (95%
interval for oil recall 0.901 – 0.966), and this is a single run with one seed.

The two example predictions printed at the end of the notebook run
(`ow-0001`, `nw-0001-00-000001`) were training patches, so they only show
that prediction works, not how well. The notebook now uses test patches.

## Limitations

- A prediction is a model classification of an image patch, not a confirmed
  oil spill.
- DARTIS covers the Eastern Mediterranean in 2019; performance elsewhere is
  unknown.
- The classifier sees one patch; it does not locate the slick within it.
  The Grad-CAM regions are a rough hint (see above), not a detection. Exact
  locations would need a detector trained on the DARTIS boxes.
- Patches were cut by the DARTIS authors; the model has not been tested on
  whole scenes or on patches cut by this project's own pipeline.
- Single run and seed: no measure of run-to-run variation yet.
