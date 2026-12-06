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

## Results

Not trained yet. Test-split results will be copied here from
`metrics_test.json` after the Colab run.

## Limitations

- A prediction is a model classification of an image patch, not a confirmed
  oil spill.
- DARTIS covers the Eastern Mediterranean in 2019; performance elsewhere is
  unknown.
- The classifier sees one patch; it does not locate the slick within it.
