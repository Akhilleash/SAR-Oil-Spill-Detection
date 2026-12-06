# Dataset report: DARTIS

Facts about the DARTIS files as they sit on Google Drive. Sources:

- **Download and archive listing (2026-12-06):** hashes and the listing of the
  ZIP (read without extracting).
- **Inspection job:** `inspect_dataset-20261206T073137Z-d1c6a5`
  ([issue #9](https://github.com/Akhilleash/SAR-Oil-Spill-Detection/issues/9)).
  It ran at commit `119c511` with `configs/inspect/dartis.yaml` on a Colab
  Tesla T4, succeeded on attempt 1 in 2.8 min, and wrote its full output to
  `MyDrive/oilspill/runs/inspect_dataset-20261206T073137Z-d1c6a5/attempts/1/outputs/inspection.md`.
  The tables below are copied from that report and from the job's metrics.

Class meanings come from the publisher's documentation (see
[../datasets.md](../datasets.md#dartis)), not from the files.

## Provenance

| File | Bytes | SHA-256 |
|---|---|---|
| `DARTIS_2019_allfiles.zip` (PANGAEA "ZIP", all files) | 502,718,219 | `62522174af63177d825903fe2137997ab56cf66da9b08571bab9d5a4d31d7b83` |
| `DARTIS_2019.tab` (tab-delimited data table, UTF-8) | 2,411,266 | `bf88895370b69aef624dad6bb49d166274663a9842df87541cdc2297a96a6da8` |

- **Downloaded:** 2026-12-06 from PANGAEA,
  [doi:10.1594/PANGAEA.980773](https://doi.org/10.1594/PANGAEA.980773).
  Licence: CC BY 4.0.
- **ZIP integrity:** the CRC check passed. It holds 5020 entries with no
  folders and no unsafe paths.
- **Upload:** the ZIP was extracted unchanged, and its 5020 files plus the
  `.tab` were uploaded to `MyDrive/oilspill/datasets/dartis/`. The ZIP itself
  stays off Drive.

## Files

- 5021 files, 503,926,748 bytes, all in one folder (no subfolders).
- 0 groups of byte-identical images.

| Prefix | Meaning (from the documentation) | Files by extension |
|---|---|---|
| `ow` | oil set, water | .jpg: 990, .xml: 990 |
| `oc` | oil set, coast | .jpg: 375, .xml: 375 |
| `nw` | no-oil set, water | .jpg: 1939 |
| `nc` | no-oil set, coast | .jpg: 351 |
| (none) | data table | .tab: 1 |

- **Oil patches:** 990 + 375 = 1365. **No-oil patches:** 1939 + 351 = 2290.
  Both match the publisher's counts.
- **Filenames:** oil files are named `ow-0001.jpg`. No-oil files also carry
  the cluster tag, for example `nc-0001-00-000001.jpg`.

## Annotations (every XML file checked)

- **Files:** 1365 XML files, all Pascal VOC (root element `<annotation>`),
  none unreadable.
- **Pairing:** they exist only for `ow` and `oc`, one per oil JPG. **All 2290
  no-oil JPGs have no XML.** The no-oil (look-alike) set carries no object
  annotation, only its subset.
- **Objects:** 3225, every one with class name `oil`.
- **Boxes:** every coordinate is an integer. None are inverted, have missing
  values, or extend outside the XML's `<size>`.
- **Objects per file:**

  | Objects | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 24 |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | Files | 641 | 317 | 170 | 92 | 48 | 29 | 21 | 11 | 9 | 11 | 5 | 1 | 2 | 2 | 1 | 3 | 2 |

- **Patch size in `<size>`:** 1291 patches are 640×640, and 74 have other
  sizes. The report lists only the 32 most common sizes, which cover 1325
  patches. The 31 non-640 sizes listed are all square, from 657×657 to
  3164×3164, each used by one or two patches. The sizes of the remaining 40
  patches aren't listed.

### Finding: `<filename>` keeps the original patch name (all 1365 files)

Each XML's `<filename>` field holds the patch name from generation time, not
the file's own name. Examples from the report:

| XML file | `<filename>` |
|---|---|
| `oc-0001.xml` | `S1_20190101_034235_034350_VV_0.jpg` |
| `oc-0002.xml` | `S1_20190101_034235_034350_VV_4.jpg` |
| `oc-0004.xml` | `S1_20190104_155638_155818_VV_0.jpg` |

This matches the data paper: the publisher renamed files to tags and left the
annotations as they were. **Consequences:**
- Pair an annotation with its image by file stem (`ow-0001.xml` ↔
  `ow-0001.jpg`), never by `<filename>`.
- `<filename>` is not a unique ID: the paper notes that patch names can repeat
  between the oil and no-oil sets.
- The files and the field are kept unchanged.

## Images (sampled)

Five JPGs per prefix were sampled with seed 0. Every sample shown in the
report has:
- one band, `uint8`, maximum 255 (minimum 0 or 2), size 640×640;
- no CRS and an identity transform: **not georeferenced**. Patch and object
  locations (WGS84 corners) are only in the `.tab` table.

## Not yet checked

- **Image size:** whether `<size>` matches the actual image size for the 74
  non-640 patches. The sampled JPGs were all 640×640, and the sizes of 40 of
  those patches aren't listed in the report.
- **The `.tab` table:** its columns and the Sentinel-1 product IDs. These give
  the scene grouping needed for leakage-free splits.
- **XML text:** the exact text of a sampled annotation file (fields other than
  those summarised above).

These are for the DARTIS reader, which builds the per-image index from the
files and the table, using `group_id` = Sentinel-1 product.
