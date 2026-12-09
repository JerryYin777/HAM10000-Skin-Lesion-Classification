# Data

The images are **not** stored in this repository. Everything is downloaded from the public
Harvard Dataverse record of HAM10000 by

```bash
python src/main.py prepare        # about 3 GB, 5-15 minutes
```

| File (Harvard Dataverse, doi:10.7910/DVN/DBW86T) | What it is |
|---|---|
| `HAM10000_images_part_1.zip`, `HAM10000_images_part_2.zip` | 10,015 dermoscopic images (600 x 450 JPEG) |
| `HAM10000_metadata.tab` | diagnosis, how it was confirmed, age, sex, body site, source dataset, lesion id |
| `HAM10000_segmentations_lesion_tschandl.zip` | expert lesion masks (used only for the Grad-CAM and input-probe analyses) |
| `ISIC2018_Task3_Test_Images.zip`, `ISIC2018_Task3_Test_GroundTruth.tab` | the labelled ISIC 2018 Task 3 test set (1,511 images), used as an external test set |

Links: <https://doi.org/10.7910/DVN/DBW86T> (also mirrored on Kaggle as
"Skin Cancer MNIST: HAM10000", <https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000>).
License: CC BY-NC 4.0 (Tschandl, Rosendahl and Kittler, *Scientific Data* 5, 180161, 2018).

After `prepare` this folder contains:

```
data/
├── raw/              downloaded zips and the metadata tables (CSV)
├── images/           10,015 HAM10000 JPEGs
├── isic2018_test/    1,511 ISIC 2018 test JPEGs
├── masks/            10,015 lesion masks
└── cache/            uint8 .npy caches: every image resized once to 144 x 144 and 252 x 252,
                      raw and Shades-of-Gray color-constant copies (training reads only these)
```

The lesion-grouped 70/15/15 split is written to `results/split.csv` (seed 42; no lesion appears in two
sets; md5 `e9c2fa60b3af6705732d16976faf2684`). A different folder can be used with
`python src/main.py --data-dir <folder> ...` or the `HAM_ROOT` environment variable.
