"""Synthetic stand-in for HAM10000 used by `python src/main.py smoke` (CPU, no download).

Takes the REAL metadata rows (subsampled to 70 lesions per class and 20 external images per class) and draws a
class- and source-dependent synthetic lesion for each, plus an elliptical lesion mask, so that every stage of
the pipeline (split, caches, baselines, training, statistics, figures, final model, prediction) can run in a
few minutes on a laptop."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

COL = {"akiec": (190, 90, 80), "bcc": (200, 120, 140), "bkl": (150, 110, 70), "df": (170, 120, 100),
       "mel": (60, 40, 30), "nv": (120, 80, 50), "vasc": (180, 40, 60)}
CAST = {"vidir_molemax": (1.0, 0.95, 0.9), "vidir_modern": (0.95, 1.0, 1.05), "rosendahl": (1.05, 0.95, 1.0),
        "vienna_dias": (0.9, 1.0, 0.95), "external": (1.0, 1.0, 1.0)}


def _fake(rng, row, img_path, mask_path=None):
    W, H = 600, 450
    cast = CAST.get(row["dataset"], (1.0, 1.0, 1.0))
    bg = np.array([225, 180, 160], float) * cast
    img = Image.new("RGB", (W, H), tuple(int(v) for v in np.clip(bg, 0, 255)))
    d = ImageDraw.Draw(img)
    rx, ry = rng.integers(60, 170), rng.integers(50, 140)
    cx, cy = W // 2 + rng.integers(-40, 40), H // 2 + rng.integers(-30, 30)
    col = np.array(COL[row["dx"]], float) * cast + rng.normal(0, 12, 3)
    d.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=tuple(int(v) for v in np.clip(col, 0, 255)))
    a = np.asarray(img).astype(float) + rng.normal(0, 8, (H, W, 3))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(img_path, quality=90)
    if mask_path is not None:
        m = Image.new("L", (W, H), 0)
        ImageDraw.Draw(m).ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=255)
        m.save(mask_path)


def make_fake_data(meta_dir, C, lesions_per_class=70, ext_per_class=20, seed=0):
    """Write raw/HAM10000_metadata.csv, raw/ISIC2018_Task3_Test_GroundTruth.csv, fake JPEGs and masks."""
    rng = np.random.default_rng(seed)
    ham = pd.read_csv(meta_dir / "HAM10000_metadata.csv")
    les = ham.drop_duplicates("lesion_id")
    keep = les.sample(frac=1, random_state=seed).groupby("dx").head(lesions_per_class)
    ham = ham[ham.lesion_id.isin(keep.lesion_id)]
    ham.to_csv(C.RAW_DIR / "HAM10000_metadata.csv", index=False, lineterminator="\n")
    ext = pd.read_csv(meta_dir / "ISIC2018_Task3_Test_GroundTruth.csv")
    ext = ext.sample(frac=1, random_state=seed).groupby("dx").head(ext_per_class)
    ext.to_csv(C.RAW_DIR / "ISIC2018_Task3_Test_GroundTruth.csv", index=False, lineterminator="\n")
    for _, r in ham.iterrows():
        _fake(rng, r, C.IMG_DIR / f"{r.image_id}.jpg", C.MASK_DIR / f"{r.image_id}_segmentation.png")
    for _, r in ext.iterrows():
        _fake(rng, r, C.TEST_IMG_DIR / f"{r.image_id}.jpg")
    print("fake data:", len(ham), "HAM images,", len(ext), "external images", flush=True)
