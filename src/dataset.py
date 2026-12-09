"""Data acquisition (Harvard Dataverse), lesion-grouped split, one-time preprocessing caches and
metadata encoding.

Everything here runs on the CPU once; training later reads only the uint8 caches.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

import config as C
from utils import shades_of_gray


# =============================================================== download
UA = "Mozilla/5.0 (ham-colab research download)"   # Dataverse answers 403 to Python's default UA


def _dataverse_file_ids():
    """{filename: (file id, expected byte size of what we download)} from the Dataverse API."""
    url = f"{C.DATAVERSE}/api/datasets/:persistentId/?persistentId={C.DATASET_DOI}"
    if shutil.which("curl"):
        out = subprocess.run(["curl", "-fsSL", "--retry", "5", "-A", UA, url], capture_output=True, check=True).stdout
        meta = json.loads(out)
    else:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=60) as r:
            meta = json.load(r)
    files = meta["data"]["latestVersion"]["files"]
    out = {}
    for f in files:
        d = f["dataFile"]
        size = d.get("originalFileSize") if d["filename"].endswith(".tab") else d.get("filesize")
        out[d["filename"]] = (d["id"], size)
    return out


def _download(url, dest: Path, expected_size=None):
    if dest.exists() and dest.stat().st_size > 0 and (expected_size is None or dest.stat().st_size == expected_size):
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if shutil.which("curl"):
        r = subprocess.run(["curl", "-fsSL", "--retry", "8", "--retry-delay", "10", "--retry-all-errors",
                            "-C", "-", "-A", UA, "-o", str(tmp), url], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"curl failed for {dest.name} (exit {r.returncode}): {r.stderr[-500:]}")
    else:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=600) as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst)
    got = tmp.stat().st_size
    if expected_size is not None and got != expected_size:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name}: got {got} bytes, expected {expected_size}")
    if dest.suffix == ".zip" and not zipfile.is_zipfile(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"{dest.name} is not a valid zip")
    tmp.rename(dest)
    return dest


def download_all(files=C.DATAVERSE_FILES):
    """Download HAM10000 + lesion masks + the labelled ISIC 2018 Task 3 test set
    from Harvard Dataverse (doi:10.7910/DVN/DBW86T), in parallel."""
    C.ensure_dirs()
    ids = _dataverse_file_ids()
    jobs = []
    for name in files:
        fid, size = ids[name]
        if name.endswith(".tab"):       # tabular files: ask for the original CSV
            url = f"{C.DATAVERSE}/api/access/datafile/{fid}?format=original"
            dest = C.RAW_DIR / name.replace(".tab", ".csv")
        else:
            url = f"{C.DATAVERSE}/api/access/datafile/{fid}"
            dest = C.RAW_DIR / name
        jobs.append((url, dest, size))
    t0 = time.time()
    with ThreadPoolExecutor(len(jobs)) as ex:
        list(ex.map(lambda j: _download(*j), jobs))
    sizes = {d.name: round(d.stat().st_size / 2**20, 1) for _, d, _ in jobs}
    print(f"downloaded {len(jobs)} files in {time.time()-t0:.0f}s (MB): {sizes}")
    return sizes


def _extract_flat(zpath: Path, out: Path, suffixes):
    """Extract only files with the given suffixes, dropping folder structure."""
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            base = os.path.basename(info.filename)
            if not base or base.startswith("._") or not base.lower().endswith(suffixes):
                continue
            target = out / base
            if not target.exists():
                with z.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            n += 1
    return n


def extract_all():
    t0 = time.time()
    n1 = _extract_flat(C.RAW_DIR / "HAM10000_images_part_1.zip", C.IMG_DIR, (".jpg",))
    n2 = _extract_flat(C.RAW_DIR / "HAM10000_images_part_2.zip", C.IMG_DIR, (".jpg",))
    n3 = _extract_flat(C.RAW_DIR / "ISIC2018_Task3_Test_Images.zip", C.TEST_IMG_DIR, (".jpg",))
    n4 = _extract_flat(C.RAW_DIR / "HAM10000_segmentations_lesion_tschandl.zip", C.MASK_DIR, (".png",))
    print(f"extracted {n1+n2} HAM images, {n3} ISIC-2018 test images, {n4} masks "
          f"in {time.time()-t0:.0f}s")
    # the official test zip holds 1,511 of the 1,512 labelled images (ISIC_0035068 is absent)
    assert n1 + n2 == 10015 and n3 >= 1500, (n1 + n2, n3)
    if n4 < 10015:
        print(f"WARNING: only {n4} lesion masks found; images without a mask are excluded from Grad-CAM metrics")
    return dict(ham_images=n1 + n2, test_images=n3, masks=n4)


# =============================================================== metadata
def _table(name, prefer_results=False):
    """Metadata tables live in raw/; a copy is kept in results/ so the analysis can be
    re-run locally from the downloaded results alone. The external-test table in
    results/ is the filtered one (only images that exist), so it is preferred."""
    raw, res = C.RAW_DIR / name, C.RESULTS / name
    if prefer_results and res.exists():
        return res
    return raw if raw.exists() else res


def load_metadata():
    """HAM10000 metadata in a fixed order (sorted by image_id) + label index."""
    df = pd.read_csv(_table("HAM10000_metadata.csv"))
    df = df.sort_values("image_id").reset_index(drop=True)
    df["y"] = df["dx"].map({c: i for i, c in enumerate(C.CLASSES)}).astype(int)
    for col in ("sex", "localization", "dataset", "dx_type"):
        df[col] = df[col].fillna("unknown")
    # one diagnosis per lesion (required for lesion-level stratification)
    assert df.groupby("lesion_id")["dx"].nunique().max() == 1
    return df


def load_external():
    """Official ISIC 2018 Task 3 test set (1,512 images, labels released 2023)."""
    df = pd.read_csv(_table("ISIC2018_Task3_Test_GroundTruth.csv", prefer_results=True))
    df = df.sort_values("image_id").reset_index(drop=True)
    df["y"] = df["dx"].map({c: i for i, c in enumerate(C.CLASSES)}).astype(int)
    # one row (ISIC_0035068) has NaN sex / site / dataset
    for col in ("sex", "localization", "dataset", "dx_type"):
        df[col] = df[col].fillna("unknown")
    return df


# =============================================================== splits
def make_grouped_split(df, seed=C.SPLIT_SEED):
    """70/15/15 lesion-grouped, class-stratified split.

    StratifiedGroupKFold with 20 folds (5% each): folds 0-2 -> test,
    3-5 -> val, rest -> train. No lesion_id appears in two sets."""
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
    fold = np.full(len(df), -1)
    for k, (_, te) in enumerate(sgkf.split(np.zeros(len(df)), df["y"], groups=df["lesion_id"])):
        fold[te] = k
    split = np.where(fold < 3, "test", np.where(fold < 6, "val", "train"))
    out = df[["image_id", "lesion_id", "dx"]].copy()
    out["split"] = split
    # sanity: no lesion crosses sets
    assert out.groupby("lesion_id")["split"].nunique().max() == 1
    return out


def make_random_split(df, seed=C.SPLIT_SEED):
    """Image-level stratified 70/15/15 split that IGNORES lesion_id (E3 leakage demo)."""
    idx = np.arange(len(df))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=df["y"], random_state=seed)
    va, te = train_test_split(rest, test_size=0.50, stratify=df["y"].values[rest], random_state=seed)
    split = np.empty(len(df), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    out = df[["image_id", "lesion_id", "dx"]].copy()
    out["split"] = split
    return out


def split_report(split_df):
    tab = pd.crosstab(split_df["dx"], split_df["split"])[["train", "val", "test"]]
    share = (tab / tab.sum()).round(4)
    lesions = split_df.groupby("split")["lesion_id"].nunique().to_dict()
    tr_les = set(split_df.loc[split_df.split == "train", "lesion_id"])
    te = split_df[split_df.split == "test"]
    leaked = te["lesion_id"].isin(tr_les).mean()
    return dict(counts=tab.to_dict(), share=share.to_dict(),
                n=split_df["split"].value_counts().to_dict(), lesions=lesions,
                test_images_with_lesion_in_train=float(leaked))


# =============================================================== preprocessing caches
_W = {}


def _init_worker(spec):
    _W.update(spec)
    _W["arrs"] = {k: np.load(v, mmap_mode="r+") for k, v in spec["files"].items()}


def _process(i_path):
    i, path, mpath = i_path
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32) / 255.0
    cc = Image.fromarray((shades_of_gray(arr) * 255.0 + 0.5).astype(np.uint8))
    for s in _W["sizes"]:
        _W["arrs"][f"raw_{s}"][i] = np.asarray(im.resize((s, s), Image.BILINEAR))
        _W["arrs"][f"cc_{s}"][i] = np.asarray(cc.resize((s, s), Image.BILINEAR))
        if mpath is not None and os.path.exists(mpath):
            m = Image.open(mpath).convert("L").resize((s, s), Image.NEAREST)
            _W["arrs"][f"mask_{s}"][i] = (np.asarray(m) > 127).astype(np.uint8)
        elif mpath is not None:                      # missing mask -> all-zero (excluded later)
            _W["arrs"][f"mask_{s}"][i] = 0
    return i


def build_caches(df, img_dir: Path, prefix: str, sizes=(144, 252), mask_dir: Path | None = None,
                 workers: int | None = None):
    """Resize every image once to SxS uint8 (raw + Shades-of-Gray copy, and lesion masks
    if available). Writes CACHE_DIR/{prefix}_{raw|cc|mask}_{S}.npy in `df` row order."""
    C.ensure_dirs()
    n = len(df)
    files = {}
    for s in sizes:
        kinds = ["raw", "cc"] + (["mask"] if mask_dir is not None else [])
        for k in kinds:
            f = C.CACHE_DIR / f"{prefix}_{k}_{s}.npy"
            shape = (n, s, s, 3) if k != "mask" else (n, s, s)
            if not (f.exists() and np.load(f, mmap_mode="r").shape == shape):
                np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=shape).flush()
            files[f"{k}_{s}"] = str(f)
    done_flag = C.CACHE_DIR / f"{prefix}_done.json"
    if done_flag.exists():
        print(f"[{prefix}] caches already built")
        return files
    items = []
    for i, iid in enumerate(df["image_id"]):
        mp = (mask_dir / f"{iid}_segmentation.png") if mask_dir is not None else None
        items.append((i, str(img_dir / f"{iid}.jpg"), str(mp) if mp is not None else None))
    workers = workers or max(1, (os.cpu_count() or 2))
    t0 = time.time()
    with Pool(workers, initializer=_init_worker, initargs=({"files": files, "sizes": sizes},)) as pool:
        for k, _ in enumerate(pool.imap_unordered(_process, items, chunksize=32)):
            if (k + 1) % 2000 == 0:
                print(f"  [{prefix}] {k+1}/{n} images ({time.time()-t0:.0f}s)")
    dt = time.time() - t0
    done_flag.write_text(json.dumps(dict(n=n, seconds=dt, sizes=list(sizes), workers=workers)))
    print(f"[{prefix}] cached {n} images x {len(files)} arrays in {dt:.0f}s with {workers} workers")
    return files


def load_cache(prefix, kind, size):
    return np.load(C.CACHE_DIR / f"{prefix}_{kind}_{size}.npy")


# =============================================================== metadata encoding
def encode_metadata(df, train_mask: np.ndarray, ref_stats: dict | None = None):
    """Encode (age, sex, site) into the 20-d vector of Section 4.2.

    age  -> [z-score with train statistics, missing flag]; missing ages get the
            training median.  sex / site -> one-hot incl. an "unknown" category.
    Returns (X, missing_vector, stats)."""
    age = df["age"].to_numpy(dtype=float)
    if ref_stats is None:
        tr = age[train_mask & ~np.isnan(age)]
        ref_stats = dict(mean=float(tr.mean()), std=float(tr.std()), median=float(np.median(tr)))
    miss = np.isnan(age)
    age_f = np.where(miss, ref_stats["median"], age)
    age_z = (age_f - ref_stats["mean"]) / ref_stats["std"]
    sex = df["sex"].where(df["sex"].isin(C.SEXES), "unknown")
    loc = df["localization"].where(df["localization"].isin(C.SITES), "unknown")
    sex_oh = (sex.to_numpy()[:, None] == np.array(C.SEXES)[None]).astype(np.float32)
    loc_oh = (loc.to_numpy()[:, None] == np.array(C.SITES)[None]).astype(np.float32)
    X = np.concatenate([age_z[:, None], miss[:, None], sex_oh, loc_oh], 1).astype(np.float32)
    missing = np.zeros(C.META_DIM, np.float32)
    missing[0] = (ref_stats["median"] - ref_stats["mean"]) / ref_stats["std"]
    missing[1] = 1.0
    missing[2 + C.SEXES.index("unknown")] = 1.0
    missing[2 + len(C.SEXES) + C.SITES.index("unknown")] = 1.0
    assert X.shape[1] == C.META_DIM
    return X, missing, ref_stats


# =============================================================== one-call preparation
def prepare_everything(workers=None):
    """Download, extract, split and cache. Idempotent."""
    C.ensure_dirs()
    download_all()
    extract_all()
    shutil.copy(C.RAW_DIR / "HAM10000_metadata.csv", C.RESULTS / "HAM10000_metadata.csv")
    gt = pd.read_csv(C.RAW_DIR / "ISIC2018_Task3_Test_GroundTruth.csv")
    have = {p.stem for p in C.TEST_IMG_DIR.glob("*.jpg")}
    dropped = gt.loc[~gt["image_id"].isin(have), "image_id"].tolist()
    if dropped:
        print("external test rows without an image in the official zip (dropped):", dropped)
    gt[gt["image_id"].isin(have)].to_csv(C.RESULTS / "ISIC2018_Task3_Test_GroundTruth.csv", index=False, lineterminator="\n")
    (C.RESULTS / "ext_dropped.json").write_text(json.dumps(dropped))
    df = load_metadata()
    ext = load_external()
    split = make_grouped_split(df)
    rsplit = make_random_split(df)
    split.to_csv(C.RESULTS / "split.csv", index=False, lineterminator="\n")
    rsplit.to_csv(C.RESULTS / "split_random.csv", index=False, lineterminator="\n")
    rep = dict(grouped=split_report(split), random=split_report(rsplit))
    (C.RESULTS / "split_report.json").write_text(json.dumps(rep, indent=1))
    print("grouped split sizes:", rep["grouped"]["n"], "| lesions:", rep["grouped"]["lesions"])
    print("random split: test images whose lesion is also in train =",
          f"{rep['random']['test_images_with_lesion_in_train']:.1%}")
    t0 = time.time()
    build_caches(df, C.IMG_DIR, "ham", sizes=tuple(C.CACHE_SIZES.values()), mask_dir=C.MASK_DIR,
                 workers=workers)
    build_caches(ext, C.TEST_IMG_DIR, "ext", sizes=tuple(C.CACHE_SIZES.values()), mask_dir=None,
                 workers=workers)
    prep_s = time.time() - t0
    (C.RESULTS / "preprocess_time.json").write_text(json.dumps(dict(seconds=prep_s)))
    return df, ext, split, rsplit
