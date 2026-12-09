"""Helper functions: evaluation metrics and the lesion-level bootstrap, seeding, Shades-of-Gray color
constancy, temperature scaling and the image preprocessing used at inference time.

Metrics: balanced multi-class accuracy (BMA, the primary metric = mean per-class recall), accuracy, macro F1,
macro one-vs-rest AUROC, melanoma sensitivity / specificity, expected calibration error (ECE) and NLL.
"""
from __future__ import annotations

import random

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

import config as C

K = C.NUM_CLASSES


def confusion(y, pred, k=K):
    return np.bincount(y * k + pred, minlength=k * k).reshape(k, k)


def per_class_recall(y, pred, k=K):
    cm = confusion(y, pred, k)
    support = cm.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.diag(cm) / support
    return rec, support


def bma(y, pred, k=K):
    """Balanced multi-class accuracy = mean recall over classes present in y."""
    rec, sup = per_class_recall(y, pred, k)
    return float(np.nanmean(rec[sup > 0]))


def ece(probs, y, n_bins=15):
    """Expected calibration error of the top-1 prediction (equal-width bins)."""
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def reliability(probs, y, n_bins=15):
    conf = probs.max(1)
    correct = (probs.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        rows.append(dict(lo=float(lo), hi=float(hi), n=int(m.sum()),
                         conf=float(conf[m].mean()) if m.any() else None,
                         acc=float(correct[m].mean()) if m.any() else None))
    return rows


def compute_metrics(y, probs):
    """All test metrics for one set of predicted probabilities."""
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    rec, sup = per_class_recall(y, pred)
    cm = confusion(y, pred)
    with np.errstate(invalid="ignore", divide="ignore"):
        prec = np.diag(cm) / cm.sum(0)
    present = sup > 0
    # macro one-vs-rest AUROC (identical to sklearn's ovr/macro, without its sum-to-1 check)
    aucs = [roc_auc_score(y == k, probs[:, k]) for k in range(K) if 0 < sup[k] < len(y)]
    auroc = float(np.mean(aucs)) if aucs else float("nan")
    p = np.clip(probs[np.arange(len(y)), y], 1e-12, 1)
    mel_pred = pred == C.MEL
    out = dict(
        n=int(len(y)),
        acc=float((pred == y).mean()),
        bma=float(np.nanmean(rec[present])),
        macro_f1=float(f1_score(y, pred, average="macro", labels=np.where(present)[0], zero_division=0)),
        macro_auroc=float(auroc),
        mel_sens=float(rec[C.MEL]) if sup[C.MEL] > 0 else float("nan"),
        mel_spec=float((~mel_pred[y != C.MEL]).mean()),
        ece=ece(probs, y),
        nll=float(-np.log(p).mean()),
        recall={c: (float(rec[i]) if sup[i] > 0 else None) for i, c in enumerate(C.CLASSES)},
        precision={c: (float(prec[i]) if np.isfinite(prec[i]) else None) for i, c in enumerate(C.CLASSES)},
        support={c: int(sup[i]) for i, c in enumerate(C.CLASSES)},
        confusion=cm.tolist(),
    )
    return out


# ====================================================================== bootstrap
def lesion_bootstrap(groups, n_boot=C.N_BOOT, seed=0, y=None):
    """Resample LESIONS (not images) with replacement; returns a list of index arrays
    into the evaluation set. Shared across configs so comparisons are paired.

    If labels `y` are given, lesions are resampled within each class (each lesion has
    one diagnosis), so every resample keeps all classes and the same number of lesions
    per class; this avoids resamples that silently drop a rare class from BMA."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [[] for _ in range(len(uniq))]
    for i, g in enumerate(inv):
        members[g].append(i)
    members = [np.array(m) for m in members]
    if y is None:
        strata = [np.arange(len(uniq))]
    else:
        y = np.asarray(y)
        les_y = np.array([y[m[0]] for m in members])
        strata = [np.where(les_y == k)[0] for k in np.unique(les_y)]
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        pick = np.concatenate([st[rng.integers(0, len(st), len(st))] for st in strata])
        out.append(np.concatenate([members[j] for j in pick]))
    return out


def boot_p(d):
    """Two-sided bootstrap p-value for H0: delta = 0 with the add-one correction
    (with 1000 resamples the smallest resolvable p is about 0.002, never exactly 0)."""
    d = np.asarray(d)
    k = min((d <= 0).sum(), (d >= 0).sum())
    return float(min(1.0, 2 * (k + 1) / (len(d) + 1)))


def mel_recall(y, pred):
    m = y == C.MEL
    return float((pred[m] == C.MEL).mean()) if m.any() else float("nan")


def fast_bma(y, pred):
    cm = np.bincount(y * K + pred, minlength=K * K).reshape(K, K)
    sup = cm.sum(1)
    ok = sup > 0
    return float((np.diag(cm)[ok] / sup[ok]).mean())


def boot_stat(y, preds_list, boot_idx, fn=fast_bma):
    """Bootstrap distribution of the seed-averaged metric.

    preds_list: list (over seeds) of predicted-label arrays on the same test set."""
    y = np.asarray(y)
    vals = np.empty(len(boot_idx))
    for b, ix in enumerate(boot_idx):
        vals[b] = np.mean([fn(y[ix], p[ix]) for p in preds_list])
    return vals


def ci(vals, alpha=0.05):
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ====================================================================== reproducibility
def set_seed(seed):
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ====================================================================== color constancy (improvement C)
def shades_of_gray(img01: np.ndarray, p: int = C.SOG_P, eps: float = 1e-6) -> np.ndarray:
    """Shades-of-Gray color constancy (Finlayson & Trezzi 2004).

    e_c = (mean_i I_c(i)^p)^(1/p);  I'_c = I_c * e_bar / e_c,  e_bar = mean_c e_c.
    `img01` is float HxWx3 in [0, 1]."""
    e = np.power(np.mean(np.power(img01.astype(np.float64), p), axis=(0, 1)), 1.0 / p)
    out = img01 * (e.mean() / (e + eps))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


# ====================================================================== calibration
def softmax_logp(lp):
    """Row-wise softmax of log-probabilities / logits (numpy)."""
    z = lp - lp.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p_val, y_val):
    """Temperature T > 0 minimizing validation NLL of softmax(log p / T)."""
    from scipy.optimize import minimize_scalar
    lp = np.log(np.clip(p_val, 1e-12, 1))

    def nll(logt):
        z = lp / np.exp(logt)
        z = z - z.max(1, keepdims=True)
        lz = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lz[np.arange(len(y_val)), y_val].mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


# ====================================================================== inference preprocessing
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def list_images(inputs):
    """Expand files and folders into a sorted list of image paths."""
    from pathlib import Path
    out = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            out += sorted(q for q in p.iterdir() if q.suffix.lower() in IMG_EXTS)
        elif p.suffix.lower() in IMG_EXTS:
            out.append(p)
        else:
            raise FileNotFoundError(f"not an image or folder: {p}")
    return out


def preprocess_image(img, img_size=224, color_constancy=False):
    """Exactly the evaluation transform of training: resize the whole image to S x S (S = 252 for 224 px,
    144 for 128 px; bilinear), optional Shades-of-Gray, centre crop img_size, scale to [0, 1] and normalize
    with the ImageNet mean/std. `img` is a path or a PIL image; returns a float tensor (3, img_size, img_size)."""
    import torch
    from PIL import Image
    im = Image.open(img) if not isinstance(img, Image.Image) else img
    im = im.convert("RGB")
    if color_constancy:
        arr = np.asarray(im, dtype=np.float32) / 255.0
        im = Image.fromarray((shades_of_gray(arr) * 255.0 + 0.5).astype(np.uint8))
    S = C.CACHE_SIZES[img_size]
    a = np.asarray(im.resize((S, S), Image.BILINEAR))
    o = (S - img_size) // 2
    a = a[o:o + img_size, o:o + img_size]
    x = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float().div_(255.0)
    mean = torch.tensor(C.IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(C.IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def ensure_checkpoint(path=None):
    """Return the path of the final checkpoint, downloading it from the GitHub release when it is missing."""
    import sys
    from pathlib import Path
    path = Path(path or C.FINAL_CKPT)
    if path.exists():
        return path
    print(f"downloading the pre-trained model to {path}", flush=True)
    print(f"  from {C.FINAL_CKPT_URL}", flush=True)
    try:
        download_file(C.FINAL_CKPT_URL, path)
    except OSError as e:                      # includes urllib's URLError / HTTPError and timeouts
        path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)
        print(f"could not download the pre-trained model: {e}", file=sys.stderr)
        print(f"download it by hand from {C.FINAL_CKPT_URL}", file=sys.stderr)
        sys.exit(f"into {path} (see checkpoints/README.md)")
    return path


def download_file(url, dest, chunk=1 << 20):
    """Download `url` to `dest` (through a .part file), printing progress; returns dest."""
    import shutil
    import urllib.request
    from pathlib import Path
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "ham10000-demo"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            b = r.read(chunk)
            if not b:
                break
            f.write(b)
            done += len(b)
            if total:
                print(f"\r  {done / 2**20:6.1f} / {total / 2**20:.1f} MB", end="", flush=True)
    print()
    shutil.move(str(tmp), dest)
    return dest
