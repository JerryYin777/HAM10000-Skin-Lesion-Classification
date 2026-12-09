"""E1 baselines (Section 3.4): majority class, classical ML on hand-crafted features
(HSV color histograms + LBP texture + metadata) and a metadata-only MLP."""
from __future__ import annotations

import json
import os
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F
from skimage.color import rgb2hsv
from skimage.feature import local_binary_pattern
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import dataset as D
import utils as M
from model import MetaOnlyNet

# ---------------------------------------------------------------- hand-crafted features
HSV_BINS = 16


def _features(img):
    """82-d descriptor of one 144x144 uint8 RGB image."""
    f = []
    hsv = rgb2hsv(img)
    for c in range(3):                                      # 3 x 16 HSV histograms
        h, _ = np.histogram(hsv[..., c], bins=HSV_BINS, range=(0, 1))
        f.append(h / h.sum())
    rgb = img.reshape(-1, 3).astype(np.float32) / 255.0     # mean / std per channel
    f.append(rgb.mean(0))
    f.append(rgb.std(0))
    gray = (0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]).astype(np.uint8)
    for P, R in ((8, 1), (16, 2)):                          # uniform LBP histograms (10 + 18)
        lbp = local_binary_pattern(gray, P, R, method="uniform")
        h, _ = np.histogram(lbp, bins=P + 2, range=(0, P + 2))
        f.append(h / h.sum())
    return np.concatenate(f).astype(np.float32)


def _feat_chunk(arr):
    return np.stack([_features(a) for a in arr])


def extract_features(images: np.ndarray, workers=None):
    workers = workers or max(1, os.cpu_count() or 2)
    if workers == 1 or os.name == "nt":          # Windows spawn + large pickles can stall; Colab = fork
        return _feat_chunk(images)
    chunks = [c for c in np.array_split(np.arange(len(images)), workers * 4) if len(c)]
    with Pool(workers) as p:
        out = p.map(_feat_chunk, [images[c] for c in chunks])
    return np.concatenate(out)


# ---------------------------------------------------------------- classical models
def _lgbm(**kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(class_weight="balanced", verbose=-1, n_jobs=os.cpu_count(), **kw)


GRIDS = {
    "logreg": [dict(C=c) for c in (0.01, 0.1, 1.0, 10.0)],
    "rf": [dict(min_samples_leaf=l, max_features=mf) for l in (1, 3) for mf in ("sqrt", 0.3)],
    "lgbm": [dict(n_estimators=n, learning_rate=0.05, num_leaves=nl) for n in (300, 800) for nl in (15, 31)],
}


def _make(name, hp, seed=0):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=5000, **hp))
    if name == "rf":
        return RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                      n_jobs=-1, random_state=seed, **hp)
    if name == "lgbm":
        return _lgbm(random_state=seed, **hp)
    raise ValueError(name)


def fit_select(name, Xtr, ytr, Xva, yva):
    """Grid-search hyper-parameters on the validation BMA (test never used)."""
    best = None
    for hp in GRIDS[name]:
        m = _make(name, hp).fit(Xtr, ytr)
        s = M.bma(yva, m.predict(Xva))
        if best is None or s > best[0]:
            best = (s, hp, m)
    return best


# ---------------------------------------------------------------- metadata-only MLP
def train_meta_mlp(Xtr, ytr, Xva, yva, loss="ce", seed=0, epochs=60, lr=1e-3, bs=256, device="cpu",
                   counts=None):
    torch.manual_seed(seed)
    dev = torch.device(device)
    net = MetaOnlyNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    Xt, yt = torch.as_tensor(Xtr, device=dev), torch.as_tensor(ytr, device=dev)
    Xv = torch.as_tensor(Xva, device=dev)
    log_prior = torch.log(torch.as_tensor(counts / counts.sum(), dtype=torch.float32, device=dev))
    best = (-1, None, 0)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt) - bs + 1, bs):
            b = perm[i:i + bs]
            logits = net(Xt[b])
            if loss == "la":
                logits = logits + log_prior
            l = F.cross_entropy(logits, yt[b])
            opt.zero_grad()
            l.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            s = M.bma(yva, net(Xv).argmax(1).cpu().numpy())
        if s > best[0]:
            best = (s, {k: v.clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    net.eval()
    return net, best[0], best[2]


# ---------------------------------------------------------------- driver
def run_baselines(device=None, workers=None):
    """Runs every E1 baseline; writes results/baselines.json."""
    t0 = time.time()
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    df, ext = D.load_metadata(), D.load_external()
    import pandas as pd
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    tr, va, te = (np.where(sp == k)[0] for k in ("train", "val", "test"))
    y, ye = df["y"].to_numpy(), ext["y"].to_numpy()
    meta, _, stats = D.encode_metadata(df, sp == "train")
    meta_e, _, _ = D.encode_metadata(ext, np.zeros(len(ext), bool), ref_stats=stats)

    feats = {}
    for variant in ("raw", "cc"):
        f_h = extract_features(D.load_cache("ham", variant, 144), workers)
        f_e = extract_features(D.load_cache("ext", variant, 144), workers)
        feats[variant] = (f_h, f_e)
    print(f"[E1] features extracted in {time.time()-t0:.0f}s, dim={feats['raw'][0].shape[1]}")

    def evaluate(model_pred_proba, Xh, Xe):
        pt = model_pred_proba(Xh[te])
        pe = model_pred_proba(Xe)
        return M.compute_metrics(y[te], pt), M.compute_metrics(ye, pe)

    out = {}
    # majority class
    prior = np.bincount(y[tr], minlength=C.NUM_CLASSES)
    maj = np.zeros(C.NUM_CLASSES)
    maj[prior.argmax()] = 1.0
    out["majority"] = dict(test=M.compute_metrics(y[te], np.tile(maj, (len(te), 1))),
                           ext=M.compute_metrics(ye, np.tile(maj, (len(ye), 1))))

    feature_sets = {
        "img": lambda v: (feats[v][0], feats[v][1]),
        "img+meta": lambda v: (np.hstack([feats[v][0], meta]), np.hstack([feats[v][1], meta_e])),
    }
    for fs_name, fs in feature_sets.items():
        for variant in ("raw", "cc"):
            Xh, Xe = fs(variant)
            for name in ("logreg", "rf", "lgbm"):
                t1 = time.time()
                s, hp, m = fit_select(name, Xh[tr], y[tr], Xh[va], y[va])
                tm, em = evaluate(m.predict_proba, Xh, Xe)
                key = f"{name}|{fs_name}|{variant}"
                out[key] = dict(val_bma=s, hp=hp, test=tm, ext=em, seconds=time.time() - t1)
                print(f"[E1] {key:28s} val {s:.3f} test {tm['bma']:.3f} ext {em['bma']:.3f} "
                      f"({time.time()-t1:.0f}s)")
    # metadata only: logistic regression + LightGBM + MLP (3 seeds, CE and LA)
    for name in ("logreg", "lgbm"):
        s, hp, m = fit_select(name, meta[tr], y[tr], meta[va], y[va])
        tm, em = evaluate(m.predict_proba, meta, meta_e)
        out[f"{name}|meta|-"] = dict(val_bma=s, hp=hp, test=tm, ext=em)
        print(f"[E1] {name}|meta: val {s:.3f} test {tm['bma']:.3f}")
    for loss in ("ce", "la"):
        res = []
        for seed in C.MAIN_SEEDS:
            net, s, ep = train_meta_mlp(meta[tr], y[tr], meta[va], y[va], loss=loss, seed=seed,
                                        device=dev, counts=prior)
            with torch.no_grad():
                f = lambda X: F.softmax(net(torch.as_tensor(X, device=dev)), 1).cpu().numpy()
                tm, em = evaluate(f, meta, meta_e)
            res.append(dict(seed=seed, val_bma=s, best_epoch=ep, test=tm, ext=em))
        out[f"meta_mlp|{loss}"] = dict(runs=res,
                                       test_bma_mean=float(np.mean([r["test"]["bma"] for r in res])),
                                       test_bma_std=float(np.std([r["test"]["bma"] for r in res], ddof=1)))
        print(f"[E1] meta-only MLP ({loss}): test BMA {out[f'meta_mlp|{loss}']['test_bma_mean']:.3f}"
              f" ± {out[f'meta_mlp|{loss}']['test_bma_std']:.3f}")
    out["_seconds"] = time.time() - t0
    (C.RESULTS / "baselines.json").write_text(json.dumps(out))
    print(f"[E1] done in {out['_seconds']:.0f}s")
    return out
