"""Follow-up analyses requested in the proposal feedback (December 2026).

Feedback 1 (Yingjue Bian): "show which diagnoses improve the most, especially those with very few examples"
    -> per_class_gains(): per-diagnosis recall / precision / F1 effects of A, B and C with lesion-level
       bootstrap intervals, on the internal and external test sets and both pooled (CPU, from saved predictions).
Feedback 2 (Jimin Kim): "which features are the most relevant for diagnosis"
    GPU (Colab):
    -> train_models() + probe_all(): retrain the 128 px factorial with checkpoints, then perturb each model's
       input at test time: permute or blank out each metadata field (age, sex, site), and remove color
       (grayscale), fine texture (Gaussian blur), the surrounding skin (lesion only) or the lesion itself
       (context only, expert masks).
    -> drop_field_runs(): retrain the metadata models (010, 110) with one field removed in training and test.
    -> handcrafted_groups(): class-weighted logistic regression on hand-crafted feature groups
       (color, texture, metadata and their combinations), raw and color-constant images.
    CPU (local):
    -> meta_only_importance(): field importance in metadata-only models.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import config as C
import dataset as D
import utils as M

FB_DIR = C.RESULTS / "feedback"
PROBE_DIR = FB_DIR / "probes"
FIELDS = {"age": [0, 1], "sex": [2, 3, 4], "site": list(range(5, C.META_DIM))}
CODES = list(C.CONFIGS)
N_PERM = 5


def _dirs():
    for d in (FB_DIR, PROBE_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ====================================================================== metadata helpers
def drop_fields(meta, missing, fields):
    """Replace the columns of `fields` by their "missing" encoding (median age + flag, unknown sex / site)."""
    m = meta.clone()
    for f in fields:
        cols = FIELDS[f]
        m[:, cols] = missing[cols]
    return m


def register_drop_split(ctx, field, base="grouped"):
    """A pseudo-split identical to `base` whose metadata never contains `field` (train, val, test, external)."""
    name = f"{base}_no{field}"
    if name in ctx.meta:
        return name
    miss = ctx.meta_missing[base]
    ctx.idx[name], ctx.idx_np[name] = ctx.idx[base], ctx.idx_np[base]
    ctx.meta[name] = drop_fields(ctx.meta[base], miss, [field])
    ctx.ext_meta[name] = drop_fields(ctx.ext_meta[base], miss, [field])
    ctx.meta_missing[name] = miss
    ctx.meta_stats[name] = ctx.meta_stats[base]
    return name


# ====================================================================== image perturbations (uint8 NHWC)
def to_gray(X):
    w = torch.tensor([0.299, 0.587, 0.114], device=X.device)
    g = (X.float() * w).sum(-1, keepdim=True).round().clamp(0, 255).to(torch.uint8)
    return g.expand(-1, -1, -1, 3).contiguous()


def blur(X, sigma=2.0, chunk=256):
    r = int(np.ceil(3 * sigma))
    t = torch.arange(-r, r + 1, device=X.device, dtype=torch.float32)
    k1 = torch.exp(-t ** 2 / (2 * sigma ** 2))
    k1 = k1 / k1.sum()
    out = []
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk].permute(0, 3, 1, 2).float()
        x = F.pad(x, (r, r, r, r), mode="reflect")
        x = F.conv2d(x, k1.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
        x = F.conv2d(x, k1.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
        out.append(x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1))
    return torch.cat(out).contiguous()


def _dilate(mask, px):
    m = mask.float()[:, None]
    return (F.max_pool2d(m, 2 * px + 1, stride=1, padding=px)[:, 0] > 0)


def fill_region(X, region, ref):
    """Fill pixels where `region` is True with each image's mean color over `ref`."""
    Xf = X.float()
    w = ref.float()[..., None]
    mean = (Xf * w).sum((1, 2)) / w.sum((1, 2)).clamp_min(1)                 # N, 3
    out = torch.where(region[..., None], mean[:, None, None, :].expand_as(Xf), Xf)
    return out.round().clamp(0, 255).to(torch.uint8).contiguous()


def lesion_only(X, masks):
    return fill_region(X, ~masks, ~masks)


def context_only(X, masks, px=4):
    big = _dilate(masks, px)
    return fill_region(X, big, ~big)


# ====================================================================== evaluation helpers
def _labels(model, X, meta, crop):
    from train import predict
    idx = torch.arange(X.shape[0], device=X.device)
    return predict(model, X, idx, meta, crop).argmax(1).astype(np.int8)


def _summ(y, pred, age=None):
    cm = np.bincount(y * C.NUM_CLASSES + pred, minlength=C.NUM_CLASSES ** 2).reshape(C.NUM_CLASSES, C.NUM_CLASSES)
    sup = cm.sum(1)
    rec = np.where(sup > 0, np.diag(cm) / np.maximum(sup, 1), np.nan)
    out = dict(bma=float(np.nanmean(rec)), acc=float(np.trace(cm) / max(cm.sum(), 1)),
               recall={c: float(r) for c, r in zip(C.CLASSES, rec)})
    if age is not None:
        mel = y == C.MEL
        for name, sel in (("lt50", mel & (age < 50)), ("ge50", mel & (age >= 50))):
            out[f"mel_recall_{name}"] = float((pred[sel] == C.MEL).mean()) if sel.any() else float("nan")
    return out


def _mean_summ(ss):
    out = dict(bma=float(np.mean([s["bma"] for s in ss])), acc=float(np.mean([s["acc"] for s in ss])),
               recall={c: float(np.mean([s["recall"][c] for s in ss])) for c in C.CLASSES})
    for k in ("mel_recall_lt50", "mel_recall_ge50"):
        if k in ss[0]:
            out[k] = float(np.nanmean([s[k] for s in ss]))
    return out


# ====================================================================== GPU: retrain with checkpoints
def fb_specs(hp, seeds=None):
    from train import main_specs
    return main_specs(hp, seeds=seeds or C.MAIN_SEEDS, prefix="fb", group="fb", codes=CODES, save_model=True)


def train_models(ctx, hp):
    from train import run_many
    _dirs()
    recs, wall = run_many(fb_specs(hp), ctx)
    (FB_DIR / "fb_train_wall.json").write_text(json.dumps(dict(minutes=wall / 60, n=len(recs))))
    return wall


def probe_all(ctx, hp, crop=128):
    """Test-time perturbation probes for every fb_ model (needs its checkpoint)."""
    from train import load_model
    _dirs()
    kind = "grouped"
    te = ctx.idx_np[kind]["test"]
    te_t = ctx.idx[kind]["test"]
    y_te, y_ext = ctx.y_np[te], ctx.ext_y_np
    age_te = ctx.df["age"].to_numpy(dtype=float)[te]
    age_ext = ctx.ext["age"].to_numpy(dtype=float)
    masks_np = D.load_cache("ham", "mask", C.CACHE_SIZES[crop])[te] > 0
    valid = masks_np.reshape(len(te), -1).any(1)
    masks = torch.as_tensor(masks_np, device=ctx.dev)
    miss = ctx.meta_missing[kind]
    meta_te, meta_ext = ctx.meta[kind][te_t], ctx.ext_meta[kind]
    variants = {}
    t0 = time.time()
    for spec in fb_specs(hp):
        out_json = PROBE_DIR / f"{spec.name}.json"
        if out_json.exists():
            continue
        v = "cc" if spec.Cc else "raw"
        if v not in variants:                         # perturbed copies, built once per image variant
            Xh, Xe = ctx.images(v, crop)
            Xt = Xh[te_t].contiguous()
            variants[v] = dict(
                intact=(Xt, Xe), gray=(to_gray(Xt), to_gray(Xe)), blur=(blur(Xt), blur(Xe)),
                lesion_only=(lesion_only(Xt, masks), None), context_only=(context_only(Xt, masks), None))
        P = variants[v]
        model = load_model(spec, ctx.dev)
        m_te = meta_te if spec.B else None
        m_ext = meta_ext if spec.B else None
        res, labels = {}, {}

        def run(name, Xt_, Xe_, mt, me):
            pt = _labels(model, Xt_, mt, crop)
            labels[f"{name}|test"] = pt
            r = dict(test=_summ(y_te, pt, age_te), test_masked=_summ(y_te[valid], pt[valid]))
            if Xe_ is not None:
                pe = _labels(model, Xe_, me, crop)
                labels[f"{name}|ext"] = pe
                r["ext"] = _summ(y_ext, pe, age_ext)
            res[name] = r

        run("intact", *P["intact"], m_te, m_ext)
        run("gray", *P["gray"], m_te, m_ext)
        run("blur", *P["blur"], m_te, m_ext)
        run("lesion_only", *P["lesion_only"], m_te, m_ext)
        run("context_only", *P["context_only"], m_te, m_ext)
        if spec.B:
            run("meta_missing_all", *P["intact"], miss.expand_as(meta_te).contiguous(),
                miss.expand_as(meta_ext).contiguous())
            for f, cols in FIELDS.items():
                run(f"missing_{f}", *P["intact"], drop_fields(meta_te, miss, [f]), drop_fields(meta_ext, miss, [f]))
                perm_t, perm_e = [], []
                for k in range(N_PERM):
                    g = torch.Generator(device="cpu").manual_seed(1000 + k)
                    mt, me = meta_te.clone(), meta_ext.clone()
                    pi = torch.randperm(len(te), generator=g).to(ctx.dev)
                    pj = torch.randperm(len(y_ext), generator=g).to(ctx.dev)
                    mt[:, cols] = meta_te[pi][:, cols]
                    me[:, cols] = meta_ext[pj][:, cols]
                    pt, pe = _labels(model, P["intact"][0], mt, crop), _labels(model, P["intact"][1], me, crop)
                    if k == 0:
                        labels[f"perm_{f}|test"], labels[f"perm_{f}|ext"] = pt, pe
                    perm_t.append(_summ(y_te, pt, age_te))
                    perm_e.append(_summ(y_ext, pe, age_ext))
                res[f"perm_{f}"] = dict(test=_mean_summ(perm_t), ext=_mean_summ(perm_e))
        out = dict(name=spec.name, code=spec.code, seed=spec.seed, n_valid_masks=int(valid.sum()), probes=res)
        out_json.write_text(json.dumps(out))
        np.savez_compressed(PROBE_DIR / f"{spec.name}.npz", **labels)
        print(f"[probe {spec.name}] intact {res['intact']['test']['bma']:.4f} gray {res['gray']['test']['bma']:.4f} "
              f"blur {res['blur']['test']['bma']:.4f} lesion {res['lesion_only']['test_masked']['bma']:.4f} "
              f"context {res['context_only']['test_masked']['bma']:.4f}"
              + (f" | no-age {res['missing_age']['test']['bma']:.4f}" if spec.B else ""), flush=True)
        del model
        if ctx.dev.type == "cuda":
            torch.cuda.empty_cache()
    np.save(FB_DIR / "probe_valid_mask.npy", valid)
    print(f"probes done in {(time.time() - t0) / 60:.1f} min")


# ====================================================================== GPU: drop-one-field retraining
def drop_field_runs(ctx, hp, codes=("010", "110"), seeds=None):
    from train import RunSpec, run_many
    specs = []
    for f in FIELDS:
        split = register_drop_split(ctx, f)
        for code in codes:
            for s in seeds or C.MAIN_SEEDS:
                specs.append(RunSpec(name=f"fbdrop_{f}_{code}_s{s}", group="fbdrop", A=code[0] == "1", B=True,
                                     Cc=code[2] == "1", seed=s, lr=hp["lr"], epochs=hp["epochs"], split=split,
                                     extra=dict(dropped_field=f)))
    recs, wall = run_many(specs, ctx)
    _dirs()
    (FB_DIR / "fbdrop_wall.json").write_text(json.dumps(dict(minutes=wall / 60, n=len(recs))))
    return wall


# ====================================================================== CPU (Colab): hand-crafted feature groups
COLOR, TEXTURE = slice(0, 54), slice(54, 82)


def handcrafted_groups(ctx=None, workers=None):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .baselines import extract_features
    _dirs()
    df, ext = D.load_metadata(), D.load_external()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    tr, va, te = (np.where(sp == k)[0] for k in ("train", "val", "test"))
    y, ye = df["y"].to_numpy(), ext["y"].to_numpy()
    Mh, _, stats = D.encode_metadata(df, sp == "train")
    Me, _, _ = D.encode_metadata(ext, np.zeros(len(ext), bool), ref_stats=stats)
    out = {}
    for variant in ("raw", "cc"):
        t0 = time.time()
        Fh = extract_features(D.load_cache("ham", variant, 144), workers=workers)
        Fe = extract_features(D.load_cache("ext", variant, 144), workers=workers)
        print(f"[handcrafted {variant}] features in {time.time() - t0:.0f}s", flush=True)
        blocks = {"color": (Fh[:, COLOR], Fe[:, COLOR]), "texture": (Fh[:, TEXTURE], Fe[:, TEXTURE]),
                  "meta": (Mh, Me)}
        subsets = ["color", "texture", "meta", "color+texture", "color+meta", "texture+meta", "color+texture+meta"]
        res = {}
        for name in subsets:
            parts = name.split("+")
            Xh_ = np.concatenate([blocks[p][0] for p in parts], 1)
            Xe_ = np.concatenate([blocks[p][1] for p in parts], 1)
            best = None
            for c in (0.1, 1.0, 10.0):
                mdl = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=4000))
                mdl.fit(Xh_[tr], y[tr])
                vb = M.fast_bma(y[va], mdl.predict(Xh_[va]))
                if best is None or vb > best[0]:
                    best = (vb, c, mdl)
            vb, c, mdl = best
            pt, pe = mdl.predict(Xh_[te]), mdl.predict(Xe_)
            r = dict(C=c, val_bma=float(vb), test=_summ(y[te], pt), ext=_summ(ye, pe), n_features=int(Xh_.shape[1]))
            if name == "color+texture+meta":          # group permutation importance on the full model
                widths = [blocks[p][0].shape[1] for p in parts]
                offs = np.cumsum([0] + widths)
                rng = np.random.default_rng(0)
                imp = {}
                for p, a, b in zip(parts, offs[:-1], offs[1:]):
                    drops_t, drops_e = [], []
                    for _ in range(N_PERM):
                        Xt_p, Xe_p = Xh_[te].copy(), Xe_.copy()
                        Xt_p[:, a:b] = Xt_p[rng.permutation(len(te))][:, a:b]
                        Xe_p[:, a:b] = Xe_p[rng.permutation(len(ye))][:, a:b]
                        drops_t.append(_summ(y[te], mdl.predict(Xt_p)))
                        drops_e.append(_summ(ye, mdl.predict(Xe_p)))
                    imp[p] = dict(test=_mean_summ(drops_t), ext=_mean_summ(drops_e))
                r["perm_importance"] = imp
            res[name] = r
            print(f"[handcrafted {variant}] {name:20s} val {vb:.3f} test {r['test']['bma']:.3f} "
                  f"ext {r['ext']['bma']:.3f}", flush=True)
        out[variant] = res
    (FB_DIR / "handcrafted_groups.json").write_text(json.dumps(out, indent=1))
    return out


def package(name="ham_feedback"):
    """Zip everything the feedback runs produced (probes, run records, predictions)."""
    import zipfile
    zp = C.ROOT / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(C.RESULTS.rglob("*")):
            if p.is_file() and (p.is_relative_to(FB_DIR) or p.name.startswith(("fb_", "fbdrop_"))
                                or p.name in ("split.csv", "env.json", "stage_status.json")):
                z.write(p, p.relative_to(C.RESULTS))
    print("wrote", zp, f"{zp.stat().st_size / 1e6:.1f} MB")
    return zp
