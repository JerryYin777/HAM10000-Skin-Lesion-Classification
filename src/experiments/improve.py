"""Improvements tried after the feedback analysis.

GPU part (Colab), all at the frozen recipe (lr 0.003, 16 epochs, 3 seeds):
  idea 3  metadata without age: configs 011 and 111 retrained without the age field (010 and 110 were
          already run by feedback.drop_field_runs)
  idea 4  color constancy as augmentation: train on raw images, each sample swapped for its
          Shades-of-Gray copy with p = 0.5; evaluate on raw images (also on the color-constant copy)
  idea 5  lesion-centred crop: a square crop around the lesion (found by a mask-free heuristic, so the
          external set is treated exactly like the internal one), with a margin of skin, at 128 and 224 px

CPU part (laptop, saved predictions only):
  idea 1  post-hoc corrections: temperature scaling, post-hoc logit adjustment, per-class log-offsets
          tuned on validation BMA
  idea 2  seed ensembles
"""
from __future__ import annotations

import json
import os
import time
from multiprocessing import Pool

import numpy as np

import config as C
import dataset as D
from utils import fit_temperature, softmax_logp as _softmax_logp

IMP_DIR = C.RESULTS / "improve"
CROP_MARGIN = 0.2          # skin margin on each side, as a share of the lesion box side
CROP_MIN_FRAC = 0.4        # the crop is never smaller than 40% of the short image side


# ====================================================================== idea 5: lesion-centred crop
def lesion_box(img: np.ndarray, small: int = 200):
    """Heuristic lesion box (x0, y0, x1, y1) in pixels of `img` (H, W, 3 uint8), or None.

    Otsu threshold on a blurred grayscale copy (lesions are darker than skin); of the dark components,
    the one with the largest area inside the central 60% of the image (dark vignette corners lie outside)."""
    from PIL import Image
    from scipy import ndimage as ndi
    H, W = img.shape[:2]
    s = small / max(H, W)
    h, w = max(8, round(H * s)), max(8, round(W * s))
    g = np.asarray(Image.fromarray(img).convert("L").resize((w, h), Image.BILINEAR), dtype=np.float32)
    g = ndi.gaussian_filter(g, 2)
    hist, edges = np.histogram(g, bins=64, range=(0, 255))
    p = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    omega, mu = np.cumsum(p), np.cumsum(p * centers)
    between = (mu[-1] * omega - mu) ** 2 / (omega * (1 - omega) + 1e-12)
    t = edges[1:][int(np.nanargmax(between))]
    mask = ndi.binary_opening(g < t, iterations=1)
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    central = np.bincount(lab[int(.2 * h):int(.8 * h), int(.2 * w):int(.8 * w)].ravel(), minlength=n + 1)
    central[0] = 0
    k = int(central.argmax())
    if central[k] == 0:
        return None
    comp = ndi.binary_fill_holes(lab == k)
    if comp.sum() < 0.005 * h * w:
        return None
    ys, xs = np.where(comp)
    return xs.min() / s, ys.min() / s, (xs.max() + 1) / s, (ys.max() + 1) / s


def square_crop(box, H, W, margin=CROP_MARGIN, min_frac=CROP_MIN_FRAC):
    """Square crop (x0, y0, x1, y1) around `box` with a skin margin, kept inside the image."""
    short = min(H, W)
    if box is None:
        side, cx, cy = short, W / 2, H / 2
    else:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        side = min(max(max(x1 - x0, y1 - y0) * (1 + 2 * margin), min_frac * short), short)
    x0 = min(max(cx - side / 2, 0), W - side)
    y0 = min(max(cy - side / 2, 0), H - side)
    return int(round(x0)), int(round(y0)), int(round(x0 + side)), int(round(y0 + side))


_W = {}


def _init(spec):
    _W.update(spec)
    _W["arrs"] = {k: np.load(v, mmap_mode="r+") for k, v in spec["files"].items()}


def _crop_one(item):
    from PIL import Image
    i, path, mpath = item
    im = Image.open(path).convert("RGB")
    arr = np.asarray(im)
    H, W = arr.shape[:2]
    box = lesion_box(arr)
    cb = square_crop(box, H, W)
    cim = im.crop(cb)
    for s in _W["sizes"]:
        _W["arrs"][f"lesion_{s}"][i] = np.asarray(cim.resize((s, s), Image.BILINEAR))
    cover = None
    if mpath is not None and os.path.exists(mpath):      # share of the expert mask inside the crop
        m = np.asarray(Image.open(mpath).convert("L")) > 127
        if m.shape == (H, W) and m.sum() > 0:
            x0, y0, x1, y1 = cb
            cover = float(m[y0:y1, x0:x1].sum() / m.sum())
    return i, box is not None, (cb[2] - cb[0]) / min(H, W), cover


def build_lesion_caches(workers=None, sizes=tuple(C.CACHE_SIZES.values())):
    """Write CACHE_DIR/{ham,ext}_lesion_{S}.npy (same row order as the raw caches) and crop statistics."""
    IMP_DIR.mkdir(parents=True, exist_ok=True)
    stats = {}
    for prefix, df, img_dir, mask_dir in (("ham", D.load_metadata(), C.IMG_DIR, C.MASK_DIR),
                                          ("ext", D.load_external(), C.TEST_IMG_DIR, None)):
        files = {}
        for s in sizes:
            f = C.CACHE_DIR / f"{prefix}_lesion_{s}.npy"
            np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(len(df), s, s, 3)).flush()
            files[f"lesion_{s}"] = str(f)
        items = [(i, str(img_dir / f"{iid}.jpg"),
                  str(mask_dir / f"{iid}_segmentation.png") if mask_dir is not None else None)
                 for i, iid in enumerate(df["image_id"])]
        t0 = time.time()
        out = []
        with Pool(workers or max(1, os.cpu_count() or 2), initializer=_init,
                  initargs=({"files": files, "sizes": sizes},)) as pool:
            for r in pool.imap_unordered(_crop_one, items, chunksize=32):
                out.append(r)
        found = np.array([r[1] for r in out])
        side = np.array([r[2] for r in out])
        cover = np.array([r[3] for r in out if r[3] is not None])
        st = dict(n=len(out), seconds=time.time() - t0, lesion_found=float(found.mean()),
                  crop_side_median=float(np.median(side)), crop_side_q10=float(np.quantile(side, .1)),
                  crop_side_q90=float(np.quantile(side, .9)))
        if len(cover):
            st.update(mask_coverage_median=float(np.median(cover)), mask_coverage_mean=float(cover.mean()),
                      mask_fully_inside_share=float((cover >= 0.99).mean()),
                      mask_coverage_below_80_share=float((cover < 0.8).mean()))
        stats[prefix] = st
        print(f"[lesion crop {prefix}]", json.dumps({k: round(v, 3) for k, v in st.items()}), flush=True)
    (IMP_DIR / "lesion_crop_stats.json").write_text(json.dumps(stats, indent=1))
    return stats


# ====================================================================== GPU runs (ideas 3-5)
def improvement_specs(hp, seeds=C.MAIN_SEEDS):
    from train import RunSpec
    base = dict(lr=hp["lr"], epochs=hp["epochs"], group="imp")
    specs = []
    for code in ("100", "000"):                        # A on first: the configuration that matters
        A = code[0] == "1"
        for s in seeds:
            specs.append(RunSpec(name=f"imp_ccaug_{code}_s{s}", A=A, seed=s, extra=dict(cc_aug=0.5), **base))
        for s in seeds:
            specs.append(RunSpec(name=f"imp_lesion_{code}_s{s}", A=A, seed=s, extra=dict(variant="lesion"), **base))
    for s in seeds:
        specs.append(RunSpec(name=f"imp_lesion224_100_s{s}", A=True, seed=s, img_size=224,
                             extra=dict(variant="lesion"), **base))
    return specs


def noage_specs(ctx, hp, codes=("111", "011"), seeds=C.MAIN_SEEDS):
    from .feedback import register_drop_split
    from train import RunSpec
    split = register_drop_split(ctx, "age")
    return [RunSpec(name=f"fbdrop_age_{code}_s{s}", group="fbdrop", A=code[0] == "1", B=True, Cc=code[2] == "1",
                    seed=s, lr=hp["lr"], epochs=hp["epochs"], split=split, extra=dict(dropped_field="age"))
            for code in codes for s in seeds]


def train_improvements(ctx, hp):
    from train import run_many
    IMP_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    recs, _ = run_many(noage_specs(ctx, hp) + improvement_specs(hp), ctx)
    (IMP_DIR / "imp_train_wall.json").write_text(json.dumps(dict(minutes=(time.time() - t0) / 60, n=len(recs))))
    return len(recs)


def package(name="ham_improve"):
    import zipfile
    zp = C.ROOT / f"{name}.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(C.RESULTS.rglob("*")):
            if p.is_file() and (p.is_relative_to(IMP_DIR) or p.name.startswith(("imp_", "fbdrop_age_111",
                                                                                "fbdrop_age_011"))):
                z.write(p, p.relative_to(C.RESULTS))
    print("wrote", zp, f"{zp.stat().st_size / 1e6:.1f} MB")
    return zp


# ====================================================================== CPU: ideas 1 and 2 on saved predictions
def _labels_and_groups():
    import pandas as pd
    df, ext = D.load_metadata(), D.load_external()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    va, te = np.where(sp == "val")[0], np.where(sp == "test")[0]
    y = df["y"].to_numpy()
    prior = np.bincount(y[sp == "train"], minlength=C.NUM_CLASSES) / (sp == "train").sum()
    g_te = df["lesion_id"].to_numpy()[te]
    g_ext = ("ext_" + ext["lesion_id"].fillna(ext["image_id"]).astype(str)).to_numpy()
    return dict(val=y[va], test=y[te], ext=ext["y"].to_numpy()), dict(test=g_te, ext=g_ext), prior


def tune_offsets(p_val, y_val, grid=np.linspace(-3, 3, 25), sweeps=3):
    """Per-class additive log-offsets maximizing validation BMA (coordinate ascent from 0)."""
    from utils import fast_bma
    lp = np.log(np.clip(p_val, 1e-12, 1))
    b = np.zeros(lp.shape[1])
    best = fast_bma(y_val, (lp + b).argmax(1))
    for _ in range(sweeps):
        for k in range(lp.shape[1]):
            for v in grid:
                bb = b.copy()
                bb[k] = v
                s = fast_bma(y_val, (lp + bb).argmax(1))
                if s > best + 1e-9:
                    best, b = s, bb
    return b, best


def posthoc_and_ensembles(runsets=(("128 px", "main"), ("224 px", "e4_224"), ("128 px replicate", "fb")),
                          n_boot=C.N_BOOT, seed=0):
    """Ideas 1-2 for every configuration and run set: single models (argmax), post-hoc logit adjustment
    (log p - log prior), validation-tuned class offsets, temperature scaling (calibration only), 3-seed
    ensembles, and an ensemble with tuned offsets. Writes results/improve/posthoc.json."""
    from .analysis import load_preds
    from utils import compute_metrics, fast_bma, lesion_bootstrap, boot_p
    Y, G_, prior = _labels_and_groups()
    lprior = np.log(prior)
    boots = {s: lesion_bootstrap(G_[s], n_boot, seed + i, y=Y[s]) for i, s in enumerate(("test", "ext"))}
    out = {}
    for label, prefix in runsets:
        res = {}
        for code in C.CONFIGS:
            P = [load_preds(f"{prefix}_{code}_s{s}") for s in range(3)]
            r = dict(single={}, posthoc_la={}, offsets={}, temp={}, ens={}, ens_offsets={})
            for st in ("test", "ext"):
                y = Y[st]
                r["single"][st] = float(np.mean([fast_bma(y, p[st].argmax(1)) for p in P]))
                r["posthoc_la"][st] = float(np.mean([fast_bma(y, (np.log(np.clip(p[st], 1e-12, 1)) - lprior).argmax(1))
                                                     for p in P]))
                offs = [tune_offsets(p["val"], Y["val"])[0] for p in P]
                r["offsets"][st] = float(np.mean([fast_bma(y, (np.log(np.clip(p[st], 1e-12, 1)) + b).argmax(1))
                                                  for p, b in zip(P, offs)]))
                eces = []
                for p in P:
                    T = fit_temperature(p["val"], Y["val"])
                    pt = _softmax_logp(np.log(np.clip(p[st], 1e-12, 1)) / T)
                    eces.append((compute_metrics(y, p[st])["ece"], compute_metrics(y, pt)["ece"], T))
                r["temp"][st] = dict(ece_before=float(np.mean([e[0] for e in eces])),
                                     ece_after=float(np.mean([e[1] for e in eces])),
                                     T=float(np.mean([e[2] for e in eces])))
                pe = np.mean([p[st] for p in P], 0)
                r["ens"][st] = float(fast_bma(y, pe.argmax(1)))
                be, _ = tune_offsets(np.mean([p["val"] for p in P], 0), Y["val"])
                r["ens_offsets"][st] = float(fast_bma(y, (np.log(np.clip(pe, 1e-12, 1)) + be).argmax(1)))
            res[code] = r
            print(f"[posthoc {label} {code}] " + " | ".join(
                f"{k} {100 * v['test']:.1f}/{100 * v['ext']:.1f}" for k, v in r.items() if k != "temp")
                + f" | ECE {100 * r['temp']['test']['ece_before']:.1f}->{100 * r['temp']['test']['ece_after']:.1f}",
                flush=True)
        # key contrasts with lesion-level bootstrap CIs (mean over the 3 seeds where a method is per model)
        con = {}

        def contrast(name, fa, fb_):
            for st in ("test", "ext"):
                y = Y[st]
                pt = fa(st, slice(None)) - fb_(st, slice(None))
                dist = np.array([fa(st, ix) - fb_(st, ix) for ix in boots[st]])
                lo, hi = np.quantile(dist, [0.025, 0.975])
                con.setdefault(name, {})[st] = dict(delta=float(pt), lo=float(lo), hi=float(hi), p=boot_p(dist))

        def single(code):
            P = [load_preds(f"{prefix}_{code}_s{s}") for s in range(3)]
            return lambda st, ix: float(np.mean([fast_bma(Y[st][ix], p[st][ix].argmax(1)) for p in P]))

        def plas(code):
            P = [load_preds(f"{prefix}_{code}_s{s}") for s in range(3)]
            return lambda st, ix: float(np.mean([fast_bma(Y[st][ix], (np.log(np.clip(p[st][ix], 1e-12, 1)) - lprior).argmax(1))
                                                 for p in P]))

        def ens(code, tuned=False):
            P = [load_preds(f"{prefix}_{code}_s{s}") for s in range(3)]
            b = tune_offsets(np.mean([p["val"] for p in P], 0), Y["val"])[0] if tuned else 0
            pe = {st: np.log(np.clip(np.mean([p[st] for p in P], 0), 1e-12, 1)) + b for st in ("test", "ext")}
            return lambda st, ix: float(fast_bma(Y[st][ix], pe[st][ix].argmax(1)))

        contrast("post-hoc LA on 000 vs trained LA (100)", plas("000"), single("100"))
        contrast("post-hoc LA on 000 vs plain 000", plas("000"), single("000"))
        contrast("111 ensemble vs 111 single", ens("111"), single("111"))
        contrast("111 ensemble + tuned offsets vs 111 single", ens("111", True), single("111"))
        contrast("100 ensemble vs 100 single", ens("100"), single("100"))
        for k, v in con.items():
            print(f"[contrast {label}] {k}: " + " | ".join(
                f"{st} {100 * e['delta']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}] p={e['p']:.3f}"
                for st, e in v.items()), flush=True)
        out[label] = dict(configs=res, contrasts=con)
    IMP_DIR.mkdir(parents=True, exist_ok=True)
    (IMP_DIR / "posthoc.json").write_text(json.dumps(out, indent=1))
    return out


def improve_summary(n_boot=C.N_BOOT, seed=0):
    """Ideas 3-5 against their references (same software run where possible), with paired lesion-level
    bootstrap CIs on the internal test set, ISIC 2018 and its never-seen sources. Writes improve_summary.json."""
    from .analysis import load_preds
    from utils import fast_bma, lesion_bootstrap, boot_p
    Y, G_, _ = _labels_and_groups()
    ext = D.load_external()
    unseen = np.where((ext["dataset"] == "external").to_numpy())[0]
    Y["unseen"], G_["unseen"] = Y["ext"][unseen], G_["ext"][unseen]
    boots = {s: lesion_bootstrap(G_[s], n_boot, seed + i, y=Y[s]) for i, s in enumerate(("test", "ext", "unseen"))}
    cache = {}

    def pred(name, st, view=""):
        key = (name, st, view)
        if key not in cache:
            p = load_preds(name)
            if view == "mix":                       # raw + color-constant views averaged
                a = (p["test"] + p["test_cc"]) / 2 if st == "test" else (p["ext"] + p["ext_cc"]) / 2
            else:
                a = p[("test" if st == "test" else "ext") + view]
            a = a.argmax(1)
            cache[key] = a[unseen] if st == "unseen" else a
        return cache[key]

    def bma_of(names, st, ix, view=""):
        return float(np.mean([fast_bma(Y[st][ix], pred(n, st, view)[ix]) for n in names]))

    def runs(prefix, codes, seeds=range(3)):
        return [f"{prefix}_{c}_s{s}" for c in codes for s in seeds]

    groups = {
        "fb with age (010, 011, 110, 111)": runs("fb", ["010", "011", "110", "111"]),
        "fb without age (010, 011, 110, 111)": runs("fbdrop_age", ["010", "011", "110", "111"]),
        "fb 100 (raw)": runs("fb", ["100"]), "fb 101 (fixed color constancy)": runs("fb", ["101"]),
        "imp 100 color-constancy augmentation": runs("imp_ccaug", ["100"]),
        "fb 000 (raw)": runs("fb", ["000"]), "fb 001 (fixed color constancy)": runs("fb", ["001"]),
        "imp 000 color-constancy augmentation": runs("imp_ccaug", ["000"]),
        "imp 100 lesion crop": runs("imp_lesion", ["100"]), "imp 000 lesion crop": runs("imp_lesion", ["000"]),
        "e4 224 px 100": runs("e4_224", ["100"]), "imp 224 px 100 lesion crop": runs("imp_lesion224", ["100"]),
        "main 100": runs("main", ["100"]), "main 111": runs("main", ["111"]), "fb 111": runs("fb", ["111"]),
        "fb 111 without age": runs("fbdrop_age", ["111"]),
    }
    out = dict(groups={}, contrasts={}, mix={})
    for g, names in groups.items():
        out["groups"][g] = {st: bma_of(names, st, slice(None)) for st in ("test", "ext", "unseen")}
        print(f"[group] {g:42s} " + "  ".join(f"{st} {100 * v:.1f}" for st, v in out["groups"][g].items()))
    for g in ("imp 100 color-constancy augmentation", "imp 000 color-constancy augmentation"):
        out["mix"][g] = {st: bma_of(groups[g], st, slice(None), "mix") for st in ("test", "ext", "unseen")}
        print(f"[color TTA] {g}: " + "  ".join(f"{st} {100 * v:.1f}" for st, v in out["mix"][g].items()))
    pairs = [("fb without age (010, 011, 110, 111)", "fb with age (010, 011, 110, 111)"),
             ("fb 111 without age", "fb 111"),
             ("imp 100 color-constancy augmentation", "fb 100 (raw)"),
             ("imp 100 color-constancy augmentation", "fb 101 (fixed color constancy)"),
             ("imp 000 color-constancy augmentation", "fb 000 (raw)"),
             ("imp 000 color-constancy augmentation", "fb 001 (fixed color constancy)"),
             ("imp 100 lesion crop", "fb 100 (raw)"), ("imp 000 lesion crop", "fb 000 (raw)"),
             ("imp 224 px 100 lesion crop", "e4 224 px 100")]
    for a, b in pairs:
        name = f"{a} vs {b}"
        for st in ("test", "ext", "unseen"):
            pt = bma_of(groups[a], st, slice(None)) - bma_of(groups[b], st, slice(None))
            dist = np.array([bma_of(groups[a], st, ix) - bma_of(groups[b], st, ix) for ix in boots[st]])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            out["contrasts"].setdefault(name, {})[st] = dict(delta=pt, lo=float(lo), hi=float(hi), p=boot_p(dist))
        print(f"[contrast] {name}: " + " | ".join(
            f"{st} {100 * e['delta']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}] p={e['p']:.3f}"
            for st, e in out["contrasts"][name].items()), flush=True)
    # idea 3: melanoma recall by age group, pooled test images, metadata with / without age / none
    import pandas as pd
    df = D.load_metadata()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    age = np.concatenate([df["age"].to_numpy(float)[sp == "test"], ext["age"].to_numpy(float)])
    y = np.concatenate([Y["test"], Y["ext"]])
    g = np.concatenate([G_["test"], G_["ext"]])
    sets = {"no metadata": runs("fb", ["000", "001", "100", "101"]), "metadata with age": groups["fb with age (010, 011, 110, 111)"],
            "metadata without age": groups["fb without age (010, 011, 110, 111)"]}

    def mel_rec(names, ix):
        return float(np.mean([(np.concatenate([pred(n, "test"), pred(n, "ext")])[ix] == C.MEL).mean() for n in names]))
    out["age"] = {}
    for grp, sel in (("lt50", (y == C.MEL) & (age < 50)), ("ge50", (y == C.MEL) & (age >= 50))):
        idx = np.where(sel)[0]
        bb = [idx[b] for b in lesion_bootstrap(g[idx], n_boot, seed, y=y[idx])]
        res = {k: mel_rec(v, idx) for k, v in sets.items()}
        for a, b in (("metadata without age", "no metadata"), ("metadata without age", "metadata with age")):
            pt = mel_rec(sets[a], idx) - mel_rec(sets[b], idx)
            dist = np.array([mel_rec(sets[a], ix) - mel_rec(sets[b], ix) for ix in bb])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            res[f"{a} - {b}"] = dict(delta=pt, lo=float(lo), hi=float(hi), p=boot_p(dist))
        out["age"][grp] = res
        print(f"[age {grp}] " + json.dumps({k: (round(v, 3) if isinstance(v, float) else
                                                {kk: round(vv, 3) for kk, vv in v.items()}) for k, v in res.items()}))
    (IMP_DIR / "improve_summary.json").write_text(json.dumps(out, indent=1))
    return out


def posthoc_recipe(runsets=(("128 px", "main"), ("224 px", "e4_224"), ("128 px replicate", "fb")),
                   n_boot=C.N_BOOT, seed=0):
    """The cheapest recipe suggested by posthoc_and_ensembles: average the 3 seeds, subtract the log training
    prior (post-hoc logit adjustment) when the model was trained with plain CE, then fit a temperature on the
    validation set. BMA and ECE per configuration, plus the recipe on 000 against the trained-LA ensemble 100
    and the single selected model 111. Adds `recipe` to results/improve/posthoc.json."""
    from .analysis import load_preds
    from utils import compute_metrics, fast_bma, lesion_bootstrap, boot_p
    Y, G_, prior = _labels_and_groups()
    lprior = np.log(prior)
    boots = {s: lesion_bootstrap(G_[s], n_boot, seed + i, y=Y[s]) for i, s in enumerate(("test", "ext"))}
    out = {}
    for label, prefix in runsets:
        res, preds = {}, {}
        for code in C.CONFIGS:
            P = [load_preds(f"{prefix}_{code}_s{s}") for s in range(3)]
            adj = 0 if code[0] == "1" else lprior           # LA models are already adjusted
            lp = {st: np.log(np.clip(np.mean([p[st] for p in P], 0), 1e-12, 1)) - adj for st in ("val", "test", "ext")}
            pv = _softmax_logp(lp["val"])
            T = fit_temperature(pv, Y["val"])
            r = dict(T=T)
            for st in ("test", "ext"):
                pr = _softmax_logp(lp[st] / T)
                m = compute_metrics(Y[st], pr)
                r[st] = dict(bma=m["bma"], ece=m["ece"], mel_sens=m["mel_sens"],
                             ece_uncalibrated=compute_metrics(Y[st], _softmax_logp(lp[st]))["ece"])
                preds[(code, st)] = pr.argmax(1)
            res[code] = r
            print(f"[recipe {label} {code}] T={T:.2f} " + " | ".join(
                f"{st} BMA {100 * r[st]['bma']:.1f} ECE {100 * r[st]['ece_uncalibrated']:.1f}->{100 * r[st]['ece']:.1f}"
                f" mel {100 * r[st]['mel_sens']:.1f}" for st in ("test", "ext")), flush=True)
        singles = {st: [load_preds(f"{prefix}_111_s{s}")[st].argmax(1) for s in range(3)] for st in ("test", "ext")}
        con = {}
        for name, fa, fb_ in (("recipe 000 vs recipe 100", lambda st, ix: fast_bma(Y[st][ix], preds[("000", st)][ix]),
                               lambda st, ix: fast_bma(Y[st][ix], preds[("100", st)][ix])),
                              ("recipe 000 vs single 111", lambda st, ix: fast_bma(Y[st][ix], preds[("000", st)][ix]),
                               lambda st, ix: float(np.mean([fast_bma(Y[st][ix], p[ix]) for p in singles[st]])))):
            for st in ("test", "ext"):
                pt = fa(st, slice(None)) - fb_(st, slice(None))
                dist = np.array([fa(st, ix) - fb_(st, ix) for ix in boots[st]])
                lo, hi = np.quantile(dist, [0.025, 0.975])
                con.setdefault(name, {})[st] = dict(delta=float(pt), lo=float(lo), hi=float(hi), p=boot_p(dist))
            print(f"[recipe contrast {label}] {name}: " + " | ".join(
                f"{st} {100 * e['delta']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}] p={e['p']:.3f}"
                for st, e in con[name].items()), flush=True)
        out[label] = dict(configs=res, contrasts=con)
    p = IMP_DIR / "posthoc.json"
    d = json.loads(p.read_text()) if p.exists() else {}
    d["recipe"] = out
    p.write_text(json.dumps(d, indent=1))
    return out
