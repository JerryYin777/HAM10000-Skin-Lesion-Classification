"""Grad-CAM evaluation over the trained models + image figures (color constancy
examples, Grad-CAM overlays, most-confident errors). Needs the GPU caches and
the saved checkpoints, so it runs on the Colab runtime."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import config as C
import dataset as D
from . import gradcam as GC
from . import plots as P
from .analysis import load_preds, load_runs
from train import RunSpec, load_model


def _spec(rec):
    s = dict(rec["spec"])
    return RunSpec(**s)


def gradcam_eval(ctx, groups=("main", "e4_224")):
    """Lesion-focus metrics for every saved model of the given groups (test set)."""
    out = {}
    te_np = ctx.idx_np["grouped"]["test"]
    for grp in groups:
        recs = [r for r in load_runs() if r["spec"]["group"] == grp and r["spec"]["save_model"]]
        if not recs:
            continue
        crop = recs[0]["spec"]["img_size"]
        masks = GC.center_crop_masks(D.load_cache("ham", "mask", C.CACHE_SIZES[crop])[te_np], crop)
        per = {}
        prior = GC.summarize_focus(GC.focus_metrics(GC.center_prior(len(te_np), crop, crop), masks))
        for r in recs:
            spec = _spec(r)
            if not (C.MODEL_DIR / f"{spec.name}.pt").exists():
                continue
            model = load_model(spec, ctx.dev)
            Xh, _ = ctx.images("cc" if spec.Cc else "raw", crop)
            meta = ctx.meta["grouped"] if spec.B else None
            cams, logits = GC.gradcam(model, Xh, ctx.idx["grouped"]["test"], meta, crop)
            fm = GC.focus_metrics(cams, masks)
            correct = logits.argmax(1) == ctx.y_np[te_np]
            summ = GC.summarize_focus(fm)
            summ["energy_in_lesion_correct"] = float(fm["energy_in_lesion"][fm["valid"] & correct].mean())
            summ["energy_in_lesion_wrong"] = float(fm["energy_in_lesion"][fm["valid"] & ~correct].mean())
            if spec.arch == "resnet18":          # finer 8x8 (128 px) / 14x14 (224 px) maps from layer3
                cams3, _ = GC.gradcam(model, Xh, ctx.idx["grouped"]["test"], meta, crop, layer=model.backbone.layer3)
                s3 = GC.summarize_focus(GC.focus_metrics(cams3, masks))
                for k in ("energy_in_lesion", "lift", "pointing_game", "corner_energy"):
                    summ[f"l3_{k}"] = s3[k]
            per.setdefault(spec.code, []).append(summ)
            del model
        out[grp] = {code: {k: float(np.mean([s[k] for s in v])) for k in v[0]} for code, v in per.items()}
        out[grp + "_per_seed"] = per
        out[grp + "_center_prior"] = prior
        print(f"[Grad-CAM] {grp}: " + ", ".join(f"{c}: in-lesion {v['energy_in_lesion']:.2f} "
                                                 f"corner {v['corner_energy']:.2f}" for c, v in out[grp].items()))
    (C.RESULTS / "gradcam.json").write_text(json.dumps(out, indent=1))
    return out


# ====================================================================== image figures
def _crop_img(X, i, crop):
    S = X.shape[1]
    o = (S - crop) // 2
    return X[i, o:o + crop, o:o + crop]


def fig_color_constancy_examples(ctx, n_per_class=2, seed=0):
    P.setup_style()
    rng = np.random.default_rng(seed)
    Xr = D.load_cache("ham", "raw", 144)
    Xc = D.load_cache("ham", "cc", 144)
    df = ctx.df
    fig, axes = plt.subplots(2 * n_per_class, 7, figsize=(11, 3.3 * n_per_class))
    for j, cls in enumerate(C.CLASSES):
        ids = rng.choice(np.where(df.dx == cls)[0], n_per_class, replace=False)
        for k, i in enumerate(ids):
            for r, (X, lab) in enumerate(((Xr, "raw"), (Xc, "Shades of Gray"))):
                ax = axes[2 * k + r, j]
                ax.imshow(X[i])
                ax.set_xticks([])
                ax.set_yticks([])
                ax.grid(False)
                for s in ax.spines.values():
                    s.set_visible(False)
                if j == 0:
                    ax.set_ylabel(lab, fontsize=8, color=P.INK2)
                if k == 0 and r == 0:
                    ax.set_title(cls, loc="center")
    fig.suptitle("Improvement C: raw images (odd rows) vs Shades-of-Gray color constancy, p = 6 (even rows)",
                 fontsize=10, x=0.01, ha="left", color=P.INK2)
    P._save(fig, "examples_color_constancy")
    # by acquisition source
    fig, axes = plt.subplots(2, 4, figsize=(9, 4.8))
    for j, src in enumerate(["vidir_molemax", "vidir_modern", "rosendahl", "vienna_dias"]):
        i = rng.choice(np.where((df["dataset"] == src) & (df.dx == "nv"))[0])
        for r, (X, lab) in enumerate(((Xr, "raw"), (Xc, "color constancy"))):
            ax = axes[r, j]
            ax.imshow(X[i])
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            if j == 0:
                ax.set_ylabel(lab, fontsize=8, color=P.INK2)
            if r == 0:
                ax.set_title(src, loc="center", fontsize=9)
    fig.suptitle("Nevi from the four HAM10000 sources: device color casts before / after color constancy",
                 fontsize=10, x=0.01, ha="left", color=P.INK2)
    P._save(fig, "examples_sources")


def fig_gradcam_examples(ctx, best_code, n=8, seed=0):
    """Image + expert mask contour, Grad-CAM of baseline 000 and of the best config."""
    P.setup_style()
    te = ctx.idx_np["grouped"]["test"]
    y = ctx.y_np[te]
    rng = np.random.default_rng(seed)
    pick = []
    for cls in [C.CLASSES.index(c) for c in ("mel", "bcc", "akiec", "bkl", "df", "vasc", "nv", "mel")]:
        cand = np.where(y == cls)[0]
        pick.append(int(rng.choice(cand)))
    pick = np.array(pick[:n])
    crop = 128
    masks = GC.center_crop_masks(D.load_cache("ham", "mask", 144)[te[pick]], crop)
    cols = []
    for code in ("000", best_code):
        name = f"main_{code}_s0"
        rec = json.loads((C.RUNS_DIR / f"{name}.json").read_text())
        spec = _spec(rec)
        model = load_model(spec, ctx.dev)
        Xh, _ = ctx.images("cc" if spec.Cc else "raw", crop)
        meta = ctx.meta["grouped"] if spec.B else None
        idx = torch.as_tensor(te[pick], device=ctx.dev)
        cams, logits = GC.gradcam(model, Xh, idx, meta, crop)
        cols.append((code, cams, logits.argmax(1), spec.Cc))
    Xr = D.load_cache("ham", "raw", 144)
    Xc = D.load_cache("ham", "cc", 144)
    fig, axes = plt.subplots(3, n, figsize=(1.55 * n, 5.2))
    for j, i in enumerate(pick):
        img = _crop_img(Xr, te[i], crop)
        ax = axes[0, j]
        ax.imshow(img)
        ax.contour(masks[j], levels=[0.5], colors=["white"], linewidths=0.8)
        ax.set_title(C.CLASSES[y[i]], loc="center", fontsize=9)
        for r, (code, cams, pred, cc) in enumerate(cols, start=1):
            ax = axes[r, j]
            ax.imshow(_crop_img(Xc if cc else Xr, te[i], crop))
            ax.imshow(cams[j], cmap="jet", alpha=0.45, vmin=0, vmax=1)
            ax.contour(masks[j], levels=[0.5], colors=["white"], linewidths=0.6)
            ok = pred[j] == y[i]
            ax.set_xlabel(f"pred {C.CLASSES[pred[j]]}", fontsize=7.5, color=P.INK if ok else "#d03b3b")
        for r in range(3):
            axes[r, j].set_xticks([])
            axes[r, j].set_yticks([])
            axes[r, j].grid(False)
    axes[0, 0].set_ylabel("image + mask", fontsize=8)
    axes[1, 0].set_ylabel("Grad-CAM 000", fontsize=8)
    axes[2, 0].set_ylabel(f"Grad-CAM {best_code}", fontsize=8)
    fig.suptitle("Grad-CAM (layer4, predicted class) on test images; white contour = expert lesion mask",
                 fontsize=10, x=0.01, ha="left", color=P.INK2)
    P._save(fig, "gradcam_examples")


def fig_error_gallery(ctx, best_code, n=12):
    """Most confident mistakes of the best config (seed ensemble)."""
    P.setup_style()
    te = ctx.idx_np["grouped"]["test"]
    y = ctx.y_np[te]
    names = [f"main_{best_code}_s{s}" for s in C.MAIN_SEEDS]
    Pm = np.mean([load_preds(nm)["test"] for nm in names], 0)
    pred = Pm.argmax(1)
    wrong = np.where(pred != y)[0]
    conf = Pm[wrong, pred[wrong]]
    pick = wrong[np.argsort(-conf)[:n]]
    X = D.load_cache("ham", "cc" if best_code[2] == "1" else "raw", 144)
    Xr = D.load_cache("ham", "raw", 144)
    fig, axes = plt.subplots(2, n // 2, figsize=(1.7 * n / 2, 4.3))
    for ax, i in zip(axes.ravel(), pick):
        ax.imshow(_crop_img(Xr, te[i], 128))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        row = ctx.df.iloc[te[i]]
        ax.set_title(f"true {C.CLASSES[y[i]]} → {C.CLASSES[pred[i]]}\np={Pm[i, pred[i]]:.2f} · "
                     f"{row.dx_type} · {'' if np.isnan(row.age) else int(row.age)}", fontsize=7, loc="center")
    fig.suptitle(f"Most confident errors of config {best_code} (seed ensemble)", fontsize=10, x=0.01, ha="left",
                 color=P.INK2)
    P._save(fig, "error_gallery")
    # error statistics by label confirmation
    stats = dict(n_errors=int(len(wrong)), top_pairs={})
    from collections import Counter
    cnt = Counter((C.CLASSES[y[i]], C.CLASSES[pred[i]]) for i in wrong)
    stats["top_pairs"] = {f"{a}->{b}": v for (a, b), v in cnt.most_common(8)}
    dt = ctx.df.iloc[te]["dx_type"].to_numpy()
    stats["error_rate_by_dx_type"] = {t: float((pred[dt == t] != y[dt == t]).mean()) for t in np.unique(dt)}
    (C.RESULTS / "error_analysis.json").write_text(json.dumps(stats, indent=1))
    return stats
