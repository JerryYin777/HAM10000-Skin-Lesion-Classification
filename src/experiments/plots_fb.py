"""Figures for the feedback follow-up analyses (read results/feedback/*.json)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config as C
from .plots import FACTOR_COLOR, INK, INK2, MUTED, NEUTRAL, SERIES, _save, setup_style

FB = C.RESULTS / "feedback"
CL = C.CLASSES


def _load(name):
    p = FB / name
    return json.loads(p.read_text()) if p.exists() else None


def _order(counts):
    return list(np.argsort(counts))            # rarest first


# ---------------------------------------------------------------- feedback 1
def fig_per_class_gains(tag="128px"):
    d = _load(f"per_class_gains_{tag}.json")
    if d is None:
        return []
    counts = np.array(d["train_counts"])
    order = _order(counts)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2), sharey=True, layout="constrained")
    for col, f in enumerate(("A", "B", "C")):
        for row, m in enumerate(("recall", "f1")):
            ax = axes[row, col]
            pooled = d["sets"]["pooled"][f][m]
            ys = np.arange(len(order))
            for yi, k in zip(ys, order):
                lo, hi, dv = pooled["lo"][k], pooled["hi"][k], pooled["delta"][k]
                sig = pooled["p"][k] < 0.05
                ax.plot([100 * lo, 100 * hi], [yi, yi], color=FACTOR_COLOR[f], lw=2.2, alpha=1 if sig else 0.45,
                        solid_capstyle="round")
                ax.plot(100 * dv, yi, "o", color=FACTOR_COLOR[f], ms=6, mec="white", mew=0.8)
                ax.plot(100 * d["sets"]["test"][f][m]["delta"][k], yi + 0.22, "|", color=INK2, ms=7)
                ax.plot(100 * d["sets"]["ext"][f][m]["delta"][k], yi + 0.22, "x", color=INK2, ms=4.5)
            ax.axvline(0, color=INK2, lw=0.8)
            ax.set_yticks(ys, [f"{CL[k]}  (n={counts[k]:,})" for k in order], fontsize=8.5)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{f}: {m.replace('f1', 'F1')} change (points)", fontsize=10)
    axes[0, 0].invert_yaxis()                   # shared y axis: invert once (rarest class on top)
    h = [axes[1, 0].plot([], [], "o", color=INK2)[0], axes[1, 0].plot([], [], "|", color=INK2)[0],
         axes[1, 0].plot([], [], "x", color=INK2)[0]]
    fig.legend(h, ["pooled (internal + external), 95% CI", "internal test only", "ISIC 2018 only"],
               loc="outside lower center", ncol=3, fontsize=8, frameon=False)
    fig.suptitle(f"Per-diagnosis effect of each improvement ({tag.replace('px', ' px')}); classes ordered from "
                 "rarest (top) to most frequent; faded bars: CI includes 0", fontsize=9.5, x=0.01, ha="left",
                 color=INK2)
    return [_save(fig, f"fb_per_class_gains_{tag}")]


def fig_gain_vs_frequency():
    ds = {t: _load(f"per_class_gains_{t}.json") for t in ("128px", "224px")}
    if any(v is None for v in ds.values()):
        return []
    counts = np.array(ds["128px"]["train_counts"])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for ax, m, lab in zip(axes, ("recall", "precision"), ("recall", "precision")):
        for (tag, d), colr, dx in zip(ds.items(), (SERIES[0], INK), (0.97, 1.03)):
            g = d["sets"]["pooled"]["A"][m]
            x = counts * dx
            y = 100 * np.array(g["delta"])
            err = [y - 100 * np.array(g["lo"]), 100 * np.array(g["hi"]) - y]
            ax.errorbar(x, y, yerr=err, fmt="o", color=colr, ms=6, capsize=3, lw=1.3, label=tag.replace("px", " px"))
        for k in range(len(CL)):
            yk = 100 * np.mean([d["sets"]["pooled"]["A"][m]["delta"][k] for d in ds.values()])
            left = CL[k] == "df"                 # df (81) and vasc (90) sit side by side: label df on the left
            ax.annotate(CL[k], (counts[k] * (0.97 if left else 1.03), yk), textcoords="offset points",
                        xytext=(-9 if left else 9, 0), ha="right" if left else "left", va="center",
                        fontsize=8.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xlim(45, 9000)                    # room for the df label on the left and nv on the right
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("training images of the class (log scale)")
        ax.set_ylabel(f"{lab} change from A (points)")
        ax.set_title(f"Logit adjustment: {lab} gain vs class size", fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Pooled internal + ISIC 2018 test images, lesion-level bootstrap 95% CI", fontsize=9.5,
                 x=0.01, ha="left", color=INK2)
    return [_save(fig, "fb_gain_vs_frequency")]


def fig_rare_flows(tag="128px"):
    d = _load(f"per_class_gains_{tag}.json")
    if d is None:
        return []
    counts = np.array(d["train_counts"])
    targets = [CL.index(c) for c in ("df", "vasc", "akiec", "mel")]
    flows = d["sets"]["pooled"]["flows"]
    sup = d["sets"]["pooled"]["support"]
    fig, axes = plt.subplots(len(targets), 1, figsize=(9, 5.0), sharex=True, layout="constrained")
    cols = {k: SERIES[i % len(SERIES)] for i, k in enumerate(range(len(CL)))}
    for ax, k in zip(axes, targets):
        for yi, code in ((1, "000"), (0, "111")):      # baseline on top, selected model below
            left = 0.0
            row = flows[code][k]
            for j in range(len(CL)):
                w = row[j]
                if w <= 0:
                    continue
                ax.barh(yi, w, left=left, color=cols[j] if j != k else INK, height=0.62, edgecolor="white", lw=0.6)
                if w >= 0.07:
                    ax.text(left + w / 2, yi, f"{CL[j]} {w:.0%}", ha="center", va="center", fontsize=7,
                            color="white")
                left += w
        ax.set_yticks([1, 0], ["000", "111"], fontsize=8)
        ax.set_ylabel(f"{CL[k]}\n(n={sup[k]})", rotation=0, ha="right", va="center", fontsize=9)
        ax.grid(False)
        ax.set_xlim(0, 1)
    axes[-1].set_xlabel("share of the class's images predicted as each diagnosis")
    from matplotlib.patches import Patch
    fig.legend([Patch(color=INK)] + [Patch(color=cols[j]) for j in range(len(CL))],
               ["correct diagnosis"] + [f"predicted {c}" for c in CL], loc="outside lower center", ncol=8,
               fontsize=7.5, frameon=False, handlelength=1.2, columnspacing=1.0)
    fig.suptitle(f"Where rare-class images go: baseline 000 vs selected 111 ({tag.replace('px', ' px')}, pooled test sets, "
                 "mean over 3 seeds)", fontsize=9.5, x=0.01, ha="left", color=INK2)
    return [_save(fig, f"fb_rare_flows_{tag}")]


# ---------------------------------------------------------------- feedback 2 (metadata-only)
def fig_meta_only():
    d = _load("meta_only_importance.json")
    if d is None:
        return []
    names = ["all", "no age", "no sex", "no site", "age only", "sex only", "site only"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    x = np.arange(len(names))
    ax.bar(x - 0.19, [d[n]["test"]["bma"] for n in names], 0.38, color=SERIES[1], label="internal test")
    ax.bar(x + 0.19, [d[n]["ext"]["bma"] for n in names], 0.38, color=NEUTRAL, label="ISIC 2018")
    ax.axhline(1 / 7, color=MUTED, lw=0.8, ls="--", label="chance (1/7)")
    ax.set_xticks(x, names, fontsize=8.5, rotation=20)
    ax.set_ylabel("BMA (metadata only)")
    ax.set_title("Which metadata fields carry signal?", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    base = d["all"]["test"]["recall"]
    mat = np.array([[100 * (base[c] - d["all"]["perm"][f]["test_recall"][c]) for c in CL] for f in ("age", "sex", "site")])
    lim = max(5, np.abs(mat).max())
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.0f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(mat[i, j]) > lim * 0.6 else INK)
    ax.set_xticks(range(len(CL)), CL, fontsize=8.5)
    ax.set_yticks(range(3), ["age", "sex", "site"], fontsize=9)
    ax.set_title("Recall lost when a field is shuffled (points)", fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    return [_save(fig, "fb_meta_only")]


def make_local():
    setup_style()
    files = []
    for fn in (lambda: fig_per_class_gains("128px"), lambda: fig_per_class_gains("224px"), fig_gain_vs_frequency,
               lambda: fig_rare_flows("128px"), fig_meta_only):
        files += fn()
    print("wrote", [f.name for f in files])
    return files


# ---------------------------------------------------------------- feedback 2 (feature probes, Colab)
IMG_LABEL = {"gray": "color removed (grayscale)", "blur": "fine texture removed (blur)",
             "context_only": "lesion removed (skin only)", "lesion_only": "surrounding skin removed"}
META_LABEL = {"meta_missing_all": "all metadata blanked", "missing_age": "age blanked", "missing_site": "site blanked",
              "missing_sex": "sex blanked"}


def _bar(ax, y, e, color, label=None, ms=7, marker="o", alpha=1.0):
    if e is None:
        return
    ax.plot([100 * e["lo"], 100 * e["hi"]], [y, y], color=color, lw=2.4, alpha=alpha, solid_capstyle="round")
    ax.plot(100 * e["delta"], y, marker, color=color, ms=ms, mec="white", mew=0.8, label=label, alpha=alpha)


def fig_feature_importance():
    d = _load("feature_importance.json")
    if d is None:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.1]))
    ax = axes[0]
    keys = ["gray", "blur", "context_only", "lesion_only"]
    for i, k in enumerate(keys):
        _bar(ax, i, d["image"][k]["test"], SERIES[0], "internal test" if i == 0 else None)
        _bar(ax, i + 0.25, d["image"][k].get("ext"), NEUTRAL, "ISIC 2018" if i == 0 else None, ms=5, marker="s")
    ax.set_yticks(range(len(keys)), [IMG_LABEL[k] for k in keys], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("BMA lost (points), mean over the 24 models, 95% CI")
    ax.set_title("Image content: what the CNN relies on", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    keys = ["meta_missing_all", "missing_site", "missing_age", "missing_sex"]
    for i, k in enumerate(keys):
        _bar(ax, i, d["meta"][k]["test"], SERIES[1], "blanked at test time" if i == 0 else None)
        pk = {"missing_age": "perm_age", "missing_site": "perm_site", "missing_sex": "perm_sex"}.get(k)
        if pk:
            _bar(ax, i + 0.22, d["meta"][pk]["test"], SERIES[3], "shuffled at test time" if i == 1 else None, ms=5,
                 marker="D")
        fld = k.replace("missing_", "")
        if fld in d.get("drop", {}):
            _bar(ax, i + 0.44, d["drop"][fld]["test"], INK, "retrained without it" if i == 1 else None, ms=5,
                 marker="s")
    ax.set_yticks(range(len(keys)), [META_LABEL[k] for k in keys], fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("BMA lost (points), models with metadata (B on), 95% CI")
    ax.set_title("Metadata fields inside the fused CNN", fontsize=10)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.suptitle("Which inputs matter: BMA lost when one input is removed (internal test set; masks for the lesion "
                 "probes)", fontsize=9.5, x=0.01, ha="left", color=INK2)
    return [_save(fig, "fb_feature_importance")]


def fig_feature_by_class():
    d = _load("feature_importance.json")
    if d is None:
        return []
    rows = [("gray", IMG_LABEL["gray"]), ("blur", IMG_LABEL["blur"]), ("context_only", IMG_LABEL["context_only"]),
            ("lesion_only", IMG_LABEL["lesion_only"]), ("meta_missing_all", "all metadata blanked (B on)"),
            ("missing_site", "site blanked (B on)"), ("missing_age", "age blanked (B on)"),
            ("missing_sex", "sex blanked (B on)")]
    rows = [(k, l) for k, l in rows if d["per_class"].get(k)]
    mat = np.array([[100 * d["per_class"][k][c] for c in CL] for k, _ in rows])
    lim = max(10, np.nanmax(np.abs(mat)))
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.3), layout="constrained")
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:+.0f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(mat[i, j]) > 0.6 * lim else INK)
    ax.set_xticks(range(len(CL)), CL)
    ax.set_yticks(range(len(rows)), [l for _, l in rows], fontsize=8.5)
    ax.grid(False)
    ax.set_title("Recall lost per diagnosis when one input is removed (points, internal test set)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.85, label="recall lost (points)")
    return [_save(fig, "fb_feature_by_class")]


def fig_age_mechanism():
    d = _load("feature_importance.json")
    if d is None or not d.get("age"):
        return []
    labels = ["no metadata (B off)", "metadata (B on)", "B on, age blanked", "B on, site blanked", "B on, sex blanked"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True, layout="constrained")
    for ax, grp, title in zip(axes, ("lt50", "ge50"), ("patients < 50", "patients >= 50")):
        g = d["age"][grp]
        vals = [g[l]["recall"] for l in labels]
        cols = [NEUTRAL, FACTOR_COLOR["B"], SERIES[3], SERIES[4], SERIES[5]]
        ax.bar(range(len(labels)), vals, color=cols, width=0.62)
        for i, v in enumerate(vals):
            if v is not None:
                ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5, color=INK2)
        ax.set_xticks(range(len(labels)), [l.replace(", ", ",\n").replace(" (", "\n(") for l in labels], fontsize=8)
        ax.set_title(f"Melanoma recall, {title} (n = {g['n_melanomas']}, internal + ISIC 2018)", fontsize=9.5)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("melanoma recall (mean over models)")
    fig.suptitle("Is the metadata effect on young patients driven by age?", fontsize=9.5, x=0.01, ha="left", color=INK2)
    return [_save(fig, "fb_age_mechanism")]


def fig_handcrafted():
    d = _load("handcrafted_groups.json")
    if d is None:
        return []
    names = ["color", "texture", "meta", "color+texture", "color+meta", "texture+meta", "color+texture+meta"]
    fig, ax = plt.subplots(figsize=(9.5, 3.4), layout="constrained")
    x = np.arange(len(names))
    for off, (v, colr, lab) in zip((-0.2, 0.2), (("raw", SERIES[0], "raw images"),
                                                ("cc", FACTOR_COLOR["C"], "color-constant images"))):
        ax.bar(x + off, [d[v][n]["test"]["bma"] for n in names], 0.38, color=colr, label=f"{lab}: internal test")
        ax.plot(x + off, [d[v][n]["ext"]["bma"] for n in names], "_", color=INK, ms=14, mew=2,
                label="ISIC 2018" if v == "raw" else None)
    ax.axhline(1 / 7, color=MUTED, lw=0.8, ls="--", label="chance (1/7)")
    ax.set_xticks(x, [n.replace("+", " +\n") for n in names], fontsize=8.5)
    ax.set_ylim(0, 0.72)
    ax.set_ylabel("test BMA (logistic regression)")
    ax.set_title("Hand-crafted feature groups: color vs texture vs metadata", fontsize=10)
    ax.legend(fontsize=7.5, ncol=4, loc="upper center", frameon=False)
    ax.grid(axis="x", visible=False)
    return [_save(fig, "fb_handcrafted")]


def make_colab():
    setup_style()
    files = []
    for fn in (fig_feature_importance, fig_feature_by_class, fig_age_mechanism, fig_handcrafted):
        files += fn()
    print("wrote", [f.name for f in files])
    return files


# ---------------------------------------------------------------- improvements (ideas 1-5)
def fig_improvements():
    """Forest plot: BMA change of each improvement against its reference, with lesion-level 95% CIs."""
    ph, im = _load("../improve/posthoc.json"), _load("../improve/improve_summary.json")
    if ph is None or im is None:
        return []
    c128 = ph["128 px"]["contrasts"]
    rows = [
        ("1  post-hoc logit adjustment on 000\n    vs plain 000", c128["post-hoc LA on 000 vs plain 000"]),
        ("1  post-hoc logit adjustment on 000\n    vs logit adjustment in training (100)", c128["post-hoc LA on 000 vs trained LA (100)"]),
        ("2  3-seed ensemble of 111\n    vs single 111", c128["111 ensemble vs 111 single"]),
        ("1+2  000 ensemble, post-hoc adjustment,\n    temperature vs single 111", ph["recipe"]["128 px"]["contrasts"]["recipe 000 vs single 111"]),
        ("3  metadata without age vs with age\n    (010, 011, 110, 111; replicate)", im["contrasts"]["fb without age (010, 011, 110, 111) vs fb with age (010, 011, 110, 111)"]),
        ("4  color-constancy augmentation (100)\n    vs raw images", im["contrasts"]["imp 100 color-constancy augmentation vs fb 100 (raw)"]),
        ("4  color-constancy augmentation (100)\n    vs fixed color constancy (101)", im["contrasts"]["imp 100 color-constancy augmentation vs fb 101 (fixed color constancy)"]),
        ("5  lesion-centred crop (100, 128 px)\n    vs full image", im["contrasts"]["imp 100 lesion crop vs fb 100 (raw)"]),
        ("5  lesion-centred crop (100, 224 px)\n    vs full image", im["contrasts"]["imp 224 px 100 lesion crop vs e4 224 px 100"]),
    ]
    fig, ax = plt.subplots(figsize=(10, 6.6), layout="constrained")
    marks = (("test", "o", SERIES[0], "internal test"), ("ext", "s", INK, "ISIC 2018"),
             ("unseen", "^", SERIES[2], "ISIC 2018, never-seen sources"))
    for i, (lab, c) in enumerate(rows):
        for j, (st, mk, col, name) in enumerate(marks):
            if st in c:
                _bar(ax, i + 0.22 * j, c[st], col, name if i == 7 else None, ms=6, marker=mk)
    ax.set_yticks([i + 0.22 for i in range(len(rows))], [r[0] for r in rows], fontsize=8.3)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("BMA change (points), lesion-level bootstrap 95% CI")
    ax.set_title("Improvements tried after the follow-up (128 px unless noted)", fontsize=10)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="y", visible=False)
    return [_save(fig, "fb_improvements")]
