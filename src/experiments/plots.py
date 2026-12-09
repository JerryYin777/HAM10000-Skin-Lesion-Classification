"""All metric figures (matplotlib, static PNG). Reads results/summary.json and
tables, so it can be re-run locally on the downloaded results.

Style: fixed categorical order (A = blue, B = orange, C = aqua), one sequential
hue (blue) for magnitude, blue<->red diverging with a gray midpoint for signed
effects, thin marks and hairline grids, legends whenever >= 2 series."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import config as C

# ---------------------------------------------------------------- palette
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
FACTOR_COLOR = {"A": SERIES[0], "B": SERIES[1], "C": SERIES[2]}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
NEUTRAL = "#b9b8b2"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div_br", ["#184f95", "#6da7ec", "#f0efec", "#ec8a89", "#b02a2a"])
FACTOR_LABEL = {"A": "A · logit-adjusted loss", "B": "B · metadata fusion", "C": "C · color constancy"}


def setup_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": INK2, "axes.edgecolor": GRID, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "axes.axisbelow": True, "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)
    return C.FIG_DIR / f"{name}.png"


def _load():
    return json.loads((C.RESULTS / "summary.json").read_text())


# ====================================================================== EDA
def fig_eda(S):
    import dataset as D
    df = D.load_metadata()
    out = []
    # class distribution
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    counts = df.dx.value_counts().reindex(C.CLASSES)
    order = counts.sort_values(ascending=False).index
    cols = ["#e34948" if c in C.MALIGNANT else SERIES[0] for c in order]
    bars = ax.bar(order, counts[order], color=cols, width=0.6)
    for b, c in zip(bars, order):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 80, f"{counts[c]:,}\n{counts[c]/len(df):.1%}",
                ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_ylabel("images")
    ax.set_title("HAM10000 class distribution (largest : smallest = 58 : 1)")
    ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=SERIES[0], label="benign"), Patch(color="#e34948", label="malignant / pre-malignant")],
              loc="upper right", fontsize=8)
    out.append(_save(fig, "eda_class_distribution"))

    # age by class (box) + images per lesion
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw=dict(width_ratios=[2.2, 1]))
    ax = axes[0]
    data = [df.loc[df.dx == c, "age"].dropna() for c in C.CLASSES]
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                    medianprops=dict(color=INK, linewidth=1.2))
    ax.set_xticks(range(1, len(C.CLASSES) + 1), C.CLASSES)   # version-agnostic (labels/tick_labels)
    for p, c in zip(bp["boxes"], C.CLASSES):
        p.set_facecolor("#f3d0cf" if c in C.MALIGNANT else "#cde2fb")
        p.set_edgecolor(INK2)
        p.set_linewidth(0.8)
    ax.set_ylabel("age (years)")
    ax.set_title("Age by diagnosis")
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    ipl = df.groupby("lesion_id").size().value_counts().sort_index()
    ax.bar(ipl.index.astype(str), ipl.values, color=SERIES[0], width=0.6)
    for x, v in zip(ipl.index.astype(str), ipl.values):
        ax.text(x, v, f"{v:,}", ha="center", va="bottom", fontsize=8, color=INK2)
    ax.set_xlabel("images per lesion")
    ax.set_ylabel("lesions")
    ax.set_title("7,470 lesions, 10,015 images")
    ax.grid(axis="x", visible=False)
    out.append(_save(fig, "eda_age_lesions"))

    # site x class heatmap (row-normalized) and source x class
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw=dict(width_ratios=[1.2, 1], wspace=0.5))
    tab = pd.crosstab(df.localization, df.dx).reindex(columns=C.CLASSES)
    tab = tab.loc[tab.sum(1).sort_values(ascending=False).index]
    share = tab.div(tab.sum(1), axis=0)
    ax = axes[0]
    im = ax.imshow(share.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(7), C.CLASSES)
    ax.set_yticks(range(len(share)), [f"{s} ({tab.loc[s].sum()})" for s in share.index], fontsize=8)
    for i in range(share.shape[0]):
        for j in range(7):
            v = share.values[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else INK)
    ax.grid(False)
    ax.set_title("Diagnosis mix by body site (row %)")
    ax = axes[1]
    tab2 = pd.crosstab(df["dataset"], df.dx).reindex(columns=C.CLASSES)
    share2 = tab2.div(tab2.sum(1), axis=0)
    im = ax.imshow(share2.values, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(7), C.CLASSES)
    ax.set_yticks(range(len(share2)), [f"{s} ({tab2.loc[s].sum()})" for s in share2.index], fontsize=8)
    for i in range(share2.shape[0]):
        for j in range(7):
            v = share2.values[i, j]
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else INK)
    ax.grid(False)
    ax.set_title("Diagnosis mix by acquisition source (row %)")
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, format=matplotlib.ticker.PercentFormatter(1, 0))
    out.append(_save(fig, "eda_site_source_heatmaps"))

    # dx_type by class
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    t = pd.crosstab(df.dx, df.dx_type).reindex(C.CLASSES)
    t = t.div(t.sum(1), axis=0)
    left = np.zeros(7)
    for k, col in enumerate(["histo", "follow_up", "consensus", "confocal"]):
        ax.barh(C.CLASSES, t[col], left=left, color=SERIES[k], label=col, height=0.6,
                edgecolor=SURFACE, linewidth=1)
        left += t[col].values
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_title("How the label was confirmed (dx_type) — dropped: it leaks the label", pad=24)
    ax.grid(axis="y", visible=False)
    out.append(_save(fig, "eda_dx_type"))
    return out


# ====================================================================== tuning / curves
def fig_tuning(S):
    if "tuning" not in S:
        return []
    t = pd.DataFrame(S["tuning"]["table"])
    pv = t.pivot(index="lr", columns="epochs", values="val_bma")
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    im = ax.imshow(pv.values, cmap=SEQ, aspect="auto")
    ax.set_xticks(range(pv.shape[1]), [f"{e} ep" for e in pv.columns])
    ax.set_yticks(range(pv.shape[0]), [f"lr {l:g}" for l in pv.index])
    ch = S["tuning"]["chosen"]
    for i, lr in enumerate(pv.index):
        for j, ep in enumerate(pv.columns):
            v = pv.values[i, j]
            chosen = (lr == ch["lr"] and ep == ch["epochs"])
            ax.text(j, i, f"{v:.3f}" + ("\n(chosen)" if chosen else ""), ha="center", va="center", fontsize=8,
                    color="white" if v > np.nanmean(pv.values) else INK, fontweight="bold" if chosen else None)
    ax.grid(False)
    ax.set_title("Config 000 validation BMA (2 seeds)")
    fig.colorbar(im, ax=ax, fraction=0.05)
    return [_save(fig, "tuning_heatmap")]


def fig_curves(recs_main):
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for code, col in (("000", NEUTRAL), ("100", FACTOR_COLOR["A"]), ("010", FACTOR_COLOR["B"]),
                      ("001", FACTOR_COLOR["C"]), ("111", INK)):
        rs = [r for r in recs_main if r["code"] == code]
        if not rs:
            continue
        v = np.array([[e["val_bma"] for e in r["curve"]] for r in rs])
        x = np.arange(1, v.shape[1] + 1)
        ax.plot(x, v.mean(0), color=col, lw=2, label=code)
        ax.fill_between(x, v.min(0), v.max(0), color=col, alpha=0.12, lw=0)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation BMA")
    ax.set_title("Validation BMA during training (mean, range over 3 seeds)")
    ax.legend(title="config ABC", ncol=5, fontsize=8, loc="lower right")
    return [_save(fig, "training_curves")]


# ====================================================================== main factorial
def fig_main_ablation(S, tag="main", name="main_ablation"):
    if tag not in S:
        return []
    cfg = pd.DataFrame(S[tag]["configs"]).set_index("code").reindex(C.CONFIGS)
    boot = S[tag]["bootstrap_test"]["config"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=False)
    for ax, (metric, title) in zip(axes, (("test_bma", "Lesion-grouped test set (HAM10000)"),
                                          ("ext_bma", "External ISIC 2018 test set"))):
        m, s = cfg[metric], cfg[metric + "_std"]
        x = np.arange(8)
        best = S[tag]["best_code_by_val"]
        cols = [INK if c == best else (NEUTRAL if c == "000" else SERIES[0]) for c in cfg.index]
        ax.bar(x, m, color=cols, width=0.55, yerr=s, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
        for i, c in enumerate(cfg.index):
            ax.text(i, m[c] + s[c] + 0.004, f"{m[c]:.3f}", ha="center", va="bottom", fontsize=8, color=INK2)
        lo = np.nanmin(m - s)
        ax.set_ylim(max(0, lo - 0.06), np.nanmax(m + s) + 0.04)
        ax.set_xticks(x, [f"{c}\n" + "+".join([f for f, b in zip("ABC", c) if b == "1"] or ["base"]) for c in cfg.index],
                      fontsize=8)
        ax.set_ylabel("BMA (mean ± std, 3 seeds)")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)
        if metric == "test_bma":
            for yv, lab, ls in ((0.65, "proposal pass mark 0.65", ":"), (0.72, "proposal target 0.72", "--")):
                if ax.get_ylim()[0] < yv < ax.get_ylim()[1]:
                    ax.axhline(yv, color=MUTED, lw=0.9, ls=ls, zorder=0, label=lab)
            ax.legend(fontsize=7, loc="upper left", handlelength=2.2)
    fig.suptitle(f"2×2×2 factorial ablation ({'128' if tag == 'main' else '224'} px, ResNet-18). "
                 f"Dark bar = best config by validation BMA ({S[tag]['best_code_by_val']})",
                 fontsize=10, x=0.01, ha="left", color=INK2)
    return [_save(fig, name)]


def fig_effects(S, tag="main", name="main_effects"):
    if tag not in S or "effects" not in S[tag]:
        return []
    b = S[tag]
    rows = []
    for setname, key, lab in (("test", "bootstrap_test", "HAM10000 test"), ("ext", "bootstrap_ext", "ISIC 2018 test")):
        if key not in b:
            continue
        for f in "ABC":
            p = b[key]["paired"][f"main_{f}"]
            rows.append(dict(set=lab, f=f, d=p["delta"], lo=p["ci"][0], hi=p["ci"][1], p=p["p"]))
    if "ext_new_site_main_C" in b:
        p = b["ext_new_site_main_C"]
        rows.append(dict(set="ISIC 2018 unseen site", f="C", d=p["delta"], lo=p["ci"][0], hi=p["ci"][1], p=p["p"]))
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(df) + 1.2))
    ylab = []
    for i, r in df.iterrows():
        ax.plot([r.lo, r.hi], [i, i], color=FACTOR_COLOR[r.f], lw=2, solid_capstyle="round")
        ax.plot(r.d, i, "o", color=FACTOR_COLOR[r.f], ms=7, mec=SURFACE, mew=1.5)
        ax.text(max(r.hi, r.d) + 0.003, i, (f"{r.d:+.3f}  (p≤{0.002:.3f})" if r.p <= 0.0021 else f"{r.d:+.3f}  (p={r.p:.3f})"), va="center", fontsize=8, color=INK2)
        ylab.append(f"{FACTOR_LABEL[r.f]} — {r.set}")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(df)), ylab, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("main effect on BMA (on − off), 95% lesion-level bootstrap CI")
    ax.set_title("Main effects of the three improvements")
    lo, hi = df.lo.min(), df.hi.max()
    ax.set_xlim(min(lo, 0) - 0.01, hi + 0.06)
    return [_save(fig, name)]


def fig_per_class_effects(S, tag="main", name="per_class_effects"):
    if tag not in S or "per_class_effects" not in S[tag]:
        return []
    pce = S[tag]["per_class_effects"]
    M_ = np.array([[pce[f][c] for c in C.CLASSES] for f in "ABC"])
    v = np.nanmax(np.abs(M_))
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    im = ax.imshow(M_, cmap=DIV, vmin=-v, vmax=v, aspect="auto")
    for i in range(3):
        for j in range(7):
            ax.text(j, i, f"{M_[i, j]*100:+.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(M_[i, j]) > 0.65 * v else INK)
    ax.set_xticks(range(7), C.CLASSES)
    ax.set_yticks(range(3), [FACTOR_LABEL[f] for f in "ABC"])
    ax.grid(False)
    ax.set_title("Main effect on per-class recall (percentage points, test set)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, format=matplotlib.ticker.PercentFormatter(1, 0))
    return [_save(fig, name)]


def fig_interactions(S, tag="main", name="interactions"):
    if tag not in S:
        return []
    cfg = pd.DataFrame(S[tag]["configs"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), sharey=True, layout="constrained")
    pairs = (("A", "B"), ("A", "C"), ("B", "C"))
    col = {"A": "A", "B": "B", "C": "Cc"}
    for ax, (f1, f2) in zip(axes, pairs):
        for lvl, ls, colr in ((0, "-", NEUTRAL), (1, "-", FACTOR_COLOR[f2])):
            sub = cfg[cfg[col[f2]] == lvl].groupby(col[f1])["test_bma"].mean()
            ax.plot([0, 1], sub.values, ls, color=colr, lw=2, marker="o", ms=6,
                    label=f"{f2} {'on' if lvl else 'off'}")
        ax.set_xticks([0, 1], [f"{f1} off", f"{f1} on"])
        ax.set_title(f"{f1} × {f2}")
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("test BMA (mean over runs)")
    fig.suptitle("Two-way interaction plots (parallel lines = no interaction)", fontsize=10, x=0.01, ha="left",
                 color=INK2)
    return [_save(fig, name)]


def fig_confusions(S, tag="main"):
    if tag not in S:
        return []
    b = S[tag]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, title in ((axes[0], "confusion_000", "Baseline 000"),
                           (axes[1], "confusion_best", f"Best config {b['best_code_by_val']}")):
        cm = np.array(b[key]["confusion"], float)
        cmn = cm / cm.sum(1, keepdims=True)
        im = ax.imshow(cmn, cmap=SEQ, vmin=0, vmax=1)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cmn[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=6.5,
                        color="white" if cmn[i, j] > 0.55 else INK)
        ax.set_xticks(range(7), C.CLASSES)
        ax.set_yticks(range(7), C.CLASSES)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.grid(False)
        ax.set_title(f"{title} — BMA {b[key]['bma']:.3f} (seed ensemble)")
    fig.colorbar(im, ax=axes, fraction=0.025)
    return [_save(fig, "confusion_matrices")]


def fig_reliability(S, tag="main"):
    if tag not in S:
        return []
    b = S[tag]
    best = b["best_code_by_val"]
    cfg = pd.DataFrame(b["configs"]).set_index("code")
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8)
    for code, colr in {"000": NEUTRAL, "100": FACTOR_COLOR["A"], best: INK}.items():
        rel = b["reliability"][code]
        ece_ens = sum(r["n"] * abs(r["acc"] - r["conf"]) for r in rel if r["n"]) / sum(r["n"] for r in rel)
        rows = [r for r in rel if r["n"] >= 10]
        ax.plot([r["conf"] for r in rows], [r["acc"] for r in rows], "-o", color=colr, ms=4, lw=1.6,
                label=f"{code}  ECE {ece_ens:.3f}")
    ax.set_xlabel("confidence")
    ax.set_ylabel("accuracy")
    ax.set_title("Reliability (test, seed ensemble)")
    ax.legend(fontsize=8, loc="upper left")
    return [_save(fig, "reliability")]


# ====================================================================== supplementary
def fig_baselines(S):
    if "baselines" not in S or "main" not in S:
        return []
    bl = S["baselines"]
    rows = [("Majority class (always nv)", bl["majority"]["test"]["bma"], 0)]
    for key, lab in (("logreg|img|raw", "Logistic regression, color + LBP"),
                     ("logreg|img+meta|raw", "Logistic regression, + metadata"),
                     ("lgbm|img+meta|raw", "LightGBM, color + LBP + metadata"),
                     ("rf|img+meta|raw", "Random forest, color + LBP + metadata")):
        if key in bl:
            rows.append((lab, bl[key]["test"]["bma"], 0))
    if "meta_mlp|la" in bl:
        rows.append(("Metadata-only MLP (logit-adjusted)", bl["meta_mlp|la"]["test_bma_mean"],
                     bl["meta_mlp|la"]["test_bma_std"]))
    cfg = pd.DataFrame(S["main"]["configs"]).set_index("code")
    best = S["main"]["best_code_by_val"]
    rows.append(("ResNet-18 baseline (000)", cfg.loc["000", "test_bma"], cfg.loc["000", "test_bma_std"]))
    rows.append((f"ResNet-18 selected ({best})", cfg.loc[best, "test_bma"], cfg.loc[best, "test_bma_std"]))
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    labs, vals, errs = zip(*rows)
    cols = [NEUTRAL] * (len(rows) - 2) + [SERIES[0], INK]
    ax.barh(labs, vals, xerr=errs, color=cols, height=0.55, error_kw=dict(ecolor=INK2, lw=1, capsize=3))
    for i, (v, e) in enumerate(zip(vals, errs)):
        ax.text(v + e + 0.012, i, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("test BMA (lesion-grouped test set)")
    ax.set_title("E1 baselines vs the deep models")
    ax.grid(axis="y", visible=False)
    return [_save(fig, "baselines")]


def fig_e2(S):
    if "e2" not in S:
        return []
    t = pd.DataFrame(S["e2"])
    order = ["CE (baseline, 000)", "wce", "focal", "balsamp", "la_tau0.5", "LA tau=1 (100)", "la_tau1.5"]
    lab = {"wce": "Weighted CE", "focal": "Focal (γ=2)", "balsamp": "Class-balanced sampling",
           "la_tau0.5": "LA τ=0.5", "la_tau1.5": "LA τ=1.5"}
    t = t.set_index("method").reindex([o for o in order if o in set(t.method)])
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cols = [NEUTRAL if "baseline" in m else (FACTOR_COLOR["A"] if ("LA" in m or "la_" in m) else SERIES[6])
            for m in t.index]
    ax.barh([lab.get(m, m) for m in t.index], t["bma"], color=cols, height=0.55)
    for i, (m, v) in enumerate(zip(t.index, t["bma"])):
        ax.text(v + 0.003, i, f"{v:.3f}  (mel {t.loc[m, 'mel_sens']:.2f})", va="center", fontsize=8, color=INK2)
    ax.invert_yaxis()
    lo = t["bma"].min()
    ax.set_xlim(lo - 0.06, t["bma"].max() + 0.06)
    ax.set_xlabel("test BMA (seed 0, indicative)")
    ax.set_title("E2 imbalance alternatives (image only, raw color)")
    ax.grid(axis="y", visible=False)
    return [_save(fig, "e2_imbalance")]


def fig_e3(S):
    if "e3" not in S:
        return []
    e = S["e3"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), gridspec_kw=dict(width_ratios=[1, 1.5]))
    ax = axes[0]
    vals = [e["grouped"]["test_bma"], e["random"]["test_bma"]]
    errs = [e["grouped"]["test_bma_std"], e["random"]["test_bma_std"]]
    ax.bar(["lesion-grouped\nsplit", "random image\nsplit"], vals, yerr=errs, color=[SERIES[0], SERIES[7]],
           width=0.5, error_kw=dict(ecolor=INK2, capsize=3, lw=1))
    for i, v in enumerate(vals):
        ax.text(i, v + errs[i] + 0.006, f"{v:.3f}", ha="center", fontsize=9, color=INK2)
    ax.set_ylim(0.5, max(vals) + 0.08)
    ax.set_ylabel("test BMA (config 000, 3 seeds)")
    ax.set_title(f"Random split: {e['inflation']:+.3f} BMA (95% CI spans 0)", fontsize=10)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    if "did" in e:
        d = e["did"]
        x = np.arange(2)
        g = [d["grouped_single"], d["grouped_multi"]]
        r = [d["random_single"], d["random_multi_leaked"]]
        ax.bar(x - 0.18, g, 0.34, color=SERIES[0], label="lesion-grouped split (unseen lesions)")
        ax.bar(x + 0.18, r, 0.34, color=SERIES[7], label="random split")
        for i in range(2):
            ax.text(i - 0.18, g[i] + 0.006, f"{g[i]:.3f}", ha="center", fontsize=8, color=INK2)
            ax.text(i + 0.18, r[i] + 0.006, f"{r[i]:.3f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, [f"single-image lesions\n(cannot leak) {d['gain_single']:+.3f}",
                          f"multi-image lesions\n(seen in train if random) {d['gain_multi']:+.3f}"], fontsize=8)
        ax.set_ylim(0.5, max(g + r) + 0.1)
        ax.set_title(f"Leakage DiD: {d['leakage_did']:+.3f} (point estimate; wide CI)", fontsize=10)
        ax.legend(fontsize=8, loc="upper right")
        ax.grid(axis="x", visible=False)
    return [_save(fig, "e3_leakage")]


def fig_e4(S):
    out = []
    if "main" in S and "e4_224" in S and "effects" in S["e4_224"]:
        fig, ax = plt.subplots(figsize=(6.2, 3.0))
        x = np.arange(3)
        for k, (tag, lab, col) in enumerate((("main", "128 px", SERIES[0]), ("e4_224", "224 px", INK))):
            pr = S[tag]["bootstrap_test"]["paired"]
            d = [pr[f"main_{f}"]["delta"] for f in "ABC"]
            lo = [pr[f"main_{f}"]["delta"] - pr[f"main_{f}"]["ci"][0] for f in "ABC"]
            hi = [pr[f"main_{f}"]["ci"][1] - pr[f"main_{f}"]["delta"] for f in "ABC"]
            ax.errorbar(x + (k - 0.5) * 0.25, d, yerr=[lo, hi], fmt="o", color=col, ms=7, capsize=3, lw=1.5,
                        label=lab)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [FACTOR_LABEL[f] for f in "ABC"], fontsize=8)
        ax.set_ylabel("main effect on test BMA")
        ax.set_title("E4: do the conclusions hold at 224 px?")
        ax.legend(fontsize=8)
        ax.grid(axis="x", visible=False)
        out.append(_save(fig, "e4_resolution_effects"))
    if "e4_effb0" in S:
        ef = pd.DataFrame(S["e4_effb0"]["effnet"]).set_index("code")
        rn = pd.DataFrame(S["e4_effb0"]["resnet"]).set_index("code")
        codes = list(ef.index)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
        x = np.arange(len(codes))
        for ax, (m, lab) in zip(axes, (("test_bma", "test BMA (mean ± std, 3 seeds)"),
                                       ("img_per_s", "training throughput (img/s)"))):
            ax.bar(x - 0.15, rn.loc[codes, m], 0.3, color=SERIES[0], label="ResNet-18",
                   yerr=rn.loc[codes, m + "_std"] if m == "test_bma" else None, error_kw=dict(capsize=3, lw=1))
            ax.bar(x + 0.15, ef.loc[codes, m], 0.3, color=SERIES[1], label="EfficientNet-B0",
                   yerr=ef.loc[codes, m + "_std"] if m == "test_bma" else None, error_kw=dict(capsize=3, lw=1))
            ax.set_xticks(x, codes)
            ax.set_title(lab)
            if m == "test_bma":
                ax.legend(fontsize=8, loc="upper left")
            ax.grid(axis="x", visible=False)
            if m == "test_bma":
                lo = min(rn.loc[codes, m].min(), ef.loc[codes, m].min())
                ax.set_ylim(lo - 0.08, None)
        fig.suptitle("E4: ResNet-18 vs EfficientNet-B0 at 128 px", fontsize=10, x=0.01, ha="left", color=INK2)
        out.append(_save(fig, "e4_effnet"))
    return out


def fig_tta(S, tag="main"):
    if tag not in S:
        return []
    t = S[tag]["tta"]
    codes = C.CONFIGS
    fig, ax = plt.subplots(figsize=(7, 2.8))
    d = [t[c]["delta"] for c in codes]
    lo = [t[c]["delta"] - t[c]["ci"][0] for c in codes]
    hi = [t[c]["ci"][1] - t[c]["delta"] for c in codes]
    best = S[tag]["best_code_by_val"]
    for i, c in enumerate(codes):
        ax.errorbar(i, d[i], yerr=[[lo[i]], [hi[i]]], fmt="o", color=INK if c == best else SERIES[0], ms=7,
                    capsize=3, lw=1.5)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(8), codes)
    ax.set_ylabel("Δ test BMA (TTA − none)")
    ax.set_title(f"E5: 8-view dihedral TTA (best config {best}: {t[best]['no_tta']:.3f} → {t[best]['tta']:.3f})")
    ax.grid(axis="x", visible=False)
    return [_save(fig, "e5_tta")]


def fig_external_sources(S, tag="main"):
    if tag not in S or "subgroups_ext" not in S[tag]:
        return []
    sg = S[tag]["subgroups_ext"]
    best = S[tag]["best_code_by_val"]
    codes = [c for c in ("000", "001", "010", "100", best) if c in sg]
    codes = list(dict.fromkeys(codes))
    sources = ["vidir_molemax", "vidir_modern", "rosendahl", "external"]   # vienna_dias: 19 images, too few
    sources = [s for s in sources if s in sg[codes[0]]["source"]]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    w = 0.8 / len(codes)
    colmap = {"000": NEUTRAL, "100": FACTOR_COLOR["A"], "010": FACTOR_COLOR["B"], "001": FACTOR_COLOR["C"]}
    for k, c in enumerate(codes):
        vals = [sg[c]["source"][s] if sg[c]["source"][s] is not None else np.nan for s in sources]
        ax.bar(np.arange(len(sources)) + (k - len(codes) / 2 + 0.5) * w, vals, w * 0.9,
               color=colmap.get(c, INK), label=c)
    n = sg[codes[0]]["source_n"]
    ax.set_xticks(range(len(sources)), [f"{s}\n(n={n.get(s, 0)})" for s in sources], fontsize=8)
    ax.set_ylabel("BMA")
    ax.set_title("ISIC 2018 test set by source ('external' = sources never seen in training)")
    ax.set_ylim(0.4, 0.82)
    ax.legend(title="config", fontsize=8, ncol=len(codes))
    ax.grid(axis="x", visible=False)
    return [_save(fig, "external_by_source")]


def fig_subgroups(S, tag="main"):
    if tag not in S:
        return []
    sg = S[tag]["subgroups_test"]
    best = S[tag]["best_code_by_val"]
    codes = list(dict.fromkeys(["000", "010", best]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.0), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axes[0]
    bins = list(sg["000"]["age"].keys())
    w = 0.8 / len(codes)
    colmap = {"000": NEUTRAL, "010": FACTOR_COLOR["B"]}
    for k, c in enumerate(codes):
        vals = [sg[c]["age"][b]["acc"] if sg[c]["age"][b]["acc"] is not None else np.nan for b in bins]
        ax.bar(np.arange(len(bins)) + (k - len(codes) / 2 + 0.5) * w, vals, w * 0.9, color=colmap.get(c, INK), label=c)
    ax.set_xticks(range(len(bins)), [f"{b}\n(n={sg['000']['age'][b]['n']})" for b in bins], fontsize=8)
    ax.set_ylabel("accuracy")
    ax.set_title("Accuracy by age group (test)")
    ax.legend(title="config", fontsize=8, ncol=3)
    ax.set_ylim(0.4, 1.0)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    pairs = [("000", "010"), ("100", "110"), ("001", "011"), ("101", "111")]
    for j, key in enumerate(("mel_recall_age_lt50", "mel_recall_age_ge50")):
        off = [sg[a][key] for a, _ in pairs]
        on = [sg[b][key] for _, b in pairs]
        ax.bar(j - 0.17, np.mean(off), 0.32, color=NEUTRAL, label="B off" if j == 0 else None)
        ax.bar(j + 0.17, np.mean(on), 0.32, color=FACTOR_COLOR["B"], label="B on (metadata)" if j == 0 else None)
        for o, n in zip(off, on):
            ax.plot([j - 0.17, j + 0.17], [o, n], color=INK2, lw=0.8, marker="o", ms=3.5)
        ax.text(j, max(max(off), max(on)) + 0.05, f"{(np.mean(on) - np.mean(off)) * 100:+.1f} pts",
                ha="center", fontsize=9, color=INK, fontweight="bold")
    ax.set_xticks([0, 1], [f"age < 50\n(n={sg['000']['mel_recall_age_lt50_n']} mel)",
                          f"age \u2265 50\n(n={sg['000']['mel_recall_age_ge50_n']} mel)"], fontsize=8)
    ax.set_ylabel("melanoma recall")
    ax.set_title("Metadata lowers melanoma recall under 50")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    return [_save(fig, "subgroups_age")]


def fig_metadata_risk(S, tag="main"):
    """Single-panel version of the melanoma-recall-by-age result (B off vs on, all A x C cells)."""
    if tag not in S or "subgroups_test" not in S[tag]:
        return []
    sg = S[tag]["subgroups_test"]
    pairs = [("000", "010"), ("100", "110"), ("001", "011"), ("101", "111")]
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    for j, key in enumerate(("mel_recall_age_lt50", "mel_recall_age_ge50")):
        off = [sg[a][key] for a, _ in pairs]
        on = [sg[b][key] for _, b in pairs]
        ax.bar(j - 0.18, np.mean(off), 0.34, color=NEUTRAL, label="without metadata" if j == 0 else None)
        ax.bar(j + 0.18, np.mean(on), 0.34, color=FACTOR_COLOR["B"], label="with metadata (B)" if j == 0 else None)
        for o, n in zip(off, on):
            ax.plot([j - 0.18, j + 0.18], [o, n], color=INK2, lw=0.8, marker="o", ms=3.5)
        ax.text(j, max(max(off), max(on)) + 0.05, f"{(np.mean(on) - np.mean(off)) * 100:+.1f} pts",
                ha="center", fontsize=10, color=INK, fontweight="bold")
    ax.set_xticks([0, 1], [f"patients < 50\n({sg['000']['mel_recall_age_lt50_n']} melanoma images)",
                          f"patients \u2265 50\n({sg['000']['mel_recall_age_ge50_n']} melanoma images)"], fontsize=9)
    ax.set_ylabel("melanoma recall (test)")
    ax.set_ylim(0, 1)
    ax.set_title("Melanoma recall by age, without vs with metadata")
    ax.text(0.5, -0.30, "mean of the 4 A x C cells; lines = cells. Under-50 drop not significant (37 melanomas)",
            transform=ax.transAxes, ha="center", fontsize=7, color=INK2)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    return [_save(fig, "metadata_risk")]


def fig_gradcam_focus(S):
    """Grad-CAM lesion focus per config at 128 px (main) and 224 px (E4), with the
    lesion-area share / uniform-map reference and a centre-only prior baseline."""
    if "gradcam" not in S:
        return []
    g = S["gradcam"]
    tags = [(t, lab, col) for t, lab, col in (("main", "128 px", "#9ec5f4"), ("e4_224", "224 px", "#184f95"))
            if g.get(t)]
    if not tags:
        return []
    codes = [c for c in C.CONFIGS if c in g[tags[0][0]]]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    w = 0.8 / len(tags)
    x = np.arange(len(codes))
    for ax, (k, lab, ref, reflab) in zip(axes, (
            ("energy_in_lesion", "share of CAM mass inside the lesion", "lesion_area", "lesion area share"),
            ("corner_energy", "share of CAM mass in dark corners", "corner_uniform", "uniform map"))):
        for t, (tag, tlab, col) in enumerate(tags):
            v = [g[tag][c][k] for c in codes]
            xs = x + (t - (len(tags) - 1) / 2) * w
            ax.bar(xs, v, w * 0.92, color=col, label=tlab)
            for xi, vi in zip(xs, v):
                ax.text(xi, vi + 0.006, f"{vi:.2f}", ha="center", fontsize=6.5, color=INK2)
        r = g[tags[0][0]][codes[0]][ref]
        ax.axhline(r, color=MUTED, lw=0.9, ls="--", label=reflab)
        cp = g.get("main_center_prior")
        if cp is not None:
            ax.axhline(cp[k], color=SERIES[3], lw=1.2, label="centre-only prior")
        ax.set_xticks(x, codes)
        ax.set_title(lab)
        top = max([g[tag][c][k] for tag, _, _ in tags for c in codes] + [r] + ([cp[k]] if cp else []))
        ax.set_ylim(0, top * 1.25)
        ax.grid(axis="x", visible=False)
        ax.legend(fontsize=7.5, loc="upper left", ncol=2)
    fig.suptitle("Grad-CAM (layer4) vs expert lesion masks on the 1,502 test images; mean over 3 seeds",
                 fontsize=10, x=0.01, ha="left", color=INK2)
    return [_save(fig, "gradcam_focus")]


def make_all(include_eda=True):
    setup_style()
    S = _load()
    from .analysis import load_runs
    files = []
    if include_eda:
        try:
            files += fig_eda(S)
        except Exception as e:  # noqa: BLE001
            print("EDA figures failed:", e)
    recs_main = [r for r in load_runs("main_")]
    for fn in (fig_tuning, lambda s: fig_curves(recs_main), fig_main_ablation, fig_effects, fig_per_class_effects,
               fig_interactions, fig_confusions, fig_reliability, fig_baselines, fig_e2, fig_e3, fig_e4, fig_tta,
               fig_external_sources, fig_subgroups, fig_metadata_risk, fig_gradcam_focus,
               lambda s: fig_main_ablation(s, "e4_224", "e4_224_ablation"),
               lambda s: fig_effects(s, "e4_224", "e4_224_effects"),
               lambda s: fig_per_class_effects(s, "e4_224", "e4_224_per_class_effects")):
        try:
            files += fn(S)
        except Exception as e:  # noqa: BLE001
            import traceback
            print("figure failed:", getattr(fn, "__name__", fn), e)
            traceback.print_exc()
    print(f"[plots] wrote {len(files)} figures to {C.FIG_DIR}")
    return files
