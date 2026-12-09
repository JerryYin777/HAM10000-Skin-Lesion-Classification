"""Demo: classify the sample dermoscopic images in demo/samples with the trained model.

    python demo/demo.py                      # all images in demo/samples  -> results/demo/
    python demo/demo.py path/to/img.jpg ...  # your own images or folders  -> results/demo/custom/

1. loads the pre-trained model checkpoints/ham10000_resnet18_224_ensemble.pt (downloaded from the GitHub
   release on first use, 64 MB),
2. predicts the 7 diagnoses for every image (CPU is fine, about 0.1 s per image),
3. writes results/demo/predictions.csv, results/demo/predictions.png and results/demo/summary.txt
   (results/demo/custom/ for your own images, so the bundled example outputs stay as they are).

When demo/samples/labels.csv is present (it is for the bundled samples), the true diagnosis is shown next to
the prediction. The samples come from the lesion-grouped TEST split, so the model never saw them in training
or model selection.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import config as C  # noqa: E402
from model import load_final, predict_images  # noqa: E402
from utils import ensure_checkpoint, list_images  # noqa: E402

SAMPLES = REPO / "demo" / "samples"
OUT = REPO / "results" / "demo"
INK, MUTED, GOOD, BAD, BAR = "#1F2937", "#6B7280", "#1B7F4C", "#B42318", "#2F6DB5"


def get_model(device):
    return load_final(ensure_checkpoint(C.FINAL_CKPT), device)


def figure(df, paths, probs, classes, path):
    n = len(paths)
    cols = 2
    rows = int(np.ceil(n / cols))
    height = 2.35 * rows + 0.4
    fig, axes = plt.subplots(rows, 2 * cols, figsize=(13, height),
                             gridspec_kw=dict(width_ratios=[1, 1.35] * cols, wspace=0.35, hspace=0.55,
                                              left=0.02, right=0.99, top=1 - 0.75 / height, bottom=0.03))
    axes = np.atleast_2d(axes)
    for ax in axes.ravel():
        ax.axis("off")
    for i, (p, row) in enumerate(zip(paths, df.itertuples())):
        r, c = divmod(i, cols)
        ai, ab = axes[r, 2 * c], axes[r, 2 * c + 1]
        ai.imshow(Image.open(p).convert("RGB"))
        truth = getattr(row, "true_label", None)
        ok = truth is None or not isinstance(truth, str) or truth == row.prediction
        title = f"{row.image}\npred: {row.prediction} ({row.confidence:.0%})"
        if isinstance(truth, str):
            title += f"  |  true: {truth}"
        ai.set_title(title, fontsize=8.5, color=INK if ok else BAD, loc="left")
        ab.axis("on")
        k = probs[i].argmax()
        colors = [BAR if j != k else (GOOD if ok else BAD) for j in range(len(classes))]
        ab.barh(range(len(classes)), probs[i], color=colors, height=0.7)
        ab.set_yticks(range(len(classes)), classes, fontsize=8, color=INK)
        ab.invert_yaxis()
        ab.set_xlim(0, 1)
        ab.set_xticks([0, 0.5, 1], ["0", "0.5", "1"], fontsize=7, color=MUTED)
        for s in ("top", "right"):
            ab.spines[s].set_visible(False)
        ab.tick_params(length=0)
    fig.suptitle("HAM10000 demo: calibrated class probabilities of the 3-model ResNet-18 ensemble (224 px)",
                 fontsize=11, color=INK, x=0.02, y=1 - 0.12 / height, ha="left")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(argv):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = get_model(device)
    paths = list_images(argv or [SAMPLES])
    if not paths:
        sys.exit("no images found")
    t0 = time.time()
    probs = predict_images(model, paths, meta["img_size"], device)
    dt = time.time() - t0
    classes = meta["classes"]
    top = probs.argmax(1)
    df = pd.DataFrame({"image": [p.stem for p in paths], "prediction": [classes[k] for k in top],
                       "diagnosis": [meta["class_names"][classes[k]] for k in top],
                       "confidence": probs.max(1).round(4)})
    labels = SAMPLES / "labels.csv"
    if labels.exists():
        truth = pd.read_csv(labels).set_index("image_id")["dx"]
        true = [truth.get(s, np.nan) for s in df["image"]]
        if any(isinstance(t, str) for t in true):          # only when some inputs are bundled samples
            df.insert(1, "true_label", true)
    for k, c in enumerate(classes):
        df[f"p_{c}"] = probs[:, k].round(4)

    out = OUT / "custom" if argv else OUT
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "predictions.csv", index=False, lineterminator="\n")
    figure(df, paths, probs, classes, out / "predictions.png")
    lines = [f"model: {C.FINAL_CKPT.name} ({len(model.members)} x ResNet-18, {meta['img_size']} px, "
             f"post-hoc logit adjustment, temperature {meta['temperature']:.2f})",
             f"device: {device}; {len(paths)} images in {dt:.1f} s", ""]
    show = ["image"] + (["true_label"] if "true_label" in df else []) + ["prediction", "confidence"]
    lines.append(df[show].to_string(index=False))
    if "true_label" in df and df["true_label"].notna().any():
        m = df["true_label"].notna()
        acc = (df.loc[m, "true_label"] == df.loc[m, "prediction"]).mean()
        lines += ["", f"correct: {int(round(acc * m.sum()))} / {int(m.sum())} labelled images ({acc:.0%})"]
        test = meta.get("info", {}).get("metrics", {}).get("test")
        if test:
            ext = meta["info"]["metrics"].get("ext", {})
            lines.append(f"(balanced multi-class accuracy of this model on the whole internal test set: {test['bma']:.3f}"
                         + (f"; on the external ISIC 2018 test set: {ext['bma']:.3f})" if ext else ")"))
    rel = out.relative_to(REPO).as_posix()
    lines += ["", f"wrote {rel}/predictions.csv, {rel}/predictions.png, {rel}/summary.txt"]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n", encoding="utf8", newline="\n")
    print(text)
    return df


if __name__ == "__main__":
    main(sys.argv[1:])
