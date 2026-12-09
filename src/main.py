"""Entry point: HAM10000 7-class skin-lesion classification (EE P 596 final project).

    python src/main.py predict demo/samples                 classify images with the trained model (CPU is fine)
    python src/main.py prepare                              download HAM10000 + ISIC 2018 test set, split, caches
    python src/main.py build-final                          train the final model and write its checkpoint (GPU)
    python src/main.py evaluate                             evaluate the checkpoint on val / test / ISIC 2018
    python src/main.py train --config 100 --seed 0          train one configuration of the factorial
    python src/main.py study                                the complete 2x2x2 factorial study (GPU, ~80 min on an L4)
    python src/main.py followup                             feedback probes + improvement experiments (GPU, ~70 min)
    python src/main.py analyze                              statistics, tables and figures from saved predictions (CPU)
    python src/main.py smoke                                CPU smoke test of every stage on synthetic images

Global options (before the command): --data-dir, --results-dir, --checkpoint-dir, --device.
Hyper-parameters and paths are documented in src/config.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


# ====================================================================== commands
def cmd_predict(a):
    import numpy as np
    import pandas as pd
    import torch

    import config as C
    from model import load_final, predict_images
    from utils import ensure_checkpoint, list_images

    ckpt = Path(a.checkpoint) if a.checkpoint else C.FINAL_CKPT
    if a.checkpoint and not ckpt.exists():
        sys.exit(f"checkpoint not found: {ckpt}")
    ckpt = ensure_checkpoint(ckpt)
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_final(ckpt, device)
    paths = list_images(a.inputs)
    if not paths:
        sys.exit("no images found")
    t0 = time.time()
    probs = predict_images(model, paths, meta["img_size"], device)
    dt = time.time() - t0
    classes = meta["classes"]
    top = probs.argmax(1)
    df = pd.DataFrame({"image": [p.name for p in paths], "prediction": [classes[k] for k in top],
                       "diagnosis": [meta["class_names"][classes[k]] for k in top],
                       "confidence": probs.max(1).round(4)})
    for k, c in enumerate(classes):
        df[f"p_{c}"] = probs[:, k].round(4)
    out = Path(a.output) if a.output else C.RESULTS / "predictions.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")
    with pd.option_context("display.width", 140, "display.max_columns", 20):
        print(df[["image", "prediction", "diagnosis", "confidence"]].to_string(index=False))
    print(f"\n{len(paths)} images in {dt:.1f}s on {device}; wrote {out}")
    return df


def _require_prepared():
    """Exit with a hint when the image caches built by `prepare` are missing."""
    import config as C
    if not any(C.CACHE_DIR.glob("ham_raw_*.npy")):
        sys.exit(f"the dataset is not prepared (no image caches in {C.CACHE_DIR}): "
                 "run `python src/main.py prepare` first (downloads about 3 GB)")


def cmd_prepare(a):
    import pipeline as PL
    PL.stage("env", PL.env_info)
    PL.stage("prepare", PL.prepare)
    _status(PL)


def cmd_train(a):
    import config as C
    import pipeline as PL
    from train import run_many, spec_from_code
    _require_prepared()
    hp = dict(lr=a.lr or C.TUNED["lr"], epochs=a.epochs or C.TUNED["epochs"])
    ctx = PL.make_ctx(a.device)
    spec = spec_from_code(a.config, a.seed, group="cli", prefix=f"cli{a.img_size}", lr=hp["lr"],
                          epochs=hp["epochs"], img_size=a.img_size, save_model=True)
    (rec,), _ = run_many([spec], ctx, force=a.force)
    print(json.dumps({k: rec[k] for k in ("code", "best_epoch", "best_val_bma")}),
          "| test BMA", round(rec["test"]["bma"], 4), "| ISIC 2018 BMA", round(rec["ext"]["bma"], 4))
    print("checkpoint:", C.MODEL_DIR / f"{spec.name}.pt")


def cmd_build_final(a):
    import pipeline as PL
    _require_prepared()
    PL.env_info()
    ctx = PL.make_ctx(a.device)
    PL.build_final(ctx)
    PL.evaluate_final(ctx)


def cmd_evaluate(a):
    import pipeline as PL
    from utils import ensure_checkpoint
    if a.checkpoint and not Path(a.checkpoint).exists():
        sys.exit(f"checkpoint not found: {a.checkpoint}")
    _require_prepared()
    ckpt = Path(a.checkpoint) if a.checkpoint else ensure_checkpoint()
    ctx = PL.make_ctx(a.device)
    PL.evaluate_final(ctx, ckpt)


def cmd_study(a):
    """The original study, stage by stage (see the README for the expected run time)."""
    import pipeline as PL
    t0 = time.time()
    PL.stage("env", PL.env_info)
    PL.stage("prepare", PL.prepare)              # download, lesion-grouped split, uint8 caches (CPU)
    PL.stage("eda", PL.eda)
    PL.stage("baselines", PL.baselines)          # E1: hand-crafted features, metadata only, frozen CNN
    ctx = PL.stage("ctx", PL.make_ctx)
    PL.stage("benchmark", PL.benchmark, ctx)     # one-epoch speed benchmark
    hp = PL.stage("tuning", PL.tuning, ctx) or PL.load_hp()   # lr x epochs on config 000's validation set
    PL.stage("core", PL.core_runs, ctx, hp)      # factorial 8 configs x 3 seeds + E2 (5) + E3 (3) = 32 runs
    PL.stage("e4", PL.e4_runs, ctx, hp)          # 224 px factorial + EfficientNet-B0
    PL.stage("interpret", PL.interpret, ctx)     # Grad-CAM against expert lesion masks + image figures
    PL.stage("analyze", PL.analyze)              # ANOVA, bootstrap, effects, figures
    _status(PL, t0)


def cmd_followup(a):
    import pipeline as PL
    t0 = time.time()
    PL.stage("env", PL.env_info)
    PL.stage("prepare", PL.prepare)
    ctx = PL.stage("ctx", PL.make_ctx)
    PL.followup_gpu(ctx, PL.load_hp())
    PL.followup_analysis()
    _status(PL, t0)


def cmd_analyze(a):
    import pipeline as PL
    t0 = time.time()
    PL.stage("analyze", PL.analyze)
    if not a.main_only:
        PL.followup_analysis()
    _status(PL, t0)


def cmd_smoke(a):
    """Every stage on a tiny synthetic dataset built from the real metadata rows (CPU, no download)."""
    import pandas as pd

    import config as C
    import dataset as D
    import pipeline as PL
    from smoke import make_fake_data

    C.ensure_dirs()
    make_fake_data(REPO / "results", C)
    PL.stage("env", PL.env_info)
    df, ex = D.load_metadata(), D.load_external()
    split, rsplit = D.make_grouped_split(df), D.make_random_split(df)
    split.to_csv(C.RESULTS / "split.csv", index=False, lineterminator="\n")
    rsplit.to_csv(C.RESULTS / "split_random.csv", index=False, lineterminator="\n")
    (C.RESULTS / "split_report.json").write_text(json.dumps(dict(grouped=D.split_report(split),
                                                                 random=D.split_report(rsplit))))
    for name in ("HAM10000_metadata.csv", "ISIC2018_Task3_Test_GroundTruth.csv"):
        pd.read_csv(C.RAW_DIR / name).to_csv(C.RESULTS / name, index=False, lineterminator="\n")
    D.build_caches(df, C.IMG_DIR, "ham", sizes=(144, 252), mask_dir=C.MASK_DIR, workers=4)
    D.build_caches(ex, C.TEST_IMG_DIR, "ext", sizes=(144, 252), workers=4)
    PL.stage("eda", PL.eda)
    PL.stage("baselines", PL.baselines)
    ctx = PL.make_ctx()
    hp = PL.stage("tuning", PL.tuning, ctx)
    PL.stage("core", PL.core_runs, ctx, hp)
    PL.stage("e4", PL.e4_runs, ctx, hp, seeds_224=[0, 1])
    PL.stage("interpret", PL.interpret, ctx)
    PL.stage("analyze", PL.analyze)
    PL.stage("build_final", PL.build_final, ctx, hp)
    PL.stage("evaluate_final", PL.evaluate_final, ctx)
    args = argparse.Namespace(inputs=[str(C.TEST_IMG_DIR)], checkpoint=str(C.FINAL_CKPT), output=None,
                              device="cpu")
    PL.stage("predict", cmd_predict, args)
    bad = _status(PL)
    sys.exit(1 if bad else 0)


def cmd_demo_samples(a):
    """Maintainers: copy a few lesion-grouped TEST images (never seen in training or model selection) per
    class to demo/samples and write their labels to demo/samples/labels.csv."""
    import shutil

    import pandas as pd

    import config as C
    import dataset as D
    df = D.load_metadata()
    sp = pd.read_csv(C.RESULTS / "split.csv")
    test = df[sp["split"].to_numpy() == "test"].drop_duplicates("lesion_id")
    pick = pd.concat([g.sample(min(len(g), a.per_class), random_state=0) for _, g in test.groupby("dx")])
    out = REPO / "demo" / "samples"
    out.mkdir(parents=True, exist_ok=True)
    for iid in pick["image_id"]:
        shutil.copy(C.IMG_DIR / f"{iid}.jpg", out / f"{iid}.jpg")
    pick[["image_id", "dx", "dx_type", "age", "sex", "localization"]].sort_values("image_id").to_csv(
        out / "labels.csv", index=False, lineterminator="\n")
    print(f"copied {len(pick)} test images to {out}")


def _status(PL, t0=None):
    bad = {k: v for k, v in PL.STATUS.items() if not v["ok"]}
    print("\nstages:", ", ".join(f"{k} {'ok' if v['ok'] else 'FAILED'}" for k, v in PL.STATUS.items()))
    if t0 is not None:
        print(f"total {(time.time() - t0) / 60:.1f} min")
    return bad


# ====================================================================== CLI
def build_parser():
    p = argparse.ArgumentParser(prog="python src/main.py", description=__doc__.split("\n\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", help="dataset + cache folder (default: data/)")
    p.add_argument("--results-dir", help="results folder (default: results/)")
    p.add_argument("--checkpoint-dir", help="checkpoint folder (default: checkpoints/)")
    p.add_argument("--device", help="cpu | cuda (default: cuda if available)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("predict", help="classify image files or folders with the trained model")
    s.add_argument("inputs", nargs="+", help="image files and/or folders")
    s.add_argument("--checkpoint", help="default: checkpoints/ham10000_resnet18_224_ensemble.pt "
                                        "(downloaded automatically if missing)")
    s.add_argument("--output", help="CSV path (default: results/predictions.csv)")
    s.set_defaults(fn=cmd_predict)

    sub.add_parser("prepare", help="download data, make the lesion-grouped split, build caches").set_defaults(fn=cmd_prepare)

    s = sub.add_parser("train", help="train one configuration of the factorial")
    s.add_argument("--config", default="000", help="ABC code, e.g. 101 = logit adjustment + color constancy")
    s.add_argument("--img-size", type=int, default=128, choices=[128, 224])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--lr", type=float)
    s.add_argument("--epochs", type=int)
    s.add_argument("--force", action="store_true", help="retrain even if the run already exists")
    s.set_defaults(fn=cmd_train)

    sub.add_parser("build-final", help="train the final 3-member model and save its checkpoint").set_defaults(
        fn=cmd_build_final)
    s = sub.add_parser("evaluate", help="evaluate the final checkpoint on val / test / ISIC 2018")
    s.add_argument("--checkpoint")
    s.set_defaults(fn=cmd_evaluate)
    sub.add_parser("study", help="run the complete factorial study (GPU)").set_defaults(fn=cmd_study)
    sub.add_parser("followup", help="feedback + improvement experiments (GPU)").set_defaults(fn=cmd_followup)
    s = sub.add_parser("analyze", help="statistics, tables and figures from saved predictions (CPU)")
    s.add_argument("--main-only", action="store_true", help="skip the follow-up analyses")
    s.set_defaults(fn=cmd_analyze)
    sub.add_parser("smoke", help="CPU smoke test of every stage on synthetic images").set_defaults(fn=cmd_smoke)
    s = sub.add_parser("demo-samples", help="(maintainers) copy sample test images to demo/samples")
    s.add_argument("--per-class", type=int, default=2)
    s.set_defaults(fn=cmd_demo_samples)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd == "smoke":            # isolated temporary folders and tiny settings
        import tempfile
        work = Path(tempfile.mkdtemp(prefix="ham_smoke_"))
        os.environ.update(HAM_SMOKE="1", HAM_ROOT=str(work / "data"), HAM_RESULTS=str(work / "results"),
                          HAM_CHECKPOINTS=str(work / "checkpoints"))
        print("smoke test work folder:", work)
    for opt, env in (("data_dir", "HAM_ROOT"), ("results_dir", "HAM_RESULTS"), ("checkpoint_dir", "HAM_CHECKPOINTS")):
        if getattr(a, opt):
            os.environ[env] = str(Path(getattr(a, opt)).resolve())
    # config reads the environment at import time, so nothing project-specific is imported above this line
    return a.fn(a)


if __name__ == "__main__":
    main()
