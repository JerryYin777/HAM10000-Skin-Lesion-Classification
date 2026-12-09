"""End-to-end driver used by main.py: each function is one stage of the study. Every stage is
idempotent (finished runs are cached as JSON in results/runs), so a crashed stage can be re-run."""
from __future__ import annotations

import json
import os
import platform
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import config as C

STATUS = {}



def stage(name, fn, *a, **kw):
    """Run one stage; never let a failure stop the remaining stages (logged to stage_status.json)."""
    t0 = time.time()
    print(f"\n===== {name} =====", flush=True)
    try:
        out = fn(*a, **kw)
        STATUS[name] = dict(ok=True, seconds=time.time() - t0)
        return out
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        STATUS[name] = dict(ok=False, seconds=time.time() - t0, error=repr(e))
        return None
    finally:
        C.RESULTS.mkdir(parents=True, exist_ok=True)
        f = C.RESULTS / "stage_status.json"
        try:
            merged = json.loads(f.read_text()) if f.exists() else {}
        except ValueError:
            merged = {}
        merged.update(STATUS)
        f.write_text(json.dumps(merged, indent=1))
        print(f"----- {name}: {'ok' if STATUS[name]['ok'] else 'FAILED'} in {time.time()-t0:.0f}s", flush=True)


def env_info():
    C.ensure_dirs()
    info = dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                cpus=os.cpu_count(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                gpu_mem_gb=(torch.cuda.get_device_properties(0).total_memory / 2**30
                            if torch.cuda.is_available() else None),
                bf16=torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)
    try:
        import psutil
        info["ram_gb"] = psutil.virtual_memory().total / 2**30
    except Exception:  # noqa: BLE001
        pass
    import torchvision
    info["torchvision"] = torchvision.__version__
    (C.RESULTS / "env.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return info


def prepare():
    import dataset as D
    return D.prepare_everything()


def eda():
    from experiments import eda as E
    return E.run_eda()


def baselines():
    from experiments import baselines as B
    return B.run_baselines()


def make_ctx(device=None):
    from gpu import Ctx
    ctx = Ctx(device)
    print("context ready on", ctx.dev, "| train/val/test =",
          {k: len(v) for k, v in ctx.idx_np["grouped"].items()})
    return ctx


def budget_minutes():
    """Compute budget of the proposal: 15 min on an A100-class GPU, 30 min on a T4-class GPU
    (used for any other GPU, e.g. an L4 when no A100 is available)."""
    name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    return 15.0 if any(k in name for k in ("A100", "H100")) else 30.0


def benchmark(ctx):
    from train import budget_check, speed_benchmark
    out = {"128": speed_benchmark(ctx, 128)}
    out["budget"] = budget_check(out["128"], epochs=C.DEFAULTS["epochs"], budget_min=budget_minutes())
    print("estimated core-run minutes:", round(out["budget"]["est_core_minutes"], 1),
          f"| within {budget_minutes():.0f}-min budget:", out["budget"]["within_budget"])
    out["224"] = speed_benchmark(ctx, 224)
    ctx.free(224)
    (C.RESULTS / "speed_benchmark.json").write_text(json.dumps(out, indent=1))
    return out


def tuning(ctx):
    from train import run_many, select_hparams, tuning_specs
    recs, wall = run_many(tuning_specs(), ctx)
    hp, agg = select_hparams(recs)
    # proposal 7.3: if the day-1 benchmark says the core plan would exceed the budget,
    # cap the epoch count first (12 -> 10)
    bpath = C.RESULTS / "speed_benchmark.json"
    if bpath.exists():
        from train import budget_check
        b = budget_check(json.loads(bpath.read_text())["128"], epochs=hp["epochs"], budget_min=budget_minutes())
        if not b["within_budget"] and hp["epochs"] > 10:
            print(f"over budget ({b['est_core_minutes']:.1f} min): epochs {hp['epochs']} -> 10")
            hp["epochs"] = 10
    print(agg.to_string(index=False))
    print("chosen:", hp)
    (C.RESULTS / "hparams.json").write_text(json.dumps(dict(chosen=hp, wall_seconds=wall)))
    return hp


def load_hp():
    p = C.RESULTS / "hparams.json"
    if p.exists():
        return json.loads(p.read_text())["chosen"]
    return dict(lr=C.DEFAULTS["lr"], epochs=C.DEFAULTS["epochs"])


def core_runs(ctx, hp):
    """The 32 core GPU runs: main factorial (24) + E2 (5) + E3 (3), timed together."""
    from train import e2_specs, e3_specs, main_specs, run_many
    t0 = time.time()
    _, w_main = run_many(main_specs(hp), ctx)
    _, w_e2 = run_many(e2_specs(hp), ctx)
    _, w_e3 = run_many(e3_specs(hp), ctx)
    wall = time.time() - t0
    out = dict(main_minutes=w_main / 60, e2_minutes=w_e2 / 60, e3_minutes=w_e3 / 60, core_minutes=wall / 60,
               budget_minutes_a100=15, budget_minutes_t4=30, budget_minutes_used=budget_minutes(),
               within_budget=wall / 60 <= budget_minutes(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
    (C.RESULTS / "wallclock.json").write_text(json.dumps(out, indent=1))
    print("core wall-clock:", json.dumps(out))
    return out


def best_code_by_val():
    from experiments.analysis import load_runs
    recs = [r for r in load_runs("main_")]
    by = {}
    for r in recs:
        by.setdefault(r["code"], []).append(r["best_val_bma"])
    return max(by, key=lambda c: np.mean(by[c]))


def e4_runs(ctx, hp, seeds_224=C.MAIN_SEEDS):
    from train import main_specs, run_many
    best = best_code_by_val()
    print("best config by mean validation BMA:", best)
    _, w224 = run_many(main_specs(hp, seeds=seeds_224, img_size=224, prefix="e4_224", group="e4_224"), ctx)
    ctx.free(224)
    codes = list(dict.fromkeys(["000", best, "111"]))
    _, weff = run_many(main_specs(hp, img_size=128, prefix="e4_effb0", group="e4_effb0", arch="efficientnet_b0",
                                  codes=codes, save_model=False), ctx)
    out = dict(best=best, minutes_224=w224 / 60, minutes_effnet=weff / 60, effnet_codes=codes)
    (C.RESULTS / "e4_info.json").write_text(json.dumps(out))
    return out


def interpret(ctx):
    from experiments import interpret as I
    best = best_code_by_val()
    g = I.gradcam_eval(ctx)
    ctx.free(224)
    I.fig_color_constancy_examples(ctx)
    I.fig_gradcam_examples(ctx, best)
    err = I.fig_error_gallery(ctx, best)
    return dict(gradcam=g, errors=err)


def analyze():
    from experiments import analysis as A
    from experiments import plots as P
    S = None
    try:
        S, _ = A.summarize()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    try:
        P.make_all()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
    return S


def package(name="ham_results"):
    """Zip results (JSON, CSV, predictions, figures) for download. Models are excluded."""
    out = shutil.make_archive(str(C.ROOT / name), "zip", root_dir=C.RESULTS)
    mb = os.path.getsize(out) / 2**20
    print(f"packaged {out} ({mb:.1f} MB)")
    return out


# ====================================================================== follow-up experiments
def followup_gpu(ctx, hp):
    """Feedback experiments (retrained 128 px factorial with checkpoints, input probes, metadata models
    retrained without one field, hand-crafted feature groups) and the improvement runs (no-age metadata,
    color constancy as augmentation, lesion-centred crops). About 70 min on an NVIDIA L4."""
    from experiments import feedback as FB
    from experiments import improve as IM
    stage("fb_train", FB.train_models, ctx, hp)
    stage("fb_probe", FB.probe_all, ctx, hp)
    stage("fb_drop", FB.drop_field_runs, ctx, hp)
    stage("fb_handcrafted", FB.handcrafted_groups, ctx)
    stage("imp_cache", IM.build_lesion_caches)
    stage("imp_train", IM.train_improvements, ctx, hp)


def followup_analysis():
    """CPU analyses of the follow-up experiments from saved predictions (each stage is skipped with a
    message if its inputs are missing)."""
    from experiments import feedback_local as FL
    from experiments import improve as IM
    from experiments import plots_fb as PF
    stage("fb_gains_128", FL.per_class_gains, "main", "128px")
    stage("fb_gains_224", FL.per_class_gains, "e4_224", "224px")
    stage("fb_meta_only", FL.meta_only_importance)
    stage("fb_probe_summary", FL.probe_summary)
    stage("fb_age_tests", FL.age_mechanism_tests)
    stage("fb_age_onoff", FL.age_onoff_by_runset)
    stage("imp_posthoc", IM.posthoc_and_ensembles)
    stage("imp_recipe", IM.posthoc_recipe)
    stage("imp_summary", IM.improve_summary)
    stage("fig_fb_local", PF.make_local)
    stage("fig_fb_probes", PF.make_colab)
    stage("fig_improvements", PF.fig_improvements)


# ====================================================================== final model
def final_specs(hp=None):
    from train import spec_from_code
    hp = hp or C.TUNED
    F = C.FINAL
    return [spec_from_code(F["code"], s, group="final", prefix=f"final{F['img_size']}", lr=hp["lr"],
                           epochs=hp["epochs"], img_size=F["img_size"], save_model=True) for s in F["seeds"]]


def build_final(ctx, hp=None):
    """Train the members of the final model (config 000 at 224 px, seeds 0-2; cached runs are reused),
    fit the temperature of the post-hoc-adjusted ensemble on the validation set, report validation, test
    and ISIC 2018 metrics and write checkpoints/ham10000_resnet18_224_ensemble.pt + results/final_model.json."""
    from model import LesionEnsemble, save_final
    from train import run_many
    from utils import compute_metrics, fit_temperature, softmax_logp
    hp = hp or C.TUNED
    specs = final_specs(hp)
    recs, wall = run_many(specs, ctx)
    ctx.free()
    code = C.FINAL["code"]
    posthoc = C.FINAL["posthoc_la"] and code[0] == "0"      # LA-trained members are already adjusted
    counts = ctx.class_counts("grouped")
    log_prior = np.log(counts / counts.sum())
    P = [dict(np.load(C.PRED_DIR / f"{s.name}.npz")) for s in specs]
    y = {"val": ctx.y_np[ctx.idx_np["grouped"]["val"]], "test": ctx.y_np[ctx.idx_np["grouped"]["test"]],
         "ext": ctx.ext_y_np}
    lp_val = np.log(np.clip(np.mean([p["val"] for p in P], 0), 1e-12, 1)) - (log_prior if posthoc else 0)
    T = fit_temperature(softmax_logp(lp_val), y["val"])
    out = dict(code=code, img_size=C.FINAL["img_size"], seeds=C.FINAL["seeds"], posthoc_la=posthoc,
               temperature=T, lr=hp["lr"], epochs=hp["epochs"], train_minutes=wall / 60,
               members={s.name: dict(best_epoch=r["best_epoch"], val_bma=r["best_val_bma"],
                                     test_bma=r["test"]["bma"], ext_bma=r["ext"]["bma"])
                        for s, r in zip(specs, recs)})
    for st in ("val", "test", "ext"):
        probs = LesionEnsemble.combine([p[st] for p in P], log_prior, T, posthoc)
        m = compute_metrics(y[st], probs)
        out[st] = {k: m[k] for k in ("n", "bma", "acc", "macro_f1", "macro_auroc", "mel_sens", "mel_spec",
                                     "ece", "nll", "recall")}
    print(f"final model: T = {T:.3f} | val BMA {out['val']['bma']:.4f} | test BMA {out['test']['bma']:.4f} "
          f"| ISIC 2018 BMA {out['ext']['bma']:.4f}", flush=True)
    import torch as _t
    states = [_t.load(C.MODEL_DIR / f"{s.name}.pt", map_location="cpu", weights_only=True) for s in specs]
    info = dict(arch="resnet18", img_size=C.FINAL["img_size"], posthoc_la=posthoc, code=code,
                members=[s.name for s in specs], lr=hp["lr"], epochs=hp["epochs"],
                split="lesion-grouped 70/15/15, results/split.csv", temperature_fitted_on="validation NLL",
                metrics={st: dict(n=out[st]["n"], bma=out[st]["bma"], ece=out[st]["ece"])
                         for st in ("val", "test", "ext")})
    save_final(C.FINAL_CKPT, states, log_prior, T, info)
    (C.RESULTS / "final_model.json").write_text(json.dumps(out, indent=1))
    print("wrote", C.FINAL_CKPT, f"({C.FINAL_CKPT.stat().st_size / 2**20:.1f} MB)")
    return out


@torch.no_grad()
def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def evaluate_final(ctx, path=None, bs=256):
    """Load the saved final checkpoint and evaluate it from the image caches on the validation set, the
    internal test set and ISIC 2018 (checks that the file reproduces results/final_model.json)."""
    import gpu as G
    from model import load_final
    from utils import compute_metrics
    path = path or C.FINAL_CKPT
    model, meta = load_final(path, ctx.dev)
    crop = meta["img_size"]
    Xh, Xe = ctx.images("raw", crop)
    sets = {"val": (Xh, ctx.idx["grouped"]["val"], ctx.y_np[ctx.idx_np["grouped"]["val"]]),
            "test": (Xh, ctx.idx["grouped"]["test"], ctx.y_np[ctx.idx_np["grouped"]["test"]]),
            "ext": (Xe, torch.arange(Xe.shape[0], device=ctx.dev), ctx.ext_y_np)}
    out = dict(checkpoint=Path(path).name, sha256=_sha256(path), temperature=meta["temperature"], posthoc_la=meta["posthoc_la"])
    for st, (X, idx, y) in sets.items():
        probs = []
        for i in range(0, idx.numel(), bs):
            x = G.make_batch(X, idx[i:i + bs], crop, train=False)
            probs.append(model(x).float().cpu())
        m = compute_metrics(y, torch.cat(probs).numpy())
        out[st] = {k: m[k] for k in ("n", "bma", "acc", "macro_f1", "macro_auroc", "mel_sens", "ece", "recall")}
        print(f"[{st:4s}] n={m['n']:5d}  BMA {m['bma']:.4f}  acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
              f"AUROC {m['macro_auroc']:.4f}  mel sens {m['mel_sens']:.4f}  ECE {m['ece']:.4f}", flush=True)
    (C.RESULTS / "final_eval.json").write_text(json.dumps(out, indent=1))
    return out
