"""Training engine (Section 4.3) and experiment runners (Sections 6.1-6.2).

All runs execute in one Python process: the GPU caches are loaded once and the
ImageNet weights are copied from an in-memory state dict for every run.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

import config as C
import gpu as G
import utils as M
from utils import set_seed
from model import LesionNet, make_loss, n_params


# ====================================================================== run spec
@dataclass
class RunSpec:
    name: str
    group: str = "main"
    A: bool = False            # logit-adjusted loss
    B: bool = False            # metadata fusion
    Cc: bool = False           # color constancy
    seed: int = 0
    loss: str | None = None    # override: ce | la | wce | focal (default from A)
    tau: float = C.DEFAULTS["tau"]
    sampler: str = "random"    # random | balanced
    arch: str = C.DEFAULTS["arch"]
    img_size: int = C.DEFAULTS["img_size"]
    epochs: int = C.DEFAULTS["epochs"]
    lr: float = C.DEFAULTS["lr"]
    wd: float = C.DEFAULTS["wd"]
    bs: int = C.DEFAULTS["bs"]
    split: str = "grouped"     # grouped | random
    meta_dropout: float = C.DEFAULTS["meta_dropout"]
    head_dropout: float = C.DEFAULTS["head_dropout"]
    eval_test: bool = True     # False for tuning runs (test set never touched)
    save_model: bool = False
    pretrained: bool = True
    extra: dict = field(default_factory=dict)

    @property
    def code(self):
        return f"{int(self.A)}{int(self.B)}{int(self.Cc)}"

    @property
    def loss_kind(self):
        return self.loss or ("la" if self.A else "ce")


def spec_from_code(code: str, seed: int, group="main", prefix="main", **kw) -> RunSpec:
    A, B, Cc = (c == "1" for c in code)
    return RunSpec(name=f"{prefix}_{code}_s{seed}", group=group, A=A, B=B, Cc=Cc, seed=seed, **kw)




def amp_dtype(dev):
    """bf16 on Ampere+ (A100/L4), fp16 + GradScaler on older GPUs (T4/V100)."""
    if dev.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.get_device_capability(dev)[0] >= 8 else torch.float16


# ====================================================================== inference
@torch.no_grad()
def predict(model, X, idx, meta, crop, tta=False, bs=1024):
    """Softmax probabilities (float32, numpy). tta=True averages the 8 dihedral views."""
    model.eval()
    dev = X.device
    dt = amp_dtype(dev)
    views = range(8) if tta else [0]
    out = []
    for i in range(0, idx.numel(), bs):
        b = idx[i:i + bs]
        x0 = G.make_batch(X, b, crop, train=False)
        m = meta[b] if meta is not None else None
        p = 0
        for t in views:
            x = G.dihedral(x0, t).contiguous(memory_format=torch.channels_last)
            with torch.autocast(dev.type, dtype=dt, enabled=dt is not None):
                logits = model(x, m)
            p = p + F.softmax(logits.float(), 1)
        out.append((p / len(views)).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def _val_score(model, X, idx, meta, y, crop):
    probs = predict(model, X, idx, meta, crop)
    yv = y[idx].cpu().numpy()
    loss = float(-np.log(np.clip(probs[np.arange(len(yv)), yv], 1e-12, 1)).mean())
    return M.fast_bma(yv, probs.argmax(1)), loss


# ====================================================================== one run
def train_run(spec: RunSpec, ctx: G.Ctx, verbose=True):
    t_start = time.time()
    set_seed(spec.seed)
    dev = ctx.dev
    variant = spec.extra.get("variant") or ("cc" if spec.Cc else "raw")   # "lesion": lesion-centred crops
    Xh, Xe = ctx.images(variant, spec.img_size)
    cc_aug = float(spec.extra.get("cc_aug", 0) or 0)   # p of swapping a training image for its color-constant copy
    if cc_aug > 0:
        Xh_cc, Xe_cc = ctx.images("cc", spec.img_size)
    idx = ctx.idx[spec.split]
    tr, va, te = idx["train"], idx["val"], idx["test"]
    y = ctx.y
    meta = ctx.meta[spec.split] if spec.B else None
    ext_meta = ctx.ext_meta[spec.split] if spec.B else None
    missing = ctx.meta_missing[spec.split]
    counts = ctx.class_counts(spec.split)
    loss_fn = make_loss(spec.loss_kind, counts, tau=spec.tau, device=dev)

    model = LesionNet(spec.arch, use_meta=spec.B, head_dropout=spec.head_dropout,
                      pretrained=spec.pretrained).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=spec.lr, weight_decay=spec.wd)
    n_tr = tr.numel()
    steps = max(1, n_tr // spec.bs)                     # drop_last
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=spec.lr, total_steps=spec.epochs * steps)
    dt = amp_dtype(dev)
    scaler = torch.amp.GradScaler("cuda", enabled=(dt == torch.float16))
    if spec.sampler == "balanced":                      # class-balanced sampling (E2)
        w = 1.0 / torch.as_tensor(counts, dtype=torch.float32, device=dev)[y[tr]]

    best = dict(bma=-1.0, epoch=-1, state=None)
    curve = []
    train_time = 0.0
    for ep in range(spec.epochs):
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        if spec.sampler == "balanced":
            order = torch.multinomial(w, steps * spec.bs, replacement=True)
        else:
            order = torch.randperm(n_tr, device=dev)
        tot, cnt = torch.zeros((), device=dev), 0
        for s in range(steps):
            bi = tr[order[s * spec.bs:(s + 1) * spec.bs]]
            x = G.make_batch(Xh, bi, spec.img_size, train=True)
            if cc_aug > 0:
                swap = (torch.rand(bi.numel(), device=dev) < cc_aug).view(-1, 1, 1, 1)
                x = torch.where(swap, G.make_batch(Xh_cc, bi, spec.img_size, train=True), x)
            yb = y[bi]
            m = None
            if spec.B:
                m = meta[bi]
                if spec.meta_dropout > 0:     # hide the whole metadata vector w.p. 0.1
                    drop = torch.rand(bi.numel(), device=dev) < spec.meta_dropout
                    m = torch.where(drop[:, None], missing[None, :], m)
            with torch.autocast(dev.type, dtype=dt, enabled=dt is not None):
                logits = model(x, m)
            loss = loss_fn(logits.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.detach()
            cnt += 1
        if dev.type == "cuda":
            torch.cuda.synchronize()
        train_time += time.time() - t0
        vb, vl = _val_score(model, Xh, va, meta, y, spec.img_size)
        curve.append(dict(epoch=ep + 1, train_loss=float(tot) / cnt, val_bma=vb, val_loss=vl,
                          lr=float(sched.get_last_lr()[0])))
        if vb > best["bma"]:
            best = dict(bma=vb, epoch=ep + 1,
                        state={k: v.detach().clone() for k, v in model.state_dict().items()})
        if verbose >= 2:
            print(f"    ep{ep+1:02d} loss {curve[-1]['train_loss']:.3f} val_bma {vb:.3f}")

    model.load_state_dict(best["state"])
    rec = dict(spec=asdict(spec), code=spec.code, loss_kind=spec.loss_kind,
               best_epoch=best["epoch"], best_val_bma=best["bma"], curve=curve,
               train_seconds=train_time, img_per_s=spec.epochs * steps * spec.bs / max(train_time, 1e-9),
               n_params=n_params(model), device=str(torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"))
    preds = {}
    preds["val"] = predict(model, Xh, va, meta, spec.img_size)
    rec["val"] = M.compute_metrics(ctx.y_np[ctx.idx_np[spec.split]["val"]], preds["val"])
    if spec.eval_test:
        yt = ctx.y_np[ctx.idx_np[spec.split]["test"]]
        preds["test"] = predict(model, Xh, te, meta, spec.img_size)
        preds["test_tta"] = predict(model, Xh, te, meta, spec.img_size, tta=True)
        rec["test"] = M.compute_metrics(yt, preds["test"])
        rec["test_tta"] = M.compute_metrics(yt, preds["test_tta"])
        if spec.split.startswith("grouped"):  # external ISIC 2018 Task 3 test set (also drop-field splits)
            eidx = torch.arange(Xe.shape[0], device=dev)
            preds["ext"] = predict(model, Xe, eidx, ext_meta, spec.img_size)
            preds["ext_tta"] = predict(model, Xe, eidx, ext_meta, spec.img_size, tta=True)
            rec["ext"] = M.compute_metrics(ctx.ext_y_np, preds["ext"])
            rec["ext_tta"] = M.compute_metrics(ctx.ext_y_np, preds["ext_tta"])
        if cc_aug > 0:                        # the same model on the color-constant copies
            preds["test_cc"] = predict(model, Xh_cc, te, meta, spec.img_size)
            rec["test_cc"] = M.compute_metrics(yt, preds["test_cc"])
            if "ext" in preds:
                preds["ext_cc"] = predict(model, Xe_cc, torch.arange(Xe_cc.shape[0], device=dev), ext_meta,
                                          spec.img_size)
                rec["ext_cc"] = M.compute_metrics(ctx.ext_y_np, preds["ext_cc"])
    rec["total_seconds"] = time.time() - t_start
    if spec.save_model:
        torch.save({k: v.half() if v.is_floating_point() else v for k, v in best["state"].items()},
                   C.MODEL_DIR / f"{spec.name}.pt")
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    (C.RUNS_DIR / f"{spec.name}.json").write_text(json.dumps(rec))
    np.savez_compressed(C.PRED_DIR / f"{spec.name}.npz",
                        **{k: v.astype(np.float32) for k, v in preds.items()})
    if verbose:
        msg = f"[{spec.name}] best ep {best['epoch']:2d} val {best['bma']:.4f}"
        if spec.eval_test:
            msg += f" | test BMA {rec['test']['bma']:.4f}"
            if "ext" in rec:
                msg += f" ext {rec['ext']['bma']:.4f}"
        msg += f" | {train_time:.1f}s train, {rec['img_per_s']:.0f} img/s"
        print(msg, flush=True)
    del model, opt, best
    return rec


def load_model(spec: RunSpec, device):
    model = LesionNet(spec.arch, use_meta=spec.B, head_dropout=spec.head_dropout, pretrained=False)
    sd = torch.load(C.MODEL_DIR / f"{spec.name}.pt", map_location=device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()})
    return model.to(device).to(memory_format=torch.channels_last).eval()


def run_many(specs, ctx, force=False, verbose=True):
    """Run a list of specs, skipping any whose result JSON already exists (resumable). A run that must save
    its weights (spec.save_model) is only skipped when its checkpoint is present too, so a fresh clone, which
    has the result JSONs but not the per-run weights, retrains it."""
    t0 = time.time()
    recs = []
    for s in specs:
        f = C.RUNS_DIR / f"{s.name}.json"
        weights_ok = not s.save_model or (C.MODEL_DIR / f"{s.name}.pt").exists()
        if f.exists() and weights_ok and not force:
            recs.append(json.loads(f.read_text()))
            if verbose:
                print(f"[{s.name}] cached")
            continue
        recs.append(train_run(s, ctx, verbose=verbose))
    wall = time.time() - t0
    if verbose:
        print(f"== {len(specs)} runs in {wall/60:.1f} min wall-clock")
    return recs, wall


# ====================================================================== experiments
def speed_benchmark(ctx, crop=128, epochs=1):
    """Day-1 one-epoch benchmark: measured throughput for config 000 and 111."""
    out = {}
    for code in ("000", "111"):
        spec = spec_from_code(code, seed=999, group="bench", prefix=f"bench{crop}", epochs=epochs,
                              img_size=crop, eval_test=False)
        warm = RunSpec(**{**asdict(spec), "name": spec.name + "_warm"})
        try:
            train_run(warm, ctx, verbose=False)          # warm-up (cuDNN autotune)
            r = train_run(spec, ctx, verbose=False)      # timed epoch
            out[code] = dict(sec_per_epoch=r["train_seconds"] / epochs, img_per_s=r["img_per_s"],
                             total_seconds=r["total_seconds"])
        finally:
            for nm in (spec.name, warm.name):
                for p in (C.RUNS_DIR / f"{nm}.json", C.PRED_DIR / f"{nm}.npz"):
                    p.unlink(missing_ok=True)
    print(f"speed benchmark @{crop}px:", json.dumps(out, indent=1))
    return out


def budget_check(bench128, epochs, n_runs=32, budget_min=15.0, overhead=1.35):
    """Proposal Section 7.3: estimate the 32 core runs from the one-epoch benchmark and,
    if over budget, apply the fallbacks in order (here only 12 -> 10 epochs is automatic)."""
    spe = float(np.mean([v["sec_per_epoch"] for v in bench128.values()]))
    est = n_runs * spe * epochs * overhead / 60
    return dict(sec_per_epoch=spe, est_core_minutes=est, budget_minutes=budget_min,
                within_budget=bool(est <= budget_min))


def tuning_specs():
    return [RunSpec(name=f"tune_lr{lr:g}_ep{ep}_s{s}", group="tune", seed=s, lr=lr, epochs=ep,
                    eval_test=False)
            for lr in C.TUNE_LRS for ep in C.TUNE_EPOCHS for s in C.TUNE_SEEDS]


def select_hparams(recs):
    """Pick (lr, epochs) with the highest mean config-000 validation BMA."""
    import pandas as pd
    df = pd.DataFrame([dict(lr=r["spec"]["lr"], epochs=r["spec"]["epochs"], seed=r["spec"]["seed"],
                            val_bma=r["best_val_bma"], best_epoch=r["best_epoch"],
                            train_seconds=r["train_seconds"]) for r in recs])
    agg = df.groupby(["lr", "epochs"]).agg(val_bma=("val_bma", "mean"), val_std=("val_bma", "std"),
                                           best_epoch=("best_epoch", "mean"),
                                           train_seconds=("train_seconds", "mean")).reset_index()
    best = agg.sort_values(["val_bma", "epochs"], ascending=[False, True]).iloc[0]
    return dict(lr=float(best.lr), epochs=int(best.epochs)), agg


def main_specs(hp, seeds=C.MAIN_SEEDS, img_size=128, prefix="main", group="main", arch="resnet18",
               codes=C.CONFIGS, save_model=True):
    return [spec_from_code(c, s, group=group, prefix=prefix, lr=hp["lr"], epochs=hp["epochs"],
                           img_size=img_size, arch=arch, save_model=save_model)
            for c in codes for s in seeds]


def e2_specs(hp, seed=0):
    """Imbalance alternatives on top of config 000 (image only, raw images), 1 seed each."""
    base = dict(group="e2", seed=seed, lr=hp["lr"], epochs=hp["epochs"])
    return [
        RunSpec(name=f"e2_wce_s{seed}", loss="wce", **base),
        RunSpec(name=f"e2_focal_s{seed}", loss="focal", **base),
        RunSpec(name=f"e2_balsamp_s{seed}", loss="ce", sampler="balanced", **base),
        RunSpec(name=f"e2_la_tau0.5_s{seed}", A=True, tau=0.5, **base),
        RunSpec(name=f"e2_la_tau1.5_s{seed}", A=True, tau=1.5, **base),
    ]


def e3_specs(hp, seeds=C.MAIN_SEEDS):
    """Leakage demo: config 000 trained/evaluated on a random image-level split."""
    return [RunSpec(name=f"e3_random_000_s{s}", group="e3", seed=s, split="random",
                    lr=hp["lr"], epochs=hp["epochs"]) for s in seeds]
