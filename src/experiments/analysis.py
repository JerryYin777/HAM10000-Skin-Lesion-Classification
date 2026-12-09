"""Statistics for every experiment (Section 6): seed means, factorial main effects and
interactions, three-way ANOVA, lesion-level (paired) bootstrap, per-class effects,
subgroup analyses, E2-E5, tuning and the compute budget.

Runs from the results directory only (runs/*.json + preds/*.npz), so it can be
re-run locally on the downloaded results."""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pandas as pd

import config as C
import dataset as D
import utils as M

SCALARS = ["bma", "macro_f1", "macro_auroc", "mel_sens", "ece", "acc", "nll"]


# ====================================================================== loading
def load_runs(prefix=None):
    recs = []
    for f in sorted(C.RUNS_DIR.glob("*.json")):
        if prefix and not f.stem.startswith(prefix):
            continue
        recs.append(json.loads(f.read_text()))
    return recs


def load_preds(name):
    z = np.load(C.PRED_DIR / f"{name}.npz")
    return {k: z[k].astype(np.float32) for k in z.files}


def runs_frame(recs, sets=("test", "test_tta", "ext", "ext_tta", "val")):
    rows = []
    for r in recs:
        s = r["spec"]
        row = dict(name=s["name"], group=s["group"], code=r["code"], A=int(s["A"]), B=int(s["B"]),
                   Cc=int(s["Cc"]), seed=s["seed"], arch=s["arch"], img_size=s["img_size"],
                   loss=r["loss_kind"], tau=s["tau"], sampler=s["sampler"], split=s["split"],
                   lr=s["lr"], epochs=s["epochs"], best_epoch=r["best_epoch"],
                   best_val_bma=r["best_val_bma"], train_seconds=r["train_seconds"],
                   total_seconds=r["total_seconds"], img_per_s=r["img_per_s"])
        for st in sets:
            if st in r:
                for k in SCALARS:
                    row[f"{st}_{k}"] = r[st][k]
                for c in C.CLASSES:
                    row[f"{st}_rec_{c}"] = r[st]["recall"][c]
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(df, by, cols):
    g = df.groupby(by)[cols]
    m, s = g.mean(), g.std(ddof=1)
    out = m.copy()
    for c in cols:
        out[c + "_std"] = s[c]
    out["n"] = g.size()
    return out.reset_index()


# ====================================================================== factorial
def factorial_effects(df, metric):
    """Effect of each factorial term = mean(metric | term=+1) - mean(metric | term=-1),
    using all runs (ABC coded as -1/+1)."""
    a, b, c = (2 * df[k].to_numpy() - 1 for k in ("A", "B", "Cc"))
    y = df[metric].to_numpy()
    terms = {"A": a, "B": b, "C": c, "AxB": a * b, "AxC": a * c, "BxC": b * c, "AxBxC": a * b * c}
    return {t: float(y[s > 0].mean() - y[s < 0].mean()) for t, s in terms.items()}


def anova3(df, metric):
    """Three-way ANOVA with seeds as replicates (balanced design: type II == type I)."""
    import statsmodels.api as sm
    from statsmodels.formula.api import ols
    # numeric 0/1 factors give the same design as treatment-coded 2-level factors
    # (patsy's C() would resolve to this module's `C` = config, so it is avoided)
    d = df[["A", "B", "Cc", metric]].rename(columns={metric: "y"}).astype(float)
    fit = ols("y ~ A * B * Cc", data=d).fit()
    tab = sm.stats.anova_lm(fit, typ=2)
    ss_res = tab.loc["Residual", "sum_sq"]
    out = {}
    names = {"A": "A", "B": "B", "Cc": "C", "A:B": "AxB", "A:Cc": "AxC", "B:Cc": "BxC", "A:B:Cc": "AxBxC"}
    for k, v in names.items():
        out[v] = dict(F=float(tab.loc[k, "F"]), p=float(tab.loc[k, "PR(>F)"]),
                      df=float(tab.loc[k, "df"]), sum_sq=float(tab.loc[k, "sum_sq"]),
                      partial_eta2=float(tab.loc[k, "sum_sq"] / (tab.loc[k, "sum_sq"] + ss_res)))
    out["_resid_df"] = float(tab.loc["Residual", "df"])
    out["_r2"] = float(fit.rsquared)
    return out


def per_class_effects(df, prefix="test"):
    out = {}
    for f, col in (("A", "A"), ("B", "B"), ("C", "Cc")):
        out[f] = {c: float(df.loc[df[col] == 1, f"{prefix}_rec_{c}"].mean()
                           - df.loc[df[col] == 0, f"{prefix}_rec_{c}"].mean()) for c in C.CLASSES}
    return out


# ====================================================================== bootstrap
def _pred_labels(names, key):
    return [load_preds(n)[key].argmax(1) for n in names]


def bootstrap_factorial(df, y, groups, key="test", n_boot=C.N_BOOT, seed=0, extra_pairs=(), fn=M.fast_bma):
    """Lesion-level bootstrap on the test set.

    For each config: CI of the seed-averaged BMA. Paired deltas (same resamples)
    for single improvements vs 000, 111 vs 000, extra pairs, and the three
    main-effect contrasts (mean of 4 'on' configs - mean of 4 'off' configs)."""
    boots = M.lesion_bootstrap(groups, n_boot, seed, y=y)
    codes = sorted(df["code"].unique())
    dist = {}
    point = {}
    for code in codes:
        names = df.loc[df.code == code, "name"].tolist()
        labels = _pred_labels(names, key)
        dist[code] = M.boot_stat(y, labels, boots, fn=fn)
        point[code] = float(np.mean([fn(y, p) for p in labels]))
    res = {"config": {c: dict(bma=point[c], ci=M.ci(dist[c])) for c in codes}, "paired": {}}

    def paired(name, d, pt):
        res["paired"][name] = dict(delta=float(pt), ci=M.ci(d), p=M.boot_p(d))

    pairs = [("100", "000"), ("010", "000"), ("001", "000"), ("111", "000")] + list(extra_pairs)
    for a, b in pairs:
        if a in dist and b in dist and a != b:
            paired(f"{a}-{b}", dist[a] - dist[b], point[a] - point[b])
    if len(codes) == 8:
        for i, f in enumerate("ABC"):
            on = [c for c in codes if c[i] == "1"]
            off = [c for c in codes if c[i] == "0"]
            d = np.mean([dist[c] for c in on], 0) - np.mean([dist[c] for c in off], 0)
            pt = np.mean([point[c] for c in on]) - np.mean([point[c] for c in off])
            paired(f"main_{f}", d, pt)
    return res


# ====================================================================== subgroup helpers
def _subset_bma(y, probs_list, mask):
    if mask.sum() == 0:
        return None
    return float(np.mean([M.bma(y[mask], p[mask].argmax(1)) for p in probs_list]))


def _subset_recall(y, probs_list, mask, cls):
    m = mask & (y == cls)
    if m.sum() == 0:
        return None, 0
    return float(np.mean([(p[m].argmax(1) == cls).mean() for p in probs_list])), int(m.sum())


AGE_BINS = [(0, 30), (30, 45), (45, 60), (60, 75), (75, 200)]


def subgroup_tables(df_runs, meta, y, key="test", source_col="dataset"):
    """BMA by histopathology confirmation, dataset source, sex and age group, and
    melanoma recall for young vs older patients, for every config (seed-averaged)."""
    out = {}
    age = meta["age"].to_numpy()
    for code in sorted(df_runs["code"].unique()):
        names = df_runs.loc[df_runs.code == code, "name"].tolist()
        P = [load_preds(n)[key] for n in names]
        r = {}
        histo = (meta["dx_type"] == "histo").to_numpy()
        r["histo"] = _subset_bma(y, P, histo)
        r["non_histo"] = _subset_bma(y, P, ~histo)
        r["n_histo"] = int(histo.sum())
        src = meta[source_col].fillna("unknown").astype(str)
        r["source"] = {s: _subset_bma(y, P, (src == s).to_numpy()) for s in sorted(src.unique())}
        r["source_n"] = src.value_counts().to_dict()
        r["sex"] = {s: _subset_bma(y, P, (meta["sex"] == s).to_numpy()) for s in ("male", "female")}
        r["age"] = {}
        for lo, hi in AGE_BINS:
            m = (age >= lo) & (age < hi)
            r["age"][f"{lo}-{hi if hi < 200 else ''}"] = dict(
                bma=_subset_bma(y, P, m), n=int(m.sum()),
                acc=float(np.mean([(p[m].argmax(1) == y[m]).mean() for p in P])) if m.any() else None)
        for nm, m in (("mel_recall_age_lt50", age < 50), ("mel_recall_age_ge50", age >= 50)):
            r[nm], r[nm + "_n"] = _subset_recall(y, P, m, C.MEL)
        for nm, m in (("akiec_recall_age_lt60", age < 60), ("akiec_recall_age_ge60", age >= 60)):
            r[nm], r[nm + "_n"] = _subset_recall(y, P, m, C.CLASSES.index("akiec"))
        out[code] = r
    return out


# ====================================================================== experiments
def e3_leakage(df_all, ctx_df, rsplit, gsplit=None):
    """Random image-level split vs lesion-grouped split for config 000.

    Besides the headline inflation, a difference-in-differences separates real
    duplicate leakage from split-to-split variation: multi-image lesions can leak
    (another view of the lesion is in training), single-image lesions cannot."""
    grp = df_all[(df_all.group == "main") & (df_all.code == "000")]
    rnd = df_all[df_all.group == "e3"]
    out = dict(grouped=dict(test_bma=grp["test_bma"].mean(), test_bma_std=grp["test_bma"].std(ddof=1),
                            val_bma=grp["best_val_bma"].mean()),
               random=dict(test_bma=rnd["test_bma"].mean(), test_bma_std=rnd["test_bma"].std(ddof=1),
                           val_bma=rnd["best_val_bma"].mean()))
    out["inflation"] = out["random"]["test_bma"] - out["grouped"]["test_bma"]
    y_all = ctx_df["y"].to_numpy()
    multi = (ctx_df.groupby("lesion_id")["image_id"].transform("count") > 1).to_numpy()
    sp = rsplit["split"].to_numpy()
    te = np.where(sp == "test")[0]
    tr_les = set(rsplit.loc[sp == "train", "lesion_id"])
    leaked = np.array([l in tr_les for l in rsplit["lesion_id"].to_numpy()[te]])
    y = y_all[te]
    P = [load_preds(n)["test"] for n in rnd["name"]]
    out["leaked_fraction"] = float(leaked.mean())
    out["bma_leaked_images"] = _subset_bma(y, P, leaked)
    out["bma_clean_images"] = _subset_bma(y, P, ~leaked)
    out["acc_leaked_images"] = float(np.mean([(p[leaked].argmax(1) == y[leaked]).mean() for p in P]))
    out["acc_clean_images"] = float(np.mean([(p[~leaked].argmax(1) == y[~leaked]).mean() for p in P]))
    if gsplit is not None:
        gte = np.where(gsplit["split"].to_numpy() == "test")[0]
        yg = y_all[gte]
        G = [load_preds(n)["test"] for n in grp["name"]]
        did = dict(
            grouped_single=_subset_bma(yg, G, ~multi[gte]),
            grouped_multi=_subset_bma(yg, G, multi[gte]),
            random_single=_subset_bma(y, P, ~multi[te]),
            random_multi_leaked=_subset_bma(y, P, leaked),
            n_grouped_single=int((~multi[gte]).sum()), n_grouped_multi=int(multi[gte].sum()),
            n_random_single=int((~multi[te]).sum()), n_random_leaked=int(leaked.sum()),
        )
        did["gain_multi"] = did["random_multi_leaked"] - did["grouped_multi"]
        did["gain_single"] = did["random_single"] - did["grouped_single"]
        did["leakage_did"] = did["gain_multi"] - did["gain_single"]
        out["did"] = did
    return out


def tta_table(df, y, groups, key="test", n_boot=C.N_BOOT):
    boots = M.lesion_bootstrap(groups, n_boot, seed=1, y=y)
    out = {}
    for code in sorted(df.code.unique()):
        names = df.loc[df.code == code, "name"].tolist()
        p0 = _pred_labels(names, key)
        p1 = _pred_labels(names, key + "_tta")
        d = M.boot_stat(y, p1, boots) - M.boot_stat(y, p0, boots)
        pt = np.mean([M.fast_bma(y, p) for p in p1]) - np.mean([M.fast_bma(y, p) for p in p0])
        out[code] = dict(no_tta=float(np.mean([M.fast_bma(y, p) for p in p0])),
                         tta=float(np.mean([M.fast_bma(y, p) for p in p1])),
                         delta=float(pt), ci=M.ci(d), p=M.boot_p(d))
    return out


def seed_ensemble_confusion(names, y, key="test"):
    P = np.mean([load_preds(n)[key] for n in names], 0)
    return M.compute_metrics(y, P)


def _safe(store, key, fn):
    """Compute one block of the summary; a failure is recorded, not fatal."""
    import traceback
    try:
        store[key] = fn()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        store.setdefault("_errors", {})[key] = repr(e)


def summarize(save=True):
    """Build results/summary.json and CSV tables from all finished runs."""
    df_meta = D.load_metadata()
    ext = D.load_external()
    split = pd.read_csv(C.RESULTS / "split.csv")
    rsplit = pd.read_csv(C.RESULTS / "split_random.csv")
    te = np.where(split["split"].to_numpy() == "test")[0]
    y_te = df_meta["y"].to_numpy()[te]
    g_te = df_meta["lesion_id"].to_numpy()[te]
    meta_te = df_meta.iloc[te].reset_index(drop=True)
    y_ext = ext["y"].to_numpy()
    g_ext = ext["lesion_id"].to_numpy()

    recs = load_runs()
    df = runs_frame(recs)
    C.TAB_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.TAB_DIR / "all_runs.csv", index=False, lineterminator="\n")
    S = {}

    # ---------------- tuning
    tune = df[df.group == "tune"]
    if len(tune):
        agg = tune.groupby(["lr", "epochs"]).agg(val_bma=("best_val_bma", "mean"),
                                                 val_bma_std=("best_val_bma", "std"),
                                                 best_epoch=("best_epoch", "mean"),
                                                 n=("best_val_bma", "size")).reset_index()
        agg.to_csv(C.TAB_DIR / "tuning.csv", index=False, lineterminator="\n")
        best = agg.sort_values(["val_bma", "epochs"], ascending=[False, True]).iloc[0]
        S["tuning"] = dict(table=agg.to_dict("records"), chosen=dict(lr=float(best.lr), epochs=int(best.epochs)))

    # ---------------- main factorial (128 px) and E4 factorial (224 px)
    for grp, tag in (("main", "main"), ("e4_224", "e4_224")):
        d = df[(df.group == grp) & df.name.str.startswith(grp + "_")]
        if len(d) == 0:
            continue
        block = {}
        S[tag] = block
        cols = [c for c in df.columns if c.startswith(("test_", "ext_", "best_val"))]
        ms = mean_std(d, ["code", "A", "B", "Cc"], cols)
        ms.to_csv(C.TAB_DIR / f"{tag}_configs.csv", index=False, lineterminator="\n")
        block["configs"] = ms.to_dict("records")
        full = d["code"].nunique() == 8 and d.groupby("code").size().min() >= 2
        metrics_for_effects = ["test_bma", "test_macro_f1", "test_macro_auroc", "test_mel_sens", "test_ece",
                               "test_acc", "ext_bma", "ext_macro_f1", "ext_mel_sens", "ext_ece",
                               "test_tta_bma", "best_val_bma"]
        # best config chosen on mean VALIDATION BMA (never on test)
        best_code = ms.sort_values("best_val_bma", ascending=False).iloc[0]["code"]
        block["best_code_by_val"] = best_code
        extra = [(best_code, "000")] if best_code not in ("000", "111", "100", "010", "001") else []
        if full:
            _safe(block, "effects", lambda: {m: factorial_effects(d, m) for m in metrics_for_effects if m in d})
            _safe(block, "anova", lambda: {m: anova3(d, m) for m in ("test_bma", "ext_bma", "test_macro_f1",
                                                                     "test_macro_auroc", "test_mel_sens",
                                                                     "test_ece") if m in d})
            _safe(block, "per_class_effects", lambda: per_class_effects(d, "test"))
            _safe(block, "per_class_effects_ext", lambda: per_class_effects(d, "ext"))
        _safe(block, "bootstrap_test", lambda: bootstrap_factorial(d, y_te, g_te, "test", extra_pairs=extra))
        _safe(block, "bootstrap_test_mel", lambda: bootstrap_factorial(d, y_te, g_te, "test", extra_pairs=extra,
                                                                       fn=M.mel_recall))
        if "ext_bma" in d:
            _safe(block, "bootstrap_ext", lambda: bootstrap_factorial(d, y_ext, g_ext, "ext", extra_pairs=extra))
            ext_only = (ext["dataset"] == "external").to_numpy()

            def _new_site():
                sub = {}
                for code in sorted(d.code.unique()):
                    names = d.loc[d.code == code, "name"].tolist()
                    P = [load_preds(n)["ext"] for n in names]
                    vals = [M.compute_metrics(y_ext[ext_only], p[ext_only]) for p in P]
                    sub[code] = dict(bma=float(np.mean([v["bma"] for v in vals])),
                                     bma_std=float(np.std([v["bma"] for v in vals], ddof=1)) if len(vals) > 1 else None,
                                     mel_sens=float(np.mean([v["mel_sens"] for v in vals])),
                                     n=int(ext_only.sum()))
                return sub
            _safe(block, "ext_new_site", _new_site)

            def _new_site_effects():
                rows = [dict(code=k, A=int(k[0]), B=int(k[1]), Cc=int(k[2]), seed=s_,
                             bma=M.bma(y_ext[ext_only], load_preds(n)["ext"][ext_only].argmax(1)))
                        for k in sorted(d.code.unique())
                        for n, s_ in zip(d.loc[d.code == k, "name"], d.loc[d.code == k, "seed"])]
                eff = factorial_effects(pd.DataFrame(rows), "bma")
                yy = y_ext[ext_only]
                bo = M.lesion_bootstrap(g_ext[ext_only], C.N_BOOT, seed=2, y=yy)
                dist = {}
                for code in sorted(d.code.unique()):
                    names = d.loc[d.code == code, "name"].tolist()
                    dist[code] = M.boot_stat(yy, [load_preds(n)["ext"][ext_only].argmax(1) for n in names], bo)
                block["ext_new_site_main"] = {}
                for i, f in enumerate("ABC"):
                    dd = (np.mean([dist[c] for c in dist if c[i] == "1"], 0)
                          - np.mean([dist[c] for c in dist if c[i] == "0"], 0))
                    block["ext_new_site_main"][f] = dict(delta=float(eff[f]), ci=M.ci(dd), p=M.boot_p(dd))
                block["ext_new_site_main_C"] = block["ext_new_site_main"]["C"]
                return eff
            if full:
                _safe(block, "ext_new_site_effects", _new_site_effects)
            _safe(block, "subgroups_ext", lambda: subgroup_tables(d, ext, y_ext, "ext"))
        _safe(block, "subgroups_test", lambda: subgroup_tables(d, meta_te, y_te, "test"))
        _safe(block, "tta", lambda: tta_table(d, y_te, g_te, "test"))
        if "ext_tta_bma" in d:
            _safe(block, "tta_ext", lambda: tta_table(d, y_ext, g_ext, "ext"))
        _safe(block, "confusion_best",
              lambda: seed_ensemble_confusion(d.loc[d.code == best_code, "name"].tolist(), y_te))
        _safe(block, "confusion_000", lambda: seed_ensemble_confusion(d.loc[d.code == "000", "name"].tolist(), y_te))
        _safe(block, "reliability", lambda: {c: M.reliability(np.mean([load_preds(n)["test"] for n in
                                                                       d.loc[d.code == c, "name"]], 0), y_te)
                                             for c in sorted(d.code.unique())})
        block["timing"] = dict(train_seconds_sum=float(d.train_seconds.sum()),
                               total_seconds_sum=float(d.total_seconds.sum()),
                               mean_img_per_s=float(d.img_per_s.mean()))

    # ---------------- E2
    e2 = df[df.group == "e2"]
    if len(e2):
        def _e2():
            main0 = df[(df.group == "main") & (df.seed == 0) & df.code.isin(["000", "100"])]
            rows = []
            for _, r in pd.concat([main0, e2]).iterrows():
                if r.group == "main":
                    label = {"000": "CE (baseline, 000)", "100": "LA tau=1 (100)"}.get(r.code)
                else:
                    label = r["name"].replace("e2_", "").replace("_s0", "")
                rows.append(dict(method=label, **{k: r[f"test_{k}"] for k in SCALARS},
                                 **{f"rec_{c}": r[f"test_rec_{c}"] for c in C.CLASSES},
                                 ext_bma=r.get("ext_bma"), val_bma=r.best_val_bma))
            t = pd.DataFrame(rows)
            t.to_csv(C.TAB_DIR / "e2_imbalance.csv", index=False, lineterminator="\n")
            return t.to_dict("records")
        _safe(S, "e2", _e2)

    # ---------------- E3
    if len(df[df.group == "e3"]):
        _safe(S, "e3", lambda: e3_leakage(df, df_meta, rsplit, split))

    # ---------------- E4 EfficientNet-B0
    ef = df[df.group == "e4_effb0"]
    if len(ef):
        def _eff():
            cols = ["test_bma", "test_macro_f1", "test_macro_auroc", "test_mel_sens", "ext_bma", "best_val_bma",
                    "img_per_s", "train_seconds"]
            ms = mean_std(ef, ["code"], cols)
            ref = mean_std(df[(df.group == "main") & df.code.isin(ef.code.unique())], ["code"], cols)
            return dict(effnet=ms.to_dict("records"), resnet=ref.to_dict("records"))
        _safe(S, "e4_effb0", _eff)

    # ---------------- compute budget: the 32 core runs
    core = df[df.group.isin(["main", "e2", "e3"])]
    S["budget"] = dict(n_core_runs=int(len(core)), core_train_minutes=float(core.train_seconds.sum() / 60),
                       core_total_minutes=float(core.total_seconds.sum() / 60),
                       per_run_seconds=float(core.total_seconds.mean()),
                       sec_per_epoch=float((core.train_seconds / core.epochs).mean()),
                       img_per_s=float(core.img_per_s.mean()),
                       device=recs[0]["device"] if recs else None,
                       all_runs=int(len(df)), all_gpu_minutes=float(df.total_seconds.sum() / 60))
    for f in ("baselines.json", "split_report.json", "speed_benchmark.json", "gradcam.json",
              "eda.json", "preprocess_time.json", "wallclock.json", "hparams.json", "e4_info.json",
              "env.json", "error_analysis.json", "stage_status.json"):
        p = C.RESULTS / f
        if p.exists():
            S[f.replace(".json", "")] = json.loads(p.read_text())
    if save:
        (C.RESULTS / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    return S, df
