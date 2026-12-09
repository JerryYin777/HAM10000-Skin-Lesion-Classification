"""CPU-only follow-up analyses for the proposal feedback, run locally on the downloaded results.

per_class_gains()      Feedback 1: which diagnoses gain most from A, B, C (and 111 vs 000), with class-stratified
                       lesion-level bootstrap intervals, on the internal test set, the external ISIC 2018 set and
                       both pooled (pooling triples the rare classes: df 11 -> 55 images, vasc 26 -> 61, akiec 38 -> 81).
meta_only_importance() Feedback 2 (metadata part): how much age, sex and body site carry on their own, from
                       metadata-only classifiers (drop-one-field, single-field, permutation importance).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config as C
import dataset as D
import utils as M

K = C.NUM_CLASSES
FB_DIR = C.RESULTS / "feedback"
FACTORS = {"A": 0, "B": 1, "C": 2}


def _cm_stats(y, p):
    """Per-class recall, precision, F1 (arrays of length K) from labels."""
    cm = np.bincount(y * K + p, minlength=K * K).reshape(K, K)
    tp = np.diag(cm).astype(float)
    sup, pred = cm.sum(1), cm.sum(0)
    rec = np.divide(tp, sup, out=np.full(K, np.nan), where=sup > 0)
    prec = np.divide(tp, pred, out=np.zeros(K), where=pred > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return np.stack([rec, prec, f1])            # 3 x K


def _sets():
    """Labels, lesion groups and row order for the internal test set, the external set and both pooled."""
    df = D.load_metadata()                       # sorted by image_id, the row order of split.csv and preds
    sp = pd.read_csv(C.RESULTS / "split.csv")
    assert (sp["image_id"].to_numpy() == df["image_id"].to_numpy()).all()
    te = np.where(sp["split"].to_numpy() == "test")[0]
    ext = D.load_external()                      # sorted by image_id, the row order of the ext preds
    y_te = df["dx"].map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()[te]
    y_ext = ext["dx"].map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()
    g_te = df["lesion_id"].to_numpy()[te]
    g_ext = ("ext_" + ext["lesion_id"].fillna(ext["image_id"]).astype(str)).to_numpy()
    train_counts = np.bincount(df["dx"].map({c: i for i, c in enumerate(C.CLASSES)}).to_numpy()[
        sp["split"].to_numpy() == "train"], minlength=K)
    return dict(test=(y_te, g_te), ext=(y_ext, g_ext),
                pooled=(np.concatenate([y_te, y_ext]), np.concatenate([g_te, g_ext]))), train_counts


def _load_labels(prefix, codes, seeds):
    from .analysis import load_preds
    out = {}
    for c in codes:
        for s in seeds:
            p = load_preds(f"{prefix}_{c}_s{s}")
            out[(c, s)] = dict(test=p["test"].argmax(1), ext=p["ext"].argmax(1))
            out[(c, s)]["pooled"] = np.concatenate([out[(c, s)]["test"], out[(c, s)]["ext"]])
    return out


def per_class_gains(prefix="main", tag="128px", n_boot=C.N_BOOT, seed=0):
    codes, seeds = list(C.CONFIGS), list(C.MAIN_SEEDS)
    sets, train_counts = _sets()
    L = _load_labels(prefix, codes, seeds)
    out = dict(classes=C.CLASSES, train_counts=train_counts.tolist(), tag=tag, sets={})
    for sname, (y, g) in sets.items():
        boots = M.lesion_bootstrap(g, n_boot, seed, y=y)

        def cfg_stats(ix):
            """config -> seed-averaged 3 x K (recall, precision, F1)."""
            return {c: np.nanmean([_cm_stats(y[ix], L[(c, s)][sname][ix]) for s in seeds], 0) for c in codes}

        point = cfg_stats(np.arange(len(y)))
        dist = [cfg_stats(ix) for ix in boots]

        def contrast(st, kind):
            if kind == "111-000":
                return st["111"] - st["000"]
            j = FACTORS[kind]
            on = [c for c in codes if c[j] == "1"]
            off = [c for c in codes if c[j] == "0"]
            return np.mean([st[c] for c in on], 0) - np.mean([st[c] for c in off], 0)

        res = {"support": np.bincount(y, minlength=K).tolist(),
               "config_point": {c: point[c].tolist() for c in codes}}
        for kind in ("A", "B", "C", "111-000"):
            pt = contrast(point, kind)
            d = np.stack([contrast(st, kind) for st in dist])            # boot x 3 x K
            lo, hi = np.nanquantile(d, 0.025, 0), np.nanquantile(d, 0.975, 0)
            p = np.array([[M.boot_p(d[:, m, k]) for k in range(K)] for m in range(3)])
            res[kind] = {m: dict(delta=pt[i].tolist(), lo=lo[i].tolist(), hi=hi[i].tolist(), p=p[i].tolist())
                         for i, m in enumerate(("recall", "precision", "f1"))}
        # where do the rare classes go? seed-averaged prediction distribution of each true class, 000 vs 111
        flows = {}
        for c in ("000", "100", "111"):
            rows = np.zeros((K, K))
            for s in seeds:
                cm = np.bincount(y * K + L[(c, s)][sname], minlength=K * K).reshape(K, K)
                rows += cm / np.maximum(cm.sum(1, keepdims=True), 1)
            flows[c] = (rows / len(seeds)).tolist()
        res["flows"] = flows
        out["sets"][sname] = res
        print(f"[per-class {tag} {sname}] A recall gains:",
              {C.CLASSES[k]: round(100 * res["A"]["recall"]["delta"][k], 1) for k in range(K)})
    FB_DIR.mkdir(parents=True, exist_ok=True)
    (FB_DIR / f"per_class_gains_{tag}.json").write_text(json.dumps(out, indent=1))
    return out


# ====================================================================== metadata-only field importance
FIELDS = {"age": [0, 1], "sex": [2, 3, 4], "site": list(range(5, C.META_DIM))}


def meta_only_importance(n_perm=20, seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    df, ext = D.load_metadata(), D.load_external()     # same row order as split.csv and the predictions
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    tr, va, te = (np.where(sp == k)[0] for k in ("train", "val", "test"))
    Xh, miss, stats = D.encode_metadata(df, sp == "train")
    Xe, _, _ = D.encode_metadata(ext, np.zeros(len(ext), bool), ref_stats=stats)
    y, ye = df["y"].to_numpy(), ext["y"].to_numpy()

    def blank(X, fields):
        X = X.copy()
        for f in fields:
            X[:, FIELDS[f]] = miss[FIELDS[f]]
        return X

    def fit(Xtr, Xva):
        best = None
        for c in (0.01, 0.1, 1.0, 10.0):
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000))
            m.fit(Xtr, y[tr])
            vb = M.fast_bma(y[va], m.predict(Xva))
            if best is None or vb > best[0]:
                best = (vb, m)
        return best

    def summ(yy, pp):
        st = _cm_stats(yy, pp)
        return dict(bma=float(np.nanmean(st[0])), recall=dict(zip(C.CLASSES, st[0].round(4).tolist())))

    variants = {"all": [], "no age": ["age"], "no sex": ["sex"], "no site": ["site"],
                "age only": ["sex", "site"], "sex only": ["age", "site"], "site only": ["age", "sex"]}
    out = {}
    for name, fields in variants.items():
        Xh_, Xe_ = blank(Xh, fields), blank(Xe, fields)
        vb, m = fit(Xh_[tr], Xh_[va])
        out[name] = dict(val_bma=float(vb), test=summ(y[te], m.predict(Xh_[te])), ext=summ(ye, m.predict(Xe_)))
        if name == "all":
            rng = np.random.default_rng(seed)
            perm = {}
            for f, cols in FIELDS.items():
                bt, be, rt = [], [], []
                for _ in range(n_perm):
                    Xt, Xx = Xh_[te].copy(), Xe_.copy()
                    Xt[:, cols] = Xt[rng.permutation(len(te))][:, cols]
                    Xx[:, cols] = Xx[rng.permutation(len(ye))][:, cols]
                    st = summ(y[te], m.predict(Xt))
                    bt.append(st["bma"])
                    rt.append([st["recall"][c] for c in C.CLASSES])
                    be.append(summ(ye, m.predict(Xx))["bma"])
                perm[f] = dict(test_bma=float(np.mean(bt)), ext_bma=float(np.mean(be)),
                               test_recall=dict(zip(C.CLASSES, np.mean(rt, 0).round(4).tolist())))
            out["all"]["perm"] = perm
        print(f"[meta-only] {name:9s} val {vb:.3f} test {out[name]['test']['bma']:.3f} ext {out[name]['ext']['bma']:.3f}")
    FB_DIR.mkdir(parents=True, exist_ok=True)
    (FB_DIR / "meta_only_importance.json").write_text(json.dumps(out, indent=1))
    return out


# ====================================================================== feature probes (Colab results)
PROBES_IMG = ["gray", "blur", "lesion_only", "context_only"]
PROBES_META = ["meta_missing_all", "missing_age", "missing_sex", "missing_site", "perm_age", "perm_sex", "perm_site"]
MASKED = {"lesion_only", "context_only"}


def _bma(y, p):
    return M.fast_bma(y, p)


def probe_summary(n_boot=C.N_BOOT, seed=0):
    """Effects of the test-time probes (intact minus perturbed) with lesion-level bootstrap CIs.

    Point estimates of the permutation probes average the 5 permutations (from the probe JSON); their
    intervals come from the bootstrap of the first permutation, re-centred on that point."""
    from .analysis import load_preds
    pdir = FB_DIR / "probes"
    sets, _ = _sets()
    (y_te, g_te), (y_ext, g_ext) = sets["test"], sets["ext"]
    valid = np.load(FB_DIR / "probe_valid_mask.npy")
    df, ext = D.load_metadata(), D.load_external()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    age_te = df["age"].to_numpy(float)[sp == "test"]
    age_ext = ext["age"].to_numpy(float)
    J, L = {}, {}
    for f in sorted(pdir.glob("fb_*.json")):
        r = json.loads(f.read_text())
        key = (r["code"], r["seed"])
        J[key] = r["probes"]
        L[key] = dict(np.load(pdir / f"{f.stem}.npz"))
    codes_all = sorted({k[0] for k in J})
    seeds = sorted({k[1] for k in J})
    b_on = [c for c in codes_all if c[1] == "1"]
    bt = M.lesion_bootstrap(g_te, n_boot, seed, y=y_te)
    be = M.lesion_bootstrap(g_ext, n_boot, seed + 1, y=y_ext)
    vt = np.where(valid)[0]
    bv = M.lesion_bootstrap(g_te[vt], n_boot, seed + 2, y=y_te[vt])

    def effect(probe, codes, where):
        """Mean over configs and seeds of BMA(intact) - BMA(probe), point + 95% CI + p."""
        if where == "masked":
            y, boots, sel = y_te[vt], bv, vt
        elif where == "test":
            y, boots, sel = y_te, bt, slice(None)
        else:
            y, boots, sel = y_ext, be, slice(None)
        tag = "test" if where in ("test", "masked") else "ext"
        keys = [(c, s) for c in codes for s in seeds if (c, s) in L and f"{probe}|{tag}" in L[(c, s)]]
        if not keys:
            return None
        sub = "test_masked" if where == "masked" else tag
        point = float(np.mean([J[k]["intact"][sub]["bma"] - J[k][probe][sub]["bma"] for k in keys]))
        p0 = np.mean([_bma(y, L[k][f"intact|{tag}"][sel]) - _bma(y, L[k][f"{probe}|{tag}"][sel]) for k in keys])
        dist = np.array([np.mean([_bma(y[ix], L[k][f"intact|{tag}"][sel][ix]) - _bma(y[ix], L[k][f"{probe}|{tag}"][sel][ix])
                                  for k in keys]) for ix in boots])
        dist = dist - p0 + point
        lo, hi = np.quantile(dist, [0.025, 0.975])
        return dict(delta=point, lo=float(lo), hi=float(hi), p=M.boot_p(dist), n_models=len(keys))

    def per_class(probe, codes, where):
        keys = [(c, s) for c in codes for s in seeds if (c, s) in J and probe in J[(c, s)]]
        sub = {"masked": "test_masked", "test": "test", "ext": "ext"}[where]
        if not keys or sub not in J[keys[0]][probe]:
            return None
        return {cl: float(np.mean([J[k]["intact"][sub]["recall"][cl] - J[k][probe][sub]["recall"][cl] for k in keys]))
                for cl in C.CLASSES}

    out = dict(intact=dict(), image={}, meta={}, by_factor={}, age={}, drop={}, per_class={})
    out["intact"] = {c: float(np.mean([J[(c, s)]["intact"]["test"]["bma"] for s in seeds if (c, s) in J]))
                     for c in codes_all}
    for p in PROBES_IMG:
        where = "masked" if p in MASKED else "test"
        out["image"][p] = dict(test=effect(p, codes_all, where),
                               ext=None if p in MASKED else effect(p, codes_all, "ext"))
        out["per_class"][p] = per_class(p, codes_all, where)
        for fname, j in (("A", 0), ("C", 2)):           # does A or C change the reliance on this cue?
            for lvl in "01":
                cs = [c for c in codes_all if c[j] == lvl]
                out["by_factor"].setdefault(p, {})[f"{fname}={lvl}"] = effect(p, cs, where)
    for p in PROBES_META:
        out["meta"][p] = dict(test=effect(p, b_on, "test"), ext=effect(p, b_on, "ext"))
        out["per_class"][p] = per_class(p, b_on, "test")
    # age mechanism: melanoma recall of patients < 50 / >= 50, pooled test + external
    y_pool = np.concatenate([y_te, y_ext])
    age_pool = np.concatenate([age_te, age_ext])
    for grp, sel in (("lt50", (y_pool == C.MEL) & (age_pool < 50)), ("ge50", (y_pool == C.MEL) & (age_pool >= 50))):
        res = {}
        for label, codes, probe in (("no metadata (B off)", [c for c in codes_all if c[1] == "0"], "intact"),
                                    ("metadata (B on)", b_on, "intact"),
                                    ("B on, age blanked", b_on, "missing_age"),
                                    ("B on, sex blanked", b_on, "missing_sex"),
                                    ("B on, site blanked", b_on, "missing_site")):
            vals = []
            for c in codes:
                for s in seeds:
                    k = (c, s)
                    if k in L and f"{probe}|test" in L[k] and f"{probe}|ext" in L[k]:
                        pr = np.concatenate([L[k][f"{probe}|test"], L[k][f"{probe}|ext"]])
                        vals.append(float((pr[sel] == C.MEL).mean()))
            res[label] = dict(recall=float(np.mean(vals)) if vals else None, n_models=len(vals))
        res["n_melanomas"] = int(sel.sum())
        out["age"][grp] = res
    # drop-one-field retraining (010 and 110): BMA of the full-metadata model minus the model trained without the field
    for field in ("age", "sex", "site"):
        rows = []
        for code in ("010", "110"):
            for s in seeds:
                try:
                    full = load_preds(f"fb_{code}_s{s}")
                    drop = load_preds(f"fbdrop_{field}_{code}_s{s}")
                except FileNotFoundError:
                    continue
                rows.append((full, drop))
        if not rows:
            continue
        res = {}
        for tag, y, boots in (("test", y_te, bt), ("ext", y_ext, be)):
            pt = float(np.mean([_bma(y, f_[tag].argmax(1)) - _bma(y, d_[tag].argmax(1)) for f_, d_ in rows]))
            dist = np.array([np.mean([_bma(y[ix], f_[tag].argmax(1)[ix]) - _bma(y[ix], d_[tag].argmax(1)[ix])
                                      for f_, d_ in rows]) for ix in boots])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            res[tag] = dict(delta=pt, lo=float(lo), hi=float(hi), p=M.boot_p(dist), n_models=len(rows))
        out["drop"][field] = res
    hc = FB_DIR / "handcrafted_groups.json"
    out["handcrafted"] = json.loads(hc.read_text()) if hc.exists() else None
    (FB_DIR / "feature_importance.json").write_text(json.dumps(out, indent=1))
    for p in PROBES_IMG + PROBES_META:
        e = (out["image"].get(p) or out["meta"].get(p) or {}).get("test")
        if e:
            print(f"[probe] {p:18s} BMA drop {100 * e['delta']:+.1f} [{100 * e['lo']:+.1f}, {100 * e['hi']:+.1f}] p={e['p']:.3f}")
    return out


def age_mechanism_tests(n_boot=C.N_BOOT, seed=0):
    """Melanoma recall by age group on the pooled test images (internal + ISIC 2018): metadata on vs off, and
    the B-on models with one field blanked vs intact. Lesion-level bootstrap over the melanomas of each group;
    each recall is the mean over the 12 models of the group. Adds `age_tests` to feature_importance.json."""
    pdir = FB_DIR / "probes"
    sets, _ = _sets()
    (y_te, g_te), (y_ext, g_ext) = sets["test"], sets["ext"]
    df, ext = D.load_metadata(), D.load_external()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    age = np.concatenate([df["age"].to_numpy(float)[sp == "test"], ext["age"].to_numpy(float)])
    y, g = np.concatenate([y_te, y_ext]), np.concatenate([g_te, g_ext])
    L = {f.stem: dict(np.load(f)) for f in sorted(pdir.glob("fb_*.npz"))}
    b_on = [k for k in L if k.split("_")[1][1] == "1"]
    b_off = [k for k in L if k.split("_")[1][1] == "0"]

    def pred(k, probe):
        return np.concatenate([L[k][f"{probe}|test"], L[k][f"{probe}|ext"]])

    def recall(keys, probe, ix):
        return float(np.mean([(pred(k, probe)[ix] == C.MEL).mean() for k in keys]))

    contrasts = {"metadata on - off": ((b_on, "intact"), (b_off, "intact")),
                 "age blanked - intact (B on)": ((b_on, "missing_age"), (b_on, "intact")),
                 "site blanked - intact (B on)": ((b_on, "missing_site"), (b_on, "intact")),
                 "sex blanked - intact (B on)": ((b_on, "missing_sex"), (b_on, "intact"))}
    out = {}
    for grp, sel in (("lt50", (y == C.MEL) & (age < 50)), ("ge50", (y == C.MEL) & (age >= 50))):
        idx = np.where(sel)[0]
        boots = [idx[b] for b in M.lesion_bootstrap(g[idx], n_boot, seed, y=y[idx])]
        res = dict(n_melanomas=int(len(idx)), n_lesions=int(len(np.unique(g[idx]))))
        for name, ((ka, pa), (kb, pb)) in contrasts.items():
            pt = recall(ka, pa, idx) - recall(kb, pb, idx)
            dist = np.array([recall(ka, pa, ix) - recall(kb, pb, ix) for ix in boots])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            res[name] = dict(delta=pt, lo=float(lo), hi=float(hi), p=M.boot_p(dist))
            print(f"[age {grp}] {name:30s} {100 * pt:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] p={M.boot_p(dist):.3f}")
        out[grp] = res
    fi = FB_DIR / "feature_importance.json"
    d = json.loads(fi.read_text())
    d["age_tests"] = out
    fi.write_text(json.dumps(d, indent=1))
    return out


def age_onoff_by_runset(n_boot=C.N_BOOT, seed=0, runsets=(("main 128 px", "main"), ("main 224 px", "e4_224"),
                                                           ("follow-up 128 px", "fb"))):
    """Melanoma recall with metadata on minus off, by age group, on the pooled test images, for each set of 24
    runs (original 128 px, original 224 px, follow-up replicate). Adds `age_onoff` to feature_importance.json."""
    from .analysis import load_preds
    sets, _ = _sets()
    (y_te, g_te), (y_ext, g_ext) = sets["test"], sets["ext"]
    df, ext = D.load_metadata(), D.load_external()
    sp = pd.read_csv(C.RESULTS / "split.csv")["split"].to_numpy()
    age = np.concatenate([df["age"].to_numpy(float)[sp == "test"], ext["age"].to_numpy(float)])
    y, g = np.concatenate([y_te, y_ext]), np.concatenate([g_te, g_ext])
    out = {}
    for label, prefix in runsets:
        P = {}
        for c in C.CONFIGS:
            for s in range(3):                    # seeds 0-2 of every factorial run set
                p = load_preds(f"{prefix}_{c}_s{s}")
                P[(c, s)] = np.concatenate([p["test"].argmax(1), p["ext"].argmax(1)])
        on = [k for k in P if k[0][1] == "1"]
        off = [k for k in P if k[0][1] == "0"]
        res = {}
        for grp, sel in (("lt50", (y == C.MEL) & (age < 50)), ("ge50", (y == C.MEL) & (age >= 50))):
            idx = np.where(sel)[0]
            boots = [idx[b] for b in M.lesion_bootstrap(g[idx], n_boot, seed, y=y[idx])]

            def rec(keys, ix):
                return float(np.mean([(P[k][ix] == C.MEL).mean() for k in keys]))

            pt = rec(on, idx) - rec(off, idx)
            dist = np.array([rec(on, ix) - rec(off, ix) for ix in boots])
            lo, hi = np.quantile(dist, [0.025, 0.975])
            res[grp] = dict(off=rec(off, idx), on=rec(on, idx), delta=pt, lo=float(lo), hi=float(hi),
                            p=M.boot_p(dist), n_melanomas=int(len(idx)))
            print(f"[age on-off] {label:17s} {grp}: {100 * pt:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] p={M.boot_p(dist):.3f}")
        out[label] = res
    fi = FB_DIR / "feature_importance.json"
    d = json.loads(fi.read_text())
    d["age_onoff"] = out
    fi.write_text(json.dumps(d, indent=1))
    return out
