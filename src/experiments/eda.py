"""Exploratory data analysis (Section 2): statistics + figures, plus a color/site
probe that measures how much acquisition-site information plain color carries
(the shortcut that improvement C targets)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import dataset as D


def eda_stats(df, ext):
    s = {}
    s["n_images"] = int(len(df))
    s["n_lesions"] = int(df.lesion_id.nunique())
    s["images_per_lesion"] = df.groupby("lesion_id").size().value_counts().sort_index().to_dict()
    s["class_counts"] = df.dx.value_counts().reindex(C.CLASSES).to_dict()
    s["imbalance_ratio"] = float(df.dx.value_counts().max() / df.dx.value_counts().min())
    s["majority_acc"] = float((df.dx == "nv").mean())
    s["missing"] = dict(age_nan=int(df.age.isna().sum()), sex_unknown=int((df.sex == "unknown").sum()),
                        site_unknown=int((df.localization == "unknown").sum()),
                        age_zero=int((df.age == 0).sum()))
    s["dx_type_by_class"] = pd.crosstab(df.dx, df.dx_type).to_dict()
    s["histo_share"] = float((df.dx_type == "histo").mean())
    s["source_by_class"] = pd.crosstab(df.dx, df["dataset"]).to_dict()
    s["age_by_class"] = df.groupby("dx").age.describe()[["mean", "50%", "std"]].round(1).to_dict()
    s["site_by_class"] = pd.crosstab(df.localization, df.dx).to_dict()
    s["sex_by_class"] = pd.crosstab(df.dx, df.sex).to_dict()
    s["ext"] = dict(n_images=int(len(ext)), n_lesions=int(ext.lesion_id.nunique()),
                    class_counts=ext.dx.value_counts().reindex(C.CLASSES).to_dict(),
                    source=ext["dataset"].value_counts().to_dict(),
                    age_nan=int(ext.age.isna().sum()),
                    site_unknown=int((ext.localization == "unknown").sum()))
    lesions_ham = set(df.lesion_id)
    s["ext"]["lesion_overlap_with_ham"] = int(ext.lesion_id.isin(lesions_ham).sum())
    return s


def color_stats(X):
    """Per-image mean / std of RGB and chromaticity (r, g) from a uint8 cache."""
    f = X.reshape(len(X), -1, 3).astype(np.float32) / 255.0
    mean = f.mean(1)
    std = f.std(1)
    chrom = mean / mean.sum(1, keepdims=True).clip(1e-6)
    return np.hstack([mean, std, chrom[:, :2]])


def site_probe(df, X_raw, X_cc, seed=0):
    """5-fold lesion-grouped CV: can simple color statistics predict the acquisition
    source (4 sites)? Lower balanced accuracy after color constancy = less shortcut."""
    out = {}
    y = df["dataset"].astype("category").cat.codes.to_numpy()
    groups = df["lesion_id"].to_numpy()
    for name, X in (("raw", X_raw), ("cc", X_cc)):
        feats = color_stats(X)
        scores = []
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(feats, y, groups):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
            m.fit(feats[tr], y[tr])
            scores.append(balanced_accuracy_score(y[te], m.predict(feats[te])))
        out[name] = dict(bacc=float(np.mean(scores)), std=float(np.std(scores)))
        out[name + "_mean_rgb_by_source"] = (pd.DataFrame(feats[:, :3], columns=["R", "G", "B"])
                                             .groupby(df["dataset"].to_numpy()).mean().round(4).to_dict())
    out["chance"] = 0.25
    return out


def run_eda(save=True):
    df, ext = D.load_metadata(), D.load_external()
    s = eda_stats(df, ext)
    Xr = D.load_cache("ham", "raw", 144)
    Xc = D.load_cache("ham", "cc", 144)
    s["site_probe"] = site_probe(df, Xr, Xc)
    # dataset-wide average color before / after Shades-of-Gray
    s["global_mean_rgb"] = dict(raw=color_stats(Xr)[:, :3].mean(0).round(4).tolist(),
                                cc=color_stats(Xc)[:, :3].mean(0).round(4).tolist())
    if save:
        (C.RESULTS / "eda.json").write_text(json.dumps(s, indent=1, default=str))
    print("[EDA] images", s["n_images"], "lesions", s["n_lesions"], "| imbalance", round(s["imbalance_ratio"], 1),
          "| site-probe bAcc raw", round(s["site_probe"]["raw"]["bacc"], 3),
          "-> cc", round(s["site_probe"]["cc"]["bacc"], 3))
    return s
