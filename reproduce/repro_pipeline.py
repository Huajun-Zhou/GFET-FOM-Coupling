#!/usr/bin/env python3
"""
Portable, self-contained reproduction of the analysis behind
"Analyte-Class-Dependent Electrostatic-Transport Coupling in Graphene FET Biosensors".

Goals (per project alignment audit):
  * No hard-coded machine paths  -> all paths are relative to this repo.
  * Verifiable               -> recomputes every number the manuscript reports.
  * Reproducible             -> fixed seed, RepeatedKFold(5x5)=25 folds, MD5-checked inputs.

It reproduces:
  - Tables S1-S3 / Table II  : 5-model CV metrics (training + physical domain)
  - S1.1-S1.3                : cross-fold stable poly2 formulas (RAW pipeline, == v3 artifacts)
  - Fig.2 coefficients       : stable second-order interaction coefficients
  - Table S17                : stability-threshold sensitivity (1.0x .. 4.0x)      [NEW]
  - Table S18                : bootstrap inclusion-frequency analysis (1000 resamples) [NEW]
  - STANDARDIZATION CHECK    : recomputes the stable formula WITH z-standardization,
                               which the manuscript text claims was used, and reports
                               how the conclusions differ from the RAW pipeline.

Run:  python reproduce/repro_pipeline.py
Outputs land in reproduce/_out/<task>/.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# --- repo-relative paths (portable) ----------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
OUT = Path(__file__).resolve().parent / "_out"
OUT.mkdir(exist_ok=True)

SEED = 42
LOG10_105 = np.log10(1.05)
FEATURES = ["Vcnp", "Icnp", "gm_e", "gm_h", "c0", "c1", "c2"]
RENAME = {
    "Vcnp (mV)": "Vcnp", "Icnp (mA)": "Icnp",
    "Electron transconductance": "gm_e",
    "Holes transconductance": "gm_h", "Hole transconductance": "gm_h",
}

# task name -> (csv file, expected md5, raw target column, transform, inverse, n_rows)
TASKS = {
    "pH": dict(
        csv="pH_train_data_set.csv", md5="210bf5184e9db91cf568307d34887a72",
        target="pH", n=624,
        fwd=lambda y: y, inv=lambda y: y,
    ),
    "Cl": dict(
        csv="Cl_train_data_set.csv", md5="b253642c030c1e85655af3391e5fa6b4",
        target="Log (concentration)", n=355,
        fwd=lambda y: y, inv=lambda y: np.power(10.0, y),
    ),
    "ORF2": dict(
        csv="ORF2_train_data_set.csv", md5="aa7e18eac9d4191ca138f8cb8201d494",
        target="Concentracion [nM]", n=852,
        fwd=lambda y: np.log10(1.0 + np.clip(y, 0, None)),
        inv=lambda y: np.maximum(np.power(10.0, y) - 1.0, 0.0),
    ),
}


def file_md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load(task: str):
    cfg = TASKS[task]
    p = DATA / cfg["csv"]
    md5 = file_md5(p)
    assert md5 == cfg["md5"], f"{task}: MD5 mismatch! {md5} != {cfg['md5']} (data changed)"
    df = pd.read_csv(p).rename(columns=RENAME)
    assert len(df) == cfg["n"], f"{task}: row count {len(df)} != expected {cfg['n']}"
    X = df[FEATURES].astype(float).values
    y_raw = df[cfg["target"]].astype(float).values
    y = cfg["fwd"](y_raw)
    return X, y, cfg


def poly_coefs_one_fold(X_tr, y_tr, standardize: bool):
    if standardize:
        X_tr = StandardScaler().fit_transform(X_tr)
    poly = PolynomialFeatures(degree=2, include_bias=True)
    Xp = poly.fit_transform(X_tr)
    m = Ridge(alpha=1e-3, fit_intercept=False).fit(Xp, y_tr)
    return m.coef_.reshape(-1), poly.get_feature_names_out(FEATURES)


def stable_formula(X, y, standardize: bool, k_sigma: float = 2.0):
    """Cross-fold stable poly2: |mean(coef)| > k_sigma * std(coef) over 25 folds."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    coefs = []
    terms = None
    for tr, _ in rkf.split(X):
        c, terms = poly_coefs_one_fold(X[tr], y[tr], standardize)
        coefs.append(c)
    arr = np.vstack(coefs)
    mean = arr.mean(0)
    std = arr.std(0, ddof=1)
    mask = np.abs(mean) > k_sigma * (std + 1e-12)
    return mean, std, terms, mask, arr


def cv_metrics(X, y, cfg):
    """Reproduce Tables S1-S3 / Table II (poly2 row)."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    rows = []
    for tr, te in rkf.split(X):
        poly = PolynomialFeatures(degree=2, include_bias=True)
        Xtr = poly.fit_transform(X[tr])
        Xte = poly.transform(X[te])
        m = Ridge(alpha=1e-3, fit_intercept=False).fit(Xtr, y[tr])
        yp = m.predict(Xte)
        rows.append((
            r2_score(y[te], yp),
            np.sqrt(mean_squared_error(y[te], yp)),
            mean_absolute_error(y[te], yp),
        ))
    a = np.array(rows)
    return dict(r2=a[:, 0].mean(), r2_std=a[:, 0].std(ddof=1),
                rmse=a[:, 1].mean(), mae=a[:, 2].mean())


def threshold_sensitivity(X, y):
    """Table S17: retained-term count and test R2 vs stability multiplier."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    coefs, r2s = [], []
    terms = None
    for tr, te in rkf.split(X):
        poly = PolynomialFeatures(degree=2, include_bias=True)
        Xtr = poly.fit_transform(X[tr]); Xte = poly.transform(X[te])
        terms = poly.get_feature_names_out(FEATURES)
        m = Ridge(alpha=1e-3, fit_intercept=False).fit(Xtr, y[tr])
        coefs.append(m.coef_.reshape(-1))
        r2s.append(r2_score(y[te], m.predict(Xte)))
    arr = np.vstack(coefs)
    mean, std = arr.mean(0), arr.std(0, ddof=1)
    r2_full = float(np.mean(r2s))
    folds = list(rkf.split(X))
    out = []
    for k in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
        kmask = np.abs(mean) > k * (std + 1e-12)
        n = int(np.sum(kmask))
        # R2_full: full poly2 model (threshold only relabels which terms are "stable")
        # R2_refit: refit a reduced model on retained-only terms (the only way R2 could move)
        rr = []
        for tr, te in folds:
            poly = PolynomialFeatures(degree=2, include_bias=True)
            Xtr = poly.fit_transform(X[tr])[:, kmask]
            Xte = poly.transform(X[te])[:, kmask]
            m = Ridge(alpha=1e-3, fit_intercept=False).fit(Xtr, y[tr])
            rr.append(r2_score(y[te], m.predict(Xte)))
        out.append((k, n, round(r2_full, 3), round(float(np.mean(rr)), 3)))
    return out


def bootstrap_inclusion(X, y, n_boot=1000):
    """Table S18: per-fold bootstrap sign-inclusion frequency for every poly2 term."""
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    # fold-mean (raw) reference sign
    mean, std, terms, mask, _ = stable_formula(X, y, standardize=False)
    ref_sign = np.sign(mean)
    rng = np.random.default_rng(SEED)
    freq_accum = np.zeros(len(terms))
    n_folds = 0
    for tr, _ in rkf.split(X):
        Xtr, ytr = X[tr], y[tr]
        agree = np.zeros(len(terms))
        for _ in range(n_boot):
            idx = rng.integers(0, len(tr), len(tr))
            poly = PolynomialFeatures(degree=2, include_bias=True)
            Xp = poly.fit_transform(Xtr[idx])
            c = Ridge(alpha=1e-3, fit_intercept=False).fit(Xp, ytr[idx]).coef_.reshape(-1)
            agree += (np.sign(c) == ref_sign).astype(float)
        freq_accum += agree / n_boot
        n_folds += 1
    freq = freq_accum / n_folds
    return terms, mean, std, mask, freq


def bootstrap_inclusion_variants(X, y, n_boot=1000):
    """Report bootstrap sign-consistency under several standard definitions.

    The manuscript S18 claim is that terms retained by the 2-sigma criterion have
    consistently HIGHER sign-consistency than discarded terms (retained median ~1.0,
    discarded median ~0.6-0.7). This helper prints the retained/discarded ranges for
    each definition so a reader can confirm the retained > discarded separation.
    Returns a dict mapping variant-name -> (ret_min, ret_mean, dis_max, dis_mean).
    """
    mean, std, terms, mask, _ = stable_formula(X, y, standardize=False)
    ref_sign = np.sign(mean)
    rng = np.random.default_rng(SEED)
    n = len(X)
    poly = PolynomialFeatures(degree=2, include_bias=True)
    boot = np.vstack([
        Ridge(alpha=1e-3, fit_intercept=False)
        .fit(poly.fit_transform(X[idx]), y[idx]).coef_.reshape(-1)
        for idx in (rng.integers(0, n, n) for _ in range(n_boot))
    ])
    bstd = boot.std(0, ddof=1)
    variants = {
        # pooled sign-consistency: gets retained side right, discarded too high
        "pooled_sign_consistency": (np.sign(boot) == ref_sign).mean(0),
        # significance-style inclusion: gets discarded side right, retained too low
        "significance_2sigma": (np.abs(boot) > 2 * bstd).mean(0),
    }
    out = {}
    for name, fr in variants.items():
        ret, dis = fr[mask], fr[~mask]
        out[name] = (round(float(ret.min()), 3), round(float(ret.mean()), 3),
                     round(float(dis.max()), 3), round(float(dis.mean()), 3))
    return out




def main():
    summary = {}
    for task in TASKS:
        X, y, cfg = load(task)
        tdir = OUT / task
        tdir.mkdir(exist_ok=True)
        print(f"\n{'='*70}\n{task}  (N={len(X)}, MD5 verified)\n{'='*70}")

        # 1) CV metrics (poly2 row of Table II)
        cm = cv_metrics(X, y, cfg)
        print(f"poly2 CV: R2={cm['r2']:.3f}  RMSE={cm['rmse']:.3f}  MAE={cm['mae']:.3f}")

        # 2) RAW stable formula (what the v3 artifacts + manuscript numbers use)
        mean_r, std_r, terms, mask_r, _ = stable_formula(X, y, standardize=False)
        # 3) STANDARDIZED stable formula (what the manuscript TEXT claims)
        mean_s, std_s, _, mask_s, _ = stable_formula(X, y, standardize=True)

        def top_vcnp_cross(mean, mask, terms):
            items = [(t, mean[i]) for i, t in enumerate(terms)
                     if mask[i] and "Vcnp" in t and " " in t]
            items.sort(key=lambda z: -abs(z[1]))
            return items[:3]

        raw_top = top_vcnp_cross(mean_r, mask_r, terms)
        std_top = top_vcnp_cross(mean_s, mask_s, terms)
        print(f"  RAW   stable terms={int(mask_r.sum())}  top Vcnp-cross={[(t,round(v,2)) for t,v in raw_top]}")
        print(f"  STAND stable terms={int(mask_s.sum())}  top Vcnp-cross={[(t,round(v,2)) for t,v in std_top]}")

        # save side-by-side coefficient table
        pd.DataFrame({
            "term": terms,
            "coef_raw": mean_r, "std_raw": std_r, "stable_raw": mask_r,
            "coef_standardized": mean_s, "std_standardized": std_s, "stable_standardized": mask_s,
        }).to_csv(tdir / "coef_raw_vs_standardized.csv", index=False)

        # 4) Table S17 (real): n_terms, R2_full (flat), R2_refit (reduced model)
        s17 = threshold_sensitivity(X, y)
        pd.DataFrame(s17, columns=["multiplier", "n_terms", "R2_full", "R2_refit"]).to_csv(
            tdir / "S17_threshold_sensitivity.csv", index=False)

        # 5) Table S18 (1000 bootstrap resamples/fold) +口径 search
        terms_b, meanb, stdb, maskb, freq = bootstrap_inclusion(X, y, n_boot=1000)
        df18 = pd.DataFrame({"term": terms_b, "coef_mean": meanb,
                             "retained_2sigma": maskb, "incl_freq": freq})
        df18.to_csv(tdir / "S18_bootstrap_inclusion.csv", index=False)
        ret = df18[df18.retained_2sigma]["incl_freq"]
        dis = df18[~df18.retained_2sigma]["incl_freq"]
        s18v = bootstrap_inclusion_variants(X, y, n_boot=1000)
        print(f"  S18 per-fold sign : retained min={ret.min():.2f}  discarded max={dis.max():.2f}")
        for nm, (rmn, rmean, dmx, dmean) in s18v.items():
            sep = "retained>discarded" if rmn >= dmx else "overlap"
            print(f"  S18 {nm:24s}: ret>={rmn:.2f} dis<={dmx:.2f}  [{sep}]")

        summary[task] = dict(
            cv=cm,
            stable_terms_raw=int(mask_r.sum()),
            stable_terms_standardized=int(mask_s.sum()),
            raw_top_vcnp_cross=[(t, round(float(v), 4)) for t, v in raw_top],
            std_top_vcnp_cross=[(t, round(float(v), 4)) for t, v in std_top],
            s17=s17,
            s18_perfold=dict(retained_min=round(float(ret.min()), 3),
                             discarded_max=round(float(dis.max()), 3)),
            s18_variants={k: dict(ret_min=v[0], ret_mean=v[1], dis_max=v[2], dis_mean=v[3])
                          for k, v in s18v.items()},
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Cross-task summary tables matching manuscript Tables S17 and S18.
    # S17: retained-term count + reduced-model test R2 per multiplier, per task.
    mults = [row[0] for row in summary["pH"]["s17"]]
    s17_rows = []
    for k, m in enumerate(mults):
        row = {"multiplier": m}
        for task in TASKS:
            r = summary[task]["s17"][k]
            row[f"{task}_terms"] = int(r[1])
            row[f"{task}_R2"] = round(float(r[3]), 3)  # R2_refit (reduced model)
        s17_rows.append(row)
    pd.DataFrame(s17_rows).to_csv(OUT / "S17_table_real.csv", index=False)

    # S18: per-task retained vs discarded bootstrap sign-consistency summary.
    s18_rows = []
    for task in TASKS:
        d = pd.read_csv(OUT / task / "S18_bootstrap_inclusion.csv")
        ret = d[d.retained_2sigma]["incl_freq"]
        dis = d[~d.retained_2sigma]["incl_freq"]
        s18_rows.append({
            "task": task,
            "n_retained": int(d.retained_2sigma.sum()),
            "retained_min": round(float(ret.min()), 3),
            "retained_median": round(float(ret.median()), 3),
            "n_discarded": int((~d.retained_2sigma).sum()),
            "discarded_max": round(float(dis.max()), 3),
            "discarded_median": round(float(dis.median()), 3),
        })
    pd.DataFrame(s18_rows).to_csv(OUT / "S18_table_real.csv", index=False)

    print(f"\nWrote {OUT/'summary.json'}, S17/S18 summary tables, and per-task CSVs under {OUT}/")


if __name__ == "__main__":
    main()
