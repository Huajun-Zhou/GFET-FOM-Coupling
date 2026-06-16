#!/usr/bin/env python3
"""
Freeze tests: lock the project to the numbers printed in the manuscript.

These assertions encode WHAT THE PAPER REPORTS, so the repo can be re-run and
checked against the paper without editing the manuscript. Run:

    python reproduce/test_paper_alignment.py      # or: pytest reproduce/test_paper_alignment.py

P1 guard: the published S1 coefficients come from the RAW (un-standardized)
poly2 pipeline. If anyone later "fixes" the code to standardize features, the
coefficients change (e.g. Vcnp*gm_h: -22.42 -> -1.13) and these tests FAIL,
flagging that the code no longer matches the paper.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score, mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "dataset"
FEATURES = ["Vcnp", "Icnp", "gm_e", "gm_h", "c0", "c1", "c2"]
RENAME = {"Vcnp (mV)": "Vcnp", "Icnp (mA)": "Icnp",
          "Electron transconductance": "gm_e",
          "Holes transconductance": "gm_h", "Hole transconductance": "gm_h"}


def _load(csv, target, fwd):
    df = pd.read_csv(DATA / csv).rename(columns=RENAME)
    X = df[FEATURES].astype(float).values
    y = fwd(df[target].astype(float).values)
    return X, y


def _stable(X, y, standardize=False):
    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
    coefs, terms = [], None
    for tr, _ in rkf.split(X):
        Xtr = StandardScaler().fit_transform(X[tr]) if standardize else X[tr]
        poly = PolynomialFeatures(degree=2, include_bias=True)
        Xp = poly.fit_transform(Xtr)
        coefs.append(Ridge(alpha=1e-3, fit_intercept=False).fit(Xp, y[tr]).coef_.reshape(-1))
        terms = poly.get_feature_names_out(FEATURES)
    arr = np.vstack(coefs)
    mean, std = arr.mean(0), arr.std(0, ddof=1)
    return mean, std, terms


def _coef(mean, terms, name):
    return mean[list(terms).index(name)]


TASKS = {
    "pH": ("pH_train_data_set.csv", "pH", lambda y: y),
    "Cl": ("Cl_train_data_set.csv", "Log (concentration)", lambda y: y),
    "ORF2": ("ORF2_train_data_set.csv", "Concentracion [nM]",
             lambda y: np.log10(1 + np.clip(y, 0, None))),
}

# Published values (manuscript Table II / Supplementary S1) — DO NOT edit to match code.
PAPER = {
    "pH":   dict(r2=0.966, rmse=0.461, n_stable=29, vcnp_gmh=-22.4243),
    "Cl":   dict(r2=0.949, rmse=0.240, n_stable=26, vcnp_gmh=1.44427),
    "ORF2": dict(r2=0.824, rmse=0.356, n_stable=35, vcnp_gmh=-1.80435),
}


def test_cv_metrics_match_table_II():
    for t, (csv, tgt, fwd) in TASKS.items():
        X, y = _load(csv, tgt, fwd)
        rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=42)
        r2s, rmses = [], []
        for tr, te in rkf.split(X):
            poly = PolynomialFeatures(degree=2, include_bias=True)
            m = Ridge(alpha=1e-3, fit_intercept=False).fit(poly.fit_transform(X[tr]), y[tr])
            yp = m.predict(poly.transform(X[te]))
            r2s.append(r2_score(y[te], yp))
            rmses.append(np.sqrt(mean_squared_error(y[te], yp)))
        assert abs(np.mean(r2s) - PAPER[t]["r2"]) < 1e-3, (t, np.mean(r2s))
        assert abs(np.mean(rmses) - PAPER[t]["rmse"]) < 1e-3, (t, np.mean(rmses))


def test_stable_formula_is_RAW_pipeline():
    """P1 guard: published coefficients reproduce ONLY without standardization."""
    for t, (csv, tgt, fwd) in TASKS.items():
        X, y = _load(csv, tgt, fwd)
        mean, std, terms = _stable(X, y, standardize=False)
        mask = np.abs(mean) > 2 * (std + 1e-12)
        assert int(mask.sum()) == PAPER[t]["n_stable"], (t, int(mask.sum()))
        got = _coef(mean, terms, "Vcnp gm_h")
        assert abs(got - PAPER[t]["vcnp_gmh"]) < 1e-3, (t, got, PAPER[t]["vcnp_gmh"])


def test_standardized_pipeline_would_NOT_match_paper():
    """Documents WHY P1 matters: standardizing breaks the published pH headline."""
    X, y = _load(*TASKS["pH"])
    mean, std, terms = _stable(X, y, standardize=True)
    got = _coef(mean, terms, "Vcnp gm_h")
    # standardized Vcnp*gm_h is ~ -1.1, far from the published -22.4
    assert abs(got - PAPER["pH"]["vcnp_gmh"]) > 1.0, (got,)


if __name__ == "__main__":
    test_cv_metrics_match_table_II()
    test_stable_formula_is_RAW_pipeline()
    test_standardized_pipeline_would_NOT_match_paper()
    print("OK: project reproduces the manuscript's RAW-pipeline numbers.")
    print("    (CV metrics, 29/26/35 stable terms, Vcnp*gm_h coefficients all match Table II / S1.)")
