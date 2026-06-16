#!/usr/bin/env python3
"""
Physics Prior + Residual SR
"""

import os
import json
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]  # repo root (portable)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, RepeatedKFold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

try:
    from gplearn.genetic import SymbolicRegressor
    HAS_GPLEARN = True
except Exception:
    HAS_GPLEARN = False

DATA_PATH = (_REPO / "dataset/ORF2_train_data_set.csv")
OUTPUT_DIR = (_REPO / "results/orf2/sr")
RANDOM_STATE = 42
LOG10_105 = np.log10(1.05)

ORF2_DELTA = float(os.getenv('MSR_ORF2_DELTA_NM', '10'))
PH_UNSAFE_MODE = os.getenv('MSR_PH_UNSAFE_MODE', 'absolute').lower()
PH_ABS_DELTA = float(os.getenv('MSR_PH_ABS_DELTA', '0.1'))
PH_REL_ALPHA = float(os.getenv('MSR_PH_REL_ALPHA', '1.05'))
RESIDUAL_CLIP_STD = float(os.getenv('MSR_RESIDUAL_CLIP_STD', '3.0'))
SR_STABILITY_SPLITS = int(os.getenv('MSR_SR_STABILITY_SPLITS', '5'))
SR_STABILITY_REPEATS = int(os.getenv('MSR_SR_STABILITY_REPEATS', '5'))
SR_STABILITY_GENERATIONS = int(os.getenv('MSR_SR_STABILITY_GENERATIONS', '8'))
SR_STABILITY_POP = int(os.getenv('MSR_SR_STABILITY_POP', '150'))

FEATURE_ORDER = ['Vcnp', 'Icnp', 'gm_e', 'gm_h', 'c0', 'c1', 'c2']


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        'Vcnp (mV)': 'Vcnp',
        'Icnp (mA)': 'Icnp',
        'Electron transconductance': 'gm_e',
        'Holes transconductance': 'gm_h',
        'Hole transconductance': 'gm_h',
    }
    return df.rename(columns=rename_map)


def detect_target(df: pd.DataFrame) -> str:
    for col in ['Log (concentration)', 'Concentracion [nM]', 'pH']:
        if col in df.columns:
            return col
    return df.columns[0]


def build_task_config(df: pd.DataFrame, raw_target: str):
    if raw_target == 'Log (concentration)':
        task = 'Cl'
        y_raw = df[raw_target].astype(float).values
        y_train = y_raw
        y_phys = np.power(10.0, y_raw)
        def to_phys(y_pred_train):
            return np.power(10.0, y_pred_train)
        def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
            return float(np.mean(y_pred_train > y_true_train + LOG10_105))
        unsafe_def = 'y_pred_log > y_true_log + log10(1.05)'
    elif raw_target.lower() == 'ph':
        task = 'pH'
        y_raw = df[raw_target].astype(float).values
        y_train = y_raw
        y_phys = y_raw
        def to_phys(y_pred_train):
            return y_pred_train
        if PH_UNSAFE_MODE == 'relative':
            def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
                thresh = (PH_REL_ALPHA - 1.0) * np.abs(y_true_phys)
                return float(np.mean(np.abs(y_pred_phys - y_true_phys) > thresh))
            unsafe_def = f'|y_pred - y_true| > {(PH_REL_ALPHA - 1.0):.4f}*|y_true|'
        else:
            def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
                return float(np.mean(np.abs(y_pred_phys - y_true_phys) > PH_ABS_DELTA))
            unsafe_def = f'|y_pred - y_true| > {PH_ABS_DELTA}'
    else:
        task = 'ORF2'
        y_raw = df[raw_target].astype(float).values
        y_raw = np.clip(y_raw, 0, None)
        y_train = np.log10(1.0 + y_raw)
        y_phys = y_raw
        def to_phys(y_pred_train):
            return np.maximum(np.power(10.0, y_pred_train) - 1.0, 0.0)
        def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
            thresh = np.maximum(1.05 * y_true_phys, y_true_phys + ORF2_DELTA)
            return float(np.mean(y_pred_phys > thresh))
        unsafe_def = f'y_pred > max(1.05*y_true, y_true+{ORF2_DELTA})'

    return task, y_train, y_phys, to_phys, unsafe, unsafe_def


def postprocess_residual(pred_train, pred_test, residual_train):
    mean_pred = float(np.mean(pred_train)) if len(pred_train) else 0.0
    pred_train = pred_train - mean_pred
    pred_test = pred_test - mean_pred
    std = float(np.std(residual_train)) if len(residual_train) else 0.0
    clip = RESIDUAL_CLIP_STD * std if std > 0 else None
    if clip is not None and clip > 0:
        pred_train = np.clip(pred_train, -clip, clip)
        pred_test = np.clip(pred_test, -clip, clip)
    return pred_train, pred_test, mean_pred, clip


def main():
    print("=" * 60)
    print("Physics Prior + Residual SR")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(DATA_PATH)
    raw_target = detect_target(df_raw)
    df = normalize_columns(df_raw)

    task, y_train, y_phys, to_phys, unsafe_fn, unsafe_def = build_task_config(df_raw, raw_target)

    features = [c for c in FEATURE_ORDER if c in df.columns]
    if not features:
        features = [c for c in df.columns if c != raw_target]

    phys_features = [c for c in ['Vcnp', 'c1'] if c in df.columns]
    if not phys_features:
        phys_features = [features[0]]

    residual_features = [c for c in features if c not in phys_features]
    if not residual_features:
        residual_features = phys_features

    X_phys = df[phys_features].fillna(df[phys_features].median(numeric_only=True)).values
    X_res = df[residual_features].fillna(df[residual_features].median(numeric_only=True)).values

    y_train = np.asarray(y_train)
    y_phys = np.asarray(y_phys)

    Xp_train, Xp_test, Xr_train, Xr_test, y_train_tr, y_train_te, y_phys_tr, y_phys_te = train_test_split(
        X_phys, X_res, y_train, y_phys, test_size=0.2, random_state=RANDOM_STATE
    )

    phys_model = LinearRegression()
    phys_model.fit(Xp_train, y_train_tr)
    y_phys_pred = phys_model.predict(Xp_test)

    residual = y_train_tr - phys_model.predict(Xp_train)
    if HAS_GPLEARN:
        sr = SymbolicRegressor(
            population_size=300,
            generations=15,
            stopping_criteria=0.01,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            max_samples=0.9,
            verbose=0,
            parsimony_coefficient=0.001,
            random_state=RANDOM_STATE,
            function_set=['add', 'sub', 'mul', 'div', 'sqrt', 'abs'],
            n_jobs=1
        )
        sr.fit(Xr_train, residual)
        resid_pred_tr = sr.predict(Xr_train)
        resid_pred_te = sr.predict(Xr_test)
        residual_formula = str(sr._program)
    else:
        resid_pred_tr = np.zeros_like(y_train_tr)
        resid_pred_te = np.zeros_like(y_train_te)
        residual_formula = '0'

    nonneg_before = bool(np.all(resid_pred_tr >= 0) or np.all(resid_pred_tr <= 0))
    resid_pred_tr, resid_pred, resid_mean, resid_clip = postprocess_residual(resid_pred_tr, resid_pred_te, residual)

    y_pred = y_phys_pred + resid_pred
    y_pred_phys = to_phys(y_pred)

    r2 = float(r2_score(y_train_te, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_train_te, y_pred)))
    mae = float(mean_absolute_error(y_train_te, y_pred))
    unsafe = unsafe_fn(y_train_te, y_pred, y_phys_te, y_pred_phys)

    results = [
        {
            'model': 'phys_linear',
            'r2': float(r2_score(y_train_te, y_phys_pred)),
            'rmse': float(np.sqrt(mean_squared_error(y_train_te, y_phys_pred))),
            'mae': float(mean_absolute_error(y_train_te, y_phys_pred)),
            'unsafe': unsafe_fn(y_train_te, y_phys_pred, y_phys_te, to_phys(y_phys_pred)),
            'formula': 'linear'
        },
        {
            'model': 'phys_plus_residual_sr',
            'r2': r2,
            'rmse': rmse,
            'mae': mae,
            'unsafe': unsafe,
            'formula': residual_formula
        }
    ]

    pd.DataFrame(results).to_csv(OUTPUT_DIR / 'sr_residual_leaderboard.csv', index=False)

    coef = phys_model.coef_.reshape(-1)
    intercept = phys_model.intercept_
    phys_terms = [f"{c:.6g}*{n}" for c, n in zip(coef, phys_features)]
    phys_formula = f"y = {intercept:.6g} + " + " + ".join(phys_terms)
    feat_map = {f"X{i}": name for i, name in enumerate(residual_features)}
    formula_text = (
        f"# Physics prior formula (train domain)\n{phys_formula}\n\n"
        f"# Residual SR formula\n{residual_formula}\n\n"
        f"# Residual feature mapping\n{json.dumps(feat_map)}\n\n"
        f"# Residual postprocess: centered={True}, clip_std={RESIDUAL_CLIP_STD}\n\n"
        f"# Combined: y = y_phys + residual\n"
        f"# Unsafe definition: {unsafe_def}\n"
    )
    (OUTPUT_DIR / 'residual_formula.txt').write_text(formula_text, encoding='utf-8')

    audit = {
        'unsafe_definition': unsafe_def,
        'residual_postprocess': {
            'centered': True,
            'clip_std': RESIDUAL_CLIP_STD,
            'mean_shift': resid_mean,
            'clip_value': resid_clip,
            'nonnegative_before_center': nonneg_before
        },
        'models': {
            'phys_linear': results[0]['unsafe'],
            'phys_plus_residual_sr': results[1]['unsafe']
        }
    }
    with open(OUTPUT_DIR / 'physics_audit.json', 'w', encoding='utf-8') as f:
        json.dump(audit, f, indent=2)

    # Residual SR stability analysis
    freq = {}
    sign_counts = {feat: {'pos': 0, 'neg': 0, 'zero': 0} for feat in residual_features}
    if HAS_GPLEARN:
        rkf = RepeatedKFold(n_splits=SR_STABILITY_SPLITS, n_repeats=SR_STABILITY_REPEATS, random_state=RANDOM_STATE)
        for tr_idx, te_idx in rkf.split(X_res):
            Xp_tr, Xp_te = X_phys[tr_idx], X_phys[te_idx]
            Xr_tr, Xr_te = X_res[tr_idx], X_res[te_idx]
            y_tr, y_te = y_train[tr_idx], y_train[te_idx]

            phys_model = LinearRegression()
            phys_model.fit(Xp_tr, y_tr)
            resid_tr = y_tr - phys_model.predict(Xp_tr)

            sr = SymbolicRegressor(
                population_size=SR_STABILITY_POP,
                generations=SR_STABILITY_GENERATIONS,
                stopping_criteria=0.01,
                p_crossover=0.7,
                p_subtree_mutation=0.1,
                p_hoist_mutation=0.05,
                p_point_mutation=0.1,
                max_samples=0.9,
                verbose=0,
                parsimony_coefficient=0.001,
                random_state=RANDOM_STATE,
                function_set=['add', 'sub', 'mul', 'div', 'sqrt', 'abs'],
                n_jobs=1
            )
            sr.fit(Xr_tr, resid_tr)
            formula = str(sr._program)
            freq[formula] = freq.get(formula, 0) + 1

            pred_tr = sr.predict(Xr_tr)
            pred_te = sr.predict(Xr_te)
            _, pred_te, _, _ = postprocess_residual(pred_tr, pred_te, resid_tr)

            for i, feat in enumerate(residual_features):
                if Xr_te.shape[0] < 2:
                    sign = 0
                else:
                    corr = np.corrcoef(Xr_te[:, i], pred_te)[0, 1]
                    if np.isnan(corr) or abs(corr) < 1e-6:
                        sign = 0
                    else:
                        sign = 1 if corr > 0 else -1
                if sign > 0:
                    sign_counts[feat]['pos'] += 1
                elif sign < 0:
                    sign_counts[feat]['neg'] += 1
                else:
                    sign_counts[feat]['zero'] += 1

    freq_rows = []
    total = sum(freq.values()) if freq else 0
    for formula, count in sorted(freq.items(), key=lambda x: x[1], reverse=True)[:5]:
        freq_rows.append({'formula': formula, 'count': count, 'freq': count / total if total else 0.0})
    pd.DataFrame(freq_rows).to_csv(OUTPUT_DIR / 'sr_formula_frequency.csv', index=False)

    sign_rows = []
    for feat, counts in sign_counts.items():
        sign_rows.append({
            'feature': feat,
            'positive': counts['pos'],
            'negative': counts['neg'],
            'zero': counts['zero']
        })
    pd.DataFrame(sign_rows).to_csv(OUTPUT_DIR / 'sr_sign_consistency.csv', index=False)

    plt.figure(figsize=(5, 5))
    plt.scatter(y_train_te, y_pred, alpha=0.6, s=12)
    max_val = max(np.max(y_train_te), np.max(y_pred))
    min_val = min(np.min(y_train_te), np.min(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
    plt.xlabel('True (train domain)')
    plt.ylabel('Pred (train domain)')
    plt.title('Phys+Residual SR: Pred vs True')
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / 'predictions_comparison.png', dpi=150)
    plt.close()

    print("SR residual experiment complete.")


if __name__ == '__main__':
    main()
