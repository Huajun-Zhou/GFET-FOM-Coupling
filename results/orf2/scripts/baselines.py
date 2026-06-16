#!/usr/bin/env python3
"""
Baseline Models (CV + Explicit Formula)
"""

import os
import json
import hashlib
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]  # repo root (portable)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import LinearRegression, Ridge, LassoCV, ElasticNetCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import Pipeline

# Configuration
DATA_PATH = (_REPO / "dataset/ORF2_train_data_set.csv")
OUTPUT_DIR = (_REPO / "results/orf2/baselines")
RANDOM_STATE = 42
LOG10_105 = np.log10(1.05)

ORF2_DELTA = float(os.getenv('MSR_ORF2_DELTA_NM', '10'))
PH_UNSAFE_MODE = os.getenv('MSR_PH_UNSAFE_MODE', 'absolute').lower()
PH_ABS_DELTA = float(os.getenv('MSR_PH_ABS_DELTA', '0.1'))
PH_REL_ALPHA = float(os.getenv('MSR_PH_REL_ALPHA', '1.05'))
UNSAFE_TARGET = float(os.getenv('MSR_UNSAFE_TARGET', '0.1'))

FEATURE_ORDER = ['Vcnp', 'Icnp', 'gm_e', 'gm_h', 'c0', 'c1', 'c2']


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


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


def smape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(2 * np.abs(y_pred - y_true) / (np.abs(y_true) + np.abs(y_pred) + eps)))


def median_rel_err(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    mask = np.abs(y_true) > eps
    if not np.any(mask):
        return float('nan')
    rel = np.abs(y_pred[mask] - y_true[mask]) / np.abs(y_true[mask])
    return float(np.median(rel))


def build_task_config(df: pd.DataFrame, raw_target: str):
    task = {}
    if raw_target == 'Log (concentration)':
        task['name'] = 'Cl'
        task['train_domain'] = 'log10_concentration'
        task['physical_domain'] = 'concentration'
        y_raw = df[raw_target].astype(float).values
        y_train = y_raw
        y_phys = np.power(10.0, y_raw)

        def to_phys(y_pred_train):
            return np.power(10.0, y_pred_train)

        def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
            return float(np.mean(y_pred_train > y_true_train + LOG10_105))

        task['unsafe_definition'] = 'y_pred_log > y_true_log + log10(1.05)'
    elif raw_target.lower() == 'ph':
        task['name'] = 'pH'
        task['train_domain'] = 'pH'
        task['physical_domain'] = 'pH'
        y_raw = df[raw_target].astype(float).values
        y_train = y_raw
        y_phys = y_raw

        def to_phys(y_pred_train):
            return y_pred_train

        if PH_UNSAFE_MODE == 'relative':
            def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
                thresh = (PH_REL_ALPHA - 1.0) * np.abs(y_true_phys)
                return float(np.mean(np.abs(y_pred_phys - y_true_phys) > thresh))
            task['unsafe_definition'] = f'|y_pred - y_true| > {(PH_REL_ALPHA - 1.0):.4f}*|y_true|'
        else:
            def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
                return float(np.mean(np.abs(y_pred_phys - y_true_phys) > PH_ABS_DELTA))
            task['unsafe_definition'] = f'|y_pred - y_true| > {PH_ABS_DELTA}'
    else:
        task['name'] = 'ORF2'
        task['train_domain'] = 'log10(1+concentration_nM)'
        task['physical_domain'] = 'concentration_nM'
        y_raw = df[raw_target].astype(float).values
        y_raw = np.clip(y_raw, 0, None)
        y_train = np.log10(1.0 + y_raw)
        y_phys = y_raw

        def to_phys(y_pred_train):
            return np.maximum(np.power(10.0, y_pred_train) - 1.0, 0.0)

        def unsafe(y_true_train, y_pred_train, y_true_phys, y_pred_phys):
            thresh = np.maximum(1.05 * y_true_phys, y_true_phys + ORF2_DELTA)
            return float(np.mean(y_pred_phys > thresh))

        task['unsafe_definition'] = f'y_pred > max(1.05*y_true, y_true+{ORF2_DELTA})'

    return task, y_train, y_phys, to_phys, unsafe


def poly2_model(alpha=1e-3):
    return Pipeline([
        ('poly', PolynomialFeatures(degree=2, include_bias=True)),
        ('ridge', Ridge(alpha=alpha, fit_intercept=False))
    ])


def export_poly2_formula(X, y_train, feature_names, out_dir: Path, task):
    poly = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly.fit_transform(X)
    model = Ridge(alpha=1e-3, fit_intercept=False)
    model.fit(X_poly, y_train)

    terms = poly.get_feature_names_out(feature_names)
    coef = model.coef_.reshape(-1)
    df_terms = pd.DataFrame({'term': terms, 'coef': coef})
    df_terms.to_csv(out_dir / 'poly2_formula_terms.csv', index=False)

    parts = []
    for t, c in zip(terms, coef):
        if abs(c) < 1e-12:
            continue
        sign = '+' if c >= 0 else '-'
        parts.append(f"{sign} {abs(c):.6g}*{t}")

    formula = 'y = ' + (' '.join(parts)).lstrip('+ ').strip()
    header = f"# Poly2 explicit formula (train domain: {task['train_domain']})\n"
    (out_dir / 'poly2_formula.txt').write_text(header + formula + "\n", encoding='utf-8')
    return terms, coef


def compute_poly2_stability(coef_matrix, terms, out_dir: Path, task):
    if coef_matrix is None or len(coef_matrix) == 0:
        return None
    coef_arr = np.vstack(coef_matrix)
    mean = coef_arr.mean(axis=0)
    std = coef_arr.std(axis=0, ddof=1) if coef_arr.shape[0] > 1 else np.zeros_like(mean)
    df = pd.DataFrame({'term': terms, 'coef_mean': mean, 'coef_std': std})
    df.to_csv(out_dir / 'poly2_coeff_stability.csv', index=False)

    stable_mask = np.abs(mean) > (2.0 * (std + 1e-12))
    if not np.any(stable_mask):
        return None
    stable_terms = terms[stable_mask]
    stable_coef = mean[stable_mask]
    df_stable = pd.DataFrame({'term': stable_terms, 'coef': stable_coef})
    df_stable.to_csv(out_dir / 'poly2_stable_terms.csv', index=False)

    parts = []
    for t, c in zip(stable_terms, stable_coef):
        if abs(c) < 1e-12:
            continue
        sign = '+' if c >= 0 else '-'
        parts.append(f"{sign} {abs(c):.6g}*{t}")
    formula = 'y = ' + (' '.join(parts)).lstrip('+ ').strip()
    header = f"# Poly2 stable formula (train domain: {task['train_domain']})\n"
    (out_dir / 'poly2_stable_formula.txt').write_text(header + formula + "\n", encoding='utf-8')
    return df_stable


def fit_sparse_poly2(X_train, y_train, feature_names, method='lasso'):
    poly = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly.fit_transform(X_train)
    terms = poly.get_feature_names_out(feature_names)

    bias = X_poly[:, :1]
    X_rest = X_poly[:, 1:]
    scaler = StandardScaler()
    X_scaled = np.hstack([bias, scaler.fit_transform(X_rest)])

    if method == 'elastic':
        model = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=5, random_state=RANDOM_STATE, max_iter=5000)
    else:
        model = LassoCV(cv=5, random_state=RANDOM_STATE, max_iter=5000)
    model.fit(X_scaled, y_train)

    coef = model.coef_.reshape(-1)
    mask = np.abs(coef) > 1e-6
    mask[0] = True

    X_sel = X_poly[:, mask]
    refit = LinearRegression(fit_intercept=False)
    refit.fit(X_sel, y_train)

    return poly, terms, mask, refit.coef_.reshape(-1)


def predict_sparse_poly2(poly, terms, mask, coef, X):
    X_poly = poly.transform(X)
    X_sel = X_poly[:, mask]
    return X_sel @ coef


def export_sparse_formula(tag, terms, mask, coef, out_dir: Path, task):
    sel_terms = terms[mask]
    df_terms = pd.DataFrame({'term': sel_terms, 'coef': coef})
    df_terms.to_csv(out_dir / f'{tag}_terms.csv', index=False)

    parts = []
    for t, c in zip(sel_terms, coef):
        if abs(c) < 1e-12:
            continue
        sign = '+' if c >= 0 else '-'
        parts.append(f"{sign} {abs(c):.6g}*{t}")

    formula = 'y = ' + (' '.join(parts)).lstrip('+ ').strip()
    header = f"# {tag} formula (train domain: {task['train_domain']})\n"
    (out_dir / f'{tag}_formula.txt').write_text(header + formula + "\n", encoding='utf-8')


def compute_tradeoff(task, phys_metrics_df: pd.DataFrame, model_complexity: dict,
                     cv_pred_poly2, y_train, y_phys, to_phys, unsafe_fn, out_dir: Path):
    if task['name'] == 'pH':
        rows = []
        for _, row in phys_metrics_df.iterrows():
            model = row['model']
            within_tol = 1.0 - float(row['unsafe_mean'])
            rows.append({
                'model': model,
                'complexity': int(model_complexity.get(model, 0)),
                'within_tol_mean': within_tol,
                'within_tol_std': float(row.get('unsafe_std', 0.0))
            })
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / 'unsafe_rmse_tradeoff.csv', index=False)

        plt.figure(figsize=(6, 4))
        plt.scatter(df['complexity'], df['within_tol_mean'])
        plt.xlabel('Model Complexity')
        plt.ylabel('P(|err| ≤ 0.1)')
        plt.title('Within-Tolerance vs Complexity')
        plt.tight_layout()
        plt.savefig(out_dir / 'unsafe_rmse_tradeoff.png', dpi=150)
        plt.close()
        return

    if cv_pred_poly2 is None:
        return
    resid = cv_pred_poly2 - y_train
    smax = float(np.clip(np.std(resid) * 2.0, 0.05, 0.5))
    shifts = np.linspace(0.0, smax, 21)
    rows = []
    for s in shifts:
        y_shift = cv_pred_poly2 - s
        y_pred_phys = to_phys(y_shift)
        unsafe = unsafe_fn(y_train, y_shift, y_phys, y_pred_phys)
        rmse = float(np.sqrt(mean_squared_error(y_train, y_shift)))
        rows.append({'shift': s, 'rmse': rmse, 'unsafe': unsafe})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / 'unsafe_rmse_tradeoff.csv', index=False)

    plt.figure(figsize=(6, 4))
    plt.plot(df['unsafe'], df['rmse'], marker='o')
    plt.xlabel('Unsafe Rate')
    plt.ylabel('RMSE (train domain)')
    plt.title('Unsafe vs RMSE Tradeoff')
    plt.tight_layout()
    plt.savefig(out_dir / 'unsafe_rmse_tradeoff.png', dpi=150)
    plt.close()


def calibrate_shift_fold(y_tr, y_pred_tr, y_te, y_pred_te, y_phys_tr, y_phys_te, to_phys, unsafe_fn, task_name, target=0.1):
    if task_name == 'pH':
        return 0.0, y_pred_te, unsafe_fn(y_te, y_pred_te, y_phys_te, to_phys(y_pred_te))
    resid = y_pred_tr - y_tr
    smax = float(np.clip(np.std(resid) * 3.0, 0.05, 1.0))
    shifts = np.linspace(0.0, smax, 51)
    chosen = smax
    for s in shifts:
        y_shift_tr = y_pred_tr - s
        unsafe = unsafe_fn(y_tr, y_shift_tr, y_phys_tr, to_phys(y_shift_tr))
        if unsafe <= target:
            chosen = s
            break
    y_shift_te = y_pred_te - chosen
    unsafe_te = unsafe_fn(y_te, y_shift_te, y_phys_te, to_phys(y_shift_te))
    return chosen, y_shift_te, unsafe_te


def compute_alpha_sensitivity_cl(fold_records, model_names, alpha_values, out_dir: Path, unsafe_target=0.1):
    rows = []
    for model in model_names:
        for alpha in alpha_values:
            thresh = np.log10(alpha)
            unsafe_list = []
            shift_list = []
            unsafe_cal_list = []
            rmse_cal_list = []
            for rec in fold_records.get(model, []):
                y_tr = rec['y_tr']
                y_te = rec['y_te']
                y_pred_tr = rec['y_pred_tr']
                y_pred_te = rec['y_pred_te']
                # unsafe on test
                unsafe = float(np.mean(y_pred_te > y_te + thresh))
                unsafe_list.append(unsafe)
                # fold-wise shift to reach unsafe_target
                resid = y_pred_tr - y_tr
                smax = float(np.clip(np.std(resid) * 3.0, 0.05, 1.0))
                shifts = np.linspace(0.0, smax, 51)
                chosen = smax
                for s in shifts:
                    if float(np.mean((y_pred_tr - s) > (y_tr + thresh))) <= unsafe_target:
                        chosen = s
                        break
                shift_list.append(chosen)
                y_shift_te = y_pred_te - chosen
                unsafe_cal_list.append(float(np.mean(y_shift_te > y_te + thresh)))
                rmse_cal_list.append(float(np.sqrt(mean_squared_error(y_te, y_shift_te))))
            rows.append({
                'model': model,
                'alpha': alpha,
                'unsafe_mean': float(np.mean(unsafe_list)) if unsafe_list else np.nan,
                'unsafe_std': float(np.std(unsafe_list, ddof=1)) if len(unsafe_list) > 1 else 0.0,
                'shift_mean': float(np.mean(shift_list)) if shift_list else np.nan,
                'shift_std': float(np.std(shift_list, ddof=1)) if len(shift_list) > 1 else 0.0,
                'unsafe_after_shift_mean': float(np.mean(unsafe_cal_list)) if unsafe_cal_list else np.nan,
                'rmse_after_shift_mean': float(np.mean(rmse_cal_list)) if rmse_cal_list else np.nan,
            })

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / 'alpha_sensitivity.csv', index=False)
        plt.figure(figsize=(6, 4))
        for model in model_names:
            sub = df[df['model'] == model]
            plt.plot(sub['alpha'], sub['unsafe_mean'], marker='o', label=model)
        plt.xlabel('alpha')
        plt.ylabel('Unsafe Rate')
        plt.title('Unsafe vs Alpha (Cl)')
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / 'alpha_sensitivity.png', dpi=150)
        plt.close()


def leave_one_level_out(X, y_train, y_phys, to_phys, unsafe_fn, level_labels, out_dir: Path):
    rows = []
    model = poly2_model(alpha=1e-3)
    levels = np.unique(level_labels)
    for level in levels:
        test_idx = (level_labels == level)
        train_idx = ~test_idx
        if test_idx.sum() == 0:
            continue
        model.fit(X[train_idx], y_train[train_idx])
        y_pred = model.predict(X[test_idx])
        y_pred_phys = to_phys(y_pred)
        rmse = float(np.sqrt(mean_squared_error(y_train[test_idx], y_pred)))
        unsafe = unsafe_fn(y_train[test_idx], y_pred, y_phys[test_idx], y_pred_phys)
        rows.append({'level': level, 'count': int(test_idx.sum()), 'rmse': rmse, 'unsafe': unsafe})

    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / 'lolo_metrics.csv', index=False)


def main():
    print("=" * 60)
    print("Baseline CV + Explicit Formula")
    print("=" * 60)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df_raw = pd.read_csv(DATA_PATH)
    raw_target = detect_target(df_raw)
    df = normalize_columns(df_raw)

    task, y_train, y_phys, to_phys, unsafe_fn = build_task_config(df_raw, raw_target)

    available_features = [c for c in FEATURE_ORDER if c in df.columns]
    if not available_features:
        available_features = [c for c in df.columns if c != raw_target]

    X = df[available_features].copy()
    X = X.fillna(X.median(numeric_only=True))

    task_config = {
        'dataset_path': str(DATA_PATH.relative_to(_REPO)),
        'dataset_md5': file_md5(DATA_PATH),
        'target_raw': raw_target,
        'features': available_features,
        'task_name': task['name'],
        'train_domain': task['train_domain'],
        'physical_domain': task['physical_domain'],
        'unsafe_definition': task['unsafe_definition'],
        'orf2_delta_nm': ORF2_DELTA,
        'ph_unsafe_mode': PH_UNSAFE_MODE,
        'ph_abs_delta': PH_ABS_DELTA,
        'ph_rel_alpha': PH_REL_ALPHA,
        'unsafe_target': UNSAFE_TARGET,
        'cv': {'n_splits': 5, 'n_repeats': 5, 'random_state': RANDOM_STATE}
    }
    with open(OUTPUT_DIR / 'task_config.json', 'w', encoding='utf-8') as f:
        json.dump(task_config, f, indent=2, ensure_ascii=False)

    X_np = X.values
    y_train = np.asarray(y_train)
    y_phys = np.asarray(y_phys)

    rkf = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)

    models = [
        ('phys_linear(Vcnp)', 'vcnp', LinearRegression()),
        ('ridge(all)', 'all', Ridge(alpha=1.0)),
        ('poly2', 'all', poly2_model(alpha=1e-3)),
        ('poly2_lasso', 'all', 'lasso'),
        ('poly2_elastic', 'all', 'elastic'),
    ]

    model_complexity = {
        'phys_linear(Vcnp)': 1,
        'ridge(all)': len(available_features),
        'poly2': 0,
        'poly2_lasso': 0,
        'poly2_elastic': 0,
    }

    log_rows = []
    phys_rows = []
    cv_pred = np.full_like(y_train, np.nan, dtype=float)
    poly2_coef_list = []
    poly2_terms = None
    fold_records = {'phys_linear(Vcnp)': [], 'poly2': []}
    shift_records = []

    for name, mode, model in models:
        log_metrics = []
        phys_metrics = []
        for train_idx, test_idx in rkf.split(X_np):
            if mode == 'vcnp':
                col_idx = available_features.index('Vcnp') if 'Vcnp' in available_features else 0
                X_tr = X_np[train_idx][:, [col_idx]]
                X_te = X_np[test_idx][:, [col_idx]]
            else:
                X_tr = X_np[train_idx]
                X_te = X_np[test_idx]

            y_tr = y_train[train_idx]
            y_te = y_train[test_idx]
            y_phys_tr = y_phys[train_idx]
            y_phys_te = y_phys[test_idx]

            if name in ('poly2_lasso', 'poly2_elastic'):
                method = 'elastic' if name == 'poly2_elastic' else 'lasso'
                poly, terms, mask, coef = fit_sparse_poly2(X_tr, y_tr, available_features, method=method)
                y_pred = predict_sparse_poly2(poly, terms, mask, coef, X_te)
                y_pred_tr = predict_sparse_poly2(poly, terms, mask, coef, X_tr)
            else:
                model.fit(X_tr, y_tr)
                y_pred = model.predict(X_te)
                y_pred_tr = model.predict(X_tr)
                if name == 'poly2':
                    ridge_coef = model.named_steps['ridge'].coef_.reshape(-1)
                    poly2_coef_list.append(ridge_coef)

            y_pred_phys = to_phys(y_pred)

            r2 = float(r2_score(y_te, y_pred))
            rmse = float(np.sqrt(mean_squared_error(y_te, y_pred)))
            mae = float(mean_absolute_error(y_te, y_pred))

            log_metrics.append((r2, rmse, mae))

            unsafe = unsafe_fn(y_te, y_pred, y_phys_te, y_pred_phys)
            phys_metrics.append((
                smape(y_phys_te, y_pred_phys),
                median_rel_err(y_phys_te, y_pred_phys),
                unsafe,
                1.0 - unsafe
            ))

            if name in fold_records:
                fold_records[name].append({
                    'y_tr': y_tr,
                    'y_te': y_te,
                    'y_pred_tr': y_pred_tr,
                    'y_pred_te': y_pred,
                })

            if name == 'poly2':
                cv_pred[test_idx] = y_pred
                if task['name'] != 'pH':
                    shift, y_shift_te, unsafe_shift = calibrate_shift_fold(
                        y_tr, y_pred_tr, y_te, y_pred, y_phys_tr, y_phys_te,
                        to_phys, unsafe_fn, task['name'], target=UNSAFE_TARGET
                    )
                    rmse_after = float(np.sqrt(mean_squared_error(y_te, y_shift_te)))
                    shift_records.append({
                        'shift': shift,
                        'rmse_before': rmse,
                        'rmse_after': rmse_after,
                        'unsafe_before': unsafe,
                        'unsafe_after': unsafe_shift
                    })

        log_metrics = np.asarray(log_metrics)
        phys_metrics = np.asarray(phys_metrics)

        log_rows.append({
            'model': name,
            'r2_mean': log_metrics[:, 0].mean(),
            'r2_std': log_metrics[:, 0].std(ddof=1),
            'rmse_mean': log_metrics[:, 1].mean(),
            'rmse_std': log_metrics[:, 1].std(ddof=1),
            'mae_mean': log_metrics[:, 2].mean(),
            'mae_std': log_metrics[:, 2].std(ddof=1),
        })

        phys_rows.append({
            'model': name,
            'smape_mean': phys_metrics[:, 0].mean(),
            'smape_std': phys_metrics[:, 0].std(ddof=1),
            'median_rel_err_mean': np.nanmean(phys_metrics[:, 1]),
            'median_rel_err_std': np.nanstd(phys_metrics[:, 1], ddof=1),
            'unsafe_mean': phys_metrics[:, 2].mean(),
            'unsafe_std': phys_metrics[:, 2].std(ddof=1),
            'within_tol_mean': phys_metrics[:, 3].mean(),
            'within_tol_std': phys_metrics[:, 3].std(ddof=1),
        })

    log_df = pd.DataFrame(log_rows)
    phys_df = pd.DataFrame(phys_rows)
    log_df.to_csv(OUTPUT_DIR / 'metrics_table_log.csv', index=False)
    phys_df.to_csv(OUTPUT_DIR / 'metrics_table_phys.csv', index=False)

    poly2_terms, _ = export_poly2_formula(X_np, y_train, available_features, OUTPUT_DIR, task)
    model_complexity['poly2'] = len(poly2_terms)
    compute_poly2_stability(poly2_coef_list, poly2_terms, OUTPUT_DIR, task)

    # Sparse poly2 formulas (full data)
    for tag, method in [('poly2_lasso', 'lasso'), ('poly2_elastic', 'elastic')]:
        poly, terms, mask, coef = fit_sparse_poly2(X_np, y_train, available_features, method=method)
        export_sparse_formula(tag, terms, mask, coef, OUTPUT_DIR, task)
        model_complexity[tag] = int(mask.sum())

    if np.isfinite(cv_pred).all():
        plt.figure(figsize=(5, 5))
        plt.scatter(y_train, cv_pred, alpha=0.6, s=12)
        max_val = max(np.max(y_train), np.max(cv_pred))
        min_val = min(np.min(y_train), np.min(cv_pred))
        plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=1)
        plt.xlabel('True (train domain)')
        plt.ylabel('Pred (train domain)')
        plt.title('Poly2: Pred vs True (CV)')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'pred_vs_true.png', dpi=150)
        plt.close()

        residuals = cv_pred - y_train
        plt.figure(figsize=(6, 4))
        plt.hist(residuals, bins=30, edgecolor='black')
        plt.title('Poly2 Residual Distribution (CV)')
        plt.xlabel('Residual (train domain)')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / 'residual_distribution.png', dpi=150)
        plt.close()

        compute_tradeoff(task, phys_df, model_complexity, cv_pred, y_train, y_phys, to_phys, unsafe_fn, OUTPUT_DIR)

    if shift_records:
        df_shift = pd.DataFrame(shift_records)
        summary = {
            'unsafe_target': UNSAFE_TARGET,
            'shift_mean': df_shift['shift'].mean(),
            'shift_std': df_shift['shift'].std(ddof=1),
            'rmse_before_mean': df_shift['rmse_before'].mean(),
            'rmse_before_std': df_shift['rmse_before'].std(ddof=1),
            'rmse_after_mean': df_shift['rmse_after'].mean(),
            'rmse_after_std': df_shift['rmse_after'].std(ddof=1),
            'unsafe_before_mean': df_shift['unsafe_before'].mean(),
            'unsafe_before_std': df_shift['unsafe_before'].std(ddof=1),
            'unsafe_after_mean': df_shift['unsafe_after'].mean(),
            'unsafe_after_std': df_shift['unsafe_after'].std(ddof=1),
        }
        pd.DataFrame([summary]).to_csv(OUTPUT_DIR / 'shift_calibration.csv', index=False)

    if task['name'] == 'Cl':
        alpha_values = np.linspace(1.01, 1.50, 11)
        compute_alpha_sensitivity_cl(fold_records, ['phys_linear(Vcnp)', 'poly2'], alpha_values, OUTPUT_DIR, unsafe_target=UNSAFE_TARGET)

    level_labels = np.round(y_train.astype(float), 6)
    unique_levels = np.unique(level_labels)
    if len(unique_levels) <= 20:
        leave_one_level_out(X_np, y_train, y_phys, to_phys, unsafe_fn, level_labels, OUTPUT_DIR)

    print("Baseline CV complete. Outputs saved to", OUTPUT_DIR)


if __name__ == '__main__':
    main()
