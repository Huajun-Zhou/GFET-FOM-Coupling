#!/usr/bin/env python3
"""
Comprehensive Analysis Script
"""

import json
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]  # repo root (portable)
import hashlib

import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = (_REPO / "results/orf2")
BASELINES_DIR = BASE_DIR / 'baselines'
SR_DIR = BASE_DIR / 'sr'
ANALYSIS_DIR = BASE_DIR / 'analysis'
DATA_PATH = (_REPO / "dataset/ORF2_train_data_set.csv")


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def load_table(path: Path):
    if path.exists():
        return pd.read_csv(path)
    return None


def main():
    print("=" * 60)
    print("Comprehensive Analysis")
    print("=" * 60)

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    log_table = load_table(BASELINES_DIR / 'metrics_table_log.csv')
    phys_table = load_table(BASELINES_DIR / 'metrics_table_phys.csv')

    if log_table is not None and phys_table is not None:
        comparison = pd.merge(log_table, phys_table, on='model', how='left')
        comparison.to_csv(ANALYSIS_DIR / 'comparison_table.csv', index=False)

        # Plot comparison summary
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))

        order = comparison.sort_values('r2_mean', ascending=True)
        axes[0, 0].barh(order['model'], order['r2_mean'])
        axes[0, 0].set_title('R² (mean)')

        order = comparison.sort_values('rmse_mean', ascending=False)
        axes[0, 1].barh(order['model'], order['rmse_mean'])
        axes[0, 1].set_title('RMSE (mean)')

        if 'unsafe_mean' in comparison.columns:
            order = comparison.sort_values('unsafe_mean', ascending=True)
            axes[1, 0].barh(order['model'], order['unsafe_mean'])
            axes[1, 0].set_title('Unsafe Rate (mean)')

        if 'smape_mean' in comparison.columns:
            order = comparison.sort_values('smape_mean', ascending=True)
            axes[1, 1].barh(order['model'], order['smape_mean'])
            axes[1, 1].set_title('sMAPE (mean)')

        plt.tight_layout()
        plt.savefig(ANALYSIS_DIR / 'comprehensive_comparison.png', dpi=150)
        plt.close()

    registry = {
        'dataset_path': str(DATA_PATH),
        'dataset_md5': file_md5(DATA_PATH),
        'experiments': [
            {'id': 'E0', 'name': 'Task config & scale audit', 'outputs': [str(BASELINES_DIR / 'task_config.json')]},
            {'id': 'E1', 'name': 'Repeated CV (log domain)', 'outputs': [str(BASELINES_DIR / 'metrics_table_log.csv')]},
            {'id': 'E1b', 'name': 'Repeated CV (physical domain)', 'outputs': [str(BASELINES_DIR / 'metrics_table_phys.csv')]},
            {'id': 'E2', 'name': 'Explicit Poly2 formula export', 'outputs': [str(BASELINES_DIR / 'poly2_formula_terms.csv'), str(BASELINES_DIR / 'poly2_formula.txt')]},
            {'id': 'E2b', 'name': 'Poly2 coefficient stability', 'outputs': [str(BASELINES_DIR / 'poly2_coeff_stability.csv'), str(BASELINES_DIR / 'poly2_stable_terms.csv'), str(BASELINES_DIR / 'poly2_stable_formula.txt')]},
            {'id': 'E2c', 'name': 'Sparse Poly2 (Lasso/ElasticNet)', 'outputs': [str(BASELINES_DIR / 'poly2_lasso_terms.csv'), str(BASELINES_DIR / 'poly2_lasso_formula.txt'), str(BASELINES_DIR / 'poly2_elastic_terms.csv'), str(BASELINES_DIR / 'poly2_elastic_formula.txt')]},
            {'id': 'E3', 'name': 'Physics prior + residual SR', 'outputs': [str(SR_DIR / 'sr_residual_leaderboard.csv'), str(SR_DIR / 'residual_formula.txt')]},
            {'id': 'E3b', 'name': 'Residual SR stability', 'outputs': [str(SR_DIR / 'sr_formula_frequency.csv'), str(SR_DIR / 'sr_sign_consistency.csv')]},
            {'id': 'E4', 'name': 'Unsafe-RMSE tradeoff', 'outputs': [str(BASELINES_DIR / 'unsafe_rmse_tradeoff.csv')]},
            {'id': 'E4b', 'name': 'Fold-wise shift calibration', 'outputs': [str(BASELINES_DIR / 'shift_calibration.csv')]},
            {'id': 'E4c', 'name': 'Alpha sensitivity (Cl)', 'outputs': [str(BASELINES_DIR / 'alpha_sensitivity.csv')]},
            {'id': 'E5', 'name': 'Leave-one-level-out', 'outputs': [str(BASELINES_DIR / 'lolo_metrics.csv')]},
        ]
    }

    with open(ANALYSIS_DIR / 'experiment_registry.json', 'w', encoding='utf-8') as f:
        json.dump(registry, f, indent=2)

    print("Analysis complete.")


if __name__ == '__main__':
    main()
