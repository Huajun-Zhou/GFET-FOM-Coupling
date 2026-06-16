#!/usr/bin/env python3
"""
EDA Script - Auto-generated for <repo>/dataset/ORF2_train_data_set.csv
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
_REPO = Path(__file__).resolve().parents[3]  # repo root (portable)
import json
import warnings
warnings.filterwarnings('ignore')

# Configuration
DATA_PATH = (_REPO / 'dataset/ORF2_train_data_set.csv')
OUTPUT_DIR = (_REPO / 'results/orf2/eda')
FIGS_DIR = OUTPUT_DIR / 'figs'

TARGET_COL = 'Concentracion [nM]'
FEATURE_COLS = ['Vcnp (mV)', 'Icnp (mA)', 'Electron transconductance', 'Hole transconductance', 'c0', 'c1', 'c2']

def main():
    print("=" * 60)
    print("Exploratory Data Analysis")
    print("=" * 60)

    # Create output directories
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} samples, {len(df.columns)} columns")

    # Basic statistics
    summary = {
        'shape': {'rows': len(df), 'columns': len(df.columns)},
        'target_variable': df[TARGET_COL].describe().to_dict() if TARGET_COL in df.columns else {},
        'missing_values': df.isnull().sum().to_dict(),
        'dtypes': df.dtypes.astype(str).to_dict()
    }

    # Target distribution
    if TARGET_COL in df.columns:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        df[TARGET_COL].hist(ax=axes[0], bins=30, edgecolor='black')
        axes[0].set_title(f'{TARGET_COL} Distribution')
        axes[0].set_xlabel(TARGET_COL)

        # Safe log transform for negative values
        min_val = df[TARGET_COL].min()
        shift = 0 if min_val > -1 else (-min_val + 1)
        np.log1p(df[TARGET_COL] + shift).hist(ax=axes[1], bins=30, edgecolor='black')
        axes[1].set_title(f'log({TARGET_COL}+1+shift) Distribution')

        df.boxplot(column=TARGET_COL, ax=axes[2])
        axes[2].set_title(f'{TARGET_COL} Boxplot')

        plt.tight_layout()
        plt.savefig(FIGS_DIR / 'target_distribution.png', dpi=150)
        plt.close()
        print("✓ Target distribution plot saved")

        # Feature distributions
        num_features = [c for c in FEATURE_COLS if c in df.columns]
        if num_features:
            ncols = 3
            nrows = int(np.ceil(len(num_features) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3 * nrows))
            axes = np.array(axes).reshape(-1)
            for i, col in enumerate(num_features):
                df[col].hist(ax=axes[i], bins=30, edgecolor='black')
                axes[i].set_title(col)
            for j in range(i + 1, len(axes)):
                axes[j].axis('off')
            plt.tight_layout()
            plt.savefig(FIGS_DIR / 'feature_distributions.png', dpi=150)
            plt.close()
            print("✓ Feature distributions plot saved")

        # Scatter vs target (top correlations)
        if TARGET_COL in df.columns and num_features:
            corr = df[num_features + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL).abs().sort_values(ascending=False)
            top_cols = corr.head(4).index.tolist() if len(corr) else num_features[:4]
            ncols = 2
            nrows = int(np.ceil(len(top_cols) / ncols))
            fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 4 * nrows))
            axes = np.array(axes).reshape(-1)
            for i, col in enumerate(top_cols):
                axes[i].scatter(df[col], df[TARGET_COL], s=12, alpha=0.7)
                axes[i].set_xlabel(col)
                axes[i].set_ylabel(TARGET_COL)
                axes[i].set_title(f"{col} vs {TARGET_COL}")
            for j in range(i + 1, len(axes)):
                axes[j].axis('off')
            plt.tight_layout()
            plt.savefig(FIGS_DIR / 'scatter_vs_target.png', dpi=150)
            plt.close()
            print("✓ Scatter vs target plot saved")

    # Correlation matrix
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_cols) > 1:
        corr_matrix = df[numeric_cols].corr()
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True if len(numeric_cols) < 15 else False,
                   cmap='coolwarm', center=0, fmt='.2f')
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.savefig(FIGS_DIR / 'correlation_matrix.png', dpi=150)
        plt.close()
        print("✓ Correlation matrix plot saved")

        # Target correlations
        if TARGET_COL in numeric_cols:
            target_corrs = corr_matrix[TARGET_COL].drop(TARGET_COL).sort_values(ascending=True)
            plt.figure(figsize=(10, 8))
            target_corrs.plot(kind='barh')
            plt.title(f'Feature Correlations with {TARGET_COL}')
            plt.xlabel('Correlation')
            plt.tight_layout()
            plt.savefig(FIGS_DIR / 'target_correlations.png', dpi=150)
            plt.close()
            print("✓ Target correlations plot saved")

            summary['target_correlations'] = target_corrs.to_dict()

    # Save summary
    with open(OUTPUT_DIR / 'summary.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"✓ Summary saved to {OUTPUT_DIR / 'summary.json'}")

    print("\n" + "=" * 60)
    print("EDA Complete!")
    print("=" * 60)

if __name__ == '__main__':
    main()
