#!/usr/bin/env python3
"""
Real-value figures for Supplementary S17 (threshold sensitivity) and
S18 (bootstrap inclusion frequency).

Reads the true outputs produced by reproduce/repro_pipeline.py
(reproduce/_out/<task>/S17_threshold_sensitivity.csv and S18_bootstrap_inclusion.csv)
and renders publication-style figures matching figures/plot_figures.py conventions.

These show the ACTUAL reproduced values — not the manuscript's tabulated numbers.

Run:  python reproduce/plot_s17_s18.py
Out:  figures/supplementary/FigS3_threshold_sensitivity.{png,pdf}
      figures/supplementary/FigS4_bootstrap_inclusion.{png,pdf}
"""
import pathlib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

plt.rcParams.update({
    "font.family": "Helvetica", "font.size": 7,
    "axes.labelsize": 8, "axes.titlesize": 8, "axes.titleweight": "bold",
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "legend.frameon": False,
    "figure.dpi": 300, "savefig.dpi": 600, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.0, "lines.markersize": 4, "patch.linewidth": 0.4,
    "axes.spines.top": False, "axes.spines.right": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.default": "regular",
})

OUT = pathlib.Path(__file__).resolve().parent / "_out"      # input CSVs (from repro_pipeline)
FIG_SI = pathlib.Path(__file__).resolve().parent.parent / "figures" / "supplementary"
FIG_SI.mkdir(parents=True, exist_ok=True)
PAL = {"pH": "#2166AC", "Cl": "#67A9CF", "ORF2": "#B2182B", "gray": "#BDBDBD"}
TASKS = ["pH", "Cl", "ORF2"]
LABEL = {"pH": "pH", "Cl": r"Cl$^-$", "ORF2": "ORF2"}


def fig_s17():
    """Fig S3: retained-term count (left axis) and test R2 (right axis) vs multiplier."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for ax, task in zip(axes, TASKS):
        d = pd.read_csv(OUT / task / "S17_threshold_sensitivity.csv")
        c = PAL[task]
        # left axis: term count
        ax.plot(d.multiplier, d.n_terms, "o-", color=c, label="retained terms")
        ax.set_xlabel("stability threshold multiplier (×σ)")
        ax.set_ylabel("retained terms", color=c)
        ax.tick_params(axis="y", colors=c)
        ax.set_ylim(0, 37)
        ax.axvline(2.0, color=PAL["gray"], ls="--", lw=0.7, zorder=0)
        ax.set_title(LABEL[task])
        # right axis: R2 (refit reduced model — the only R2 that could move)
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(d.multiplier, d.R2_refit, "s--", color="#444444",
                 ms=3, lw=0.9, label=r"test $R^2$ (refit)")
        ax2.set_ylabel(r"test $R^2$", color="#444444")
        ax2.tick_params(axis="y", colors="#444444")
        ax2.set_ylim(min(0.80, d.R2_refit.min() - 0.02), 1.0)
    fig.suptitle("S17  Stability-threshold sensitivity (real values)",
                 y=1.04, fontsize=8, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_SI / f"FigS3_threshold_sensitivity.{ext}")
    plt.close(fig)
    print("wrote FigS3_threshold_sensitivity.{png,pdf}")


def fig_s18():
    """Fig S18: bootstrap inclusion frequency, retained vs discarded, per task."""
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.4), sharey=True)
    for ax, task in zip(axes, TASKS):
        d = pd.read_csv(OUT / task / "S18_bootstrap_inclusion.csv")
        ret = d[d.retained_2sigma]["incl_freq"].values
        dis = d[~d.retained_2sigma]["incl_freq"].values
        # jittered strip plot
        rng = np.random.default_rng(0)
        ax.scatter(rng.normal(0, 0.06, len(ret)), ret, s=14, color=PAL[task],
                   alpha=0.8, edgecolor="none", label=f"retained (n={len(ret)})")
        ax.scatter(rng.normal(1, 0.06, len(dis)), dis, s=14, color=PAL["gray"],
                   alpha=0.9, edgecolor="none", label=f"discarded (n={len(dis)})")
        # medians
        for x, vals in [(0, ret), (1, dis)]:
            if len(vals):
                ax.plot([x - 0.18, x + 0.18], [np.median(vals)] * 2,
                        color="#222222", lw=1.2)
        ax.axhline(0.5, color="#cccccc", ls=":", lw=0.7, zorder=0)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["retained\n(|β̄|>2σ)", "discarded"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylim(0, 1.02)
        ax.set_title(LABEL[task])
        ax.legend(loc="lower center", fontsize=5.5)
    axes[0].set_ylabel("bootstrap inclusion frequency\n(sign-consistency, 1000 resamples)")
    fig.suptitle("S18  Bootstrap sign-consistency: retained vs. discarded terms",
                 y=1.05, fontsize=7.5, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG_SI / f"FigS4_bootstrap_inclusion.{ext}")
    plt.close(fig)
    print("wrote FigS4_bootstrap_inclusion.{png,pdf}")


if __name__ == "__main__":
    fig_s17()
    fig_s18()
    print(f"figures in {FIG_SI}/")
