#!/usr/bin/env python3
"""
Publication-quality figures for the APL manuscript.
Fig 2  (main): Stable coefficient architecture heatmap + top-term lollipop
Fig S1 (SI):   Cross-task performance summary
Fig S2 (SI):   Safety/calibration tradeoff (2 + 1 panels)
"""

import pathlib, warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as ticker
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import TwoSlopeNorm

warnings.filterwarnings("ignore")

# ── Nature-style global rcParams ────────────────────────────
plt.rcParams.update({
    # Nature uses Helvetica; fall back gracefully
    "font.family":        "Helvetica",
    "font.size":          7,
    "axes.labelsize":     8,
    "axes.titlesize":     8,
    "axes.titleweight":   "bold",
    "xtick.labelsize":    6.5,
    "ytick.labelsize":    6.5,
    "legend.fontsize":    6.5,
    "legend.frameon":     False,
    "figure.dpi":         300,
    "savefig.dpi":        600,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.05,
    "axes.linewidth":     0.5,
    "xtick.major.width":  0.5,
    "ytick.major.width":  0.5,
    "xtick.major.size":   2.5,
    "ytick.major.size":   2.5,
    "xtick.minor.size":   1.5,
    "ytick.minor.size":   1.5,
    "lines.linewidth":    1.0,
    "lines.markersize":   3,
    "patch.linewidth":    0.4,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "pdf.fonttype":       42,      # TrueType in PDF
    "ps.fonttype":        42,
    "mathtext.default":   "regular",
})

# ── Paths ───────────────────────────────────────────────────
# Repo-relative paths (portable): this file lives in <repo>/figures/
_REPO = pathlib.Path(__file__).resolve().parent.parent
OUT = _REPO / "results"
_FIGDIR = pathlib.Path(__file__).resolve().parent
FIG_MAIN = _FIGDIR / "main"             # main-text figures (Fig 2)
FIG_SI = _FIGDIR / "supplementary"      # supplementary figures (Fig S1, S2)
FIG_MAIN.mkdir(parents=True, exist_ok=True)
FIG_SI.mkdir(parents=True, exist_ok=True)

# ── Colour palette (Nature-compatible, colour-blind safe) ───
PAL = {
    "pH":   "#2166AC",   # deep blue
    "Cl":   "#67A9CF",   # mid blue
    "ORF2": "#B2182B",   # deep red
    "gray": "#BDBDBD",
    "accent": "#EF8A62", # warm accent
    "bg":   "#F7F7F7",
}

# ── Load all data ───────────────────────────────────────────
def _csv(task, name):
    return pd.read_csv(OUT / task / "baselines" / name)

stab  = {t: _csv(t, "poly2_coeff_stability.csv") for t in ("cl", "ph", "orf2")}
terms = {t: _csv(t, "poly2_stable_terms.csv")    for t in ("cl", "ph", "orf2")}
trade = {t: _csv(t, "unsafe_rmse_tradeoff.csv")  for t in ("cl", "orf2")}
shift = {t: _csv(t, "shift_calibration.csv")      for t in ("cl", "orf2")}
m_log = {t: _csv(t, "metrics_table_log.csv")      for t in ("cl", "ph", "orf2")}
m_phy = {t: _csv(t, "metrics_table_phys.csv")     for t in ("cl", "ph", "orf2")}


# ═══════════════════════════════════════════════════════════
#  FIGURE 2 — Coefficient heatmap + lollipop
# ═══════════════════════════════════════════════════════════
def plot_fig2():
    # --- Select interaction terms (skip intercept, linear, squared) ---
    interaction_terms = [t for t in stab["ph"]["term"]
                         if " " in t and "^" not in t]

    pretty = {
        "Vcnp gm_e":  "$V_{CNP}$·$g_{m,e}$",
        "Vcnp gm_h":  "$V_{CNP}$·$g_{m,h}$",
        "Vcnp c0":    "$V_{CNP}$·$c_0$",
        "Vcnp c1":    "$V_{CNP}$·$c_1$",
        "Vcnp c2":    "$V_{CNP}$·$c_2$",
        "Vcnp Icnp":  "$V_{CNP}$·$I_{CNP}$",
        "Icnp gm_e":  "$I_{CNP}$·$g_{m,e}$",
        "Icnp gm_h":  "$I_{CNP}$·$g_{m,h}$",
        "Icnp c0":    "$I_{CNP}$·$c_0$",
        "Icnp c1":    "$I_{CNP}$·$c_1$",
        "Icnp c2":    "$I_{CNP}$·$c_2$",
        "gm_e gm_h":  "$g_{m,e}$·$g_{m,h}$",
        "gm_e c0":    "$g_{m,e}$·$c_0$",
        "gm_e c1":    "$g_{m,e}$·$c_1$",
        "gm_e c2":    "$g_{m,e}$·$c_2$",
        "gm_h c0":    "$g_{m,h}$·$c_0$",
        "gm_h c1":    "$g_{m,h}$·$c_1$",
        "gm_h c2":    "$g_{m,h}$·$c_2$",
        "c0 c1":      "$c_0$·$c_1$",
        "c0 c2":      "$c_0$·$c_2$",
        "c1 c2":      "$c_1$·$c_2$",
    }

    # Build matrix: rows = interaction terms, cols = pH / Cl / ORF2
    #   mat      = raw-unit Ridge coefficient (fold mean)
    #   mat_rel  = sign x (|coef| / per-task max |coef|)  -> [-1, 1], dimensionless
    #   stabm    = |mean| / std  (cross-fold reproducibility / stability score)
    #   mask     = True where the term is filtered (sub-2sigma) in that task
    tasks = ["ph", "cl", "orf2"]
    task_labels = ["pH", "Cl⁻", "ORF2"]

    stable_sets = {t: set(terms[t]["term"]) for t in tasks}
    coef_lookup = {t: stab[t].set_index("term") for t in tasks}

    # Collect all interaction terms that are stable in >= 1 system
    all_inter = set()
    for t in tasks:
        for term in interaction_terms:
            if term in stable_sets[t]:
                all_inter.add(term)

    # Sort: group by leading feature
    def sort_key(term):
        parts = term.split()
        feature_order = ["Vcnp", "Icnp", "gm_e", "gm_h", "c0", "c1", "c2"]
        i0 = feature_order.index(parts[0]) if parts[0] in feature_order else 99
        i1 = feature_order.index(parts[1]) if parts[1] in feature_order else 99
        return (i0, i1)

    ordered_terms = sorted(all_inter, key=sort_key)

    # Build raw / relative / stability matrices + filter mask
    n = len(ordered_terms)
    mat   = np.full((n, 3), 0.0)
    stabm = np.full((n, 3), np.nan)
    mask  = np.full((n, 3), True)   # True = filtered (unstable)
    for j, t in enumerate(tasks):
        d = coef_lookup[t]
        for i, term in enumerate(ordered_terms):
            if term in d.index:
                cm = d.loc[term, "coef_mean"]
                cs = d.loc[term, "coef_std"]
                mat[i, j] = cm
                if cs > 0:
                    stabm[i, j] = abs(cm) / cs
            if term in stable_sets[t]:
                mask[i, j] = False

    # Per-task max |coef| over *stable* terms -> normalisation denominator
    mat_rel = np.full((n, 3), np.nan)
    for j in range(3):
        col_stable = np.where(~mask[:, j], np.abs(mat[:, j]), 0.0)
        denom = col_stable.max() if col_stable.max() > 0 else 1.0
        for i in range(n):
            if not mask[i, j]:
                mat_rel[i, j] = np.clip(mat[i, j] / denom, -1, 1)

    # --- Layout: heatmap (left) + per-task stability bars (right) ---
    fig = plt.figure(figsize=(7.08, 5.0))
    gs = gridspec.GridSpec(1, 2, width_ratios=[3, 2], wspace=0.42)

    # ---- Panel a: Heatmap (sign x within-task relative magnitude) ----
    ax_heat = fig.add_subplot(gs[0])
    cmap = plt.cm.RdBu_r.copy()
    cmap.set_bad("#FFFFFF")
    norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)

    im = ax_heat.imshow(np.ma.masked_invalid(mat_rel), cmap=cmap, norm=norm,
                        aspect="auto", interpolation="nearest")

    # Annotate: raw coef value for stable terms, x for filtered terms
    for i in range(n):
        for j in range(3):
            if mask[i, j]:
                ax_heat.text(j, i, "×", ha="center", va="center",
                             fontsize=5, color="#999999", fontweight="bold")
            elif abs(mat[i, j]) >= 1.0:
                ax_heat.text(j, i, f"{mat[i,j]:+.1f}", ha="center",
                             va="center", fontsize=4.5,
                             color="white" if abs(mat_rel[i, j]) > 0.55 else "#333")

    ax_heat.set_xticks(range(3))
    ax_heat.set_xticklabels(task_labels, fontweight="bold")
    ax_heat.set_yticks(range(n))
    ax_heat.set_yticklabels([pretty.get(t, t) for t in ordered_terms], fontsize=6)

    # Leading-FOM group shading
    feature_groups = {}
    for i, term in enumerate(ordered_terms):
        feature_groups.setdefault(term.split()[0], []).append(i)
    group_colors = ["#FFF3E0", "#E8F5E9", "#E3F2FD", "#FCE4EC",
                    "#F3E5F5", "#E0F7FA"]
    for gi, (lead, indices) in enumerate(feature_groups.items()):
        y0, y1 = min(indices) - 0.5, max(indices) + 0.5
        ax_heat.add_patch(FancyBboxPatch((-0.5, y0), 3, y1 - y0,
                          boxstyle="square,pad=0",
                          facecolor=group_colors[gi % len(group_colors)],
                          alpha=0.08, edgecolor="none", zorder=0))

    cbar = fig.colorbar(im, ax=ax_heat, shrink=0.55, aspect=22, pad=0.03,
                        ticks=[-1, -0.5, 0, 0.5, 1])
    cbar.set_label("Relative coefficient (within task)", fontsize=6.5)
    cbar.ax.set_yticklabels(["−1\n(neg.)", "−0.5", "0", "+0.5", "+1\n(pos.)"])
    cbar.ax.tick_params(labelsize=5)
    cbar.outline.set_linewidth(0.4)

    ax_heat.tick_params(axis="both", length=0)

    # ---- Panel b: per-task reproducibility (stability) of top terms ----
    POS, NEG = "#B2182B", "#2166AC"      # red = positive, blue = negative
    gs_r = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=gs[1],
                                            hspace=0.55)
    stab_max = np.nanmax(stabm[~mask]) * 1.08

    ax_b0 = None
    for j, (t, t_label) in enumerate(zip(tasks, task_labels)):
        ax = fig.add_subplot(gs_r[j])
        if j == 0:
            ax_b0 = ax
        # top 6 stable interaction terms by |coef| (avoids near-zero, high-stab terms)
        cand = [(i, abs(mat[i, j]), stabm[i, j], mat[i, j])
                for i in range(n) if not mask[i, j]]
        cand.sort(key=lambda r: r[1], reverse=True)
        cand = cand[:6][::-1]                       # ascending for barh
        ypos = np.arange(len(cand))
        for k, (i, _absc, s, cm) in enumerate(cand):
            ax.barh(k, s, color=POS if cm >= 0 else NEG, height=0.62,
                    edgecolor="white", linewidth=0.3, zorder=3)
            ax.text(s + stab_max * 0.015, k, f"{cm:+.1f}", va="center",
                    ha="left", fontsize=4.5, color="#444")
        ax.axvline(2, color="#888", lw=0.5, ls="--", zorder=2)   # 2-sigma criterion
        ax.set_yticks(ypos)
        ax.set_yticklabels([pretty.get(ordered_terms[i], ordered_terms[i])
                            for i, *_ in cand], fontsize=5.5)
        ax.set_xlim(0, stab_max)
        ax.set_ylim(-0.6, len(cand) - 0.4)
        ax.tick_params(axis="both", length=0, labelsize=5.5)
        ax.set_title(t_label, fontsize=7, fontweight="bold", loc="left", pad=2)
        ax.xaxis.grid(True, lw=0.3, alpha=0.4, color="#ccc")
        ax.set_axisbelow(True)
        if j == 2:
            ax.set_xlabel("Cross-fold stability score", fontsize=6.5)

    # Panel letters: place both at the same figure-y so "a" and "b" align
    fig.canvas.draw()
    y_lbl = ax_heat.get_position().y1 + 0.005
    fig.text(ax_heat.get_position().x0 - 0.125, y_lbl, "a",
             fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.text(ax_b0.get_position().x0 - 0.075, y_lbl, "b",
             fontsize=10, fontweight="bold", ha="left", va="bottom")

    fig.savefig(FIG_MAIN / "Fig2_coefficients.png")
    fig.savefig(FIG_MAIN / "Fig2_coefficients.pdf")
    print("✓ Fig 2")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
#  FIGURE 3 — Safety–accuracy tradeoff
# ═══════════════════════════════════════════════════════════
def plot_fig3():
    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.2),
                              gridspec_kw={"width_ratios": [1, 1, 0.85],
                                           "wspace": 0.55})

    def _plot_tradeoff(ax, df, color, task_label, s_opt, panel):
        """Single-axis tradeoff: both curves share [0, ~0.65] range."""
        # Unsafe
        ln1 = ax.plot(df["shift"], df["unsafe"], "-", color=color,
                       lw=1.3, zorder=4, label="Unsafe rate")
        ax.fill_between(df["shift"], df["unsafe"], alpha=0.06, color=color)

        # RMSE — same axis (scale is comparable 0–0.6)
        ln2 = ax.plot(df["shift"], df["rmse"], "--", color="#333",
                       lw=1.0, zorder=4, label="RMSE")

        # 10% target
        ax.axhline(0.10, ls=":", color="#999", lw=0.5, zorder=2)
        ax.text(0.01, 0.115, "10% target", fontsize=4.5, color="#999")

        # Optimal shift
        idx_opt = (df["shift"] - s_opt).abs().idxmin()
        ax.plot(s_opt, df.loc[idx_opt, "unsafe"], "o", color=color,
                markersize=5, zorder=6, markeredgecolor="white",
                markeredgewidth=0.8)
        ax.annotate(f"$s^*$ = {s_opt:.2f}",
                    xy=(s_opt, df.loc[idx_opt, "unsafe"]),
                    xytext=(s_opt + 0.08, df.loc[idx_opt, "unsafe"] + 0.10),
                    fontsize=5.5, color="#333",
                    arrowprops=dict(arrowstyle="-|>", color="#555",
                                    lw=0.5, shrinkA=0, shrinkB=2))

        ax.set_xlabel("Shift $s$")
        ax.set_ylabel("Unsafe rate / RMSE")
        ax.set_xlim(-0.01, df["shift"].max() * 1.05)
        ax.set_ylim(0, max(df["unsafe"].max(), df["rmse"].max()) * 1.1)
        ax.legend(fontsize=5.5, loc="center right")
        ax.set_title(panel, fontsize=10, fontweight="bold", loc="left",
                     x=-0.22)
        ax.text(0.5, 1.03, task_label, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    _plot_tradeoff(axes[0], trade["cl"],  PAL["Cl"],  "Cl⁻",  0.222, "a")
    _plot_tradeoff(axes[1], trade["orf2"], PAL["ORF2"], "ORF2", 0.204, "b")

    # Panel c: pH within-tolerance progression
    ax = axes[2]
    models_short = ["SAM", "Ridge", "Poly2", "Lasso", "ElasticNet"]
    tol_mean = m_phy["ph"]["within_tol_mean"].values * 100
    tol_std  = m_phy["ph"]["within_tol_std"].values * 100
    x = np.arange(len(models_short))

    bars = ax.bar(x, tol_mean, width=0.6, color=[PAL["gray"]]*2 + [PAL["pH"]]*3,
                  edgecolor="white", linewidth=0.3, zorder=3)
    ax.errorbar(x, tol_mean, yerr=tol_std, fmt="none", ecolor="#333",
                elinewidth=0.4, capsize=2, zorder=4)
    for i, (m, s) in enumerate(zip(tol_mean, tol_std)):
        ax.text(i, m + s + 1, f"{m:.1f}", ha="center", va="bottom",
                fontsize=5, fontweight="bold", color="#333")

    ax.set_xticks(x)
    ax.set_xticklabels(models_short, rotation=35, ha="right", fontsize=5.5)
    ax.set_ylabel("Within ±0.1 pH (%)")
    ax.set_ylim(0, 38)
    ax.set_title("c", fontsize=10, fontweight="bold", loc="left", x=-0.22)
    ax.text(0.5, 1.02, "pH tolerance", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7, fontweight="bold")

    fig.savefig(FIG_SI / "FigS2_safety_tradeoff.png")
    fig.savefig(FIG_SI / "FigS2_safety_tradeoff.pdf")
    print("✓ Fig S2")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
#  FIGURE 4 — Cross-task performance comparison
# ═══════════════════════════════════════════════════════════
def plot_fig4():
    fig, axes = plt.subplots(1, 4, figsize=(7.08, 2.0),
                              gridspec_kw={"wspace": 0.45})

    row = 2  # poly2 (= poly2_stable)
    task_order = ["ph", "cl", "orf2"]
    task_labels = ["pH", "Cl⁻", "ORF2"]
    colors = [PAL["pH"], PAL["Cl"], PAL["ORF2"]]

    panels = [
        ("a", "$R^2$",       "r2_mean",    "r2_std",    m_log, (0.70, 1.02), False),
        ("b", "RMSE",        "rmse_mean",  "rmse_std",  m_log, None,         False),
        ("c", "sMAPE",       "smape_mean", "smape_std", m_phy, None,         False),
        ("d", "Unsafe rate", "unsafe_mean","unsafe_std", m_phy, None,         False),
    ]

    for ax, (panel, ylabel, col_m, col_s, src, ylim, pct) in zip(axes, panels):
        vals = [src[t].iloc[row][col_m] for t in task_order]
        errs = [src[t].iloc[row][col_s] for t in task_order]
        x = np.arange(3)

        bars = ax.bar(x, vals, width=0.55, color=colors,
                      edgecolor="white", linewidth=0.3, zorder=3)
        ax.errorbar(x, vals, yerr=errs, fmt="none", ecolor="#333",
                    elinewidth=0.4, capsize=2.5, zorder=4)

        for i, (v, e) in enumerate(zip(vals, errs)):
            label = f"{v:.3f}" if v < 1 else f"{v:.2f}"
            y_off = e + (max(vals) - min(vals)) * 0.04
            ax.text(i, v + y_off, label, ha="center", va="bottom",
                    fontsize=5.5, fontweight="bold", color="#333")

        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=6.5)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        else:
            ax.set_ylim(0, max(vals) * 1.35)
        ax.set_title(panel, fontsize=10, fontweight="bold", loc="left",
                     x=-0.25)

    # Shared x-label
    fig.text(0.5, -0.04, "← Increasing analytical complexity →",
             ha="center", fontsize=6.5, style="italic", color="#666")

    fig.savefig(FIG_SI / "FigS1_cross_task.png")
    fig.savefig(FIG_SI / "FigS1_cross_task.pdf")
    print("✓ Fig S1")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    plot_fig2()
    plot_fig3()
    plot_fig4()
    print(f"\nMain figures → {FIG_MAIN}/\nSupplementary figures → {FIG_SI}/")
