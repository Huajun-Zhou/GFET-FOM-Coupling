# Analyte-Class-Dependent Electrostatic–Transport Coupling in Graphene FET Biosensors

**Reproducibility repository.** Code, data, and exported results that reproduce every
quantitative result in the manuscript and supplementary information of:

> H. Zhou and G. Jia, *Analyte-Class-Dependent Electrostatic–Transport Coupling in
> Graphene FET Biosensors*.

<p>
<img alt="Python" src="https://img.shields.io/badge/python-3.11%E2%80%933.14-blue">
<img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-1.8.0-orange">
<img alt="reproducible" src="https://img.shields.io/badge/reproducible-byte--for--byte-brightgreen">
</p>

This is a **secondary computational analysis**: no devices were fabricated and no
measurements were performed here. The three reduced-graphene-oxide GFET (rGO-GFET)
datasets (pH, Cl⁻, and HEV ORF2 antigen) were previously published by Albesa, Giménez
*et al.* (*ACS Sens.* 2026; Ref. 17 in the paper) and are openly available at
<https://github.com/GisensB/Data-Set---Albesa-and-Gimenez-et-al.-2025>. The copies in
[`dataset/`](dataset/) are byte-for-byte identical to the released files; their MD5
checksums (Supplementary Table S19) are verified automatically at runtime.

---

## What this work does

The transfer curve of a GFET biosensor is summarized by **seven figures of merit (FOMs)**.
We ask whether explicit, physically interpretable *second-order* interactions between these
FOMs are reproducible enough to support a mechanistic reading — and whether they differ by
analyte class. The method:

1. **Expand** the seven FOMs into a degree-2 polynomial basis → **36 terms**.
2. **Fit** a Ridge regression independently on each of **25 cross-validation folds**
   (`RepeatedKFold`, 5 splits × 5 repeats, `seed = 42`).
3. **Filter** for stability: keep a term only if its coefficient is sign- and
   magnitude-consistent across folds, i.e. **|β̄| > 2σ** (Eq. 2 in the paper).
4. **Interpret** the surviving terms by sign and cross-fold reproducibility.

Features are kept in their **original (normalized) units — no z-score standardization** — so
coefficients are raw-unit Ridge weights, compared by sign and reproducibility rather than by
absolute magnitude across tasks.

### Results at a glance (Table II, `poly2_stable` model)

| Analyte | N | Target transform | CV R² | RMSE | Stable terms | Dominant stable structure |
|---|---:|---|---:|---:|---:|---|
| **pH**   | 624 | identity        | 0.966 | 0.461 | 29 | V_CNP·g_m,h electrostatic–transport coupling |
| **Cl⁻**  | 355 | log₁₀(C)        | 0.949 | 0.240 | 26 | curvature-dominated, weaker V_CNP coupling |
| **ORF2** | 852 | log₁₀(1+C)      | 0.824 | 0.356 | 35 | g_m / curvature network (Debye-screened) |

---

## Repository layout

```
dataset/                   Three analysed CSVs (MD5-verified copies of the public data)
│
reproduce/                 Portable, one-command reproduction
│   repro_pipeline.py        Recomputes Table II / S1–S3 metrics, S1 formulas,
│                            Fig. 2 coefficients, Tables S17 & S18,
│                            and the raw-vs-standardized coefficient comparison
│   test_paper_alignment.py  Freeze test: asserts the published headline numbers
│   plot_s17_s18.py          Renders Fig. S3 and Fig. S4
│   _out/                    Generated tables (S17/S18) and per-task diagnostic CSVs
│
figures/                   All publication figures
│   plot_figures.py          Renders Fig. 2 (main), Fig. S1 and Fig. S2
│   main/                    Fig. 1 (pipeline) and Fig. 2
│   supplementary/           Fig. S1–S4
│
results/                   Archived run that produced the paper numbers, per analyte
│   {ph,cl,orf2}/
│       baselines/           Exported metrics, formulas, and coefficient tables
│       scripts/             The original generating code (repo-relative paths)
│
requirements.txt           Pinned, tested dependency stack
```

### Where each paper artifact comes from

| Paper item | File(s) | Produced by |
|---|---|---|
| Table II (CV metrics)      | `results/{task}/baselines/metrics_table_{log,phys}.csv` | `results/{task}/scripts/baselines.py` |
| Tables S1–S3 (5 models)    | `results/{task}/baselines/metrics_table_log.csv`        | `results/{task}/scripts/baselines.py` |
| S1.1–S1.3 stable formulas  | `results/{task}/baselines/poly2_stable_formula.txt`     | `results/{task}/scripts/baselines.py` |
| Tables S4–S6 (calibration) | `results/{cl,orf2}/baselines/{unsafe_rmse_tradeoff,shift_calibration}.csv` | `results/{task}/scripts/baselines.py` |
| Tables S7–S9 (LOLO)        | `results/{task}/baselines/lolo_metrics.csv`             | `results/{task}/scripts/baselines.py` |
| Table S17 (threshold)      | `reproduce/_out/S17_table_real.csv`                     | `reproduce/repro_pipeline.py` |
| Table S18 (bootstrap)      | `reproduce/_out/S18_table_real.csv`                     | `reproduce/repro_pipeline.py` |
| Table S19 (MD5 checksums)  | verified at load time against `dataset/*.csv`           | every script |

| Figure | File | Produced by |
|---|---|---|
| Fig. 1 (pipeline)   | `figures/main/Fig1.png` | hand-made |
| Fig. 2 (coefficients) | `figures/main/Fig2_coefficients.{png,pdf}` | `figures/plot_figures.py` |
| Fig. S1 (cross-task) | `figures/supplementary/FigS1_cross_task.{png,pdf}` | `figures/plot_figures.py` |
| Fig. S2 (calibration) | `figures/supplementary/FigS2_safety_tradeoff.{png,pdf}` | `figures/plot_figures.py` |
| Fig. S3 (threshold)  | `figures/supplementary/FigS3_threshold_sensitivity.{png,pdf}` | `reproduce/plot_s17_s18.py` |
| Fig. S4 (bootstrap)  | `figures/supplementary/FigS4_bootstrap_inclusion.{png,pdf}` | `reproduce/plot_s17_s18.py` |

---

## Quick start

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Fast check — assert the published headline numbers (CV metrics,
#    29/26/35 stable terms, V_CNP·g_m,h coefficients)
python reproduce/test_paper_alignment.py

# 3. Full reproduction — metrics, formulas, Tables S17/S18,
#    and the raw-vs-standardized coefficient comparison
python reproduce/repro_pipeline.py            # → reproduce/_out/

# 4. Figures
python figures/plot_figures.py                # Fig. 2, S1, S2
python reproduce/plot_s17_s18.py              # Fig. S3, S4
```

To regenerate the archived per-analyte results from scratch:

```bash
python results/ph/scripts/baselines.py        # likewise cl, orf2
```

Each script writes only into its own output folder and re-derives every number from
`dataset/`; reruns are deterministic and reproduce the committed outputs byte-for-byte.

---

## Reproducibility

This repository has been verified by a clean-room reproduction: a fresh virtual
environment created from `requirements.txt`, with every generated artifact deleted and
rebuilt from code and data alone. **All 53 exported artifacts reproduce** — 50
byte-for-byte and 3 to within floating-point round-off (< 1 × 10⁻⁹, identical at the
precision reported in the paper).

**Fixed settings** (see Supplementary S8, S10):

- `RepeatedKFold(n_splits=5, n_repeats=5)` = 25 folds, `random_state = 42`.
- Ridge with `alpha = 1e-3`, `fit_intercept = False` on the full 36-term degree-2 basis.
- Stability criterion: a term is retained if `|mean(β)| > 2 × (std(β) + 1e-12)` across folds.
- Input datasets are MD5-checked on load; a checksum mismatch aborts the run.

**A note on `scikit-learn` version.** The `requirements.txt` pins `scikit-learn==1.8.0`.
The `poly2_lasso` / `poly2_elastic` baseline rows of Tables S1–S3 (and the ORF2
"extreme coefficient > 10⁶" observation) depend on the `LassoCV`/`ElasticNetCV`
coordinate-descent path, which changed in scikit-learn 1.9. Version 1.8.x reproduces the
published values exactly and installs cleanly on Python 3.11–3.14. The core results
(`poly2_stable` formulas, Fig. 2, Table II, Tables S17/S18) are identical across recent
versions.

**Tested environment:** Python 3.14 · numpy 2.4.1 · pandas 3.0.0 · scikit-learn 1.8.0 ·
matplotlib 3.10.8 · seaborn 0.13.2.

> The residual symbolic-regression diagnostics (Supplementary S5, Tables S10–S11) were
> produced with `results/*/scripts/physics_sr.py`, which additionally requires `gplearn`
> (commented out in `requirements.txt`). They are supporting diagnostics and are not
> needed to reproduce any main-text result.

---

## Data and citation

The analysed datasets were published by Albesa, Giménez *et al.* and are available at
<https://github.com/GisensB/Data-Set---Albesa-and-Gimenez-et-al.-2025>. If you use this
code or the derived results, please cite both the present manuscript and the original data
paper (Ref. 17).
