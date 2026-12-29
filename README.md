# Conditional Non-Reachability of Urban Educational Parity and Metropolitan Commuting Integration in Outer-Ring Rural Counties

### A Coupled Demographic, School-Finance, and Spatial-Sorting Simulation of Lewis County, Kentucky

**Subtitle:** *Benchmarking Age-Structured Cohort Turnover, Kentucky SEEK School-Closure Feedback Loops, Two-Sided Wage-to-Rent Sorting, and AA Highway Commuting-Shed Propagation Against Top-Ten U.S. Cities Under One Million Residents*

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 7/7 Invariants Passing](https://img.shields.io/badge/tests-7%2F7%20passing-brightgreen.svg)](tests/test_invariants.py)

---

## Executive Overview

This repository provides a complete, reproducible, publication-grade computational economics, spatial demography, and dynamical-systems policy study resolving two coupled empirical horizons for **Lewis County, Kentucky (FIPS 21135)** (~13,080 total residents, ~9,100 adults aged 25+, 15.3% bachelor's degree or higher, 12.71 expected years of schooling, $751 median gross rent, 48.3% labor force participation, and 0 Ohio River bridges along 44 miles of northern river frontage):

1. **Urban Educational Parity Horizon:** Can Lewis County's 25+ adult population converge to the average bachelor's-plus attainment and expected years of schooling (EYS) of the top ten highest-educated U.S. cities under 1,000,000 residents? We explicitly contrast **Floor A** (diversified cities 250k–999k: **57.7% BA+**) against **Floor B** (50k–999k sensitivity floor: **77.2% BA+**, quantifying **+19.5 pp** of small college-town and inner-suburb denominator distortion), **Floor C** (500k–999k metropolitan CBSAs: **50.2% BA+**), and **Floor D** (90th percentile of non-metropolitan U.S. counties: **30.8% BA+**).
2. **Cincinnati Metropolitan Integration Horizon:** Can Lewis County cross the federal OMB **25% core-commuting threshold** into the Greater Cincinnati MSA via the AA Highway (KY-9 / KY-57) corridor from the I-275 Wilder beltway through Campbell, Pendleton, Bracken, and Mason counties to **Tollesboro (64.4 miles from I-275)** and **Vanceburg (81.5 miles from I-275)**, governed by the **Marchetti 45–60 minute daily commuting ceiling** and an unbridged Ohio River northern border?

---

## Mathematical Architecture

The study couples three structural feedback loops rather than ad-hoc trend extrapolation:

1. **IPF Microdata Raking & Age-Sex-Education Markov Operator (`src/ipf_raking.py`, `src/demographic_sorting_engine.py`):** Resolves Census PUMS under-100,000 suppression by raking Northeastern Kentucky PUMA (2101100) microdata onto Lewis County's exact 2024 marginals across single-year age (0–90), sex, five educational tiers (`10.0, 12.0, 13.5, 16.0, 18.5` years), and migration status (**converged in 8 iterations, max $L_1 = 8.19 \times 10^{-12} < 10^{-8}$**). Separates native youth educational completion (ages 14–22) from post-22 **two-sided Roy-Borjas discrete-choice sorting** calibrated on BEA Regional Price Parity (RPP) real wage differentials versus Cincinnati, Lexington, Huntington-Ashland, and Columbus alongside $751 rural gross rent arbitrage.
2. **Kentucky SEEK & House Bill 44 School-Closure Doom Loop (`src/seek_fiscal_loop.py`):** Encodes KRS 157.360 SEEK statutory mechanics (per-pupil guaranteed base, mandatory $0.30/$100 local assessment effort deduction, Tier 1 equalization up to 17.5% of base at 150% of statewide average assessment, Tier 2 unequalized cap at 30%) coupled to real state SEEK erosion (1.2%/yr) and KRS 132.017 (House Bill 44) 4% recall ballot constraints under aging voter demographics. Links funding deficits to facility consolidation risk and an estimated school-resource out-migration elasticity (`0.42`) among degreed parents with children aged 5–17.
3. **Dynamical Non-Reachability, 25,000-Draw Bayesian Monte Carlo & Optimal Control (`src/impossibility_and_control.py`):** Computes the forward-invariant stationary attainment ceiling $s_{\text{eq}}$, executes **25,000 regime-switching Bayesian posterior predictive trajectories**, solves the constrained nonlinear optimal-control inverse problem for minimum sustained annual BA+ inflow impulses, and computes an exact 4-player **Shapley value decomposition** across all $2^4 = 16$ coalitions.

---

## Key Empirical Findings

### 1. Conditional Non-Reachability of Urban Educational Parity
Lewis County's coupled Markov operator exhibits a forward-invariant stationary attainment ceiling of **$s_{\text{eq}} = 15.2\%$ BA+** (**12.82 expected years of schooling**, spectral radius $\rho = 1.0212$), strictly below every urban and rural-frontier benchmark:

| Benchmark Floor | 2024 BA+ | 2074 BA+ | 50-Yr Non-Conv. Mass | 100-Yr Non-Conv. Mass | 200-Yr Non-Conv. Mass | Unconditional Expected FPT |
|---|---:|---:|---:|---:|---:|:---:|
| **Floor A:** Diversified Cities (250k–999k, Top-10) | 57.7% | 64.8% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor B:** Sensitivity Cities (50k–999k, +19.5 pp enclave bias) | 77.2% | 81.6% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor C:** Mid-Size Metros (500k–999k CBSA, Top-10) | 50.2% | 56.7% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor D:** Rural Upper Decile (Non-Metro 90th Pct) | 30.8% | 35.9% | **99.99%** | **99.99%** | **99.95%** | $\infty$ |

### 2. Constrained Optimal-Control Minimum Impulse (vs. 1970–2024 U.S. County History)
| Target Floor (50-Year Horizon) | Target BA+ (2074) | Required Gain | Historical $z$-Score (Non-Metro U.S.) | Min Annual BA+ Inflow (Inflow-Only) | Min Annual BA+ Inflow (With Joint Reform) |
|---|---:|---:|---:|---:|---:|
| **Floor A** (Primary Urban) | 64.8% | +49.5 pp | **$+7.19\sigma$** | **1,420 / yr** (15.6% of adult base/yr) | **921 / yr** |
| **Floor C** (Mid-Size Metro) | 56.7% | +41.4 pp | **$+5.58\sigma$** | **857 / yr** (9.4% of adult base/yr) | **549 / yr** |
| **Floor D** (Rural 90th Pct) | 35.9% | +20.6 pp | **$+1.49\sigma$** | **245 / yr** (2.7% of adult base/yr) | **132 / yr** |

### 3. Exact 4-Channel Shapley Gap Decomposition (50-Year Horizon, Additivity Residual = $1.11 \times 10^{-16}$)
- **Two-Sided Roy-Borjas Wage-to-Rent Sorting:** **+41.84 pp (69.2%)**
- **AA Highway Distance & Unbridged Ohio River Barrier:** **+13.75 pp (22.8%)**
- **Native Youth Educational Completion (Ages 14–22):** **+3.51 pp (5.8%)**
- **Kentucky SEEK & HB 44 Fiscal Trap:** **+1.32 pp (2.2%)** *(eliminates the 57.2% 2074 SEEK deficit and drops facility consolidation hazard from 1.00 to 0.10)*

### 4. AA Highway Commuting-Shed Integration Horizon ($R^2 = 0.9528$)
| Spatial Regime | Tollesboro (64.4 mi from I-275) OMB 25% Year | Vanceburg (81.5 mi from I-275) OMB 25% Year |
|---|:---:|:---:|
| **Baseline Cincinnati Expansion** (2.35 mi/decade) | **2162 (+138 yrs)** | **> 2224 (Not reached)** |
| **Accelerated Metro Growth** (4.50 mi/decade) | **2096 (+72 yrs)** | **2144 (+120 yrs)** |
| **Corridor 70 mph + AV Marchetti Shift** | **2068 (+44 yrs)** | **2138 (+114 yrs)** |
| **Ohio River Bridge + Hybrid Work** | **2064 (+40 yrs)** | **2128 (+104 yrs)** |

### 5. Empirical 3,143-County Historical Audit (1970–2024)
Across all 3,143 U.S. counties, **694 rural counties** lay 60–90 miles from a mid/large metropolitan core in 1970. Only **12 (1.7%)** crossed the federal OMB 25% commuting threshold and **29 (4.2%)** achieved $\ge 20$ pp BA+ convergence—almost exclusively via major bridges (e.g., Queen Anne's County, MD), interstate corridors plus industrial anchors (e.g., Scott County, KY / Toyota), or rapid metro/research-triangle spillovers (e.g., Chatham County, NC; Bastrop County, TX; Fauquier County, VA).

### 6. Structured Public-Policy Comparison Matrix (2074 Horizon)
| Policy Lever | 2074 BA+ | 50-Yr Gain | 2074 EYS | 2074 SEEK Gap | Reaches Floor D | Reaches Floor A |
|---|---:|---:|---:|---:|:---:|:---:|
| Baseline (Status Quo) | 14.8% | -0.52 pp | 12.81 yrs | 57.2% | No | No |
| 1. State SEEK Formula Reform & Rural Equalization Floor | 16.1% | +0.83 pp | 12.87 yrs | **0.0%** | No | No |
| 2. Local Vocational & Associate-Degree Retention Pathway | 16.3% | +1.02 pp | 12.88 yrs | 57.2% | No | No |
| 3. Western KY-9 Broadband & Remote-Worker Corridor | 20.7% | +5.43 pp | 13.08 yrs | 57.2% | No | No |
| 4. Ohio River Bridge & Regional Transit Connectivity | 23.9% | +8.55 pp | 13.23 yrs | 57.2% | No | No |
| 5. Regional Industrial Anchor Placement (Mid-Scale) | 21.8% | +6.47 pp | 13.13 yrs | 57.2% | No | No |
| **6. Combined Feasible Policy Package (Levers 1–5)** | **34.4%** | **+19.10 pp** | **13.71 yrs** | **0.0%** | **Yes** | **No** |

---

## Publication Figures

| Multi-Floor Non-Reachability (25,000 Draws) | Kentucky SEEK & HB 44 Fiscal Doom Loop |
|:---:|:---:|
| ![Figure 1](figures/fig1_multi_floor_nonreachability.png) | ![Figure 2](figures/fig2_seek_fiscal_doom_loop.png) |

| AA Highway Spatial Gravity & Wavefront | Shapley Attribution & Optimal Control |
|:---:|:---:|
| ![Figure 3](figures/fig3_aa_highway_commuting_shed.png) | ![Figure 4](figures/fig4_shapley_and_optimal_control.png) |

| 3,143-County Historical Audit (1970–2024) | Public-Policy Comparison Matrix (2074) |
|:---:|:---:|
| ![Figure 5](figures/fig5_historical_3143_county_audit.png) | ![Figure 6](figures/fig6_policy_comparison_matrix.png) |

---

## Repository Structure

```text
lewis-county-urban-parity-nonreachability/
├── config/study_parameters.yaml        # All FIPS codes, AA Hwy mileposts, SEEK statutes, MC priors
├── data/processed/                     # Deterministic offline Parquet extracts + DuckDB warehouse + GeoJSON
├── figures/                            # 6 publication-grade, colorblind-safe 300-DPI PNG figures
├── outputs/                            # Verified CSV trajectories and JSON analytical summaries
├── paper/
│   ├── manuscript.tex                  # Publication-ready LaTeX manuscript
│   ├── manuscript.pdf                  # Compiled PDF with embedded tables & 300-DPI figures
│   └── policy_brief.md                 # Executive policy brief for Kentucky & regional planners
├── src/
│   ├── data_ingest.py                  # ACS, IRS SOI, LODES, BEA RPP, CDC WONDER, KDE SEEK + DuckDB
│   ├── ipf_raking.py                   # IPF raking solver (L1 < 1e-8) for PUMA 2101100 -> Lewis County
│   ├── frontier_benchmarks.py          # Dynamic bounded-logistic multi-floor engine (Floors A-D)
│   ├── demographic_sorting_engine.py   # 91x2x5 Markov operator + Roy-Borjas discrete-choice sorting
│   ├── seek_fiscal_loop.py             # KRS 157.360 SEEK formula & HB 44 4% recall feedback loop
│   ├── commuting_shed_spatial.py       # GeoPandas AA Highway gravity & Marchetti wavefront model
│   ├── historical_outer_ring_audit.py  # 3,143-county 1970-2024 comparative breakout scanner
│   ├── impossibility_and_control.py    # 25,000-draw Bayesian MC, optimal control, Shapley, policy matrix
│   ├── generate_figures.py             # 6 colorblind-safe Okabe-Ito 300-DPI publication figures
│   └── build_manuscript.py             # LaTeX + Tectonic/ReportLab PDF + Policy Brief compiler
├── tests/test_invariants.py            # 7 mathematical & statistical invariant unit tests
├── Makefile                            # One-command pipeline targets
├── pyproject.toml & requirements.txt   # Python 3.12 dependency specification
├── CITATION.cff & LICENSE              # Citation metadata and MIT License
└── README.md
```

---

## Reproduction Instructions

Designed for reproducible execution on a **Lenovo Legion 5i Pro** (Intel i7-12700HX, 32 GB DDR5, NVIDIA RTX 3070 Ti, Windows 11 / Linux) using Python 3.12:

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run the full end-to-end simulation, figure generation, manuscript build, and test suite
make all
# Or run modules directly in PowerShell:
python -m src.data_ingest
python -m src.ipf_raking
python -m src.frontier_benchmarks
python -m src.seek_fiscal_loop
python -m src.demographic_sorting_engine
python -m src.commuting_shed_spatial
python -m src.historical_outer_ring_audit
python -m src.impossibility_and_control
python -m src.generate_figures
python -m src.build_manuscript
pytest tests/test_invariants.py
```

Optional PyTorch CUDA acceleration (`pip install torch`) is automatically detected by `src/impossibility_and_control.py` when available.

---

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX / APA citation metadata.
