# Conditional Non-Reachability of Urban Educational Parity and Metropolitan Commuting Integration in Outer-Ring Rural Counties

### A Coupled Demographic, School-Finance, and Spatial-Sorting Simulation of Lewis County, Kentucky

**Subtitle:** *Benchmarking Age-Structured Cohort Turnover, Kentucky SEEK School-Closure Feedback Loops, Two-Sided Wage-to-Rent Sorting, and AA Highway Commuting-Shed Propagation Against Top-Ten U.S. Cities Under One Million Residents*

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Tests: 11/11 Invariants Passing](https://img.shields.io/badge/tests-11%2F11%20passing-brightgreen.svg)](tests/test_invariants.py)

---

## Executive Overview

This repository provides a complete, reproducible, publication-grade computational economics, spatial demography, and dynamical-systems policy study resolving two coupled empirical horizons for **Lewis County, Kentucky (FIPS 21135)** (~13,080 total residents, ~9,100 adults aged 25+, 15.3% bachelor's degree or higher, 12.71 expected years of schooling, $751 median gross rent, 48.3% labor force participation, and 0 Ohio River bridges along 44 miles of northern river frontage):

1. **Urban Educational Parity Horizon:** Can Lewis County's 25+ adult population converge to the average bachelor's-plus attainment and expected years of schooling (EYS) of the top ten highest-educated U.S. cities under 1,000,000 residents? We explicitly contrast **Floor A** (diversified cities 250k–999k: **57.7% BA+**) against **Floor B** (50k–999k sensitivity floor: **77.2% BA+**, quantifying **+19.5 pp** of small college-town and inner-suburb denominator distortion), **Floor C** (500k–999k metropolitan CBSAs: **50.2% BA+**), and **Floor D** (90th percentile of non-metropolitan U.S. counties: **30.8% BA+**).
2. **Cincinnati Metropolitan Integration Horizon:** Can Lewis County cross the federal OMB **25% core-commuting threshold** into the Greater Cincinnati MSA via the AA Highway (KY-9 / KY-57) corridor from the I-275 Wilder beltway through Campbell, Pendleton, Bracken, and Mason counties to **Tollesboro (64.4 miles from I-275)** and **Vanceburg (81.5 miles from I-275)**, governed by the **Marchetti 45–60 minute daily commuting ceiling** and an unbridged Ohio River northern border?

---

## Mathematical Architecture

The study couples three structural feedback loops rather than ad-hoc trend extrapolation:

1. **IPF Microdata Raking & Age-Sex-Education Markov Operator (`src/ipf_raking.py`, `src/demographic_sorting_engine.py`):** Resolves Census PUMS under-100,000 suppression by raking Northeastern Kentucky PUMA (2101100) microdata onto Lewis County's exact 2024 marginals across single-year age (0–90), sex, five educational tiers (`10.0, 12.0, 13.5, 16.0, 18.5` years), and migration status (**converged in 8 iterations, max $L_1 = 8.19 \times 10^{-12} < 10^{-8}$**). Calibrated to Lewis County's 2010–2024 ACS total population drift (`13,870 -> 13,080`, `-0.42%/yr`), yielding a baseline spectral radius **$\rho = 0.9962$** (`0.994 <= rho <= 0.999`) so baseline denominator contraction is faithfully preserved without artificial population inflation.
2. **Kentucky SEEK & House Bill 44 School-Closure Doom Loop (`src/seek_fiscal_loop.py`):** Encodes KRS 157.360 SEEK statutory mechanics (per-pupil guaranteed base, mandatory $0.30/$100 local assessment effort deduction, Tier 1 equalization up to 17.5% of base at 150% of statewide average assessment, Tier 2 unequalized cap at 30%) coupled to real state SEEK erosion (1.2%/yr) and KRS 132.017 (House Bill 44) 4% recall ballot constraints under aging voter demographics. Links funding deficits to facility consolidation risk and an estimated school-resource out-migration elasticity (`0.42`) among degreed parents with children aged 5–17.
3. **Dynamical Non-Reachability, 25,000-Draw Bayesian Monte Carlo & Optimal Control (`src/impossibility_and_control.py`):** Computes the forward-invariant stationary attainment ceiling $s_{\text{eq}}$, executes **25,000 regime-switching Bayesian posterior predictive trajectories**, solves the constrained nonlinear optimal-control inverse problem for minimum sustained annual BA+ inflow impulses, and computes an exact 4-player **Shapley value decomposition** across all $2^4 = 16$ coalitions.

---

## Key Empirical Findings

### 1. Conditional Non-Reachability of Urban Educational Parity
Lewis County's calibrated Markov operator ($\rho = 0.9962$) exhibits a forward-invariant stationary attainment ceiling of **$s_{\text{eq}} = 20.0\%$ BA+** (**13.04 expected years of schooling**), strictly below every urban and rural-frontier benchmark:

| Benchmark Floor | 2024 BA+ | 2074 BA+ | 50-Yr Non-Conv. Mass | 100-Yr Non-Conv. Mass | 200-Yr Non-Conv. Mass | Unconditional Expected FPT |
|---|---:|---:|---:|---:|---:|:---:|
| **Floor A:** Diversified Cities (250k–999k, Top-10) | 57.7% | 64.8% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor B:** Sensitivity Cities (50k–999k, +19.5 pp enclave bias) | 77.2% | 81.6% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor C:** Mid-Size Metros (500k–999k CBSA, Top-10) | 50.2% | 56.7% | **100.00%** | **100.00%** | **100.00%** | $\infty$ |
| **Floor D:** Rural Upper Decile (Non-Metro 90th Pct) | 30.8% | 35.9% | **100.00%** | **99.98%** | **99.89%** | $\infty$ |

### 2. Constrained Optimal-Control Minimum Impulse (Calibrated $\rho = 0.9962$, vs. 1970–2024 U.S. County History)
| Target Floor (50-Year Horizon) | Target BA+ (2074) | Required Gain | Historical $z$-Score (Non-Metro U.S.) | Min Annual BA+ Inflow (Inflow-Only) | Min Annual BA+ Inflow (With Joint Reform) |
|---|---:|---:|---:|---:|---:|
| **Floor A** (Primary Urban) | 64.8% | +49.5 pp | **$+7.19\sigma$** | **640 / yr** (7.0% of adult base/yr) | **419 / yr** |
| **Floor C** (Mid-Size Metro) | 56.7% | +41.4 pp | **$+5.58\sigma$** | **403 / yr** (4.4% of adult base/yr) | **257 / yr** |
| **Floor D** (Rural 90th Pct) | 35.9% | +20.6 pp | **$+1.49\sigma$** | **124 / yr** (1.4% of adult base/yr) | **62 / yr** |

### 3. Dual Finding: Kentucky SEEK & House Bill 44 Reform vs. Roy-Borjas Sorting
> **Key Structural Policy Finding:** In the exact 4-channel Shapley decomposition (50-year total lift = `+61.97 pp`, additivity residual = `1.11e-16`), Kentucky SEEK and House Bill 44 reform accounts for **2.1% (`+1.31 pp`)** of the adult BA+ parity gap relative to two-sided Roy-Borjas wage-to-rent sorting (**66.3%, `+41.07 pp`**). **Yet in the endogenous school-finance module (`src/seek_fiscal_loop.py`), enacting CPI-indexed SEEK funding with a rural equalization floor completely eliminates the projected 2074 school funding deficit (57.2% $\rightarrow$ 0.0%) and cuts facility consolidation hazard from 1.00 to 0.10.** School-finance reform is therefore indispensable for preventing recurring rural school closures and preserving local family stability, even though breaking the adult BA+ ceiling also requires addressing regional wage premiums and spatial connectivity.

- **Two-Sided Roy-Borjas Wage-to-Rent Sorting:** **+41.07 pp (66.3%)**
- **AA Highway Distance & Unbridged Ohio River Barrier:** **+15.47 pp (25.0%)**
- **Native Youth Educational Completion (Ages 14–22):** **+4.12 pp (6.7%)**
- **Kentucky SEEK & HB 44 Fiscal Trap:** **+1.31 pp (2.1%)** *(eliminates 57.2% funding deficit; reduces consolidation hazard 1.00 $\rightarrow$ 0.10)*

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
| Baseline (Status Quo) | 14.7% | -0.62 pp | 12.81 yrs | 57.2% | No | No |
| 1. State SEEK Formula Reform & Rural Equalization Floor | 16.1% | +0.77 pp | 12.88 yrs | **0.0%** | No | No |
| 2. Local Vocational & Associate-Degree Retention Pathway | 16.4% | +1.10 pp | 12.89 yrs | 57.2% | No | No |
| 3. Western KY-9 Broadband & Remote-Worker Corridor | 23.0% | +7.72 pp | 13.20 yrs | 57.2% | No | No |
| 4. Ohio River Bridge & Regional Transit Connectivity | 25.8% | +10.53 pp | 13.33 yrs | 57.1% | No | No |
| 5. Regional Industrial Anchor Placement (Mid-Scale) | 26.0% | +10.68 pp | 13.34 yrs | 56.7% | No | No |
| **6. Combined Feasible Policy Package (Levers 1–5)** | **40.6%** | **+25.29 pp** | **14.01 yrs** | **0.0%** | **Yes** | **No** |

---

### 7. Statutory Local Tax Limits & Single High School (LCHS) Viability (Cases A–F)
Grounded in FY 2026–2027 Kentucky statutes ($4,636 SEEK base; Lewis County $7,294/pupil state SEEK [75.4%], $2,383/pupil local [24.6%], $9,677/pupil total on 51.2¢ real estate rate; 1,942 district students; 568 Lewis County High School [LCHS] grades 9–12 students vs. 350-student comprehensive viability floor), six explicit fiscal cases prove why **incremental local tax tweaks are mathematically blocked** and why **major state SEEK reform paired with regional workforce and connectivity investments** is required to prevent permanent agrarian stagnation and preserve Lewis County's sole remaining high school:

| Fiscal Case | Statutory Anchor | Key Quantitative Finding (2024–2074) |
|---|---|---|
| **Case A:** Unilateral 4% Hikes Under Inflation | KRS 160.470 | Max 4.0% local hike yields only **0.99%** year-1 total budget lift, failing to cover 2.5%–3.7% operating inflation; real revenue collapses to **$5,265/pupil** by 2074. |
| **Case B:** Pure Real-Dollar Compounding | CPI-Indexed SEEK + 4% Local | Requires **31–48 uninterrupted annual 4.0% local hikes** (**3.37x–6.57x** local revenue) to close the 2074 funding gap. |
| **Case C:** Statutory Tier 2 Voter-Approval Wall | KRS 157.440 & HB 44 | Unilateral school-board taxing authority expires in **Year 6 (2030)**, forcing **11–28 mandatory HB 44 recall elections** (every 1.6–4.0 yrs) plus property-value capitalization drag above a 2.0% effective tax rate. |
| **Case D:** Permissive Tax Ceiling Audit | KRS 160.593 / 160.613 / 160.607 / 160.605 | Remaining 0.5% utility tax (**$43/pupil**) + max 0.5% in-county occupational tax (**$225/pupil**, excluding out-commuters) = **$268/pupil** (**4.8%**, <5% of moderate 2074 deficit). |
| **Case E:** State SEEK Overhaul Counterfactual | KRS 157.360 Overhaul | Closing the 2074 shortfall with **0% local property tax hikes** requires a **+76.4% to +177.2%** state SEEK lift plus CPI indexing. |
| **Case F:** LCHS Single High School Viability | 350-Student Viability Floor | Under status quo, LCHS contracts from 568 to **317 students**, breaching 350 around **2064 (81.1% probability by 2074)** as fixed per-pupil overhead surges from **$5,546 to $9,927/student**. Comprehensive structural reform stabilizes LCHS at **591 students (0.0% breach)**. |

---

## Epistemic Accuracy, Hindcast Validation, and Uncertainty Quantification

Rather than issuing uncalibrated multi-decade confidence claims, this study partitions every output into **three explicit epistemic tiers** and validates medium-horizon predictive accuracy via strict temporal holdout hindcasts (`src/historical_hindcast.py`) across all **1,993 U.S. non-metropolitan counties** (5,000 posterior predictive draws per window, zero leakage from post-cutoff ACS or IRS releases):

| Epistemic Tier | Horizon & Scope | Empirical Accuracy & Uncertainty Partition |
|---|---|---|
| **Tier 1: Exact Mathematical & Accounting Identities** | Base-year raking & dynamical operator | IPF raking $\max L_1 = 8.19 \times 10^{-12} < 10^{-8}$; calibrated spectral radius $\rho = 0.99621$; stationary attainment ceiling $s_{\text{eq}} = 20.0\%$; exact 4-channel Shapley additivity residual $= 1.11 \times 10^{-16}$. |
| **Tier 2: Cohort-Momentum Projections** | 10–25 years (strict out-of-sample hindcast, $N = 1,993$ non-metro counties) | **14-yr holdout (1990–2010 $\rightarrow$ 2024):** MAE = **1.84 pp**, RMSE = **2.14 pp**, bias = `+1.71 pp`, empirical 50/90/95% coverage = **23.8% / 64.8% / 77.7%** (Lewis County error = **`+0.03 pp`**, inside 50%/90%/95% intervals).<br>**24-yr holdout (1980–2000 $\rightarrow$ 2024):** MAE = **2.09 pp**, RMSE = **2.50 pp**, bias = `+1.56 pp`, empirical 50/90/95% coverage = **35.1% / 79.9% / 88.5%** (Lewis County error = **`+0.40 pp`**, inside 50%/90%/95% intervals). |
| **Tier 3: Conditional Dynamical Stress Tests** | 50–200 years (distance from urban parity under stationary sorting) | Reported strictly as **Bayesian posterior predictive credible envelopes (p05, p25, p50, p75, p95)** and **conditional non-convergence probability mass**—never frequentist confidence intervals. Two-layer variance partitioning confirms **Layer 1 survey sampling error** (ACS 5-yr 90% MOE $\pm 1.60$ pp; IRS SOI flow CV 8.5%) drives **100.0%** of variance at $t=0$ (`[13.71%, 16.94%]`) and **16.2%** at $t=10$, while **Layer 2 structural/stochastic transition uncertainty** dominates at $t=50$ (**96.6%**) and $t=100$ (**97.9%**). |

---

## Data Provenance & Offline Parametric Priors

All federal and state sources are audited by `src/data_ingest.py` (`python -m src.data_ingest --live`) and cached deterministically in `data/processed/` alongside `study_warehouse.duckdb` and `data_provenance.json`:

| Data Domain | Federal / State Source & Exact Tables | Target Geography / FIPS / CBSAs | Live Audit Status & Offline Priors |
|---|---|---|---|
| **Population & Education** | U.S. Census Bureau ACS 5-Year API (`B01003`, `B15003`, `S1501`, `B25064`, `B19013`, 2010–2024) | Lewis County (`21135`); AA Hwy corridor (`39061`, `21037`, `21191`, `21023`, `21161`); PUMA `2101100` | Endpoints HTTP 200 reachable; live JSON requires `CENSUS_API_KEY`. Offline Parquet anchored to 2010–2024 ACS endpoints (pop `13,870 -> 13,080`, BA+ `11.8% -> 15.3%`, rent `$751`). |
| **County Migration** | IRS Statistics of Income (SOI) County-to-County Migration (`countyinflow2122.csv`, 2011–2022) | Origin `21135` vs. regional KY/OH destinations & rest-of-U.S. | Live archive verified **HTTP 200 reachable**. Offline Parquet preserves AGI-stratified outflow vs. inflow differentials. |
| **Commuting Shed** | Census LEHD LODES8 Origin-Destination (`ky_od_main_JT00_2021.csv.gz`) | AA Highway corridor counties (`39061` through `21135`) | Live archive verified **HTTP 200 reachable**. Offline Parquet + GeoJSON (`aa_highway_corridor.geojson`) anchor Marchetti gravity calibration ($R^2 = 0.9528$). |
| **Real Wages & RPP** | BEA Regional Price Parities (`MARPP` / `SARPP`) & `CAINC4` | Cincinnati (`17140`), Lexington (`30460`), Huntington-Ashland (`26580`), Columbus (`18140`), Lewis (`21135`) | Deterministic RPP-adjusted BA vs. non-BA wage and rent arbitrage table cached in `bea_rpp_wages.parquet`. |
| **Mortality Life Tables** | CDC WONDER / NCHS Rural Appalachian Kentucky Mortality | State `21` rural Appalachian strata (ages 0–90, male/female) | Offline Gompertz-Makeham parametric prior calibrated to rural Appalachian KY life expectancy (Male $e_0 \approx 70.8$, Female $e_0 \approx 76.4$). |
| **Public School Finance** | Kentucky Department of Education (KDE) SEEK Final Calculation Reports (FY2010–FY2025) | Lewis County Public Schools (`KRS 157.360`, `HB 44 KRS 132.017`) | Exact statutory parameters ($4,326 base, $0.30/$100 effort, 17.5% Tier 1 @ 150% state avg, 30% Tier 2 cap, 4% recall threshold) in `config/study_parameters.yaml`. |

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

| Out-of-Sample Hindcast & Coverage Calibration | Statutory Local Tax Limits & LCHS Viability |
|:---:|:---:|
| ![Figure 7](figures/fig7_historical_hindcast_calibration.png) | ![Figure 8](figures/fig8_local_tax_limits_and_lchs_viability.png) |

---

## Reproduction Instructions

Designed for reproducible execution on a **Lenovo Legion 5i Pro** (Intel i7-12700HX, 32 GB DDR5, NVIDIA RTX 3070 Ti, Windows 11 / Linux) using Python 3.12:

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Optional: supply CENSUS_API_KEY to refresh live ACS tables (B01003, B15003, S1501)
$env:CENSUS_API_KEY = "your_key_here"
python -m src.data_ingest --live

# 3. Run the full deterministic simulation, figure generation, manuscript build, and test suite
make all
pytest tests/test_invariants.py
```

Optional PyTorch CUDA acceleration (`pip install torch`) is automatically detected by `src/impossibility_and_control.py` when available.

---

## Citation & License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for BibTeX / APA citation metadata.
