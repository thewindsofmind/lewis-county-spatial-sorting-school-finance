# Executive Policy Brief: Lewis County, Kentucky

**Study:** Spatial Skill Sorting, School-Finance Equilibrium, and Commuting-Shed Dynamics in Outer-Ring Rural Counties: A Policy Simulation of Lewis County, Kentucky  
**Target Jurisdiction:** Lewis County, Kentucky (FIPS 21135) | **Base Year:** 2024

## Applied-Workforce Scope & Comparative Framing
> Rural counties sustain vital agricultural, skilled-trades, forestry, healthcare, and industrial-technician workforces whose economic and civic value is not captured by four-year college degree shares. This study evaluates urban bachelor's-degree thresholds strictly as comparative spatial benchmarks to quantify net credential export and two-sided wage-to-rent sorting, while focusing policy recommendations on school-finance stability (Kentucky SEEK and HB 44 reform), technical and associate career pathways, and regional connectivity.

## Core Verdict
1. **Stationary Spatial Equilibrium & Structural Divergence (Floor A: 57.7% BA+):** Under Lewis County's calibrated demographic operator ($\rho = 0.99621$), two-sided wage-to-rent sorting and net credential export anchor the county's forward-invariant stationary spatial equilibrium at **20.0% BA+** (13.04 EYS). Across **25,000 regime-switching Bayesian Monte Carlo trajectories**, the 200-year conditional non-convergence probability mass is **100.00%** for Floor A and **100.00%** for mid-size metros (Floor C).
2. **Minimum-Impulse Scale:** Reaching Floor A within 50 years requires a sustained net inflow of **640 BA+ adults every year** (7.0% of the 2024 adult base per year, or **$z = +7.2\sigma$** above 1970–2024 non-metro U.S. county history).
3. **Cincinnati Commuting-Shed Integration Is Century-Scale:** Along the AA Highway (KY-9 / KY-57), Tollesboro (64.4 mi from I-275) crosses OMB 25% core commuting in **2162**, and Vanceburg (81.5 mi) in **post-2224**.
4. **What *Is* Reachable — Rural Upper-Decile Convergence (Floor D: 30.8% BA+):** A coordinated package combining SEEK rural equalization, vocational/associate retention, western KY-9 broadband/remote-worker incentives, regional transit/bridge connectivity, and industrial anchoring lifts Lewis County to **40.6% BA+ (14.01 EYS)** by 2074 while eliminating the school funding deficit.

## Dual Finding: Why Kentucky SEEK & House Bill 44 Reform Remains Indispensable
> **Key Structural Distinction:** In the exact 4-channel Shapley decomposition, Kentucky SEEK and House Bill 44 reform accounts for **2.1%** (+1.31 pp) of the 50-year adult BA+ parity gap relative to two-sided Roy-Borjas wage-to-rent sorting (66.3%). **However**, in the endogenous school-finance module (`src/seek_fiscal_loop.py`), enacting CPI-indexed SEEK funding with a rural equalization floor **completely eliminates the projected 2074 school funding deficit (57.2% $\rightarrow$ 0.0%)** and **slashes facility consolidation hazard from 1.00 to 0.10**.

## Epistemic Accuracy, Hindcast Validation, and Uncertainty Quantification
All findings are organized into three explicit epistemic tiers rather than uncalibrated multi-decade confidence claims:

| Epistemic Tier | Scope & Horizon | Empirical Verification / Uncertainty Layer |
|---|---|---|
| **Tier 1: Exact Mathematical & Accounting Identities** | Base-year raking & operator structure | IPF $\max L_1 = 8.19e-12$; baseline $\rho = 0.99621$; stationary ceiling $s_{\text{eq}} = 20.0\%$; Shapley residual $= 1.11e-16$. |
| **Tier 2: Cohort-Momentum Projections & Split-Conformal Calibration** | 10–25 years (strict out-of-sample hindcast across $N=1,993$ non-metro counties) | **Raw 14-yr (1990–2010 $\rightarrow$ 2024):** MAE = 1.84 pp, bias = `+1.71 pp`, Cov90 = 64.8%. **OOF Split-Conformal 14-yr:** MAE = **1.02 pp**, Cov50/90/95 = **50.1% / 89.9% / 95.0%** (Cross-Window Cov90 = **89.6%**; Lewis 90% PI `[11.6%, 15.7%]`). **OOF Split-Conformal 24-yr:** MAE = **1.56 pp** (vs. raw 2.09 pp), Cov90 = **90.2%**. Removing the +1.56 to +1.71 pp upward drift reinforces that rural college-degree attainment grows more slowly than uncalibrated sorting models project. |
| **Tier 3: Conditional Dynamical Stress Tests** | 50–200 years (distance from urban parity under stationary sorting) | Reported strictly as Bayesian posterior predictive credible envelopes (p05–p95) and conditional non-convergence probability mass—never frequentist confidence levels. Layer 1 survey sampling error (ACS 90% MOE $\pm 1.60$ pp; IRS CV 8.5%) represents 100.0% of variance at $t=0$ and 16.2% at $t=10$, while Layer 2 structural transition uncertainty dominates at $t=50$ (96.6%) and $t=100$ (97.9%). |

## Statutory Local Tax Limits & Single High School Viability (Cases A–F)
Grounded in FY 2026–2027 Kentucky statutes ($4,636 SEEK base; Lewis County $7,294/pupil state SEEK [75.4%], $2,383/pupil local [24.6%], $9,677/pupil total on 51.2¢ real estate rate; 1,942 district students; 568 LCHS grades 9–12 students vs. 350-student viability floor), six explicit fiscal cases demonstrate why incremental local tax tweaks cannot stabilize rural school finance or preserve Lewis County's sole remaining high school:

| Fiscal Case | Statutory Anchor | Quantitative Outcome (2024–2074) |
|---|---|---|
| **Case A:** Unilateral 4% Hikes Under Inflation | KRS 160.470 | Year-1 total budget lift = **0.98%**, failing to cover 2.5%–3.7% operating inflation; real revenue falls to **$5,265/pupil** by 2074. |
| **Case B:** Pure Real-Dollar Compounding | CPI-Indexed SEEK + 4% Local | Requires **31–48 uninterrupted annual 4.0% local hikes** (3.37x–6.57x local tax revenue). |
| **Case C:** Statutory Tier 2 Voter-Approval Wall | KRS 157.440 & HB 44 | Unilateral board authority expires in **Year 6 (2030)**, forcing **11–28 HB 44 recall elections** (every 1.6–4.0 yrs) plus property-value capitalization drag above a 2.0% tax rate. |
| **Case D:** Permissive Tax Ceiling Audit | KRS 160.593 / 160.613 / 160.607 / 160.605 | Remaining 0.5% utility tax (**$43/pupil**) + max 0.5% in-county occupational tax (**$225/pupil**, excluding out-commuters) = **$268/pupil** (**4.8%**, <5% of 2074 deficit). |
| **Case E:** State SEEK Overhaul Counterfactual | KRS 157.360 Overhaul | Closing the 2074 deficit with **0% local tax hikes** requires a **+76.4% to +177.2%** state SEEK lift plus CPI indexing. |
| **Case F:** LCHS Single High School Viability | 350-Student Viability Floor | Under status quo, LCHS contracts from 568 to **317 students**, breaching 350 around **2064 (81.1% prob.)** as fixed overhead jumps from $5,546 to $9,927/student. Structural reform stabilizes LCHS at **591 students (0.0% breach)**. |

## Structured Public-Policy Comparison Matrix (2074 Horizon)

| Policy Lever | 2074 BA+ | 50-Yr Gain | 2074 EYS | 2074 SEEK Gap | Reaches Floor D | Reaches Floor A |
|---|---:|---:|---:|---:|:---:|:---:|
| Baseline (Status Quo) | 14.7% | -0.62 pp | 12.81 yrs | 57.2% | No | No |
| 1. State SEEK Formula Reform & Rural Equalization Floor | 16.1% | +0.77 pp | 12.88 yrs | 0.0% | No | No |
| 2. Local Vocational & Associate-Degree Retention Pathway | 16.4% | +1.10 pp | 12.89 yrs | 57.2% | No | No |
| 3. Western KY-9 Broadband & Remote-Worker Corridor Incentives | 23.0% | +7.72 pp | 13.20 yrs | 57.2% | No | No |
| 4. Ohio River Bridge & Regional Transit Connectivity | 25.8% | +10.53 pp | 13.33 yrs | 57.1% | No | No |
| 5. Regional Industrial Anchor Placement (Mid-Scale) | 26.0% | +10.68 pp | 13.34 yrs | 56.7% | No | No |
| 6. Combined Feasible Policy Package (Levers 1-5) | 40.6% | +25.29 pp | 14.01 yrs | 0.0% | Yes | No |
