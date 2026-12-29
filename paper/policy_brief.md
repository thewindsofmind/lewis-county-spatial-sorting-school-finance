# Executive Policy Brief: Lewis County, Kentucky

**Study:** Conditional Non-Reachability of Urban Educational Parity and Metropolitan Commuting Integration in Outer-Ring Rural Counties: A Coupled Demographic, School-Finance, and Spatial-Sorting Simulation of Lewis County, Kentucky  
**Target Jurisdiction:** Lewis County, Kentucky (FIPS 21135) | **Base Year:** 2024

## Core Verdict
1. **Urban Educational Parity (Floor A: 57.7% BA+) Is Conditionally Non-Reachable:** Under Lewis County's coupled demographic, Roy-Borjas spatial sorting, and Kentucky SEEK fiscal dynamics, the county's forward-invariant stationary attainment ceiling is **20.0% BA+** (13.04 expected years of schooling). Across **25,000 regime-switching Bayesian Monte Carlo trajectories**, the 200-year non-convergence probability mass is **100.00%** for Floor A and **100.00%** for mid-size metros (Floor C).
2. **Minimum-Impulse Scale:** Reaching Floor A within 50 years requires a sustained net inflow of **640 BA+ adults every year** (7.0% of the 2024 adult base per year, or **$z = +7.2\sigma$** above the 1970–2024 non-metro U.S. county distribution).
3. **Cincinnati Commuting-Shed Integration Is Century-Scale:** Along the AA Highway (KY-9 / KY-57), Tollesboro (64.4 mi from I-275) and Vanceburg (81.5 mi) sit past the Marchetti 45–60 minute daily commuting barrier with zero Ohio River bridges. Under baseline Cincinnati expansion (2.35 mi/decade), Tollesboro crosses the OMB 25% core-commuting threshold in **2162**, and Vanceburg in **post-2224**.
4. **What *Is* Reachable — Rural Upper-Decile Convergence (Floor D: 30.8% BA+):** A coordinated state-and-local package combining SEEK rural equalization, vocational/associate-degree retention, western KY-9 broadband/remote-worker incentives, and regional industrial anchoring can break the school-closure doom loop and propel Lewis County toward the **90th percentile of non-metropolitan U.S. counties (Floor D)**.

## Dual Finding: Why Kentucky SEEK & House Bill 44 Reform Remains Indispensable
> **Key Structural Distinction:** In the exact 4-channel Shapley decomposition, Kentucky SEEK and House Bill 44 reform accounts for **2.1%** (+1.31 pp) of the 50-year adult BA+ parity gap relative to two-sided Roy-Borjas wage-to-rent sorting (66.3%). **However**, in the endogenous school-finance module (`src/seek_fiscal_loop.py`), enacting CPI-indexed SEEK funding with a rural equalization floor **completely eliminates the projected 2074 school funding deficit (from 57.2% down to 0.0%)** and **slashes facility consolidation hazard from 1.00 to 0.10**. Policymakers must avoid the false conclusion that school-finance reform does not matter: it is the decisive lever that prevents recurring school closures and preserves local family stability, even though breaking the adult BA+ parity ceiling also requires addressing regional wage premiums and spatial connectivity.

## Causal Decomposition (Exact 4-Channel Shapley Values, 50-Year Horizon)
- **Roy-Borjas Real Wage-to-Rent Sorting:** +41.07 pp (66.3% of lift)
- **Native Youth Educational Completion (Ages 14–22):** +4.12 pp (6.7% of lift)
- **AA Highway Distance & Unbridged River Barrier:** +15.47 pp (25.0% of lift)
- **Kentucky SEEK & HB 44 Fiscal Trap:** +1.31 pp (2.1% of lift)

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

## Actionable Policy Priorities
1. **Enact a Kentucky SEEK Rural Equalization Floor & CPI Indexing:** Halt the 1.2%/yr real erosion of the SEEK base guarantee and add a rural sparsity/equalization tier immune to HB 44 recall gridlock, eliminating facility consolidation risk and retaining degreed families.
2. **Optimize for Expected Years of Schooling (EYS) & Associate/Technical Credentials:** Rather than chasing unattainable 4-year urban parity, target technical/associate pathways aligned with regional manufacturing, healthcare, and trades to raise labor force participation (48.3%) and median household income.
3. **Target Western KY-9 (Tollesboro Corridor) for Hybrid & Remote-Worker Amenity Spillover:** Recognize that low rural rents ($751/mo) plus gigabit broadband can attract selective hybrid workers even while daily 5-day Cincinnati commuting remains blocked by Marchetti travel times.
4. **Coordinate Regional Infrastructure & Industrial Anchoring:** Historical 1970–2024 evidence across 3,143 U.S. counties proves that outer-ring (60–90 mi) breakouts occur only with discrete infrastructure (e.g., river bridges) or large regional employment anchors (e.g., Toyota-scale or university/defense hubs).
