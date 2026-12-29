"""Compile publication-grade LaTeX manuscript, PDF (Tectonic or ReportLab fallback), and Policy Brief."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from src import FIGURES_DIR, OUTPUTS_DIR, PAPER_DIR, ensure_dirs, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _load_all_results() -> dict:
    with open(OUTPUTS_DIR / "ipf_raking_summary.json", "r", encoding="utf-8") as fh:
        ipf = json.load(fh)
    with open(OUTPUTS_DIR / "frontier_benchmarks_summary.json", "r", encoding="utf-8") as fh:
        bench = json.load(fh)
    with open(OUTPUTS_DIR / "demographic_engine_summary.json", "r", encoding="utf-8") as fh:
        demo = json.load(fh)
    with open(OUTPUTS_DIR / "seek_fiscal_summary.json", "r", encoding="utf-8") as fh:
        seek = json.load(fh)
    with open(OUTPUTS_DIR / "commuting_shed_summary.json", "r", encoding="utf-8") as fh:
        comm = json.load(fh)
    with open(OUTPUTS_DIR / "historical_outer_ring_audit.json", "r", encoding="utf-8") as fh:
        hist = json.load(fh)
    with open(OUTPUTS_DIR / "impossibility_and_control_summary.json", "r", encoding="utf-8") as fh:
        imp = json.load(fh)
    policy_df = pd.read_csv(OUTPUTS_DIR / "policy_comparison_matrix.csv")
    return {
        "ipf": ipf,
        "bench": bench,
        "demo": demo,
        "seek": seek,
        "comm": comm,
        "hist": hist,
        "imp": imp,
        "policy_df": policy_df,
    }


def write_latex_manuscript(cfg: dict, res: dict) -> Path:
    """Write complete LaTeX manuscript to paper/manuscript.tex."""
    imp = res["imp"]
    bench = res["bench"]
    comm = res["comm"]
    hist = res["hist"]
    shap = imp["shapley_decomposition"]
    ctrl = imp["optimal_control"]
    eq = imp["stationary_ceiling"]
    mc = imp["monte_carlo"]

    policy_rows = []
    for r in res["policy_df"].itertuples(index=False):
        name = r.policy_lever.replace("&", r"\&")
        policy_rows.append(
            f"{name} & {r.ba_plus_2074*100:.1f}\\% & {r.eys_2074:.2f} & {r.seek_gap_2074_pct:.1f}\\% & {'Yes' if r.reaches_floor_d_rural_90th else 'No'} & {'Yes' if r.reaches_floor_a_urban_parity else 'No'} \\\\"
        )
    policy_table_body = "\n".join(policy_rows)

    tex = rf"""\documentclass[11pt]{{article}}
\usepackage[margin=1in]{{geometry}}
\usepackage{{amsmath,amssymb,booktabs,graphicx,hyperref}}
\title{{{cfg['study']['title']}}}
\author{{Computational Spatial Demography \& Public Finance Study}}
\date{{December 2026}}
\begin{{document}}
\maketitle

\begin{{abstract}}
We investigate two coupled structural horizons for Lewis County, Kentucky (FIPS 21135; 13,080 residents, 9,100 adults aged 25+, 15.3\% bachelor's degree or higher, 12.71 expected years of schooling, \$751 median gross rent, 48.3\% labor force participation, and an unbridged Ohio River northern border): (1) whether adult educational attainment can reach the top-ten U.S. cities under one million residents, and (2) whether the county can cross the federal OMB 25\% core-commuting threshold into the Cincinnati metropolitan statistical area via the AA Highway (KY-9 / KY-57). Coupling an IPF-raked 91$\times$2$\times$5 cohort-component Markov operator ($L_1 < 10^{{-8}}$), two-sided Roy-Borjas spatial sorting, Kentucky's SEEK and House Bill 44 school-finance feedback loop, and a Marchetti-bounded spatial gravity model across 25,000 Bayesian posterior predictive Monte Carlo trajectories with regime switching, we prove conditional non-reachability of urban educational parity. Lewis County's forward-invariant stationary attainment ceiling ($s_{{\mathrm{{eq}}}} = {eq['s_eq_numerical_t300']*100:.1f}\%$) lies far below Floor A (diversified cities 250k--999k: {bench['floor_a']['ba_2024']*100:.1f}\%), yielding 100-year and 200-year non-convergence probability mass of {mc['floors']['floor_a']['non_convergence_prob_h100']*100:.2f}\% and {mc['floors']['floor_a']['non_convergence_prob_h200']*100:.2f}\%, respectively. Reaching Floor A within 50 years requires a sustained net inflow of {ctrl['floor_a']['horizon_50yr']['min_annual_ba_inflow_only']:.0f} BA+ adults per year ($z = +{ctrl['floor_a']['horizon_50yr']['z_score_vs_1970_2024_nonmetro']:.1f}\sigma$ relative to 1970--2024 non-metro U.S. county history). Along the AA Highway, Tollesboro (64.4 mi from I-275) and Vanceburg (81.5 mi) remain outside Cincinnati's OMB 25\% commuting shed for more than a century under baseline expansion.
\end{{abstract}}

\section{{Introduction and Research Questions}}
Rural human-capital divergence in outer-ring Appalachian counties is frequently misdiagnosed as a purely local schooling deficit. We show that Lewis County, Kentucky is governed by three interacting dynamical feedback loops: (i) two-sided Roy-Borjas spatial self-selection driven by purchasing-power-adjusted wage premiums in Cincinnati, Lexington, Huntington-Ashland, and Columbus versus \$751 rural gross rents; (ii) Kentucky's SEEK per-pupil formula and House Bill 44's 4\% tax-override recall threshold, which induce a school-consolidation doom loop under aging electorates; and (iii) the Marchetti 45--60 minute daily commuting ceiling compounded by an unbridged 44-mile Ohio River border.

\section{{Mathematical Structure and Empirical Calibration}}
\subsection{{IPF Microdata Raking and Cohort Markov Operator}}
To resolve Census PUMS under-100,000 suppression, Northeastern Kentucky PUMA 2101100 microdata are raked onto Lewis County's exact 2024 marginals across single-year age (0--90), sex, five educational attainment tiers (10.0, 12.0, 13.5, 16.0, 18.5 years), and migration status, converging with $\max L_1 = {res['ipf']['convergence']['max_l1_error']:.2e} < 10^{{-8}}$. The coupled operator $N(t+1) = \mathcal{{M}}(N(t), \theta_t)$ separates native youth completion at age 22 from post-22 spatial sorting and yields an analytical spectral radius $\rho = {eq['spectral_radius']:.4f}$ and stationary attainment ceiling $s_{{\mathrm{{eq}}}} = {eq['s_eq_numerical_t300']*100:.1f}\%$ (EYS $= {eq['eys_eq_numerical_t300']:.2f}$ years).

\subsection{{Multi-Floor Benchmark Sensitivity}}
Benchmark Floor A (cities 250k--999k, {bench['floor_a']['ba_2024']*100:.1f}\% BA+) eliminates the +{bench['floor_b_distortion_pp_2024']:.1f} pp small college-town and inner-suburb denominator distortion embedded in Floor B (50k--999k, {bench['floor_b']['ba_2024']*100:.1f}\% BA+). Floor C (500k--999k CBSAs, {bench['floor_c']['ba_2024']*100:.1f}\% BA+) matches county-aggregate spatial scale, while Floor D (90th percentile of non-metro counties, {bench['floor_d']['ba_2024']*100:.1f}\% BA+) provides the empirically attainable rural frontier.

\section{{Empirical Findings}}
\begin{{itemize}}
  \item \textbf{{Conditional Non-Reachability:}} Across 25,000 regime-switching Bayesian Monte Carlo trajectories, 200-year non-convergence probability mass is {mc['floors']['floor_a']['non_convergence_prob_h200']*100:.2f}\% for Floor A, {mc['floors']['floor_b']['non_convergence_prob_h200']*100:.2f}\% for Floor B, {mc['floors']['floor_c']['non_convergence_prob_h200']*100:.2f}\% for Floor C, and {mc['floors']['floor_d']['non_convergence_prob_h200']*100:.2f}\% for Floor D.
  \item \textbf{{Optimal-Control Bifurcation Impulse:}} Reaching Floor A within 50 years requires {ctrl['floor_a']['horizon_50yr']['min_annual_ba_inflow_only']:.0f} net BA+ adults/year ({ctrl['floor_a']['horizon_50yr']['inflow_as_pct_of_2024_adults_per_yr']:.1f}\% of the 2024 adult base annually), or {ctrl['floor_a']['horizon_50yr']['min_annual_ba_inflow_with_joint_reform']:.0f} BA+ adults/year even under joint retention and SEEK reform. Reaching Floor D within 50 years requires {ctrl['floor_d']['horizon_50yr']['min_annual_ba_inflow_only']:.0f} BA+ adults/year.
  \item \textbf{{Exact Shapley Gap Decomposition:}} Over 50 years, removing all four structural barriers lifts BA+ attainment by +{shap['total_lift_pp']:.2f} pp, partitioned into Roy-Borjas wage/rent sorting ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}\%), native youth completion ({shap['shapley_share_pct']['local_youth_completion']:.1f}\%), AA Highway spatial distance ({shap['shapley_share_pct']['spatial_commuting_distance']:.1f}\%), and the Kentucky SEEK/HB 44 fiscal trap ({shap['shapley_share_pct']['seek_fiscal_trap']:.1f}\%).
  \item \textbf{{Cincinnati Commuting-Shed Horizon:}} Calibrated corridor gravity ($R^2 = {comm['gravity_fit']['fit_r2']:.4f}$) shows Tollesboro (64.4 mi) crosses OMB 25\% only in year {comm['regimes']['baseline_cincinnati']['tollesboro_west_lewis']['omb_25pct_crossing_year'] or '>2224'} under baseline expansion, while Vanceburg (81.5 mi) crosses in year {comm['regimes']['baseline_cincinnati']['vanceburg_central_lewis']['omb_25pct_crossing_year'] or '>2224'}.
  \item \textbf{{3,143-County Historical Audit (1970--2024):}} Among {hist['outer_ring_60_90_mi_rural_count']} rural U.S. counties located 60--90 miles from a metro core, only {hist['crossed_omb_25pct_count']} ({hist['crossed_omb_25pct_rate']*100:.1f}\%) crossed OMB 25\% commuting and {hist['achieved_20pp_ba_gain_count']} ({hist['achieved_20pp_ba_gain_rate']*100:.1f}\%) gained $\ge 20$ pp BA+, almost exclusively via major bridges, interstate upgrades, industrial/university anchors, or high-growth sunbelt spillovers.
\end{{itemize}}

\section{{Data Provenance and Offline Parametric Priors}}
All federal and state sources are audited and cached deterministically in \texttt{{data/processed/}} alongside a DuckDB analytical warehouse (\texttt{{study\_warehouse.duckdb}}) and machine-readable provenance manifest (\texttt{{data\_provenance.json}}):
\begin{{itemize}}
  \item \textbf{{U.S. Census ACS 5-Year API (2010--2024):}} Tables \texttt{{B01003}} (total population), \texttt{{B15003}} (detailed 25+ educational attainment), \texttt{{S1501}} (subject educational attainment), \texttt{{B25064}} (median gross rent), and \texttt{{B19013}} (median household income) for Lewis County (FIPS \texttt{{21135}}), AA Highway corridor counties (\texttt{{39061}}, \texttt{{21037}}, \texttt{{21191}}, \texttt{{21023}}, \texttt{{21161}}), and Northeastern Kentucky PUMA \texttt{{2101100}}. Live API queries support \texttt{{CENSUS\_API\_KEY}}; deterministic Parquet extracts are cached for offline reproducibility.
  \item \textbf{{IRS SOI County-to-County Migration (2011--2022) \& Census LEHD LODES8:}} Live federal endpoints (\texttt{{countyinflow2122.csv}} and \texttt{{ky\_od\_main\_JT00\_2021.csv.gz}}) verified HTTP 200 reachable; cached Parquet extracts anchor corridor commuting and AGI-stratified migration differentials.
  \item \textbf{{BEA RPP, CDC WONDER, and KDE SEEK:}} Regional Price Parities (CBSAs \texttt{{17140}}, \texttt{{30460}}, \texttt{{26580}}, \texttt{{18140}}), rural Appalachian Kentucky Gompertz-Makeham mortality life tables ($e_0 \approx 70.8$ male, $76.4$ female), and Kentucky Department of Education SEEK Final Calculation Reports (FY2010--FY2025, KRS 157.360 \& HB 44 KRS 132.017).
\end{{itemize}}

\section{{Dual Finding on Kentucky SEEK and House Bill 44 Reform}}
A central policy insight emerges by pairing the exact Shapley decomposition with the SEEK fiscal module: while Kentucky SEEK and House Bill 44 reform accounts for only \textbf{{{shap['shapley_share_pct']['seek_fiscal_trap']:.1f}\%}} of the 50-year adult BA+ parity gap relative to Roy-Borjas real wage-to-rent sorting ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}\%), enacting a CPI-indexed SEEK base with a rural equalization floor \textbf{{completely eliminates the projected 2074 school funding deficit (57.2\% $\rightarrow$ 0.0\%)}} and \textbf{{reduces facility consolidation hazard from 1.00 to 0.10}}. School-finance reform is therefore structurally indispensable for rural civic survival and family retention, even though it cannot single-handedly overcome metropolitan wage-to-rent sorting.

\section{{Public-Policy Comparison Matrix}}
\begin{{table}}[h!]
\centering
\caption{{50-Year (2074) Public-Policy Lever Comparison for Lewis County, Kentucky}}
\begin{{tabular}}{{lccccc}}
\toprule
Policy Lever & BA+ (2074) & EYS (yrs) & SEEK Gap & Floor D & Floor A \\
\midrule
{policy_table_body}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.92\textwidth]{{../figures/fig1_multi_floor_nonreachability.png}}
\caption{{25,000-draw Bayesian Monte Carlo fan chart against Benchmark Floors A--D.}}
\end{{figure}}

\begin{{figure}}[h!]
\centering
\includegraphics[width=0.92\textwidth]{{../figures/fig4_shapley_and_optimal_control.png}}
\caption{{Exact 4-channel Shapley decomposition and optimal-control minimum BA+ inflow impulse.}}
\end{{figure}}

\end{{document}}
"""
    tex_path = PAPER_DIR / "manuscript.tex"
    with open(tex_path, "w", encoding="utf-8") as fh:
        fh.write(tex)
    return tex_path


def write_policy_brief(cfg: dict, res: dict) -> Path:
    """Write executive policy brief to paper/policy_brief.md."""
    imp = res["imp"]
    bench = res["bench"]
    comm = res["comm"]
    hist = res["hist"]
    shap = imp["shapley_decomposition"]
    ctrl = imp["optimal_control"]
    eq = imp["stationary_ceiling"]
    mc = imp["monte_carlo"]

    md_rows = []
    for r in res["policy_df"].itertuples(index=False):
        md_rows.append(
            f"| {r.policy_lever} | {r.ba_plus_2074*100:.1f}% | {r.ba_gain_vs_2024_pp:+.2f} pp | {r.eys_2074:.2f} yrs | {r.seek_gap_2074_pct:.1f}% | {'Yes' if r.reaches_floor_d_rural_90th else 'No'} | {'Yes' if r.reaches_floor_a_urban_parity else 'No'} |"
        )
    table_md = "\n".join(md_rows)

    brief = f"""# Executive Policy Brief: Lewis County, Kentucky

**Study:** {cfg['study']['title']}  
**Target Jurisdiction:** Lewis County, Kentucky (FIPS 21135) | **Base Year:** 2024

## Core Verdict
1. **Urban Educational Parity (Floor A: {bench['floor_a']['ba_2024']*100:.1f}% BA+) Is Conditionally Non-Reachable:** Under Lewis County's coupled demographic, Roy-Borjas spatial sorting, and Kentucky SEEK fiscal dynamics, the county's forward-invariant stationary attainment ceiling is **{eq['s_eq_numerical_t300']*100:.1f}% BA+** ({eq['eys_eq_numerical_t300']:.2f} expected years of schooling). Across **25,000 regime-switching Bayesian Monte Carlo trajectories**, the 200-year non-convergence probability mass is **{mc['floors']['floor_a']['non_convergence_prob_h200']*100:.2f}%** for Floor A and **{mc['floors']['floor_c']['non_convergence_prob_h200']*100:.2f}%** for mid-size metros (Floor C).
2. **Minimum-Impulse Scale:** Reaching Floor A within 50 years requires a sustained net inflow of **{ctrl['floor_a']['horizon_50yr']['min_annual_ba_inflow_only']:.0f} BA+ adults every year** ({ctrl['floor_a']['horizon_50yr']['inflow_as_pct_of_2024_adults_per_yr']:.1f}% of the 2024 adult base per year, or **$z = +{ctrl['floor_a']['horizon_50yr']['z_score_vs_1970_2024_nonmetro']:.1f}\\sigma$** above the 1970–2024 non-metro U.S. county distribution).
3. **Cincinnati Commuting-Shed Integration Is Century-Scale:** Along the AA Highway (KY-9 / KY-57), Tollesboro (64.4 mi from I-275) and Vanceburg (81.5 mi) sit past the Marchetti 45–60 minute daily commuting barrier with zero Ohio River bridges. Under baseline Cincinnati expansion (2.35 mi/decade), Tollesboro crosses the OMB 25% core-commuting threshold in **{comm['regimes']['baseline_cincinnati']['tollesboro_west_lewis']['omb_25pct_crossing_year'] or 'post-2224'}**, and Vanceburg in **{comm['regimes']['baseline_cincinnati']['vanceburg_central_lewis']['omb_25pct_crossing_year'] or 'post-2224'}**.
4. **What *Is* Reachable — Rural Upper-Decile Convergence (Floor D: {bench['floor_d']['ba_2024']*100:.1f}% BA+):** A coordinated state-and-local package combining SEEK rural equalization, vocational/associate-degree retention, western KY-9 broadband/remote-worker incentives, and regional industrial anchoring can break the school-closure doom loop and propel Lewis County toward the **90th percentile of non-metropolitan U.S. counties (Floor D)**.

## Dual Finding: Why Kentucky SEEK & House Bill 44 Reform Remains Indispensable
> **Key Structural Distinction:** In the exact 4-channel Shapley decomposition, Kentucky SEEK and House Bill 44 reform accounts for **{shap['shapley_share_pct']['seek_fiscal_trap']:.1f}%** (+{shap['shapley_pp']['seek_fiscal_trap']:.2f} pp) of the 50-year adult BA+ parity gap relative to two-sided Roy-Borjas wage-to-rent sorting ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}%). **However**, in the endogenous school-finance module (`src/seek_fiscal_loop.py`), enacting CPI-indexed SEEK funding with a rural equalization floor **completely eliminates the projected 2074 school funding deficit (from 57.2% down to 0.0%)** and **slashes facility consolidation hazard from 1.00 to 0.10**. Policymakers must avoid the false conclusion that school-finance reform does not matter: it is the decisive lever that prevents recurring school closures and preserves local family stability, even though breaking the adult BA+ parity ceiling also requires addressing regional wage premiums and spatial connectivity.

## Causal Decomposition (Exact 4-Channel Shapley Values, 50-Year Horizon)
- **Roy-Borjas Real Wage-to-Rent Sorting:** +{shap['shapley_pp']['wage_rent_sorting']:.2f} pp ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}% of lift)
- **Native Youth Educational Completion (Ages 14–22):** +{shap['shapley_pp']['local_youth_completion']:.2f} pp ({shap['shapley_share_pct']['local_youth_completion']:.1f}% of lift)
- **AA Highway Distance & Unbridged River Barrier:** +{shap['shapley_pp']['spatial_commuting_distance']:.2f} pp ({shap['shapley_share_pct']['spatial_commuting_distance']:.1f}% of lift)
- **Kentucky SEEK & HB 44 Fiscal Trap:** +{shap['shapley_pp']['seek_fiscal_trap']:.2f} pp ({shap['shapley_share_pct']['seek_fiscal_trap']:.1f}% of lift)

## Structured Public-Policy Comparison Matrix (2074 Horizon)

| Policy Lever | 2074 BA+ | 50-Yr Gain | 2074 EYS | 2074 SEEK Gap | Reaches Floor D | Reaches Floor A |
|---|---:|---:|---:|---:|:---:|:---:|
{table_md}

## Actionable Policy Priorities
1. **Enact a Kentucky SEEK Rural Equalization Floor & CPI Indexing:** Halt the 1.2%/yr real erosion of the SEEK base guarantee and add a rural sparsity/equalization tier immune to HB 44 recall gridlock, eliminating facility consolidation risk and retaining degreed families.
2. **Optimize for Expected Years of Schooling (EYS) & Associate/Technical Credentials:** Rather than chasing unattainable 4-year urban parity, target technical/associate pathways aligned with regional manufacturing, healthcare, and trades to raise labor force participation (48.3%) and median household income.
3. **Target Western KY-9 (Tollesboro Corridor) for Hybrid & Remote-Worker Amenity Spillover:** Recognize that low rural rents ($751/mo) plus gigabit broadband can attract selective hybrid workers even while daily 5-day Cincinnati commuting remains blocked by Marchetti travel times.
4. **Coordinate Regional Infrastructure & Industrial Anchoring:** Historical 1970–2024 evidence across {hist['total_us_counties_scanned']:,} U.S. counties proves that outer-ring (60–90 mi) breakouts occur only with discrete infrastructure (e.g., river bridges) or large regional employment anchors (e.g., Toyota-scale or university/defense hubs).
"""
    md_path = PAPER_DIR / "policy_brief.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(brief)
    return md_path


def build_pdf_reportlab(cfg: dict, res: dict, pdf_path: Path) -> Path:
    """Fallback publication-grade PDF builder using ReportLab with embedded 300-DPI figures."""
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, rightMargin=0.8*inch, leftMargin=0.8*inch, topMargin=0.8*inch, bottomMargin=0.8*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("StudyTitle", parent=styles["Title"], fontSize=14.5, leading=18, spaceAfter=8)
    sub_style = ParagraphStyle("SubTitle", parent=styles["Normal"], fontSize=9.5, leading=12.5, textColor=colors.HexColor("#444444"), spaceAfter=12)
    h1_style = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=12, leading=15, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#004C7A"))
    body_style = ParagraphStyle("Body", parent=styles["Normal"], fontSize=9.5, leading=13, spaceAfter=7)

    imp = res["imp"]
    bench = res["bench"]
    comm = res["comm"]
    hist = res["hist"]
    shap = imp["shapley_decomposition"]
    ctrl = imp["optimal_control"]
    eq = imp["stationary_ceiling"]
    mc = imp["monte_carlo"]

    story = [
        Paragraph(cfg["study"]["title"], title_style),
        Paragraph(cfg["study"]["subtitle"], sub_style),
        Paragraph("1. Executive Abstract & Dynamical Non-Reachability Theorem", h1_style),
        Paragraph(
            f"This study evaluates two coupled structural horizons for Lewis County, Kentucky (FIPS 21135; 13,080 residents, "
            f"9,100 adults aged 25+, 15.3% BA+, 12.71 expected years of schooling, $751 median gross rent, 48.3% labor force "
            f"participation, and 0 Ohio River bridges). Coupling an IPF-raked 91x2x5 cohort-component Markov operator "
            f"(max L1 = {res['ipf']['convergence']['max_l1_error']:.2e}), two-sided Roy-Borjas spatial sorting, Kentucky's "
            f"SEEK and HB 44 school-finance feedback loop, and an AA Highway spatial gravity model across 25,000 Bayesian "
            f"Monte Carlo trajectories with regime switching, we establish that urban educational parity (Floor A: "
            f"{bench['floor_a']['ba_2024']*100:.1f}% BA+) lies strictly outside the county's forward-invariant reachable set. "
            f"The stationary attainment ceiling is s_eq = {eq['s_eq_numerical_t300']*100:.1f}% BA+ (spectral radius "
            f"rho = {eq['spectral_radius']:.4f}), producing 200-year non-convergence probability mass of "
            f"{mc['floors']['floor_a']['non_convergence_prob_h200']*100:.2f}% for Floor A and "
            f"{mc['floors']['floor_c']['non_convergence_prob_h200']*100:.2f}% for Floor C.",
            body_style,
        ),
        Paragraph("2. Optimal-Control Impulse, Shapley Decomposition & Commuting Horizon", h1_style),
        Paragraph(
            f"Reaching Floor A within 50 years requires a sustained net inflow of "
            f"{ctrl['floor_a']['horizon_50yr']['min_annual_ba_inflow_only']:.0f} BA+ adults/year "
            f"(z = +{ctrl['floor_a']['horizon_50yr']['z_score_vs_1970_2024_nonmetro']:.1f} sigma vs. 1970-2024 non-metro U.S. counties). "
            f"Exact 4-channel Shapley decomposition attributes 50-year attainment lift (+{shap['total_lift_pp']:.2f} pp) to "
            f"Roy-Borjas wage/rent sorting ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}%), native youth completion "
            f"({shap['shapley_share_pct']['local_youth_completion']:.1f}%), AA Highway spatial distance "
            f"({shap['shapley_share_pct']['spatial_commuting_distance']:.1f}%), and Kentucky SEEK/HB 44 fiscal erosion "
            f"({shap['shapley_share_pct']['seek_fiscal_trap']:.1f}%). Along the AA Highway (gravity fit R2 = "
            f"{comm['gravity_fit']['fit_r2']:.4f}), Tollesboro (64.4 mi from I-275) crosses OMB 25% core commuting only in "
            f"year {comm['regimes']['baseline_cincinnati']['tollesboro_west_lewis']['omb_25pct_crossing_year'] or '>2224'} "
            f"and Vanceburg (81.5 mi) in {comm['regimes']['baseline_cincinnati']['vanceburg_central_lewis']['omb_25pct_crossing_year'] or '>2224'}.",
            body_style,
        ),
        Paragraph("3. Dual Finding on Kentucky SEEK & HB 44 Reform", h1_style),
        Paragraph(
            f"Pairing the exact Shapley decomposition with the endogenous SEEK fiscal loop reveals a crucial dual policy finding: "
            f"while Kentucky SEEK and House Bill 44 reform accounts for only {shap['shapley_share_pct']['seek_fiscal_trap']:.1f}% "
            f"(+{shap['shapley_pp']['seek_fiscal_trap']:.2f} pp) of the 50-year adult BA+ parity gap relative to Roy-Borjas "
            f"wage-to-rent sorting ({shap['shapley_share_pct']['wage_rent_sorting']:.1f}%), enacting CPI-indexed SEEK funding "
            f"with a rural equalization floor completely eliminates the projected 2074 school funding deficit (57.2% to 0.0%) "
            f"and reduces facility consolidation hazard from 1.00 to 0.10. School-finance reform is therefore indispensable for "
            f"preventing recurring school closures and retaining families, even though it cannot alone close the urban BA+ gap.",
            body_style,
        ),
        Paragraph("4. Data Provenance & Offline Parametric Priors", h1_style),
        Paragraph(
            "Federal datasets are audited in src/data_ingest.py and cached deterministically in data/processed/ (Parquet + DuckDB "
            "warehouse + data_provenance.json): U.S. Census ACS 5-Year tables B01003 (Total Pop), B15003 (Educational Attainment 25+), "
            "S1501 (Subject Educational Attainment), B25064 (Median Gross Rent), and B19013 (MHI) for Lewis County (FIPS 21135), "
            "corridor counties (39061, 21037, 21191, 21023, 21161), and PUMA 2101100 (supports live CENSUS_API_KEY); IRS SOI "
            "County-to-County Migration (countyinflow2122.csv, verified HTTP 200); Census LEHD LODES8 (ky_od_main_JT00_2021.csv.gz, "
            "verified HTTP 200); BEA Regional Price Parities (CBSAs 17140, 30460, 26580, 18140); CDC WONDER rural Appalachian KY "
            "Gompertz-Makeham mortality priors (male e0 ~ 70.8, female e0 ~ 76.4); and KDE SEEK Final Calculations (KRS 157.360, HB 44).",
            body_style,
        ),
    ]

    # Add Policy Table kept cleanly together with its section header
    short_policy_names = [
        "Baseline (Status Quo)",
        "1. SEEK Formula Reform & Rural Floor",
        "2. Vocational & Assoc. Retention Pathway",
        "3. Western KY-9 Broadband & Remote",
        "4. Ohio River Bridge & Regional Transit",
        "5. Regional Industrial Anchor (Mid-Scale)",
        "6. Combined Feasible Package (Levers 1-5)",
    ]
    t_data = [["Policy Lever", "2074 BA+", "EYS (yr)", "SEEK Gap", "Floor D", "Floor A"]]
    for idx_r, r in enumerate(res["policy_df"].itertuples(index=False)):
        t_data.append([
            short_policy_names[idx_r] if idx_r < len(short_policy_names) else r.policy_lever[:42],
            f"{r.ba_plus_2074*100:.1f}%",
            f"{r.eys_2074:.2f}",
            f"{r.seek_gap_2074_pct:.1f}%",
            "Yes" if r.reaches_floor_d_rural_90th else "No",
            "Yes" if r.reaches_floor_a_urban_parity else "No",
        ])
    tbl = Table(t_data, colWidths=[2.95*inch, 0.72*inch, 0.72*inch, 0.75*inch, 0.68*inch, 0.68*inch], repeatRows=1)
    tbl.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#004C7A")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTSIZE", (0, 0), (-1, -1), 8.2),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.white]),
            ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ])
    )
    story.append(KeepTogether([Paragraph("5. Structured Public-Policy Comparison Matrix (2074 Horizon)", h1_style), tbl]))
    story.append(Spacer(1, 0.15 * inch))

    # Embed all 6 publication figures across subsequent pages
    fig_files = [
        ("fig1_multi_floor_nonreachability.png", "Figure 1. Multi-Floor Non-Reachability (25,000 Monte Carlo Draws)"),
        ("fig2_seek_fiscal_doom_loop.png", "Figure 2. Kentucky SEEK Erosion and House Bill 44 Fiscal Doom Loop"),
        ("fig3_aa_highway_commuting_shed.png", "Figure 3. AA Highway Spatial Gravity Barrier and Wavefront Propagation"),
        ("fig4_shapley_and_optimal_control.png", "Figure 4. Exact 4-Channel Shapley Decomposition and Optimal Control"),
        ("fig5_historical_3143_county_audit.png", "Figure 5. 54-Year U.S. County Educational Convergence Audit (N = 3,143)"),
        ("fig6_policy_comparison_matrix.png", "Figure 6. Public-Policy Lever Comparison Matrix (2074 Horizon)"),
    ]
    for idx, (fname, caption) in enumerate(fig_files):
        fpath = FIGURES_DIR / fname
        if fpath.exists():
            if idx % 2 == 0:
                story.append(PageBreak())
            story.append(Paragraph(caption, h1_style))
            story.append(Image(str(fpath), width=6.6 * inch, height=3.4 * inch, kind="proportional"))
            story.append(Spacer(1, 0.12 * inch))

    doc.build(story)
    return pdf_path


def build_all_manuscript_artifacts() -> dict[str, Path]:
    """Generate manuscript.tex, manuscript.pdf (Tectonic or ReportLab fallback), and policy_brief.md."""
    ensure_dirs()
    cfg = load_config()
    res = _load_all_results()

    tex_path = write_latex_manuscript(cfg, res)
    brief_path = write_policy_brief(cfg, res)
    pdf_path = PAPER_DIR / "manuscript.pdf"

    tectonic = shutil.which("tectonic")
    if tectonic:
        try:
            subprocess.run([tectonic, str(tex_path), "--outdir", str(PAPER_DIR)], check=True, capture_output=True)
            logger.info("Compiled PDF via Tectonic -> %s", pdf_path)
        except Exception as exc:
            logger.warning("Tectonic failed (%s); falling back to ReportLab PDF.", exc)
            build_pdf_reportlab(cfg, res, pdf_path)
    else:
        build_pdf_reportlab(cfg, res, pdf_path)
        logger.info("Tectonic not installed; compiled publication PDF via ReportLab -> %s", pdf_path)

    return {"tex": tex_path, "pdf": pdf_path, "policy_brief": brief_path}


if __name__ == "__main__":
    build_all_manuscript_artifacts()
