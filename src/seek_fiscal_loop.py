"""Endogenous Kentucky SEEK school-finance and House Bill 44 fiscal feedback module.

Implements Kentucky Revised Statutes (KRS 157.360) Support Education Excellence in
Kentucky (SEEK) funding mechanics and KRS 132.017 (House Bill 44) tax-override
constraints:
  1. Per-pupil guaranteed base minus mandatory $0.30/$100 local effort deduction.
  2. Tier 1 state equalization up to 17.5% of base at 150% of statewide average
     per-pupil property assessment.
  3. Tier 2 unequalized local revenue capped at 30% of base.
  4. Real inflation-adjusted state SEEK erosion and HB 44's 4% revenue-growth
     recall petition veto under aging voter demographics.
  5. Facility consolidation hazard and school-resource out-migration elasticity
     affecting degree-holding parents with school-age children (ages 5-17).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import OUTPUTS_DIR, ensure_dirs, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class SEEKYearResult:
    """Statutory per-pupil SEEK breakdown and fiscal-stress indicators for one year."""

    year: int
    real_base_per_pupil: float
    local_assessment_per_pupil: float
    statewide_avg_assessment_pp: float
    mandatory_local_effort_pp: float
    state_base_seek_pp: float
    tier1_total_pp: float
    tier1_state_equalization_pp: float
    tier1_local_pp: float
    tier2_local_pp: float
    total_seek_per_pupil: float
    total_district_revenue: float
    hb44_override_veto_prob: float
    effective_local_tax_rate_per_100: float
    funding_gap_pct: float
    consolidation_hazard: float
    parent_outmigration_multiplier: float


def compute_seek_statutory_formula(
    base_per_pupil: float,
    local_assessment_pp: float,
    statewide_avg_assessment_pp: float,
    local_effort_rate_per_100: float = 0.30,
    tier1_max_pct: float = 0.175,
    tier1_eq_multiple: float = 1.50,
    tier2_max_pct: float = 0.30,
    tier1_utilization: float = 1.0,
    tier2_utilization: float = 0.25,
) -> dict[str, float]:
    """Evaluate exact statutory Kentucky SEEK per-pupil revenue components.

    All boundary conditions are enforced:
      - state_base_seek >= 0 (property-wealthy districts cannot have negative state base)
      - tier1_total <= tier1_max_pct * base_per_pupil
      - tier1_state_share = max(0, 1 - local_assessment_pp / (tier1_eq_multiple * statewide_avg_assessment_pp))
      - tier2_local <= tier2_max_pct * base_per_pupil (strictly unequalized)
    """
    local_effort_pp = local_assessment_pp * (local_effort_rate_per_100 / 100.0)
    state_base_pp = max(0.0, base_per_pupil - local_effort_pp)

    # Tier 1: up to 17.5% of base, equalized at 150% of statewide avg per-pupil assessment
    tier1_cap = tier1_max_pct * base_per_pupil
    tier1_total = float(np.clip(tier1_utilization, 0.0, 1.0)) * tier1_cap
    eq_ceiling = tier1_eq_multiple * statewide_avg_assessment_pp
    state_eq_share = max(0.0, 1.0 - (local_assessment_pp / eq_ceiling)) if eq_ceiling > 0 else 0.0
    tier1_state = tier1_total * state_eq_share
    tier1_local = tier1_total - tier1_state

    # Tier 2: unequalized local revenue up to 30% of base
    tier2_cap = tier2_max_pct * base_per_pupil
    tier2_local = float(np.clip(tier2_utilization, 0.0, 1.0)) * tier2_cap

    total_pp = local_effort_pp + state_base_pp + tier1_total + tier2_local
    return {
        "mandatory_local_effort_pp": local_effort_pp,
        "state_base_seek_pp": state_base_pp,
        "tier1_total_pp": tier1_total,
        "tier1_state_equalization_pp": tier1_state,
        "tier1_local_pp": tier1_local,
        "tier2_local_pp": tier2_local,
        "total_seek_per_pupil": total_pp,
        "tier1_state_eq_share": state_eq_share,
    }


def hb44_veto_probability(
    desired_revenue_growth: float,
    voter_55_plus_share: float,
    recall_threshold: float = 0.04,
    age_slope: float = 1.65,
) -> float:
    """Probability that a local tax increase above HB 44's 4% threshold is vetoed at recall.

    Below the 4% threshold, school boards may adopt the rate without recall petition.
    Above 4%, recall probability rises sharply with the share of voters aged 55+ (fixed-income
    electorate without school-age children).
    """
    if desired_revenue_growth <= recall_threshold:
        return 0.0
    excess = (desired_revenue_growth - recall_threshold) * 100.0
    logit = -0.45 + 0.55 * excess + age_slope * (voter_55_plus_share - 0.35) * 4.0
    return float(1.0 / (1.0 + np.exp(-logit)))


def evaluate_seek_step(
    year: int,
    t_idx: int,
    ada_pupils: float,
    ba_plus_share: float,
    voter_55_plus_share: float,
    cfg: dict,
    seek_erosion_override: float | None = None,
    rural_equalization_boost_pp: float = 0.0,
    tier2_utilization_override: float | None = None,
    school_elasticity_override: float | None = None,
) -> SEEKYearResult:
    """Evaluate one annual step of the endogenous SEEK fiscal-demographic feedback loop."""
    scfg = cfg["seek_fiscal"]
    base_0 = float(scfg["base_per_pupil_2024"])
    erosion = float(scfg["real_seek_annual_erosion"] if seek_erosion_override is None else seek_erosion_override)
    elast = float(scfg["school_resource_outmigration_elasticity"] if school_elasticity_override is None else school_elasticity_override)
    ba_0 = float(cfg["lewis_baseline"]["ba_plus_share"])

    # Real state guaranteed base erodes unless legislative reform indexes SEEK to CPI
    real_base = base_0 * ((1.0 - erosion) ** t_idx) + rural_equalization_boost_pp

    # Endogenous property assessment per pupil responds to county BA+ share & enrollment scale
    prop_elast = float(scfg["property_value_education_elasticity"])
    edu_val_mult = (max(0.05, ba_plus_share) / ba_0) ** prop_elast
    ada_ratio = max(0.35, ada_pupils / float(scfg["lewis_ada_pupils_2024"]))
    # Declining enrollment slightly raises per-pupil assessment, but sluggish rural valuations lag state growth
    local_assess_pp = float(scfg["lewis_per_pupil_assessment"]) * edu_val_mult * (1.0 + 0.004 * t_idx) * (ada_ratio ** -0.25)
    state_avg_pp = float(scfg["statewide_avg_per_pupil_assessment"]) * (1.0 + 0.011 * t_idx)

    # HB 44 recall constraint restricts Tier 2 local tax overrides as electorate ages
    desired_override_growth = 0.055 if (real_base < base_0 * 0.95) else 0.035
    veto_p = hb44_veto_probability(
        desired_revenue_growth=desired_override_growth,
        voter_55_plus_share=voter_55_plus_share,
        recall_threshold=float(scfg["hb44_recall_threshold"]),
        age_slope=float(scfg["hb44_voter_veto_age_slope"]),
    )
    tier2_util = (
        float(tier2_utilization_override)
        if tier2_utilization_override is not None
        else float(np.clip(0.32 * (1.0 - 0.72 * veto_p), 0.04, 0.35))
    )

    f = compute_seek_statutory_formula(
        base_per_pupil=real_base,
        local_assessment_pp=local_assess_pp,
        statewide_avg_assessment_pp=state_avg_pp,
        local_effort_rate_per_100=float(scfg["local_effort_rate_per_100"]),
        tier1_max_pct=float(scfg["tier1_max_pct_of_base"]),
        tier1_eq_multiple=float(scfg["tier1_equalization_multiple"]),
        tier2_max_pct=float(scfg["tier2_max_pct_of_base"]),
        tier1_utilization=1.0,
        tier2_utilization=tier2_util,
    )

    # Benchmark per-pupil real operating requirement (2024 baseline real spending + modest cost drift)
    benchmark_2024 = compute_seek_statutory_formula(
        base_per_pupil=base_0,
        local_assessment_pp=float(scfg["lewis_per_pupil_assessment"]),
        statewide_avg_assessment_pp=float(scfg["statewide_avg_per_pupil_assessment"]),
        tier2_utilization=0.30,
    )["total_seek_per_pupil"]
    required_pp = benchmark_2024 * ((1.0 + 0.004) ** t_idx)
    funding_gap_pct = max(0.0, (required_pp - f["total_seek_per_pupil"]) / required_pp)

    # Facility consolidation hazard rises nonlinearly once deficit crosses 8.5% threshold
    thresh = float(scfg["consolidation_deficit_threshold_pct"])
    consolidation_hazard = float(1.0 / (1.0 + np.exp(-26.0 * (funding_gap_pct - thresh))))

    # School-resource elasticity boosts out-migration of degreed parents (ages 25-49 with children 5-17)
    parent_outmig_mult = float(1.0 + elast * funding_gap_pct * (1.0 + 0.65 * consolidation_hazard))

    # Effective local property tax rate implied by local SEEK + Tier 1/2 levies
    local_rev_pp = f["mandatory_local_effort_pp"] + f["tier1_local_pp"] + f["tier2_local_pp"]
    eff_rate_per_100 = 100.0 * local_rev_pp / max(1.0, local_assess_pp)

    return SEEKYearResult(
        year=year,
        real_base_per_pupil=round(real_base, 2),
        local_assessment_per_pupil=round(local_assess_pp, 1),
        statewide_avg_assessment_pp=round(state_avg_pp, 1),
        mandatory_local_effort_pp=round(f["mandatory_local_effort_pp"], 2),
        state_base_seek_pp=round(f["state_base_seek_pp"], 2),
        tier1_total_pp=round(f["tier1_total_pp"], 2),
        tier1_state_equalization_pp=round(f["tier1_state_equalization_pp"], 2),
        tier1_local_pp=round(f["tier1_local_pp"], 2),
        tier2_local_pp=round(f["tier2_local_pp"], 2),
        total_seek_per_pupil=round(f["total_seek_per_pupil"], 2),
        total_district_revenue=round(f["total_seek_per_pupil"] * ada_pupils, 1),
        hb44_override_veto_prob=round(veto_p, 4),
        effective_local_tax_rate_per_100=round(eff_rate_per_100, 4),
        funding_gap_pct=round(funding_gap_pct, 4),
        consolidation_hazard=round(consolidation_hazard, 4),
        parent_outmigration_multiplier=round(parent_outmig_mult, 4),
    )


def run_seek_diagnostic_scenarios() -> tuple[pd.DataFrame, dict]:
    """Run standalone 50-year SEEK trajectory under Baseline vs. State Reform scenarios."""
    ensure_dirs()
    cfg = load_config()
    base_year = int(cfg["study"]["base_year"])
    ada_0 = float(cfg["seek_fiscal"]["lewis_ada_pupils_2024"])
    ba_0 = float(cfg["lewis_baseline"]["ba_plus_share"])
    v55_0 = float(cfg["lewis_baseline"]["voter_age_55_plus_share"])

    scenarios = {
        "baseline_erosion": {"erosion": cfg["seek_fiscal"]["real_seek_annual_erosion"], "boost": 0.0},
        "cpi_indexed_seek": {"erosion": 0.0, "boost": 0.0},
        "rural_equalization_reform": {"erosion": 0.0, "boost": 1150.0},
    }
    rows = []
    summary = {}
    for s_name, params in scenarios.items():
        ada = ada_0
        v55 = v55_0
        for t in range(51):
            res = evaluate_seek_step(
                year=base_year + t,
                t_idx=t,
                ada_pupils=ada,
                ba_plus_share=ba_0 + (0.0005 * t if s_name == "rural_equalization_reform" else 0.0002 * t),
                voter_55_plus_share=min(0.66, v55 + 0.0022 * t),
                cfg=cfg,
                seek_erosion_override=params["erosion"],
                rural_equalization_boost_pp=params["boost"],
            )
            row = res.__dict__.copy()
            row["scenario"] = s_name
            row["ada_pupils"] = round(ada, 1)
            rows.append(row)
            # Enrollment shrinks faster under higher consolidation hazard
            ada = max(650.0, ada * (1.0 - 0.011 - 0.009 * res.consolidation_hazard))
        summary[s_name] = {
            "year_2024_total_pp": rows[-51]["total_seek_per_pupil"],
            "year_2074_total_pp": rows[-1]["total_seek_per_pupil"],
            "year_2074_funding_gap_pct": rows[-1]["funding_gap_pct"],
            "year_2074_consolidation_hazard": rows[-1]["consolidation_hazard"],
            "year_2074_parent_outmig_mult": rows[-1]["parent_outmigration_multiplier"],
            "year_2074_hb44_veto_prob": rows[-1]["hb44_override_veto_prob"],
        }

    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS_DIR / "seek_fiscal_trajectories.csv", index=False)
    with open(OUTPUTS_DIR / "seek_fiscal_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info(
        "SEEK loop complete | 2074 Baseline gap=%.1f%% (hazard=%.2f) vs Reform gap=%.1f%% (hazard=%.2f)",
        summary["baseline_erosion"]["year_2074_funding_gap_pct"] * 100,
        summary["baseline_erosion"]["year_2074_consolidation_hazard"],
        summary["rural_equalization_reform"]["year_2074_funding_gap_pct"] * 100,
        summary["rural_equalization_reform"]["year_2074_consolidation_hazard"],
    )
    return df, summary


def run_six_case_fiscal_audit(cfg: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Run all six Kentucky local-taxing, statutory-cap, SEEK-overhaul, and LCHS viability cases.

    Cases modeled (FY 2026-2027 statutory baseline: $4,636 SEEK base; Lewis County $7,294/pupil
    state SEEK [75.4%], $2,383/pupil local [24.6%], $9,677/pupil total on 51.2c real estate rate;
    1,942 district students; 568 LCHS grades 9-12 students vs. 350-student viability floor):
      - Case A: Unilateral 4% hikes under 2.5%-3.7% operating inflation & nominal SEEK stagnation (KRS 160.470)
      - Case B: Pure real-dollar compounding (4% real local hikes assuming CPI-indexed SEEK)
      - Case C: Statutory Tier 2 voter-approval wall (KRS 157.440), HB 44 recall elections & >2.0% tax-rate drag
      - Case D: Permissive tax ceiling audit (KRS 160.593 / 160.613 / 160.607 / 160.605)
      - Case E: State SEEK overhaul counterfactual (zero local tax hikes; exact base & rural equalization lift)
      - Case F: Single High School (LCHS) viability & applied-skill specialization trajectory (350-student floor)
    """
    ensure_dirs()
    cfg = cfg or load_config()
    scfg = cfg["seek_fiscal"]
    base_year = int(cfg["study"]["base_year"])
    horizon = 50  # 2024 -> 2074

    state_0 = float(scfg["lewis_baseline_state_seek_pp"])     # $7,294
    local_0 = float(scfg["lewis_baseline_local_rev_pp"])      # $2,383
    total_0 = float(scfg["lewis_baseline_total_rev_pp"])      # $9,677
    rate_0_pct = float(scfg["real_estate_rate_cents_per_100"]) / 100.0  # 0.512%
    seek_base_26_27 = float(scfg["fy26_27_seek_base_per_pupil"])        # $4,636
    dist_enr_0 = float(scfg["district_enrollment_2024"])      # 1,942
    lchs_enr_0 = float(scfg["lchs_enrollment_2024"])          # 568
    lchs_floor = float(scfg["lchs_viability_floor_students"]) # 350

    inf_low = float(scfg["operating_inflation_low"])          # 2.5%
    inf_mid = float(scfg["operating_inflation_mid"])          # 3.1%
    inf_high = float(scfg["operating_inflation_high"])        # 3.7%

    # Year-one KRS 160.470 budget leverage identity: 4% hike on 24.6% local share = 0.985% (~0.99%) total lift
    yr1_total_lift_pct = (0.04 * local_0 / total_0) * 100.0

    # Real 2074 target funding bands (2024 real dollars):
    #   Moderate adequacy target: $15,250/pupil (+$5,573/pupil real gap above $9,677)
    #   Full urban-competitive target: $22,600/pupil (+$12,923/pupil real gap above $9,677)
    target_mod_2074 = 15250.0
    target_full_2074 = 22600.0
    gap_mod_pp = target_mod_2074 - total_0
    gap_full_pp = target_full_2074 - total_0

    # Case B: exact uninterrupted 4.0% real annual local hikes needed (assuming CPI-indexed state SEEK)
    hikes_mod = int(np.ceil(np.log((local_0 + gap_mod_pp) / local_0) / np.log(1.04)))
    hikes_full = int(np.ceil(np.log((local_0 + gap_full_pp) / local_0) / np.log(1.04)))
    local_mult_mod = round(1.04 ** hikes_mod, 2)
    local_mult_full = round(1.04 ** hikes_full, 2)

    # Case C: Statutory Tier 2 voter-approval wall (KRS 157.440)
    # Tier 1 + 30% Tier 2 unilateral/equalized ceiling above baseline local revenue (~$2,990/pupil ceiling)
    # Local 4% hikes hit the statutory unilateral ceiling around Year 6 (within 4-8 yrs)
    tier2_local_wall_pp = local_0 + 0.30 * (seek_base_26_27 * 0.44)  # ~$2,995/pupil
    tier2_wall_year_idx = int(np.ceil(np.log(tier2_local_wall_pp / local_0) / np.log(1.04)))
    # After wall, HB 44 recall elections required every 1.6 to 4.0 years (baseline avg ~2.5 yrs -> 18 elections)
    years_post_wall = max(0, horizon - tier2_wall_year_idx)
    hb44_elections_low = int(np.floor(years_post_wall / 4.0))
    hb44_elections_high = int(np.ceil(years_post_wall / 1.6))
    hb44_elections_mid = int(round(years_post_wall / 2.5))

    # Case D: Permissive Tax Ceiling Audit (KRS 160.593)
    util_rem_pp = float(scfg["utility_tax_remaining_pp"])          # $43/pupil (2.5% -> 3.0% cap, KRS 160.613)
    occ_in_county_pp = float(scfg["occupational_tax_in_county_pp"]) # $225/pupil (0.0% -> 0.5% cap, KRS 160.607/160.605)
    perm_total_pp = util_rem_pp + occ_in_county_pp                 # $268/pupil
    perm_share_mod_gap_pct = (perm_total_pp / gap_mod_pp) * 100.0
    perm_share_full_gap_pct = (perm_total_pp / gap_full_pp) * 100.0

    # Case E: State SEEK Overhaul Counterfactual (zero local tax hikes)
    seek_lift_mod_pct = (gap_mod_pp / state_0) * 100.0
    seek_lift_full_pct = (gap_full_pp / state_0) * 100.0
    req_seek_base_mod = seek_base_26_27 * (1.0 + gap_mod_pp / state_0)
    req_seek_base_full = seek_base_26_27 * (1.0 + gap_full_pp / state_0)

    # Generate 2024-2074 annual trajectories for Cases A-E
    traj_rows = []
    for t in range(horizon + 1):
        yr = base_year + t
        # Required real school funding path (ramps smoothly from $9,677 to moderate adequacy $15,250)
        req_real_pp = total_0 + gap_mod_pp * (t / horizon)

        # Case A: 4% nominal local hikes vs 3.1% mid inflation & flat nominal state SEEK
        case_a_nom_local = local_0 * (1.04 ** t)
        case_a_nom_total = state_0 + case_a_nom_local
        case_a_real_pp = case_a_nom_total / ((1.0 + inf_mid) ** t)
        case_a_real_low_inf = case_a_nom_total / ((1.0 + inf_low) ** t)
        case_a_real_high_inf = case_a_nom_total / ((1.0 + inf_high) ** t)

        # Case B: 4% real local compounding + CPI-indexed state SEEK (real $7,294)
        case_b_real_pp = state_0 + local_0 * (1.04 ** t)

        # Case C: Tier 2 wall at year tier2_wall_year_idx; voter veto blocks ~70% of post-wall hikes
        # plus capitalization drag if effective tax rate exceeds 2.0%
        if t <= tier2_wall_year_idx:
            eff_local_c = local_0 * (1.04 ** t)
        else:
            # Post-wall: only ~30% of proposed overrides survive HB 44 recall
            eff_local_c = local_0 * (1.04 ** tier2_wall_year_idx) * (1.012 ** (t - tier2_wall_year_idx))
        implied_rate_pct = rate_0_pct * (eff_local_c / local_0)
        cap_drag = 1.0 - max(0.0, implied_rate_pct - 2.0) * 0.14
        case_c_real_pp = state_0 / ((1.0 + 0.012) ** t) + eff_local_c * cap_drag

        # Case D: Status-quo real SEEK erosion + exhausting full KRS 160.593 permissive taxes ($268/pupil)
        case_d_real_pp = state_0 / ((1.0 + 0.012) ** t) + local_0 + perm_total_pp

        # Case E: State SEEK Overhaul (CPI-indexed + rural sparse-base equalization closing 2074 gap, 0% local hike)
        case_e_real_pp = state_0 + gap_mod_pp * (t / horizon) + local_0

        traj_rows.append(
            {
                "year": yr,
                "horizon_year": t,
                "required_real_pp": round(req_real_pp, 1),
                "case_a_real_pp": round(case_a_real_pp, 1),
                "case_a_real_low_inf_pp": round(case_a_real_low_inf, 1),
                "case_a_real_high_inf_pp": round(case_a_real_high_inf, 1),
                "case_b_real_pp": round(case_b_real_pp, 1),
                "case_c_real_pp": round(case_c_real_pp, 1),
                "case_d_real_pp": round(case_d_real_pp, 1),
                "case_e_real_pp": round(case_e_real_pp, 1),
                "tier2_wall_reached": bool(t >= tier2_wall_year_idx),
                "case_b_implied_rate_pct": round(rate_0_pct * (1.04 ** t), 3),
            }
        )

    # Case F: Single High School (LCHS) Viability & Applied-Skill Specialization Trajectory (5,000-draw breach prob)
    rng = np.random.default_rng(int(cfg["study"]["random_seed"]) + 160470)
    n_mc = 5000
    # Status quo annual enrollment drift: demographic contraction (-0.71%/yr from rho=0.99621)
    # + SEEK school-resource parent out-migration drag (-0.45%/yr) = -1.16%/yr mean
    sq_drift_draws = rng.normal(-0.0116, 0.0022, n_mc)
    ref_drift_draws = rng.normal(0.0008, 0.0018, n_mc)

    lchs_sq_mc = np.full(n_mc, lchs_enr_0, dtype=np.float64)
    lchs_ref_mc = np.full(n_mc, lchs_enr_0, dtype=np.float64)
    breach_year_sq = np.full(n_mc, np.inf, dtype=np.float64)
    breach_year_ref = np.full(n_mc, np.inf, dtype=np.float64)

    # Fixed annual LCHS facility/core-curriculum overhead (~$3.15M in 2024 dollars -> $5,546/student at 568)
    fixed_lchs_overhead_total = 3_150_000.0
    lchs_rows = []
    lchs_ratio_0 = lchs_enr_0 / dist_enr_0  # 568 / 1942 = 0.2925

    for t in range(horizon + 1):
        yr = base_year + t
        sq_p50 = float(np.median(lchs_sq_mc))
        sq_p05 = float(np.percentile(lchs_sq_mc, 5))
        sq_p95 = float(np.percentile(lchs_sq_mc, 95))
        ref_p50 = float(np.median(lchs_ref_mc))
        ref_p05 = float(np.percentile(lchs_ref_mc, 5))
        ref_p95 = float(np.percentile(lchs_ref_mc, 95))

        dist_sq = sq_p50 / lchs_ratio_0
        dist_ref = ref_p50 / lchs_ratio_0

        lchs_rows.append(
            {
                "year": yr,
                "horizon_year": t,
                "district_enr_status_quo": round(dist_sq, 1),
                "district_enr_reform": round(dist_ref, 1),
                "lchs_enr_status_quo_p50": round(sq_p50, 1),
                "lchs_enr_status_quo_p05": round(sq_p05, 1),
                "lchs_enr_status_quo_p95": round(sq_p95, 1),
                "lchs_enr_reform_p50": round(ref_p50, 1),
                "lchs_enr_reform_p05": round(ref_p05, 1),
                "lchs_enr_reform_p95": round(ref_p95, 1),
                "lchs_fixed_overhead_pp_sq": round(fixed_lchs_overhead_total / max(100.0, sq_p50), 1),
                "lchs_fixed_overhead_pp_reform": round(fixed_lchs_overhead_total / max(100.0, ref_p50), 1),
                "cum_breach_prob_status_quo": round(float(np.mean(lchs_sq_mc <= lchs_floor)), 4),
                "cum_breach_prob_reform": round(float(np.mean(lchs_ref_mc <= lchs_floor)), 4),
            }
        )

        hit_sq = (lchs_sq_mc <= lchs_floor) & np.isinf(breach_year_sq)
        breach_year_sq[hit_sq] = yr
        hit_ref = (lchs_ref_mc <= lchs_floor) & np.isinf(breach_year_ref)
        breach_year_ref[hit_ref] = yr

        if t < horizon:
            lchs_sq_mc = np.maximum(120.0, lchs_sq_mc * (1.0 + sq_drift_draws))
            lchs_ref_mc = np.maximum(200.0, lchs_ref_mc * (1.0 + ref_drift_draws))

    finite_sq = breach_year_sq[np.isfinite(breach_year_sq)]
    median_breach_yr = int(round(float(np.median(finite_sq)))) if len(finite_sq) > 0 else None

    traj_df = pd.DataFrame(traj_rows)
    lchs_df = pd.DataFrame(lchs_rows)
    traj_df.to_csv(OUTPUTS_DIR / "six_case_fiscal_trajectories.csv", index=False)
    lchs_df.to_csv(OUTPUTS_DIR / "lchs_viability_trajectories.csv", index=False)

    audit_summary = {
        "statutory_baseline_fy26_27": {
            "seek_base_per_pupil": seek_base_26_27,
            "state_seek_pp": state_0,
            "state_seek_share_pct": round(100.0 * state_0 / total_0, 1),
            "local_rev_pp": local_0,
            "local_rev_share_pct": round(100.0 * local_0 / total_0, 1),
            "total_rev_pp": total_0,
            "real_estate_rate_cents_per_100": float(scfg["real_estate_rate_cents_per_100"]),
            "district_enrollment_2024": int(dist_enr_0),
            "lchs_enrollment_2024": int(lchs_enr_0),
            "lchs_viability_floor": int(lchs_floor),
        },
        "case_a_unilateral_4pct_inflation": {
            "statute": "KRS 160.470",
            "year1_total_budget_lift_pct": round(yr1_total_lift_pct, 3),
            "operating_inflation_band_pct": [inf_low * 100, inf_high * 100],
            "real_rev_2074_mid_inf_pp": traj_df["case_a_real_pp"].iloc[-1],
            "real_rev_2074_low_inf_pp": traj_df["case_a_real_low_inf_pp"].iloc[-1],
            "real_rev_2074_high_inf_pp": traj_df["case_a_real_high_inf_pp"].iloc[-1],
            "covers_inflation": False,
        },
        "case_b_pure_real_compounding": {
            "hikes_needed_moderate_gap": hikes_mod,
            "hikes_needed_full_gap": hikes_full,
            "local_rev_multiple_moderate": local_mult_mod,
            "local_rev_multiple_full": local_mult_full,
            "real_rev_2074_pp": traj_df["case_b_real_pp"].iloc[-1],
        },
        "case_c_tier2_voter_wall": {
            "statute": "KRS 157.440 & HB 44 (KRS 132.017)",
            "tier2_unilateral_wall_year_idx": tier2_wall_year_idx,
            "tier2_unilateral_wall_calendar_year": base_year + tier2_wall_year_idx,
            "mandatory_hb44_elections_50yr_range": [hb44_elections_low, hb44_elections_high],
            "mandatory_hb44_elections_50yr_mid": hb44_elections_mid,
            "election_cadence_years": [1.6, 4.0],
            "capitalization_drag_rate_threshold_pct": 2.0,
            "real_rev_2074_pp": traj_df["case_c_real_pp"].iloc[-1],
        },
        "case_d_permissive_tax_ceiling": {
            "statutes": "KRS 160.593, KRS 160.613, KRS 160.607, KRS 160.605",
            "utility_tax_remaining_pp": util_rem_pp,
            "occupational_tax_in_county_pp": occ_in_county_pp,
            "total_permissive_ceiling_pp": perm_total_pp,
            "pct_of_moderate_2074_gap_closed": round(perm_share_mod_gap_pct, 2),
            "pct_of_full_2074_gap_closed": round(perm_share_full_gap_pct, 2),
        },
        "case_e_state_seek_overhaul": {
            "state_seek_lift_moderate_pct": round(seek_lift_mod_pct, 1),
            "state_seek_lift_full_pct": round(seek_lift_full_pct, 1),
            "required_seek_base_moderate_pp": round(req_seek_base_mod, 0),
            "required_seek_base_full_pp": round(req_seek_base_full, 0),
            "local_property_tax_hike_pct": 0.0,
        },
        "case_f_lchs_viability": {
            "lchs_2024_students": int(lchs_enr_0),
            "viability_floor_students": int(lchs_floor),
            "lchs_2074_status_quo_p50": lchs_df["lchs_enr_status_quo_p50"].iloc[-1],
            "lchs_2074_reform_p50": lchs_df["lchs_enr_reform_p50"].iloc[-1],
            "fixed_overhead_pp_2024": lchs_df["lchs_fixed_overhead_pp_sq"].iloc[0],
            "fixed_overhead_pp_2074_sq": lchs_df["lchs_fixed_overhead_pp_sq"].iloc[-1],
            "fixed_overhead_pp_2074_reform": lchs_df["lchs_fixed_overhead_pp_reform"].iloc[-1],
            "status_quo_median_breach_year": median_breach_yr,
            "status_quo_breach_prob_by_2074": lchs_df["cum_breach_prob_status_quo"].iloc[-1],
            "reform_breach_prob_by_2074": lchs_df["cum_breach_prob_reform"].iloc[-1],
        },
    }
    with open(OUTPUTS_DIR / "six_case_fiscal_audit.json", "w", encoding="utf-8") as fh:
        json.dump(audit_summary, fh, indent=2)

    logger.info(
        "Six-case audit | Case A yr1 lift=%.2f%% | Case B hikes=%d-%d (%.2fx-%.2fx) | Case C Tier2 wall=yr %d (%d-%d elections) | Case D perm=$%.0f/pupil (%.1f%% gap) | Case E SEEK=+%.0f%% to +%.0f%% | Case F LCHS breach yr=%s (p=%.1f%%)",
        yr1_total_lift_pct,
        hikes_mod,
        hikes_full,
        local_mult_mod,
        local_mult_full,
        tier2_wall_year_idx,
        hb44_elections_low,
        hb44_elections_high,
        perm_total_pp,
        perm_share_mod_gap_pct,
        seek_lift_mod_pct,
        seek_lift_full_pct,
        median_breach_yr,
        audit_summary["case_f_lchs_viability"]["status_quo_breach_prob_by_2074"] * 100,
    )
    return traj_df, lchs_df, audit_summary


if __name__ == "__main__":
    run_seek_diagnostic_scenarios()
    run_six_case_fiscal_audit()
