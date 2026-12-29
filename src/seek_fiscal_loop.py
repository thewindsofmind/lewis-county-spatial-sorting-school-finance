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


if __name__ == "__main__":
    run_seek_diagnostic_scenarios()
