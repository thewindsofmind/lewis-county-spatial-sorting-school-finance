"""Comprehensive pytest invariants suite for lewis-county-spatial-sorting-school-finance.

Verifies:
  1. Conservation of population mass across age cohorts (residual < 1e-8)
  2. IPF marginal raking L1 convergence (< 1e-8) and exact 2024 Lewis County totals
  3. Kentucky SEEK statutory formula boundaries & HB 44 4% recall constraint behavior
  4. Markov spectral radius and analytical/numerical stationary ceiling identities
  5. Exact 4-player Shapley additivity (< 1e-10)
  6. Commuting-shed Marchetti decay monotonicity & OMB 25% integration logic
  7. Deterministic seed reproducibility across Monte Carlo ensembles
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import DATA_PROCESSED_DIR, EDU_YEARS, load_config
from src.commuting_shed_spatial import calibrate_corridor_gravity, marchetti_commute_share
from src.demographic_sorting_engine import (
    compute_stationary_ceiling,
    default_sorting_params,
    load_initial_state_and_mortality,
    step_cohort_markov,
)
from src.frontier_benchmarks import build_benchmark_trajectories
from src.historical_hindcast import run_historical_hindcast
from src.equilibrium_and_policy_control import (
    compute_exact_shapley_decomposition,
    compute_uncertainty_decomposition,
    run_bayesian_monte_carlo,
)
from src.ipf_raking import run_ipf_raking
from src.seek_fiscal_loop import (
    compute_seek_statutory_formula,
    hb44_veto_probability,
    run_six_case_fiscal_audit,
)


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_ipf_marginal_raking_accuracy(cfg):
    """Verify IPF raking converges with L1 < 1e-8 and preserves exact Lewis County marginals."""
    raked_df, summary = run_ipf_raking()
    assert summary["convergence"]["max_l1_error"] < 1e-8
    assert np.isclose(summary["total_population"], cfg["lewis_baseline"]["total_population"], atol=1e-6)
    assert np.isclose(summary["adult_25_plus_population"], cfg["lewis_baseline"]["adult_25_plus"], atol=1e-6)
    assert np.isclose(summary["ba_plus_share_25_plus"], cfg["lewis_baseline"]["ba_plus_share"], atol=1e-4)
    assert np.isclose(summary["expected_years_schooling_25_plus"], cfg["lewis_baseline"]["expected_years_schooling"], atol=0.02)
    assert (raked_df["population"] >= 0).all()


def test_cohort_mass_conservation(cfg):
    """Verify exact population mass conservation across single-year age cohorts."""
    state, sx = load_initial_state_and_mortality(cfg)
    params = default_sorting_params(cfg)
    next_state, metrics = step_cohort_markov(state, sx, cfg, params, parent_outmig_mult=1.08)
    assert metrics["mass_conservation_residual"] < 1e-8
    assert (next_state >= 0.0).all()
    assert next_state.shape == (91, 2, 5)


def test_seek_statutory_boundaries():
    """Verify SEEK statutory caps, non-negative state base, Tier 1 equalization, and HB 44."""
    # Wealthy district whose 30-cent local effort exceeds base cannot receive negative state SEEK
    wealthy = compute_seek_statutory_formula(
        base_per_pupil=4326.0,
        local_assessment_pp=2_000_000.0,
        statewide_avg_assessment_pp=745_000.0,
        tier1_utilization=1.0,
        tier2_utilization=1.0,
    )
    assert wealthy["state_base_seek_pp"] == 0.0
    assert wealthy["tier1_state_equalization_pp"] == 0.0
    assert np.isclose(wealthy["tier1_total_pp"], 0.175 * 4326.0)
    assert np.isclose(wealthy["tier2_local_pp"], 0.30 * 4326.0)

    # Poor rural district (Lewis County) receives positive state base + positive Tier 1 equalization
    lewis = compute_seek_statutory_formula(
        base_per_pupil=4326.0,
        local_assessment_pp=418_000.0,
        statewide_avg_assessment_pp=745_000.0,
        tier1_utilization=1.0,
        tier2_utilization=0.25,
    )
    assert lewis["state_base_seek_pp"] > 3000.0
    assert lewis["tier1_state_equalization_pp"] > 400.0
    assert np.isclose(lewis["tier1_state_equalization_pp"] + lewis["tier1_local_pp"], lewis["tier1_total_pp"])

    # HB 44: zero veto below 4% threshold, strictly increasing with voter 55+ share above 4%
    assert hb44_veto_probability(0.039, 0.55) == 0.0
    assert hb44_veto_probability(0.040, 0.55) == 0.0
    p_young = hb44_veto_probability(0.06, 0.30)
    p_old = hb44_veto_probability(0.06, 0.55)
    assert 0.0 < p_young < p_old < 1.0


def test_markov_spectral_radius_and_stationary_ceiling(cfg):
    """Verify baseline spectral radius lies in [0.994, 0.999] matching 2010-2024 ACS drift."""
    params = default_sorting_params(cfg)
    eq = compute_stationary_ceiling(cfg, params)
    assert 0.994 <= eq["spectral_radius"] <= 0.999, f"Expected rho in [0.994, 0.999], got {eq['spectral_radius']}"
    assert 0.08 < eq["s_eq_analytical"] < 0.35
    assert 0.08 < eq["s_eq_numerical_t300"] < 0.35
    assert eq["s_eq_numerical_t300"] < cfg["benchmarks"]["floor_a"]["target_ba_2024"]


def test_shapley_exact_additivity(cfg):
    """Verify exact 4-player Shapley additivity (sum of Shapley values == total lift)."""
    shap = compute_exact_shapley_decomposition(cfg, horizon_years=50)
    assert shap["additivity_residual"] < 1e-10
    assert shap["total_lift_pp"] > 10.0
    assert np.isclose(sum(shap["shapley_share_pct"].values()), 100.0, atol=0.1)


def test_commuting_shed_marchetti_monotonicity(cfg):
    """Verify commuting share decreases monotonically with travel time and fits corridor."""
    fit = calibrate_corridor_gravity(cfg)
    assert fit["fit_r2"] > 0.90
    times = np.array([15.0, 30.0, 45.0, 60.0, 75.0, 95.0])
    shares = marchetti_commute_share(times, fit["a0_fit"], fit["tau_fit"])
    assert np.all(np.diff(shares) < 0.0)


def test_monte_carlo_deterministic_reproducibility(cfg):
    """Verify identical random seed yields bit-exact reproducible Monte Carlo outputs."""
    bench_df, bench_sum = build_benchmark_trajectories(cfg, max_horizon=200)
    # Verify 2024 benchmark anchors match config and monotonically increase
    for fk in ["floor_a", "floor_b", "floor_c", "floor_d"]:
        sub = bench_df[(bench_df["floor_id"] == fk) & (bench_df["horizon_year"] >= 0)].sort_values("horizon_year")
        assert np.isclose(sub["ba_plus_share"].iloc[0], cfg["benchmarks"][fk]["target_ba_2024"], atol=1e-3)
        assert np.all(np.diff(sub["ba_plus_share"].to_numpy()) >= 0.0)
    df1, sum1 = run_bayesian_monte_carlo(cfg, bench_df, n_draws=1000, max_horizon=100)
    df2, sum2 = run_bayesian_monte_carlo(cfg, bench_df, n_draws=1000, max_horizon=100)
    pd.testing.assert_frame_equal(df1, df2)
    assert sum1 == sum2
    # Stationary spatial equilibrium: 100-yr non-convergence mass for Floor A must be near 1.0
    assert sum1["floors"]["floor_a"]["non_convergence_prob_h100"] > 0.99


def test_historical_hindcast_holdout_and_coverage():
    """Verify strict temporal holdout isolation, finite MAE/RMSE bounds, and valid coverage in [0, 1]."""
    preds, summary = run_historical_hindcast(n_draws=1000)
    assert len(summary["windows"]) == 2
    for wkey, w in summary["windows"].items():
        # Strict temporal holdout isolation: training cutoff must strictly precede validation target
        assert w["train_start_year"] < w["train_end_year"] < w["target_year"]
        assert np.isfinite(w["mae_pp"]) and 0.0 < w["mae_pp"] < 10.0
        assert np.isfinite(w["rmse_pp"]) and w["rmse_pp"] >= w["mae_pp"]
        assert 0.0 <= w["empirical_coverage_50"] <= 1.0
        assert 0.0 <= w["empirical_coverage_90"] <= 1.0
        assert 0.0 <= w["empirical_coverage_95"] <= 1.0
        assert w["empirical_coverage_50"] <= w["empirical_coverage_90"] <= w["empirical_coverage_95"]
        assert "lewis_county_21135" in w
    assert "21135" in set(preds["fips"].astype(str))


def test_uncertainty_layer_decomposition(cfg):
    """Verify explicit partition of survey sampling error vs structural transition uncertainty."""
    bench_df, _ = build_benchmark_trajectories(cfg, max_horizon=200)
    uq = compute_uncertainty_decomposition(cfg, bench_df, n_draws=1000)
    h0 = uq["horizons"]["h0"]
    h100 = uq["horizons"]["h100"]
    # At t=0 survey sampling error dominates; by t=100 structural uncertainty dominates
    assert h0["sampling_variance_share_pct"] > 95.0
    assert h100["structural_variance_share_pct"] > h0["structural_variance_share_pct"]
    assert np.isclose(
        h100["sampling_variance_share_pct"] + h100["structural_variance_share_pct"], 100.0, atol=0.2
    )


def test_krs160_470_budget_leverage_and_permissive_caps(cfg):
    """Verify KRS 160.470 0.99% year-one budget leverage, KRS 157.440 wall, and KRS 160.593 caps."""
    traj_df, lchs_df, audit = run_six_case_fiscal_audit(cfg)
    # Year-one 4% hike on 24.6% local share = 0.985% (~0.99%) total budget lift
    assert np.isclose(audit["case_a_unilateral_4pct_inflation"]["year1_total_budget_lift_pct"], 0.985, atol=0.02)
    assert audit["case_a_unilateral_4pct_inflation"]["covers_inflation"] is False
    # Case B: 31 to 48 uninterrupted hikes (3.32x to 6.43x+ local tax revenue)
    assert 28 <= audit["case_b_pure_real_compounding"]["hikes_needed_moderate_gap"] <= 35
    assert 44 <= audit["case_b_pure_real_compounding"]["hikes_needed_full_gap"] <= 52
    # Case C: KRS 157.440 Tier 2 unilateral wall reached within years 4 to 8
    assert 4 <= audit["case_c_tier2_voter_wall"]["tier2_unilateral_wall_year_idx"] <= 8
    # Case D: KRS 160.593 permissive tax ceiling (~$43 utility + ~$225 occupational = $268/pupil < 5% gap)
    perm = audit["case_d_permissive_tax_ceiling"]
    assert np.isclose(perm["utility_tax_remaining_pp"], 43.0, atol=1.0)
    assert np.isclose(perm["occupational_tax_in_county_pp"], 225.0, atol=1.0)
    assert np.isclose(perm["total_permissive_ceiling_pp"], 268.0, atol=1.0)
    assert perm["pct_of_moderate_2074_gap_closed"] < 5.0


def test_lchs_enrollment_conservation_and_viability(cfg):
    """Verify LCHS enrollment conservation (0 < LCHS < District) and 350-student viability breach."""
    _, lchs_df, audit = run_six_case_fiscal_audit(cfg)
    assert np.isclose(lchs_df["district_enr_status_quo"].iloc[0], 1942.0, atol=1.0)
    assert np.isclose(lchs_df["lchs_enr_status_quo_p50"].iloc[0], 568.0, atol=1.0)
    assert (lchs_df["lchs_enr_status_quo_p50"] > 0).all()
    assert (lchs_df["lchs_enr_status_quo_p50"] < lchs_df["district_enr_status_quo"]).all()
    assert (lchs_df["lchs_enr_reform_p50"] < lchs_df["district_enr_reform"]).all()
    # Status quo breaches 350-student floor while comprehensive structural reform remains strictly above 350
    f = audit["case_f_lchs_viability"]
    assert f["lchs_2074_status_quo_p50"] < 350.0
    assert f["lchs_2074_reform_p50"] > 500.0
    assert f["status_quo_breach_prob_by_2074"] > 0.75
    assert f["reform_breach_prob_by_2074"] < 0.05


def test_split_conformal_calibration_invariants():
    """Verify leakage-free Lewis County exclusion, positive finite quantiles, and 90% coverage in [0.87, 0.93]."""
    _, summary = run_historical_hindcast(n_draws=1000)
    for wkey, w in summary["windows"].items():
        oof = w["split_conformal_oof"]
        assert oof["lewis_excluded_from_cal_fold"] is True
        qs = oof["conformal_quantiles"]
        for qname in ("q50", "q90", "q95"):
            assert np.isfinite(qs[qname]) and qs[qname] > 0.0
        assert qs["q50"] <= qs["q90"] <= qs["q95"]
        assert 0.87 <= oof["empirical_coverage_90"] <= 0.93, (
            f"Conformal 90% coverage out of [0.87, 0.93] on {wkey}: {oof['empirical_coverage_90']}"
        )
    cw = summary["cross_window_temporal_conformal"]
    for qname in ("q50", "q90", "q95"):
        assert np.isfinite(cw["conformal_quantiles"][qname]) and cw["conformal_quantiles"][qname] > 0.0
