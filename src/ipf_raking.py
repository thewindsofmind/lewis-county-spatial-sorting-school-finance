"""Iterative Proportional Fitting (IPF) raking solver for Lewis County, Kentucky.

Resolves Census PUMS under-100,000 population suppression by raking Northeastern
Kentucky PUMA (2101100) microdata onto Lewis County's exact marginal distributions
across:
  - Single-year age: 0..90 (91 strata)
  - Sex: male, female (2 strata)
  - Five educational attainment tiers: less_than_hs, hs_diploma, some_college_assoc,
    bachelors, graduate (5 strata, constrained to exact Lewis County 25+ shares)
  - Migration status: stayer, recent_inmigrant (2 strata)

Asserts L1 marginal convergence error < 1e-8 across every marginal table and
exact conservation of total population (13,080) and adult 25+ population (9,100).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src import (
    DATA_PROCESSED_DIR,
    EDU_TIERS,
    EDU_YEARS,
    OUTPUTS_DIR,
    ensure_dirs,
    load_config,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEXES = ["male", "female"]
MIG_STATUSES = ["stayer", "recent_inmigrant"]


def build_target_marginals(cfg: dict) -> dict[str, np.ndarray]:
    """Construct exact Lewis County 2024 marginal distributions."""
    base = cfg["lewis_baseline"]
    total_pop = float(base["total_population"])      # 13,080
    adult_25_plus = float(base["adult_25_plus"])     # 9,100
    youth_0_24 = total_pop - adult_25_plus           # 3,980

    # Single-year age marginal (0..90) calibrated to median age 43.4, youth=3,980, 25+=9,100
    ages = np.arange(0, 91)
    youth_shape = np.array(
        [1.0 - 0.008 * a + 0.04 * np.exp(-0.5 * ((a - 14.0) / 5.0) ** 2) for a in range(25)],
        dtype=float,
    )
    youth_marginal = youth_shape / youth_shape.sum() * youth_0_24

    adult_ages = np.arange(25, 91)
    adult_shape = (
        1.0
        + 0.34 * np.exp(-0.5 * ((adult_ages - 59.0) / 14.0) ** 2)
        - 0.22 * np.exp(-0.5 * ((adult_ages - 28.0) / 6.0) ** 2)
    ) * np.where(adult_ages <= 68, 1.0, np.exp(-0.088 * (adult_ages - 68)))
    adult_marginal = adult_shape / adult_shape.sum() * adult_25_plus

    age_marginal = np.concatenate([youth_marginal, adult_marginal])

    # Sex marginal (50.1% male, 49.9% female in rural Lewis County)
    sex_marginal = np.array([0.501 * total_pop, 0.499 * total_pop], dtype=float)

    # Education marginal for adults 25+ (exact Lewis County 5-tier vector)
    edu_shares_25p = np.array([t["share_25_plus"] for t in base["education_tiers"]], dtype=float)
    edu_shares_25p = edu_shares_25p / edu_shares_25p.sum()
    edu_marginal_25p = edu_shares_25p * adult_25_plus

    # Migration marginal (2.2% annual recent in-migrants across all ages)
    mig_marginal = np.array([0.978 * total_pop, 0.022 * total_pop], dtype=float)

    return {
        "age": age_marginal,
        "sex": sex_marginal,
        "edu_25_plus": edu_marginal_25p,
        "migration": mig_marginal,
    }


def rake_ipf_tensor(
    seed_tensor: np.ndarray,
    marginals: dict[str, np.ndarray],
    tol: float = 1e-10,
    max_iter: int = 500,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run Iterative Proportional Fitting on 4D tensor (age=91, sex=2, edu=5, mig=2).

    Enforces:
      - Exact age marginal (axes 0) across all 91 ages
      - Exact sex marginal (axis 1)
      - Exact 25+ education marginal (axis 2 for age >= 25)
      - Exact migration marginal (axis 3)
    """
    arr = seed_tensor.astype(np.float64).copy()
    arr = arr * (marginals["age"].sum() / arr.sum())

    target_age = marginals["age"]
    target_sex = marginals["sex"]
    target_edu_25p = marginals["edu_25_plus"]
    target_mig = marginals["migration"]

    l1_errors = {}
    for it in range(1, max_iter + 1):
        # 1. Age marginal (0..90)
        cur_age = arr.sum(axis=(1, 2, 3))
        scale_age = np.divide(target_age, cur_age, out=np.ones_like(target_age), where=cur_age > 0)
        arr *= scale_age[:, None, None, None]

        # 2. Education marginal restricted to adults 25+ (exact Lewis County 25+ attainment)
        cur_edu_25p = arr[25:].sum(axis=(0, 1, 3))
        scale_edu = np.divide(target_edu_25p, cur_edu_25p, out=np.ones_like(target_edu_25p), where=cur_edu_25p > 0)
        arr[25:] *= scale_edu[None, None, :, None]

        # 3. Sex marginal (all ages)
        cur_sex = arr.sum(axis=(0, 2, 3))
        scale_sex = np.divide(target_sex, cur_sex, out=np.ones_like(target_sex), where=cur_sex > 0)
        arr *= scale_sex[None, :, None, None]

        # 4. Migration marginal (all ages)
        cur_mig = arr.sum(axis=(0, 1, 2))
        scale_mig = np.divide(target_mig, cur_mig, out=np.ones_like(target_mig), where=cur_mig > 0)
        arr *= scale_mig[None, None, None, :]

        # Re-check L1 errors across all 4 marginals
        err_age = float(np.abs(arr.sum(axis=(1, 2, 3)) - target_age).sum())
        err_sex = float(np.abs(arr.sum(axis=(0, 2, 3)) - target_sex).sum())
        err_edu = float(np.abs(arr[25:].sum(axis=(0, 1, 3)) - target_edu_25p).sum())
        err_mig = float(np.abs(arr.sum(axis=(0, 1, 2)) - target_mig).sum())
        max_err = max(err_age, err_sex, err_edu, err_mig)
        if max_err < tol:
            l1_errors = {
                "iterations": it,
                "l1_age": err_age,
                "l1_sex": err_sex,
                "l1_edu_25_plus": err_edu,
                "l1_migration": err_mig,
                "max_l1_error": max_err,
            }
            break
    else:
        l1_errors = {
            "iterations": max_iter,
            "l1_age": err_age,
            "l1_sex": err_sex,
            "l1_edu_25_plus": err_edu,
            "l1_migration": err_mig,
            "max_l1_error": max_err,
        }

    return arr, l1_errors


def run_ipf_raking() -> tuple[pd.DataFrame, dict]:
    """Load PUMA 2101100 seed, rake onto Lewis County marginals, verify L1 < 1e-8."""
    ensure_dirs()
    cfg = load_config()
    seed_path = DATA_PROCESSED_DIR / "puma_2101100_seed.parquet"
    if not seed_path.exists():
        from src.data_ingest import run_ingestion
        run_ingestion(attempt_live=False)

    seed_df = pd.read_parquet(seed_path)
    seed_tensor = np.zeros((91, len(SEXES), len(EDU_TIERS), len(MIG_STATUSES)), dtype=np.float64)
    sex_map = {s: i for i, s in enumerate(SEXES)}
    edu_map = {e: i for i, e in enumerate(EDU_TIERS)}
    mig_map = {m: i for i, m in enumerate(MIG_STATUSES)}

    for row in seed_df.itertuples(index=False):
        seed_tensor[row.age, sex_map[row.sex], edu_map[row.education], mig_map[row.migration_status]] = (
            row.puma_weight
        )

    marginals = build_target_marginals(cfg)
    raked, diagnostics = rake_ipf_tensor(seed_tensor, marginals, tol=1e-10, max_iter=600)

    assert diagnostics["max_l1_error"] < 1e-8, (
        f"IPF failed L1 convergence threshold (<1e-8): {diagnostics['max_l1_error']}"
    )

    # Convert back to tidy Parquet table
    rows = []
    for a in range(91):
        for s_i, sex in enumerate(SEXES):
            for e_i, edu in enumerate(EDU_TIERS):
                for m_i, mig in enumerate(MIG_STATUSES):
                    w = float(raked[a, s_i, e_i, m_i])
                    if w > 0.0:
                        rows.append(
                            {
                                "age": a,
                                "sex": sex,
                                "education": edu,
                                "migration_status": mig,
                                "population": w,
                            }
                        )
    raked_df = pd.DataFrame(rows)
    out_parquet = DATA_PROCESSED_DIR / "lewis_raked_population_2024.parquet"
    raked_df.to_parquet(out_parquet, index=False)

    # Compute summary verification metrics
    pop_25p = raked[25:].sum()
    edu_25p_shares = raked[25:].sum(axis=(0, 1, 3)) / pop_25p
    ba_plus = float(edu_25p_shares[3] + edu_25p_shares[4])
    eys = float(np.dot(edu_25p_shares, EDU_YEARS))

    summary = {
        "total_population": float(raked.sum()),
        "adult_25_plus_population": float(pop_25p),
        "youth_0_24_population": float(raked[:25].sum()),
        "adult_25_plus_edu_shares": {e: round(float(edu_25p_shares[i]), 6) for i, e in enumerate(EDU_TIERS)},
        "ba_plus_share_25_plus": round(ba_plus, 6),
        "expected_years_schooling_25_plus": round(eys, 4),
        "convergence": diagnostics,
    }
    with open(OUTPUTS_DIR / "ipf_raking_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    logger.info(
        "IPF raking converged in %d iterations (max L1=%.2e) | Pop=%.1f | 25+=%.1f | BA+=%.3f | EYS=%.3f",
        diagnostics["iterations"],
        diagnostics["max_l1_error"],
        summary["total_population"],
        summary["adult_25_plus_population"],
        ba_plus,
        eys,
    )
    return raked_df, summary


if __name__ == "__main__":
    run_ipf_raking()
