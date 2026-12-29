"""Spatial gravity and commuting-shed wave-front propagation along the AA Highway (KY-9 / KY-57).

Models Greater Cincinnati metropolitan commuting penetration from downtown Cincinnati and
the I-275 Wilder beltway through Campbell, Pendleton, Bracken, and Mason counties into
western Lewis County (Tollesboro, ~64.4 miles from I-275) and central Lewis County
(Vanceburg, ~81.5 miles from I-275).

Key structural mechanisms:
  1. Unbridged Ohio River northern border (0 bridges along 44 miles of frontage ->
     ~38-minute detour penalty to Maysville or Portsmouth crossings).
  2. Marchetti 45-to-60-minute daily one-way commuting ceiling encoded via nonlinear
     travel-time impedance decay.
  3. OMB 25% core-commuting MSA integration threshold.
  4. Two-regime spillover separation distinguishing selective remote-worker / retiree
     land-price appreciation (low-density exurban amenity sorting) from genuine
     commuter-driven metropolitan urbanization.
"""

from __future__ import annotations

import json
import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from shapely.geometry import Point

from src import DATA_PROCESSED_DIR, OUTPUTS_DIR, ensure_dirs, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def marchetti_commute_share(
    travel_time_min: np.ndarray | float,
    a0: float,
    tau: float,
    soft_ceil: float = 45.0,
    hard_ceil: float = 60.0,
) -> np.ndarray:
    """Marchetti-bounded gravity commuting share as a function of one-way drive time (minutes).

    Combines smooth exponential impedance decay exp(-tau * t) with a steep logistic
    Marchetti barrier penalty once one-way travel time exceeds 45-60 minutes.
    """
    t = np.asarray(travel_time_min, dtype=np.float64)
    base_decay = a0 * np.exp(-tau * np.maximum(0.0, t - 10.0))
    # Steep Marchetti cutoff centered at 58 minutes
    marchetti_gate = 1.0 / (1.0 + np.exp(0.16 * (t - hard_ceil)))
    # Preserve smooth behavior inside soft ceiling
    blend = np.where(t <= soft_ceil, 1.0, 0.35 + 0.65 * marchetti_gate)
    return np.clip(base_decay * blend, 0.001, 0.95)


def build_corridor_geodataframe(cfg: dict) -> gpd.GeoDataFrame:
    """Construct GeoPandas spatial representation of AA Highway corridor nodes."""
    nodes = cfg["geography"]["aa_highway_nodes"]
    rows = []
    cum_min_from_cbd = 0.0
    prev_dist = 0.0
    for idx, n in enumerate(nodes):
        d_cbd = float(n["dist_cbd_mi"])
        seg_mi = max(0.0, d_cbd - prev_dist)
        if idx > 0:
            cum_min_from_cbd += (seg_mi / float(n["speed_mph"])) * 60.0
        prev_dist = d_cbd
        rows.append(
            {
                "node": n["node"],
                "county": n["county"],
                "dist_i275_mi": float(n["dist_i275_mi"]),
                "dist_cbd_mi": d_cbd,
                "segment_speed_mph": float(n["speed_mph"]),
                "drive_time_cbd_min": round(cum_min_from_cbd, 1),
                "drive_time_i275_min": round(max(0.0, cum_min_from_cbd - 12.3), 1),
                "geometry": Point(float(n["lon"]), float(n["lat"])),
            }
        )
    gdf = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    return gdf


def calibrate_corridor_gravity(cfg: dict) -> dict[str, float]:
    """Fit Marchetti-gravity commuting decay parameters on the 2024 AA Highway corridor."""
    corridor = cfg["geography"]["corridor_counties"]
    cs = cfg["commuting_shed"]
    # Compute one-way travel time to Cincinnati employment core (weighted 55% I-275 ring, 45% CBD)
    times = []
    shares = []
    for c in corridor:
        d_i275 = max(0.0, float(c["dist_i275_mi"]))
        d_cbd = float(c["dist_cincy_cbd_mi"])
        t_eff = 0.55 * (d_i275 / 55.0 * 60.0 + 6.0) + 0.45 * (d_cbd / 51.0 * 60.0 + 8.0)
        if c["role"] == "metro_core":
            t_eff = 10.0
        times.append(t_eff)
        shares.append(float(c["core_commute_share_2024"]))

    t_arr = np.array(times)
    s_arr = np.array(shares)
    popt, _ = curve_fit(
        lambda t, a0, tau: marchetti_commute_share(
            t, a0, tau, cs["marchetti_soft_ceiling_min"], cs["marchetti_hard_ceiling_min"]
        ),
        t_arr,
        s_arr,
        p0=[0.88, 0.032],
        bounds=([0.50, 0.005], [0.98, 0.12]),
    )
    preds = marchetti_commute_share(t_arr, popt[0], popt[1], cs["marchetti_soft_ceiling_min"], cs["marchetti_hard_ceiling_min"])
    r2 = float(1.0 - np.sum((s_arr - preds) ** 2) / np.sum((s_arr - s_arr.mean()) ** 2))
    return {
        "a0_fit": round(float(popt[0]), 5),
        "tau_fit": round(float(popt[1]), 5),
        "fit_r2": round(r2, 4),
    }


def simulate_wavefront_propagation(
    cfg: dict,
    fit_params: dict[str, float],
    horizon_years: int = 200,
) -> tuple[pd.DataFrame, dict]:
    """Simulate commuting-shed wave-front expansion into Tollesboro and Vanceburg over 200 years.

    Evaluates four spatial regimes:
      1. baseline_cincinnati: ~2.35 mi/decade metro edge expansion, no Ohio River bridge.
      2. accelerated_metro_growth: ~4.50 mi/decade expansion (comparable to Columbus/Nashville).
      3. corridor_speedup_av: AA Highway 70 mph upgrade + autonomous commuting (+25% Marchetti ceiling).
      4. ohio_river_bridge_plus_hybrid: New Lewis County Ohio River bridge + 3-day hybrid work tolerance.
    Also separates Regime I (remote-worker / retiree land-price spillover) from Regime II
    (genuine OMB >= 25% daily commuter integration).
    """
    cs = cfg["commuting_shed"]
    base_year = int(cfg["study"]["base_year"])
    omb_thresh = float(cs["omb_core_commute_threshold"])
    a0 = fit_params["a0_fit"]
    tau = fit_params["tau_fit"]

    # Current OMB 25% wavefront edge sits near Brooksville/Bracken County (~39.5 mi from I-275)
    edge_2024_mi = 39.5
    targets = {
        "tollesboro_west_lewis": {"dist_i275_mi": 64.4, "dist_cbd_mi": 72.2, "base_speed_mph": 55.0},
        "vanceburg_central_lewis": {"dist_i275_mi": 81.5, "dist_cbd_mi": 89.3, "base_speed_mph": 54.0},
    }

    regimes = {
        "baseline_cincinnati": {"speed_mi_decade": float(cs["cincinnati_wavefront_base_speed_mi_per_decade"]), "road_mult": 1.00, "marchetti_mult": 1.00, "bridge_bonus": 0.00},
        "accelerated_metro_growth": {"speed_mi_decade": 4.50, "road_mult": 1.00, "marchetti_mult": 1.00, "bridge_bonus": 0.00},
        "corridor_speedup_av": {"speed_mi_decade": 3.10, "road_mult": 1.24, "marchetti_mult": 1.22, "bridge_bonus": 0.00},
        "ohio_river_bridge_hybrid": {"speed_mi_decade": 3.40, "road_mult": 1.12, "marchetti_mult": 1.28, "bridge_bonus": 0.032},
    }

    rows = []
    summary = {"gravity_fit": fit_params, "regimes": {}}

    for r_name, rcfg in regimes.items():
        summary["regimes"][r_name] = {}
        for t_name, tcfg in targets.items():
            crossing_year = None
            for h in range(horizon_years + 1):
                # Effective commuting distance shrinks as Cincinnati employment sub-centers expand outward
                wave_shift_mi = (rcfg["speed_mi_decade"] / 10.0) * h
                eff_dist_i275 = max(5.0, tcfg["dist_i275_mi"] - wave_shift_mi)
                eff_dist_cbd = max(10.0, tcfg["dist_cbd_mi"] - 0.65 * wave_shift_mi)

                eff_speed = tcfg["base_speed_mph"] * rcfg["road_mult"]
                drive_min = 0.55 * (eff_dist_i275 / eff_speed * 60.0 + 6.0) + 0.45 * (eff_dist_cbd / (eff_speed * 0.93) * 60.0 + 8.0)

                commute_share = float(
                    marchetti_commute_share(
                        drive_min,
                        a0,
                        tau,
                        soft_ceil=float(cs["marchetti_soft_ceiling_min"]) * rcfg["marchetti_mult"],
                        hard_ceil=float(cs["marchetti_hard_ceiling_min"]) * rcfg["marchetti_mult"],
                    )
                ) + rcfg["bridge_bonus"]
                commute_share = min(0.85, commute_share)

                # Two-regime spillover: remote-worker / retiree amenity share grows faster than physical commuting
                remote_share = min(0.18, float(cs["remote_worker_spillover_share_2024"]) * ((1.0 + 0.014) ** min(h, 60)))
                land_price_index = 100.0 * (1.0 + float(cs["remote_worker_land_price_elasticity"]) * (remote_share / 0.031 - 1.0) + 0.65 * commute_share)

                if crossing_year is None and commute_share >= omb_thresh:
                    crossing_year = base_year + h

                if h in (0, 25, 50, 75, 100, 150, 200) or h <= 100:
                    rows.append(
                        {
                            "regime": r_name,
                            "target": t_name,
                            "year": base_year + h,
                            "horizon_year": h,
                            "wavefront_edge_mi_from_i275": round(edge_2024_mi + wave_shift_mi, 2),
                            "effective_drive_time_min": round(drive_min, 1),
                            "cincy_core_commute_share": round(commute_share, 4),
                            "remote_amenity_share": round(remote_share, 4),
                            "land_price_index": round(land_price_index, 1),
                            "omb_integrated": bool(commute_share >= omb_thresh),
                        }
                    )

            sub = [r for r in rows if r["regime"] == r_name and r["target"] == t_name]
            sh_0 = next(r["cincy_core_commute_share"] for r in sub if r["horizon_year"] == 0)
            sh_50 = next(r["cincy_core_commute_share"] for r in sub if r["horizon_year"] == 50)
            sh_100 = next(r["cincy_core_commute_share"] for r in sub if r["horizon_year"] == 100)
            sh_200 = next(r["cincy_core_commute_share"] for r in sub if r["horizon_year"] == 200)
            t_0 = next(r["effective_drive_time_min"] for r in sub if r["horizon_year"] == 0)

            summary["regimes"][r_name][t_name] = {
                "drive_time_2024_min": t_0,
                "commute_share_2024": sh_0,
                "commute_share_2074_h50": sh_50,
                "commute_share_2124_h100": sh_100,
                "commute_share_2224_h200": sh_200,
                "omb_25pct_crossing_year": crossing_year,
                "years_to_omb_integration": (crossing_year - base_year) if crossing_year is not None else None,
            }

    return pd.DataFrame(rows), summary


def run_commuting_shed_model() -> tuple[pd.DataFrame, dict]:
    """Execute spatial commuting-shed model and persist GeoJSON, CSV, and JSON outputs."""
    ensure_dirs()
    cfg = load_config()
    gdf = build_corridor_geodataframe(cfg)
    gdf.to_file(DATA_PROCESSED_DIR / "aa_highway_corridor.geojson", driver="GeoJSON")

    fit = calibrate_corridor_gravity(cfg)
    traj_df, summary = simulate_wavefront_propagation(cfg, fit, horizon_years=200)
    traj_df.to_csv(OUTPUTS_DIR / "commuting_shed_trajectories.csv", index=False)

    with open(OUTPUTS_DIR / "commuting_shed_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    base_t = summary["regimes"]["baseline_cincinnati"]["tollesboro_west_lewis"]
    base_v = summary["regimes"]["baseline_cincinnati"]["vanceburg_central_lewis"]
    logger.info(
        "Commuting-shed calibrated (R2=%.4f) | Baseline OMB 25%% crossing: Tollesboro=%s, Vanceburg=%s",
        fit["fit_r2"],
        base_t["omb_25pct_crossing_year"],
        base_v["omb_25pct_crossing_year"],
    )
    return traj_df, summary


if __name__ == "__main__":
    run_commuting_shed_model()
