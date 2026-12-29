"""Generate 6 publication-grade, colorblind-safe (Okabe-Ito) 300-DPI figures in figures/."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import DATA_PROCESSED_DIR, FIGURES_DIR, OUTPUTS_DIR, ensure_dirs, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Colorblind-safe Okabe-Ito palette
OKABE = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)


def fig1_spatial_equilibrium_trajectories(cfg: dict) -> Path:
    """Figure 1: 25,000-draw Monte Carlo credible envelopes vs. Comparative Spatial Benchmarks A-D."""
    mc_df = pd.read_csv(OUTPUTS_DIR / "monte_carlo_fan_quantiles.csv")
    bench_df = pd.read_parquet(DATA_PROCESSED_DIR / "frontier_benchmarks.parquet")
    with open(OUTPUTS_DIR / "equilibrium_and_policy_control_summary.json", "r", encoding="utf-8") as fh:
        master = json.load(fh)

    mc_100 = mc_df[mc_df["horizon_year"] <= 100]
    fig, ax = plt.subplots(figsize=(9.5, 5.6))

    # Plot benchmark floors A, B, C, D (2024-2124)
    floor_styles = [
        ("floor_b", "Floor B: Cities 50k-999k (College-Town Bias)", OKABE["purple"], ":"),
        ("floor_a", "Floor A: Diversified Cities 250k-999k (Primary)", OKABE["vermillion"], "-"),
        ("floor_c", "Floor C: Mid-Size Metros 500k-999k CBSA", OKABE["orange"], "--"),
        ("floor_d", "Floor D: Rural Upper Decile (Non-Metro 90th Pct)", OKABE["green"], "-."),
    ]
    for fk, label, col, ls in floor_styles:
        sub = bench_df[(bench_df["floor_id"] == fk) & (bench_df["horizon_year"] >= 0) & (bench_df["horizon_year"] <= 100)]
        ax.plot(sub["year"], sub["ba_plus_share"] * 100, color=col, linestyle=ls, linewidth=2.1, label=label)

    # Plot Lewis County 25,000-draw Bayesian Monte Carlo fan
    ax.fill_between(mc_100["year"], mc_100["ba_p05"] * 100, mc_100["ba_p95"] * 100, color=OKABE["skyblue"], alpha=0.28, label="Lewis County 90% Posterior Interval (25,000 Draws)")
    ax.fill_between(mc_100["year"], mc_100["ba_p25"] * 100, mc_100["ba_p75"] * 100, color=OKABE["blue"], alpha=0.35)
    ax.plot(mc_100["year"], mc_100["ba_p50"] * 100, color=OKABE["blue"], linewidth=2.4, label="Lewis County Median Trajectory")

    s_eq = master["stationary_ceiling"]["s_eq_numerical_t300"] * 100
    ax.axhline(s_eq, color=OKABE["black"], linestyle=":", linewidth=1.4, label=f"Analytical Stationary Ceiling $s_{{eq}} = {s_eq:.1f}\\%$")

    # Annotate Floor B enclave bias
    ax.annotate(
        "+19.5 pp enclave\ndenominator bias",
        xy=(2042, 69.5),
        xytext=(2050, 66.0),
        fontsize=8.5,
        color=OKABE["purple"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OKABE["purple"], lw=1.1),
    )

    p_nc_a = master["monte_carlo"]["floors"]["floor_a"]["non_convergence_prob_h100"] * 100
    ax.text(
        2026,
        5.0,
        f"100-yr Non-Convergence Mass:\nFloor A = {p_nc_a:.2f}% | Floor B = {master['monte_carlo']['floors']['floor_b']['non_convergence_prob_h100']*100:.2f}%\nFloor C = {master['monte_carlo']['floors']['floor_c']['non_convergence_prob_h100']*100:.2f}% | Floor D = {master['monte_carlo']['floors']['floor_d']['non_convergence_prob_h100']*100:.2f}%",
        fontsize=8.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor=OKABE["gray"], alpha=0.9),
    )

    ax.set_title("Figure 1. Stationary Spatial Equilibrium Trajectories vs. Comparative Benchmarks (Lewis County, KY)")
    ax.set_xlabel("Projection Year")
    ax.set_ylabel("Adults Aged 25+ with Bachelor's Degree or Higher (%)")
    ax.set_xlim(2024, 2124)
    ax.set_ylim(0, 88)
    ax.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.92)

    out = FIGURES_DIR / "fig1_spatial_equilibrium_trajectories.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig2_seek_fiscal_doom_loop(cfg: dict) -> Path:
    """Figure 2: Kentucky SEEK erosion, HB 44 recall veto, and school-closure feedback."""
    df = pd.read_csv(OUTPUTS_DIR / "seek_fiscal_trajectories.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.7))

    base = df[df["scenario"] == "baseline_erosion"]
    cpi = df[df["scenario"] == "cpi_indexed_seek"]
    ref = df[df["scenario"] == "rural_equalization_reform"]

    ax1.plot(base["year"], base["total_seek_per_pupil"], color=OKABE["vermillion"], lw=2.3, label="Baseline (1.2%/yr Real SEEK Erosion)")
    ax1.plot(cpi["year"], cpi["total_seek_per_pupil"], color=OKABE["orange"], lw=2.0, ls="--", label="CPI-Indexed SEEK Base")
    ax1.plot(ref["year"], ref["total_seek_per_pupil"], color=OKABE["green"], lw=2.2, label="Rural Equalization Floor (+$1,150/pupil)")
    ax1.set_title("A. Real Per-Pupil SEEK Revenue (2024 Dollars)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Real Total SEEK Revenue ($ / ADA Pupil)")
    ax1.legend(loc="lower left", fontsize=8.2)

    ax2.plot(base["year"], base["consolidation_hazard"] * 100, color=OKABE["vermillion"], lw=2.3, label="Facility Consolidation Hazard (%)")
    ax2.plot(base["year"], base["hb44_override_veto_prob"] * 100, color=OKABE["purple"], lw=2.1, ls="--", label="HB 44 (>4%) Recall Veto Prob. (%)")
    ax2_twin = ax2.twinx()
    ax2_twin.plot(base["year"], base["parent_outmigration_multiplier"], color=OKABE["blue"], lw=2.2, ls="-.", label="Degreed-Parent Out-Migration Multiplier")
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.set_ylabel("Parent Out-Migration Multiplier (1.0 = Baseline)", color=OKABE["blue"])
    ax2_twin.tick_params(axis="y", labelcolor=OKABE["blue"])

    ax2.set_title("B. HB 44 Veto & School-Closure Feedback (Baseline)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Probability / Hazard (%)")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="lower right", fontsize=7.8)

    fig.suptitle("Figure 2. Kentucky SEEK School-Finance Erosion and House Bill 44 Fiscal Doom Loop", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig2_seek_fiscal_doom_loop.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig3_aa_highway_commuting_shed(cfg: dict) -> Path:
    """Figure 3: AA Highway corridor gravity decay & 200-year OMB 25% integration horizon."""
    corridor = pd.DataFrame(cfg["geography"]["corridor_counties"])
    traj = pd.read_csv(OUTPUTS_DIR / "commuting_shed_trajectories.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8))

    # Panel A: Distance from I-275 vs 2024 Core Commuting Share
    x_dist = corridor["dist_i275_mi"].to_numpy()
    y_share = corridor["core_commute_share_2024"].to_numpy() * 100.0
    ax1.plot(x_dist, y_share, marker="o", color=OKABE["blue"], lw=2.2, markersize=6.5, label="Observed 2024 Corridor Share")
    ax1.axhline(25.0, color=OKABE["vermillion"], ls="--", lw=1.6, label="Federal OMB 25% MSA Threshold")
    ax1.axvspan(45.0, 62.0, color=OKABE["orange"], alpha=0.14, label="Marchetti 45–60 Min Barrier Zone")

    for r in corridor.itertuples(index=False):
        short = r.name.split(",")[0].replace(" County", "")
        if "Tollesboro" in r.name:
            short = "Tollesboro\n(64.4 mi)"
        elif "Vanceburg" in r.name:
            short = "Vanceburg\n(81.5 mi)"
        ax1.annotate(short, (r.dist_i275_mi, r.core_commute_share_2024 * 100), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.6)

    ax1.set_title("A. AA Highway (KY-9) Commuting Decay (2024)")
    ax1.set_xlabel("Highway Distance from I-275 Wilder Beltway (Miles)")
    ax1.set_ylabel("Cincinnati Core Commuting Share (%)")
    ax1.set_ylim(0, 98)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: 200-year commuting share trajectories for Tollesboro & Vanceburg
    styles = [
        ("baseline_cincinnati", "tollesboro_west_lewis", "Tollesboro — Baseline Cincinnati", OKABE["blue"], "-"),
        ("baseline_cincinnati", "vanceburg_central_lewis", "Vanceburg — Baseline Cincinnati", OKABE["skyblue"], "--"),
        ("accelerated_metro_growth", "tollesboro_west_lewis", "Tollesboro — Accelerated Metro (4.5 mi/dec)", OKABE["orange"], "-"),
        ("corridor_speedup_av", "tollesboro_west_lewis", "Tollesboro — 70 mph + AV Marchetti Shift", OKABE["green"], "-."),
        ("ohio_river_bridge_hybrid", "tollesboro_west_lewis", "Tollesboro — Ohio River Bridge + Hybrid", OKABE["purple"], ":"),
    ]
    for reg, tgt, lbl, col, ls in styles:
        sub = traj[(traj["regime"] == reg) & (traj["target"] == tgt)].sort_values("year")
        ax2.plot(sub["year"], sub["cincy_core_commute_share"] * 100, color=col, ls=ls, lw=2.1, label=lbl)

    ax2.axhline(25.0, color=OKABE["vermillion"], ls="--", lw=1.6, label="OMB 25% MSA Threshold")
    ax2.set_title("B. 200-Year Cincinnati Integration Horizon (2024–2224)")
    ax2.set_xlabel("Projection Year")
    ax2.set_ylabel("Projected Core Commuting Share (%)")
    ax2.set_xlim(2024, 2224)
    ax2.set_ylim(0, 48)
    ax2.legend(loc="upper left", fontsize=7.6)

    fig.suptitle("Figure 3. AA Highway Spatial Gravity Barrier and Cincinnati Commuting-Shed Wavefront", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig3_aa_highway_commuting_shed.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig4_shapley_and_optimal_control(cfg: dict) -> Path:
    """Figure 4: Exact 4-player Shapley decomposition and optimal-control minimum BA+ impulse."""
    with open(OUTPUTS_DIR / "equilibrium_and_policy_control_summary.json", "r", encoding="utf-8") as fh:
        master = json.load(fh)

    shap = master["shapley_decomposition"]
    ctrl = master["optimal_control"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.8))

    # Panel A: Shapley values
    labels_map = {
        "wage_rent_sorting": "Roy-Borjas\nWage/Rent Sorting",
        "local_youth_completion": "Native Youth\nCompletion (14–22)",
        "spatial_commuting_distance": "AA Hwy Distance &\nRiver Barrier",
        "seek_fiscal_trap": "KY SEEK & HB 44\nFiscal Trap",
    }
    keys = list(labels_map.keys())
    vals = [shap["shapley_pp"][k] for k in keys]
    pcts = [shap["shapley_share_pct"][k] for k in keys]
    colors = [OKABE["vermillion"], OKABE["blue"], OKABE["orange"], OKABE["purple"]]

    y_pos = np.arange(len(keys))
    bars = ax1.barh(y_pos, vals, color=colors, height=0.58, edgecolor="black", linewidth=0.5)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([labels_map[k] for k in keys], fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Shapley Contribution to 50-Year BA+ Attainment Lift (pp)")
    ax1.set_title("A. Exact 4-Channel Shapley Decomposition (2074)")
    for b, v, p in zip(bars, vals, pcts):
        ax1.text(v + 0.35, b.get_y() + b.get_height() / 2, f"+{v:.2f} pp ({p:.1f}%)", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, max(vals) * 1.38)

    # Panel B: Optimal control minimum sustained annual BA+ inflow impulse
    horizons = [30, 50, 75]
    x = np.arange(len(horizons))
    w = 0.25
    for idx, (fk, lbl, col) in enumerate([
        ("floor_d", "Floor D (Rural 90th)", OKABE["green"]),
        ("floor_c", "Floor C (Mid-Size Metro)", OKABE["orange"]),
        ("floor_a", "Floor A (Primary Urban)", OKABE["vermillion"]),
    ]):
        inflows = [ctrl[fk][f"horizon_{h}yr"]["min_annual_ba_inflow_only"] for h in horizons]
        bars2 = ax2.bar(x + (idx - 1) * w, inflows, width=w, color=col, edgecolor="black", linewidth=0.5, label=lbl)
        for b, val in zip(bars2, inflows):
            ax2.text(b.get_x() + b.get_width() / 2, val + 18, f"{val:.0f}/yr", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    z_a50 = ctrl["floor_a"]["horizon_50yr"]["z_score_vs_1970_2024_nonmetro"]
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"{h}-Year Horizon" for h in horizons])
    ax2.set_ylabel("Minimum Sustained Annual Net BA+ Inflow (Adults/Yr)")
    ax2.set_title(f"B. Optimal-Control Impulse (Floor A 50-yr: z = +{z_a50:.1f}σ)")
    ax2.set_ylim(0, max(920, max(inflows) * 1.28))
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Figure 4. Causal Gap Decomposition and Optimal-Control Bifurcation Impulse", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig4_shapley_and_optimal_control.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig5_historical_3143_county_audit(cfg: dict) -> Path:
    """Figure 5: Empirical 1970-2024 scanner across all 3,143 U.S. counties."""
    panel = pd.read_parquet(DATA_PROCESSED_DIR / "us_counties_1970_2024_audit.parquet")
    nonmetro = panel[~panel["metro_1970"]]
    doc = panel[panel["is_documented_case"]]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    ax.scatter(
        nonmetro["dist_to_metro_core_mi"],
        nonmetro["ba_gain_1970_2024"] * 100,
        c=OKABE["skyblue"],
        alpha=0.35,
        s=14,
        label="Non-Metro U.S. Counties (1970–2024)",
    )
    ax.axvspan(60.0, 90.0, color=OKABE["orange"], alpha=0.14, label="Lewis County Distance Band (60–90 mi)")
    ax.axhline(20.0, color=OKABE["green"], ls="--", lw=1.4, label="+20 pp BA+ Convergence Threshold")

    ax.scatter(
        doc["dist_to_metro_core_mi"],
        doc["ba_gain_1970_2024"] * 100,
        c=OKABE["vermillion"],
        s=52,
        edgecolor="black",
        linewidth=0.6,
        zorder=5,
        label="Documented Outer-Ring Breakout Cases",
    )

    # Highlight Lewis County empirical position (~81.5 mi, ~+9.5 pp 1970-2024 gain)
    ax.scatter([81.5], [9.5], c=OKABE["black"], marker="D", s=85, zorder=6, label="Lewis County, KY (Vanceburg, 81.5 mi)")
    ax.annotate("Lewis Co., KY", (81.5, 9.5), xytext=(95, 5.5), fontsize=8.5, fontweight="bold", arrowprops=dict(arrowstyle="->", lw=1.1))

    # Annotate key documented breakout cases with collision-free offsets
    offset_map = {
        "Chatham": (8, 4),
        "Queen Anne": (8, 4),
        "Fauquier": (8, -4),
        "Scott": (10, 6),
        "Bastrop": (-56, -16),
    }
    for r in doc.itertuples(index=False):
        for key, xy_off in offset_map.items():
            if key in r.county_name:
                short = r.county_name.replace(" County", "")
                ax.annotate(
                    short,
                    (r.dist_to_metro_core_mi, r.ba_gain_1970_2024 * 100),
                    textcoords="offset points",
                    xytext=xy_off,
                    fontsize=7.8,
                    arrowprops=dict(arrowstyle="-", color=OKABE["gray"], lw=0.6) if key == "Bastrop" else None,
                )

    ax.set_title("Figure 5. 54-Year U.S. County Educational Convergence Audit (1970–2024, N = 3,143)", pad=12)
    ax.set_xlabel("Highway Distance to Nearest Mid/Large Metropolitan Core (Miles)")
    ax.set_ylabel("54-Year Adult BA+ Gain, 1970–2024 (pp)")
    ax.set_xlim(25, 210)
    ax.set_ylim(0, 44)
    ax.legend(loc="upper right", fontsize=8.0)

    out = FIGURES_DIR / "fig5_historical_3143_county_audit.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig6_policy_comparison_matrix(cfg: dict) -> Path:
    """Figure 6: Structured public-policy lever comparison matrix (2074 outcomes)."""
    df = pd.read_csv(OUTPUTS_DIR / "policy_comparison_matrix.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)

    y = np.arange(len(df))
    short_labels = [
        "Baseline (Status Quo)",
        "1. SEEK Formula Reform",
        "2. Vocational / Assoc. Pathway",
        "3. KY-9 Broadband & Remote",
        "4. Ohio River Bridge & Transit",
        "5. Regional Industrial Anchor",
        "6. Combined Package (1–5)",
    ]

    colors = [OKABE["gray"], OKABE["purple"], OKABE["skyblue"], OKABE["blue"], OKABE["orange"], OKABE["green"], OKABE["vermillion"]]
    bars1 = ax1.barh(y, df["ba_plus_2074"] * 100, color=colors, height=0.6, edgecolor="black", lw=0.5)
    ax1.axvline(cfg["benchmarks"]["floor_d"]["target_ba_2024"] * 100, color=OKABE["green"], ls="--", lw=1.6, label="Floor D: Rural 90th Pct (30.8%)")
    ax1.axvline(cfg["benchmarks"]["floor_a"]["target_ba_2024"] * 100, color=OKABE["vermillion"], ls=":", lw=1.8, label="Floor A: Urban Parity (57.7%)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(short_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Projected 2074 Adult BA+ Attainment (%)")
    ax1.set_title("A. 50-Year BA+ Attainment vs. Floors A & D")
    ax1.set_xlim(0, 64)
    for b, v in zip(bars1, df["ba_plus_2074"] * 100):
        ax1.text(v + 0.8, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.3, fontweight="bold")
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    bars2 = ax2.barh(y, df["eys_2074"], color=colors, height=0.6, edgecolor="black", lw=0.5)
    ax2.axvline(cfg["benchmarks"]["floor_d"]["target_eys_2024"], color=OKABE["green"], ls="--", lw=1.6, label="Floor D EYS (13.72 yrs)")
    ax2.axvline(cfg["benchmarks"]["floor_a"]["target_eys_2024"], color=OKABE["vermillion"], ls=":", lw=1.8, label="Floor A EYS (15.18 yrs)")
    ax2.set_xlabel("Projected 2074 Expected Years of Schooling (Years)")
    ax2.set_title("B. Continuous Expected Years of Schooling (EYS)")
    ax2.set_xlim(11.5, 15.8)
    for b, v in zip(bars2, df["eys_2074"]):
        ax2.text(v + 0.05, b.get_y() + b.get_height() / 2, f"{v:.2f} yr", va="center", fontsize=8.3, fontweight="bold")
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Figure 6. Public-Policy Lever Comparison Matrix for Lewis County, Kentucky (2074 Horizon)", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig6_policy_comparison_matrix.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig7_historical_hindcast_calibration(cfg: dict) -> Path:
    """Figure 7: Out-of-sample historical hindcast with uncalibrated vs. split-conformal calibration."""
    preds = pd.read_csv(DATA_PROCESSED_DIR / "hindcast_county_predictions.csv")
    with open(DATA_PROCESSED_DIR / "historical_hindcast_summary.json", "r", encoding="utf-8") as fh:
        hsum = json.load(fh)

    w14 = preds[preds["window"] == "1990_2010_to_2024"].sort_values("ba_pred_p50")
    s14 = hsum["windows"]["window_1990_2010_to_2024"]
    s24 = hsum["windows"]["window_1980_2000_to_2024"]
    oof14 = s14["split_conformal_oof"]
    oof24 = s24["split_conformal_oof"]
    cw = hsum["cross_window_temporal_conformal"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.1))

    # Panel A: Predicted vs Observed 2024 BA+ (14-yr holdout) showing BOTH raw & split-conformal 90% bands
    x_cal = w14["conf_oof_p50"].to_numpy() * 100.0
    y_obs = w14["ba_obs_2024"].to_numpy() * 100.0
    grid = np.linspace(8.0, 48.0, 80)

    # Uncalibrated 90% band (shifted by +mean_bias_pp relative to bias-corrected axis)
    raw_bias = float(s14["mean_bias_pp"])
    raw_hw90 = float(s14["mean_width_90_pp"]) / 2.0
    conf_hw90 = float(oof14["mean_width_90_pp"]) / 2.0

    ax1.fill_between(grid, grid - raw_bias - raw_hw90, grid - raw_bias + raw_hw90, color=OKABE["orange"], alpha=0.16, label=f"Uncalibrated 90% Band (Cov {s14['empirical_coverage_90']*100:.1f}%)")
    ax1.plot(grid, grid - raw_bias + raw_hw90, color=OKABE["orange"], ls=":", lw=1.1)
    ax1.plot(grid, grid - raw_bias - raw_hw90, color=OKABE["orange"], ls=":", lw=1.1)

    ax1.fill_between(grid, grid - conf_hw90, grid + conf_hw90, color=OKABE["blue"], alpha=0.22, label=f"Split-Conformal 90% Band (Cov {oof14['empirical_coverage_90']*100:.1f}%)")
    ax1.plot(grid, grid, color=OKABE["black"], ls="--", lw=1.4, label="45° Perfect Calibration")
    ax1.scatter(x_cal, y_obs, s=10, color=OKABE["blue"], alpha=0.32, edgecolor="none", label=f"Non-Metro Counties (N={s14['n_nonmetro_counties']:,})")

    lewis = w14[w14["fips"].astype(str) == "21135"].iloc[0]
    lx, ly = float(lewis["conf_oof_p50"]) * 100.0, float(lewis["ba_obs_2024"]) * 100.0
    ax1.scatter([lx], [ly], s=95, marker="D", color=OKABE["vermillion"], edgecolor="black", lw=0.8, zorder=6, label="Lewis County, KY (FIPS 21135)")
    ax1.annotate(
        f"Lewis Co., KY (Excluded Fold)\nConformal {lx:.1f}% | Obs {ly:.1f}%",
        xy=(lx, ly),
        xytext=(lx + 7.5, ly - 8.2),
        fontsize=7.8,
        fontweight="bold",
        color=OKABE["vermillion"],
        arrowprops=dict(arrowstyle="->", color=OKABE["vermillion"], lw=1.1),
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=OKABE["vermillion"], alpha=0.94),
    )

    ax1.set_title(f"A. 14-Yr Holdout: Raw vs. Split-Conformal 90% Bands\nRaw MAE {s14['mae_pp']:.2f} pp → Conformal MAE {oof14['mae_pp']:.2f} pp")
    ax1.set_xlabel("Conformal-Calibrated Predicted 2024 BA+ (%)")
    ax1.set_ylabel("Observed 2024 Adult BA+ Attainment (%)")
    ax1.set_xlim(8, 46)
    ax1.set_ylim(5, 48)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: Empirical Coverage Calibration Curves vs 45-degree Nominal Diagonal
    nom = np.array([50.0, 90.0, 95.0])
    raw14 = np.array([s14["empirical_coverage_50"], s14["empirical_coverage_90"], s14["empirical_coverage_95"]]) * 100.0
    raw24 = np.array([s24["empirical_coverage_50"], s24["empirical_coverage_90"], s24["empirical_coverage_95"]]) * 100.0
    cal14 = np.array([oof14["empirical_coverage_50"], oof14["empirical_coverage_90"], oof14["empirical_coverage_95"]]) * 100.0
    cal24 = np.array([oof24["empirical_coverage_50"], oof24["empirical_coverage_90"], oof24["empirical_coverage_95"]]) * 100.0
    cw14 = np.array([cw["empirical_coverage_50"], cw["empirical_coverage_90"], cw["empirical_coverage_95"]]) * 100.0

    ax2.plot([20, 100], [20, 100], color=OKABE["black"], ls="--", lw=1.5, label="45° Nominal Calibration Diagonal")
    ax2.plot(nom, cal14, marker="o", ms=7.0, color=OKABE["blue"], lw=2.3, label=f"OOF Split-Conformal 14-Yr (90%→{cal14[1]:.1f}%)")
    ax2.plot(nom, cal24, marker="s", ms=6.5, color=OKABE["green"], lw=2.1, ls="-.", label=f"OOF Split-Conformal 24-Yr (90%→{cal24[1]:.1f}%)")
    ax2.plot(nom, cw14, marker="^", ms=6.5, color=OKABE["purple"], lw=1.9, ls=":", label=f"Cross-Window Temporal Conformal (90%→{cw14[1]:.1f}%)")
    ax2.plot(nom, raw24, marker="v", ms=6.0, color=OKABE["orange"], lw=1.7, ls="--", label=f"Uncalibrated 24-Yr Raw (90%→{raw24[1]:.1f}%)")
    ax2.plot(nom, raw14, marker="x", ms=6.5, color=OKABE["vermillion"], lw=1.7, ls="--", label=f"Uncalibrated 14-Yr Raw (90%→{raw14[1]:.1f}%)")

    ax2.set_title("B. Empirical vs. Nominal Coverage Calibration Curves\n(5-Fold State-Stratified & Cross-Window Conformal)")
    ax2.set_xlabel("Nominal Prediction Interval Coverage (%)")
    ax2.set_ylabel("Empirical Coverage Across Real Non-Metro Counties (%)")
    ax2.set_xlim(42, 100)
    ax2.set_ylim(20, 102)
    ax2.set_xticks([50, 70, 90, 95])
    ax2.legend(loc="lower right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.95)

    fig.suptitle("Figure 7. Out-of-Sample Hindcast Validation & Split-Conformal Calibration (N = 1,993 Non-Metro Counties)", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig7_historical_hindcast_calibration.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig8_local_tax_limits_and_lchs_viability(cfg: dict) -> Path:
    """Figure 8: Six-case local tax limits (Cases A-E) and LCHS 350-student viability floor (Case F)."""
    traj = pd.read_csv(OUTPUTS_DIR / "six_case_fiscal_trajectories.csv")
    lchs = pd.read_csv(OUTPUTS_DIR / "lchs_viability_trajectories.csv")
    with open(OUTPUTS_DIR / "six_case_fiscal_audit.json", "r", encoding="utf-8") as fh:
        audit = json.load(fh)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Panel A: Per-pupil real revenue trajectories across Cases A-E vs. Required School Funding
    ax1.plot(traj["year"], traj["required_real_pp"], color=OKABE["black"], ls="--", lw=2.0, label="Required Real School Funding")
    ax1.plot(traj["year"], traj["case_e_real_pp"], color=OKABE["green"], lw=2.3, label="Case E: State SEEK Overhaul (0% Local Hike)")
    ax1.plot(traj["year"], traj["case_b_real_pp"], color=OKABE["purple"], ls="-.", lw=1.9, label="Case B: Pure Real 4% Compounding")
    ax1.plot(traj["year"], traj["case_c_real_pp"], color=OKABE["orange"], lw=2.1, label="Case C: Tier 2 Wall & HB 44 Recalls")
    ax1.plot(traj["year"], traj["case_d_real_pp"], color=OKABE["skyblue"], ls=":", lw=2.2, label="Case D: Permissive Ceiling (+$268/pupil)")
    ax1.fill_between(traj["year"], traj["case_a_real_high_inf_pp"], traj["case_a_real_low_inf_pp"], color=OKABE["vermillion"], alpha=0.16)
    ax1.plot(traj["year"], traj["case_a_real_pp"], color=OKABE["vermillion"], lw=2.3, label="Case A: Unilateral 4% Under Inflation")

    wall_yr = audit["case_c_tier2_voter_wall"]["tier2_unilateral_wall_calendar_year"]
    ax1.axvline(wall_yr, color=OKABE["orange"], ls=":", lw=1.5)
    ax1.annotate(
        f"KRS 157.440 Tier 2\nUnilateral Wall ({wall_yr})",
        xy=(wall_yr, 11800),
        xytext=(wall_yr + 6, 13400),
        fontsize=7.6,
        fontweight="bold",
        color=OKABE["orange"],
        arrowprops=dict(arrowstyle="->", color=OKABE["orange"], lw=1.0),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OKABE["orange"], alpha=0.94),
    )

    ax1.annotate(
        f"KRS 160.593 Permissive Cap\n(+$268/pupil; <5% of gap)",
        xy=(2064, float(traj.loc[traj["year"] == 2064, "case_d_real_pp"].iloc[0])),
        xytext=(2042, 4200),
        fontsize=7.6,
        color=OKABE["blue"],
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=OKABE["blue"], lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OKABE["skyblue"], alpha=0.92),
    )

    ax1.set_title("A. Real Per-Pupil Revenue Limits (Cases A–E, 2024$)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Real Revenue per Pupil (2024 Dollars)")
    ax1.set_xlim(2024, 2074)
    ax1.set_ylim(2500, 21500)
    ax1.legend(loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    # Panel B: LCHS Grades 9-12 Enrollment & Fixed Per-Pupil Overhead (Case F)
    ax2.fill_between(lchs["year"], lchs["lchs_enr_status_quo_p05"], lchs["lchs_enr_status_quo_p95"], color=OKABE["vermillion"], alpha=0.18)
    ax2.plot(lchs["year"], lchs["lchs_enr_status_quo_p50"], color=OKABE["vermillion"], lw=2.4, label="LCHS Enrollment — Status Quo (p50 & 90% CI)")
    ax2.fill_between(lchs["year"], lchs["lchs_enr_reform_p05"], lchs["lchs_enr_reform_p95"], color=OKABE["green"], alpha=0.16)
    ax2.plot(lchs["year"], lchs["lchs_enr_reform_p50"], color=OKABE["green"], lw=2.3, label="LCHS Enrollment — Comprehensive Reform")
    ax2.axhline(350.0, color=OKABE["black"], ls="--", lw=1.7, label="350-Student Comprehensive HS Viability Floor")

    breach_yr = audit["case_f_lchs_viability"]["status_quo_median_breach_year"]
    breach_p = audit["case_f_lchs_viability"]["status_quo_breach_prob_by_2074"] * 100.0
    if breach_yr is not None:
        ax2.scatter([breach_yr], [350.0], color=OKABE["vermillion"], s=65, zorder=6, edgecolor="black", lw=0.7)
        ax2.annotate(
            f"Breach ~{breach_yr}\n({breach_p:.0f}% prob. by 2074)",
            xy=(breach_yr, 350.0),
            xytext=(breach_yr - 22, 245.0),
            fontsize=7.8,
            fontweight="bold",
            color=OKABE["vermillion"],
            arrowprops=dict(arrowstyle="->", color=OKABE["vermillion"], lw=1.0),
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=OKABE["vermillion"], alpha=0.92),
        )

    ax2_twin = ax2.twinx()
    ax2_twin.plot(lchs["year"], lchs["lchs_fixed_overhead_pp_sq"], color=OKABE["blue"], ls="-.", lw=1.9, label="Fixed Overhead/Pupil — Status Quo ($)")
    ax2_twin.spines["top"].set_visible(False)
    ax2_twin.set_ylabel("Fixed LCHS Overhead per Student (2024$)", color=OKABE["blue"])
    ax2_twin.tick_params(axis="y", labelcolor=OKABE["blue"])
    ax2_twin.set_ylim(4500, 12500)

    ax2.set_title("B. Lewis County High School Viability Floor (Case F)")
    ax2.set_xlabel("Year")
    ax2.set_ylabel("LCHS Grades 9–12 Enrollment (Students)")
    ax2.set_xlim(2024, 2074)
    ax2.set_ylim(180, 760)
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.94)

    fig.suptitle("Figure 8. Statutory Local Tax Limits (KRS 160.470 / 157.440 / 160.593) and LCHS Viability", y=1.02, fontweight="bold")
    fig.tight_layout()
    out = FIGURES_DIR / "fig8_local_tax_limits_and_lchs_viability.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def generate_all_figures() -> list[Path]:
    """Generate all 8 publication-grade 300-DPI figures."""
    ensure_dirs()
    cfg = load_config()
    outputs = [
        fig1_spatial_equilibrium_trajectories(cfg),
        fig2_seek_fiscal_doom_loop(cfg),
        fig3_aa_highway_commuting_shed(cfg),
        fig4_shapley_and_optimal_control(cfg),
        fig5_historical_3143_county_audit(cfg),
        fig6_policy_comparison_matrix(cfg),
        fig7_historical_hindcast_calibration(cfg),
        fig8_local_tax_limits_and_lchs_viability(cfg),
    ]
    for p in outputs:
        logger.info("Generated figure -> %s", p.name)
    return outputs


if __name__ == "__main__":
    generate_all_figures()
