"""Interactive Streamlit Dashboard for Sensor-Fault-Aware Smart Irrigation RL.

Run with:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import os
import sys

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from agents.baselines import (
    FaultAwareHeuristicPolicy,
    FixedSchedulePolicy,
    NaiveThresholdPolicy,
    OraclePolicy,
)
from agents.q_learning import QLearningAgent
from config import (
    ACTION_LABELS,
    CROP_PROFILES,
    FAULT_SCENARIOS,
    MODELS_DIR,
    PLOTS_DIR,
    RESULTS_DIR,
)
from evaluation.evaluate import discover_agents, rollout_episode

st.set_page_config(
    page_title="Smart Irrigation RL Dashboard",
    page_icon="💧",
    layout="wide",
)

st.title("Sensor-Fault-Aware RL for Smart Irrigation")
st.caption(
    "Distinguishing genuine soil dryness from faulty or misleading sensor readings to save water and protect crop health."
)

# --- Sidebar Controls ---
st.sidebar.header("Simulation Controls")
crop = st.sidebar.selectbox("Crop Type", options=list(CROP_PROFILES.keys()), format_func=lambda c: CROP_PROFILES[c].name)
fault_scenario = st.sidebar.selectbox(
    "Sensor Fault Scenario",
    options=list(FAULT_SCENARIOS),
    index=list(FAULT_SCENARIOS).index("mixed"),
)
season = st.sidebar.selectbox("Weather Season", options=["mixed", "dry_hot", "temperate", "monsoon"])
seed = st.sidebar.number_input("Random Seed", min_value=0, max_value=99999, value=42, step=1)

available = discover_agents(crop=crop)
agent_names = [a[0] for a in available]
selected_name = st.sidebar.selectbox("Irrigation Agent", options=agent_names, index=min(2, len(agent_names) - 1))
compare_naive = st.sidebar.checkbox("Compare side-by-side vs Naive Threshold", value=True)

selected_tuple = next(a for a in available if a[0] == selected_name)
_, selected_policy, selected_fa, selected_sb3 = selected_tuple

tab_sim, tab_bench, tab_about = st.tabs(["Live Simulation", "Benchmark & Fault Metrics", "Methodology & Crop Profiles"])

# --- TAB 1: Live Simulation ---
with tab_sim:
    summary, trace_df = rollout_episode(
        policy=selected_policy,
        crop=crop,
        fault_scenario=fault_scenario,
        season=season,
        fault_aware=selected_fa,
        seed=int(seed),
        is_sb3=selected_sb3,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Water Used", f"{summary['water_liters']:.1f} L")
    c2.metric("Healthy Moisture Time", f"{summary['healthy_pct']:.1f}%")
    c3.metric("Avg Crop Stress", f"{summary['avg_crop_stress']:.3f}")
    c4.metric("Unnecessary Watering", f"{summary['unnecessary_pct']:.1f}%")
    c5.metric("Fault Detection F1", f"{summary['fault_f1']:.2f}")

    if compare_naive and selected_name != "Naive Threshold":
        naive_sum, _ = rollout_episode(
            policy=NaiveThresholdPolicy(crop=crop),
            crop=crop,
            fault_scenario=fault_scenario,
            season=season,
            fault_aware=False,
            seed=int(seed),
            is_sb3=False,
        )
        saved_l = naive_sum["water_liters"] - summary["water_liters"]
        pct_saved = (saved_l / max(1e-6, naive_sum["water_liters"])) * 100.0
        stress_delta = summary["avg_crop_stress"] - naive_sum["avg_crop_stress"]
        st.info(
            f"**vs. Naive Threshold on the exact same weather & faults:** "
            f"Water difference: **{saved_l:+.1f} L ({pct_saved:+.1f}% saved)** | "
            f"Crop stress change: **{stress_delta:+.3f}** | "
            f"Unnecessary watering: **{summary['unnecessary_pct']:.1f}%** vs **{naive_sum['unnecessary_pct']:.1f}%**"
        )

    # Moisture & Reliability Chart
    profile = CROP_PROFILES[crop]
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True)
    t = trace_df["step"]

    axes[0].axhspan(profile.moisture_min, profile.moisture_max, color="#86efac", alpha=0.25, label="Healthy Band")
    axes[0].plot(t, trace_df["observed_moisture"], color="#ef4444", linestyle="--", alpha=0.55, label="Raw Sensor (Observed)")
    axes[0].plot(t, trace_df["fused_moisture"], color="#2563eb", linewidth=2.0, label="Predicted / Fused Belief")
    axes[0].plot(t, trace_df["true_moisture"], color="#16a34a", linewidth=2.0, label="True Soil Moisture")
    axes[0].set_ylabel("Moisture (%)")
    axes[0].set_title(f"{selected_name} | Crop: {profile.name} | Fault: {fault_scenario} | Season: {season}")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8.5)
    axes[0].grid(alpha=0.25)

    axes[1].plot(t, trace_df["sensor_reliability"], color="#7c3aed", linewidth=2.0, label="Sensor Reliability Score")
    axes[1].axhline(0.55, color="#6b7280", linestyle=":", label="Suspected Fault Threshold")
    fault_pts = trace_df[trace_df["actual_fault"]]
    if not fault_pts.empty:
        axes[1].scatter(fault_pts["step"], fault_pts["sensor_reliability"], color="#dc2626", s=22, label="Actual Fault Step")
    axes[1].set_ylabel("Reliability (0–1)")
    axes[1].set_ylim(-0.05, 1.08)
    axes[1].legend(loc="lower left", ncol=3, fontsize=8.5)
    axes[1].grid(alpha=0.25)

    axes[2].bar(t, trace_df["water_liters"], color="#0ea5e9", alpha=0.85, label="Irrigation Water (L)")
    ax2 = axes[2].twinx()
    ax2.plot(t, trace_df["crop_stress"], color="#dc2626", linewidth=1.6, label="Crop Stress (0–1)")
    ax2.set_ylabel("Crop Stress")
    ax2.set_ylim(-0.05, 1.05)
    axes[2].set_ylabel("Water (L)")
    axes[2].set_xlabel("Time Step (6-hour intervals)")
    axes[2].legend(loc="upper left", fontsize=8.5)
    ax2.legend(loc="upper right", fontsize=8.5)
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Inspect Step-by-Step Decision Log"):
        display_df = trace_df[
            [
                "step",
                "true_moisture",
                "observed_moisture",
                "fused_moisture",
                "sensor_reliability",
                "fault_type",
                "rainfall_mm",
                "temperature_c",
                "action",
                "water_liters",
                "crop_stress",
                "unnecessary_irrigation",
            ]
        ].copy()
        display_df["action_label"] = display_df["action"].map(ACTION_LABELS)
        st.dataframe(display_df, use_container_width=True)

# --- TAB 2: Benchmark Results ---
with tab_bench:
    summary_path = os.path.join(RESULTS_DIR, f"benchmark_summary_{crop}.csv")
    fd_path = os.path.join(RESULTS_DIR, f"fault_detection_{crop}.csv")
    if os.path.exists(summary_path):
        st.subheader(f"Benchmark Table ({CROP_PROFILES[crop].name})")
        df_sum = pd.read_csv(summary_path)
        scen_filter = st.selectbox("Filter Fault Scenario", options=["ALL"] + list(FAULT_SCENARIOS), index=8)
        view_df = df_sum if scen_filter == "ALL" else df_sum[df_sum["fault_scenario"] == scen_filter]
        st.dataframe(view_df, use_container_width=True)

        if os.path.exists(fd_path):
            st.subheader("Sensor Reliability Estimator Performance")
            st.dataframe(pd.read_csv(fd_path), use_container_width=True)

        plot_files = [
            os.path.join(PLOTS_DIR, f"mixed_fault_comparison_{crop}.png"),
            os.path.join(PLOTS_DIR, f"pareto_water_vs_stress_{crop}.png"),
            os.path.join(PLOTS_DIR, f"learning_curves_{crop}.png"),
        ]
        for pf in plot_files:
            if os.path.exists(pf):
                st.image(pf, use_container_width=True)
    else:
        st.warning(
            f"No precomputed benchmark found for `{crop}` yet. Run:\n\n"
            f"`python -m evaluation.run_all --crop {crop} --episodes 800`"
        )

# --- TAB 3: Methodology ---
with tab_about:
    st.subheader("How Sensor-Fault Awareness Works")
    st.markdown(
        """
        1. **Soil Water-Balance Physics Model**: Predicts next-step moisture $\\hat{M}_t$ from prior belief, applied irrigation, rainfall, temperature, and humidity (evapotranspiration).
        2. **Multi-Check Reliability Estimator**: Computes a continuous trust score $\\rho_t \\in [0, 1]$ using:
           - Innovation residual $|y_t - \\hat{M}_t|$
           - Rail saturation / disconnect detection ($0\\%$ or $100\\%$, NaN dropout)
           - Rolling-window variance check for stuck-at sensors
           - Rainfall and irrigation cross-consistency check
        3. **Adaptive Belief Fusion**: Blends raw sensor reading and physics prediction weighted by $\\rho_t$, shielding the RL agent from false dryness spikes and frozen sensors.
        4. **Algorithms Supported**: Tabular Q-Learning, Deep Q-Network (DQN), and Proximal Policy Optimization (PPO), benchmarked against Fixed Schedule, Naive Threshold, Fault-Aware Rule, and Oracle.
        """
    )
    st.subheader("Crop Profiles")
    crop_rows = [
        {
            "Crop": p.name,
            "Healthy Min (%)": p.moisture_min,
            "Healthy Max (%)": p.moisture_max,
            "Wilting Point (%)": p.wilting_point,
            "Saturation (%)": p.saturation_point,
            "ET Multiplier (Kc)": p.et_multiplier,
        }
        for p in CROP_PROFILES.values()
    ]
    st.dataframe(pd.DataFrame(crop_rows), use_container_width=True)
