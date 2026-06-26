"""Evaluation metrics for Q-FuseMission assignments."""

from __future__ import annotations

import pandas as pd


def evaluate_assignment(selected: pd.DataFrame, runtime_s: float, method: str) -> dict:
    """Evaluate a selected UAV assignment set."""
    mission_success_rate = selected["mission_success_probability"].mean()
    avg_risk = selected["mission_risk_score"].mean()
    avg_energy = selected["energy_cost"].mean()
    avg_distance = selected["distance_to_target"].mean()
    avg_priority = selected["target_priority"].mean()

    mission_efficiency_score = mission_success_rate / (
        (avg_energy + 1e-6) * (runtime_s + 1e-6)
    )

    return {
        "method": method,
        "selected_assignments": int(len(selected)),
        "mission_success_rate_proxy": float(mission_success_rate),
        "avg_risk": float(avg_risk),
        "avg_energy": float(avg_energy),
        "avg_distance": float(avg_distance),
        "avg_target_priority": float(avg_priority),
        "planning_latency_s": float(runtime_s),
        "mission_efficiency_score": float(mission_efficiency_score),
    }
