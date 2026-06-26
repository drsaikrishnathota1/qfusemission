"""Synthetic multi-UAV mission data generation for Q-FuseMission."""

from __future__ import annotations

import numpy as np
import pandas as pd

SCENARIOS = ("normal", "jamming", "gps_spoofing", "combined_attack")


def generate_dataset(
    n_records: int = 100_000,
    n_uavs: int = 10,
    n_targets: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic UAV-to-target mission records.

    The generated data intentionally remains compact for a short communication.
    It simulates normal, jammed, GPS-spoofed, and combined-attack conditions.
    """
    if n_records <= 0:
        raise ValueError("n_records must be positive")
    if n_uavs <= 0 or n_targets <= 0:
        raise ValueError("n_uavs and n_targets must be positive")

    rng = np.random.default_rng(seed)

    scenario = rng.choice(SCENARIOS, size=n_records, p=[0.30, 0.25, 0.25, 0.20])
    uav_id = rng.integers(0, n_uavs, size=n_records)
    target_id = rng.integers(0, n_targets, size=n_records)

    uav_x = rng.uniform(0, 100, size=n_records)
    uav_y = rng.uniform(0, 100, size=n_records)
    target_x = rng.uniform(0, 100, size=n_records)
    target_y = rng.uniform(0, 100, size=n_records)
    distance = np.sqrt((uav_x - target_x) ** 2 + (uav_y - target_y) ** 2)

    altitude = rng.uniform(50, 300, size=n_records)
    velocity = rng.uniform(5, 30, size=n_records)
    battery = rng.uniform(20, 100, size=n_records)
    target_priority = rng.integers(1, 6, size=n_records)

    signal_strength = rng.normal(0.85, 0.08, size=n_records)
    gps_error = rng.normal(2.0, 1.0, size=n_records)
    camera_confidence = rng.normal(0.88, 0.07, size=n_records)
    rf_noise = rng.normal(0.15, 0.06, size=n_records)

    jamming_level = np.zeros(n_records)
    spoofing_level = np.zeros(n_records)

    jam_idx = np.isin(scenario, ["jamming", "combined_attack"])
    spoof_idx = np.isin(scenario, ["gps_spoofing", "combined_attack"])

    jamming_level[jam_idx] = rng.uniform(0.45, 1.0, size=int(jam_idx.sum()))
    spoofing_level[spoof_idx] = rng.uniform(0.35, 1.0, size=int(spoof_idx.sum()))

    signal_strength[jam_idx] -= rng.uniform(0.25, 0.55, size=int(jam_idx.sum()))
    rf_noise[jam_idx] += rng.uniform(0.20, 0.50, size=int(jam_idx.sum()))
    gps_error[spoof_idx] += rng.uniform(8, 35, size=int(spoof_idx.sum()))
    disrupted_idx = jam_idx | spoof_idx
    camera_confidence[disrupted_idx] -= rng.uniform(0.02, 0.15, size=int(disrupted_idx.sum()))

    signal_strength = np.clip(signal_strength, 0.05, 1.0)
    gps_error = np.clip(gps_error, 0.1, 50)
    camera_confidence = np.clip(camera_confidence, 0.05, 1.0)
    rf_noise = np.clip(rf_noise, 0.01, 1.0)

    energy_cost = (distance / 100.0) * (1.0 + velocity / 40.0) * (1.0 + altitude / 500.0)
    energy_cost = np.clip(energy_cost, 0.01, 2.5)

    mission_risk_score = (
        0.28 * jamming_level
        + 0.28 * spoofing_level
        + 0.15 * (gps_error / 50.0)
        + 0.12 * rf_noise
        + 0.10 * (1.0 - camera_confidence)
        + 0.05 * (1.0 - battery / 100.0)
        + 0.02 * (distance / 141.5)
    )
    mission_risk_score = np.clip(mission_risk_score, 0.0, 1.0)

    mission_success_probability = (
        0.95
        - 0.55 * mission_risk_score
        - 0.20 * energy_cost
        + 0.03 * target_priority
        + 0.10 * camera_confidence
        + 0.05 * signal_strength
    )
    mission_success_probability = np.clip(mission_success_probability, 0.02, 0.98)
    mission_success = rng.binomial(1, mission_success_probability)

    return pd.DataFrame(
        {
            "scenario": scenario,
            "uav_id": uav_id,
            "target_id": target_id,
            "uav_x": uav_x,
            "uav_y": uav_y,
            "target_x": target_x,
            "target_y": target_y,
            "distance_to_target": distance,
            "altitude": altitude,
            "velocity": velocity,
            "battery_level": battery,
            "target_priority": target_priority,
            "signal_strength": signal_strength,
            "gps_error": gps_error,
            "jamming_level": jamming_level,
            "spoofing_level": spoofing_level,
            "camera_confidence": camera_confidence,
            "rf_noise": rf_noise,
            "energy_cost": energy_cost,
            "mission_risk_score": mission_risk_score,
            "mission_success_probability": mission_success_probability,
            "mission_success": mission_success,
        }
    )
