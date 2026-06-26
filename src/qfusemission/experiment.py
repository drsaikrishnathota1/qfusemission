"""Experiment runner for the Q-FuseMission short communication."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import generate_dataset
from .evaluation import evaluate_assignment
from .optimizer import (
    ga_light_assignment,
    greedy_assignment,
    pso_light_assignment,
    qfusemission_assignment,
    random_assignment,
)

METHODS = (
    ("Random", random_assignment),
    ("Greedy", greedy_assignment),
    ("GA-light", ga_light_assignment),
    ("PSO-light", pso_light_assignment),
    ("Q-FuseMission", qfusemission_assignment),
)


def run_experiment(
    records: int = 100_000,
    n_uavs: int = 10,
    n_targets: int = 20,
    seed: int = 42,
    candidate_sample_per_scenario: int = 5_000,
    results_dir: str | Path = "results",
    tables_dir: str | Path = "tables",
) -> pd.DataFrame:
    """Run the compact short communication experiment."""
    results_path = Path(results_dir)
    tables_path = Path(tables_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    tables_path.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(records, n_uavs, n_targets, seed)
    df.to_csv(results_path / "qfusemission_dataset.csv", index=False)

    all_results: list[dict] = []
    for scenario, scenario_df in df.groupby("scenario"):
        candidates = scenario_df.sample(
            min(len(scenario_df), candidate_sample_per_scenario),
            random_state=seed,
        )
        for method_name, method_fn in METHODS:
            selected, runtime = method_fn(candidates, n_uavs)
            metrics = evaluate_assignment(selected, runtime, method_name)
            metrics["scenario"] = scenario
            all_results.append(metrics)

    result_df = pd.DataFrame(all_results)
    ordered_cols = [
        "scenario",
        "method",
        "selected_assignments",
        "mission_success_rate_proxy",
        "avg_risk",
        "avg_energy",
        "avg_distance",
        "avg_target_priority",
        "planning_latency_s",
        "mission_efficiency_score",
    ]
    result_df = result_df[ordered_cols]
    result_df.to_csv(tables_path / "qfusemission_results_table.csv", index=False)
    return result_df
