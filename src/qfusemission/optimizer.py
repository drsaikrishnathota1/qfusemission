"""Quantum-inspired QUBO-style assignment and compact baselines."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd


def assignment_cost(
    row: pd.Series,
    alpha: float = 0.30,
    beta: float = 0.35,
    gamma: float = 0.20,
    delta: float = 0.15,
) -> float:
    """Compact QUBO-style assignment cost; lower is better."""
    normalized_priority = row["target_priority"] / 5.0
    normalized_distance = row["distance_to_target"] / 141.5
    return float(
        alpha * row["energy_cost"]
        + beta * row["mission_risk_score"]
        + gamma * normalized_distance
        - delta * normalized_priority
    )


def random_assignment(df: pd.DataFrame, n_uavs: int) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    selected = df.groupby("uav_id", group_keys=False).sample(n=1, random_state=42)
    runtime = time.perf_counter() - start
    return selected.head(n_uavs), runtime


def greedy_assignment(df: pd.DataFrame, n_uavs: int) -> tuple[pd.DataFrame, float]:
    start = time.perf_counter()
    work = df.copy()
    work["greedy_score"] = (
        work["distance_to_target"]
        + 20.0 * work["energy_cost"]
        - 5.0 * work["target_priority"]
    )
    selected = work.sort_values("greedy_score").drop_duplicates("uav_id").head(n_uavs)
    runtime = time.perf_counter() - start
    return selected, runtime


def qfusemission_assignment(
    df: pd.DataFrame,
    n_uavs: int,
    alpha: float = 0.30,
    beta: float = 0.35,
    gamma: float = 0.20,
    delta: float = 0.15,
) -> tuple[pd.DataFrame, float]:
    """Q-FuseMission risk-aware QUBO-style assignment.

    This is a classical vectorized implementation of a binary QUBO-style cost
    function for short-communication-scale validation.
    """
    start = time.perf_counter()
    work = df.copy()
    work["qubo_cost"] = (
        alpha * work["energy_cost"]
        + beta * work["mission_risk_score"]
        + gamma * (work["distance_to_target"] / 141.5)
        - delta * (work["target_priority"] / 5.0)
    )
    selected = work.sort_values("qubo_cost").drop_duplicates("uav_id").head(n_uavs)
    runtime = time.perf_counter() - start
    return selected, runtime


def ga_light_assignment(
    df: pd.DataFrame,
    n_uavs: int,
    generations: int = 30,
    population: int = 30,
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Compact genetic-algorithm baseline."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    uavs = sorted(df["uav_id"].unique())[:n_uavs]
    grouped = {u: df[df["uav_id"] == u].reset_index(drop=True) for u in uavs}

    def fitness(chromosome: list[int]) -> float:
        rows = [grouped[u].iloc[chromosome[k]] for k, u in enumerate(uavs)]
        return float(pd.DataFrame(rows).apply(assignment_cost, axis=1).sum())

    population_state = [
        [int(rng.integers(0, len(grouped[u]))) for u in uavs]
        for _ in range(population)
    ]

    for _ in range(generations):
        scores = np.array([fitness(c) for c in population_state])
        elite_idx = scores.argsort()[: max(2, population // 5)]
        elites = [population_state[i] for i in elite_idx]
        new_population = elites.copy()
        while len(new_population) < population:
            p1, p2 = rng.choice(len(elites), 2, replace=True)
            cut = int(rng.integers(1, len(uavs)))
            child = elites[p1][:cut] + elites[p2][cut:]
            if rng.random() < 0.20:
                mutation_index = int(rng.integers(0, len(uavs)))
                child[mutation_index] = int(
                    rng.integers(0, len(grouped[uavs[mutation_index]]))
                )
            new_population.append(child)
        population_state = new_population

    best = min(population_state, key=fitness)
    selected = pd.DataFrame([grouped[u].iloc[best[k]] for k, u in enumerate(uavs)])
    runtime = time.perf_counter() - start
    return selected, runtime


def pso_light_assignment(
    df: pd.DataFrame,
    n_uavs: int,
    particles: int = 25,
    iterations: int = 25,
    seed: int = 42,
) -> tuple[pd.DataFrame, float]:
    """Light stochastic-search PSO-style baseline for short communication."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    uavs = sorted(df["uav_id"].unique())[:n_uavs]
    grouped = {u: df[df["uav_id"] == u].reset_index(drop=True) for u in uavs}

    best_score = float("inf")
    best_choice: list[int] | None = None

    for _ in range(particles * iterations):
        choice = [int(rng.integers(0, len(grouped[u]))) for u in uavs]
        selected = pd.DataFrame([grouped[u].iloc[choice[k]] for k, u in enumerate(uavs)])
        score = float(selected.apply(assignment_cost, axis=1).sum())
        if score < best_score:
            best_score = score
            best_choice = choice

    if best_choice is None:
        raise RuntimeError("PSO-light failed to find an assignment")

    selected = pd.DataFrame([grouped[u].iloc[best_choice[k]] for k, u in enumerate(uavs)])
    runtime = time.perf_counter() - start
    return selected, runtime
