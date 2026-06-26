# Q-FuseMission

**Q-FuseMission: Quantum-Inspired Risk-Aware Multi-UAV Mission Planning Under Jamming and GPS Spoofing**

This repository contains a compact, reproducible research codebase for a short communication paper. The project focuses on one clean contribution: a quantum-inspired QUBO-style mission assignment mechanism combined with AI-derived risk scoring for resilient multi-UAV planning under communication jamming and GPS spoofing.

## Short Communication Scope

- **Problem:** Multi-UAV mission assignment under cyber-physical disruption.
- **Threats:** Communication jamming and GPS spoofing.
- **Core method:** AI-based risk scoring + QUBO-style quantum-inspired assignment.
- **Baselines:** Random, Greedy, Genetic Algorithm-light, PSO-light.
- **Evaluation:** Mission success proxy, risk, energy cost, planning latency, and mission efficiency score.

## Repository Structure

```text
qfusemission/
├── configs/                     # Reproducible experiment configuration
├── manuscript/                  # Short communication outline and notes
├── scripts/                     # One-command experiment runners
├── src/qfusemission/            # Main research package
├── tests/                       # Basic sanity tests
├── tables/                      # Generated manuscript-ready tables
├── results/                     # Generated datasets and raw outputs, ignored by Git
└── figures/                     # Generated figures, ignored by Git except .gitkeep
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_short_comm_experiment.py
```

## Main Output

After running the experiment, the manuscript-ready results table is saved to:

```text
tables/qfusemission_results_table.csv
```

The generated synthetic dataset is saved to:

```text
results/qfusemission_dataset.csv
```

## Method Summary

For UAV \(i\) and target \(j\), the assignment variable is:

\[
x_{ij} \in \{0,1\}
\]

The compact QUBO-style assignment cost is:

\[
C_{ij}=\alpha E_{ij}+\beta R_{ij}+\gamma D_{ij}-\delta P_j
\]

where \(E_{ij}\) is energy cost, \(R_{ij}\) is mission risk, \(D_{ij}\) is normalized distance, and \(P_j\) is target priority.

## Research Positioning

This is a **quantum-inspired** study. The repository does not claim quantum advantage or require quantum hardware. The QUBO-style formulation is solved using efficient classical computation to validate practical mission-planning behavior.

## Citation Placeholder

If this code is used, cite the associated manuscript after publication.
