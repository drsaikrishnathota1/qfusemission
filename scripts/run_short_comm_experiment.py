"""Run the short communication experiment from the repository root."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qfusemission.experiment import run_experiment


if __name__ == "__main__":
    results = run_experiment()
    print(results.to_string(index=False))
