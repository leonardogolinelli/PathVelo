"""Does LineageVI recover the direction of time without steady-state starting rates?

Trains small models from PyTorch random initialisation across three simulated
trajectories (half induced, all induced, all repressed) with both cell-specific
(default) and gene-shared degradation, and reports the net cross-boundary
direction across three seeds.

    python examples/direction_of_time.py
"""

from __future__ import annotations

import pandas as pd

import lineagevi as lvi

TRANSITIONS = [("early", "mid"), ("mid", "late"), ("late", "end")]
TRAJECTORIES = {"half induced": 0.5, "all induced": 1.0, "all repressed": 0.0}


def direction_score(induced_fraction: float, degradation: str, seed: int) -> float:
    """Net cross-boundary direction of a model trained from random rate initialisation."""
    adata = lvi.datasets.simulate(induced_fraction=induced_fraction)
    model = lvi.LineageVI(adata, degradation=degradation, seed=seed, device="cpu")
    model.fit(epochs_vae=100, epochs_velocity=100, seed=seed)
    model.annotate()
    return lvi.metrics.cross_boundary_correctness(adata, "stage", TRANSITIONS)["net"].mean()


def main() -> None:
    rows = [
        {
            "trajectory": name,
            "degradation": degradation,
            "seed": seed,
            "score": direction_score(fraction, degradation, seed),
        }
        for name, fraction in TRAJECTORIES.items()
        for degradation in ("cell", "gene")
        for seed in range(3)
    ]
    scores = pd.DataFrame(rows)
    print("Net cross-boundary direction (+1 forwards, -1 backwards; zero starting rates)")
    for name, how in (("mean of three seeds", "mean"), ("worst of three seeds", "min")):
        table = scores.pivot_table(
            index="trajectory",
            columns="degradation",
            values="score",
            aggfunc=how,
            sort=False,
        )
        print(f"\n{name}\n{table.round(2).to_string()}")

    adata = lvi.datasets.simulate()
    reference = lvi.metrics.cross_boundary_correctness(
        adata, "stage", TRANSITIONS, velocity="true_velocity"
    )
    print(f"\nTrue velocity scores {reference['net'].mean():.2f} on the same metric.")


if __name__ == "__main__":
    main()
