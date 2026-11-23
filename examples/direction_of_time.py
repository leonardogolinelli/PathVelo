"""Which way does the learned velocity point, and what decides it?

The neighbour loss is satisfied equally well by a field that runs forwards and
by one that runs backwards, so the initialisation of the rate decoder picks
the solution. This script trains small models on simulated trajectories with
known direction and compares the two initialisations. It runs in under a
minute on a laptop.

    python examples/direction_of_time.py
"""

from __future__ import annotations

import pandas as pd

import lineagevi as lvi

TRANSITIONS = [("early", "mid"), ("mid", "late"), ("late", "end")]
TRAJECTORIES = {"half induced": 0.5, "all induced": 1.0, "all repressed": 0.0}


def direction_score(induced_fraction: float, rate_init: str, seed: int) -> float:
    """Mean cross-boundary correctness of a model trained on one simulated trajectory."""
    adata = lvi.datasets.simulate(induced_fraction=induced_fraction)
    model = lvi.LineageVI(adata, rate_init=rate_init, seed=seed, device="cpu")
    model.fit(epochs_vae=100, epochs_velocity=100, seed=seed)
    model.annotate()
    return lvi.metrics.cross_boundary_correctness(adata, "stage", TRANSITIONS)["score"].mean()


def main() -> None:
    rows = [
        {
            "trajectory": name,
            "rate_init": rate_init,
            "seed": seed,
            "score": direction_score(fraction, rate_init, seed),
        }
        for name, fraction in TRAJECTORIES.items()
        for rate_init in ("constant", "steady_state")
        for seed in range(2)
    ]
    table = pd.DataFrame(rows).pivot_table(
        index="trajectory", columns="rate_init", values="score", sort=False
    )
    print("Cross-boundary direction (+1 forwards, -1 backwards), mean of two seeds\n")
    print(table.round(2).to_string())

    adata = lvi.datasets.simulate()
    reference = lvi.metrics.cross_boundary_correctness(
        adata, "stage", TRANSITIONS, velocity="true_velocity"
    )
    print(f"\nTrue velocity scores {reference['score'].mean():.2f} on the same metric.")


if __name__ == "__main__":
    main()
