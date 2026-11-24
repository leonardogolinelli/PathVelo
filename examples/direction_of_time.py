"""Which way does the learned velocity point, and what decides it?

The neighbour loss is satisfied equally well by a field that runs forwards and
by one that runs backwards, so the initialisation of the rate decoder picks
the solution. This script trains small models on simulated trajectories with
known direction and compares the three initialisations, with the default
(one degradation rate per gene) and with cell-specific degradation. The score
is the net cross-boundary direction: how well cells point across a known
boundary, minus the same for the boundary taken the wrong way round. It runs
in a few minutes on a laptop.

    python examples/direction_of_time.py
"""

from __future__ import annotations

import pandas as pd

import lineagevi as lvi

TRANSITIONS = [("early", "mid"), ("mid", "late"), ("late", "end")]
TRAJECTORIES = {"half induced": 0.5, "all induced": 1.0, "all repressed": 0.0}


def direction_score(induced_fraction: float, rate_init: str, degradation: str, seed: int) -> float:
    """Net cross-boundary direction of a model trained on one simulated trajectory."""
    adata = lvi.datasets.simulate(induced_fraction=induced_fraction)
    model = lvi.LineageVI(
        adata, rate_init=rate_init, degradation=degradation, seed=seed, device="cpu"
    )
    model.fit(epochs_vae=100, epochs_velocity=100, seed=seed)
    model.annotate()
    return lvi.metrics.cross_boundary_correctness(adata, "stage", TRANSITIONS)["net"].mean()


def main() -> None:
    rows = [
        {
            "trajectory": name,
            "degradation": degradation,
            "rate_init": rate_init,
            "seed": seed,
            "score": direction_score(fraction, rate_init, degradation, seed),
        }
        for name, fraction in TRAJECTORIES.items()
        for degradation in ("gene", "cell")
        for rate_init in ("constant", "steady_state", "common_time_scale")
        for seed in range(3)
    ]
    scores = pd.DataFrame(rows)
    print("Net cross-boundary direction (+1 forwards, -1 backwards)")
    for name, how in (("mean of three seeds", "mean"), ("worst of three seeds", "min")):
        table = scores.pivot_table(
            index=["degradation", "trajectory"],
            columns="rate_init",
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
