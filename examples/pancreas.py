"""End-to-end PathVelo analysis of mouse pancreatic endocrinogenesis.

Uses a bundled permissive-license (CC0 1.0 / CC BY 4.0) offline gene-set panel
(``"reactome"`` by default) and native Helmholtz-Hodge velocity pseudotime
(``pv.tl.pseudotime``) — zero external velocity or gene-set download dependencies
required for analysis.

    pip install "pathvelo[examples]"
    python examples/pancreas.py --out outputs/pancreas
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import scanpy as sc  # noqa: E402
import scvelo as scv  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402

import pathvelo as pv  # noqa: E402

#: Lineage relationships established for this dataset (Bastidas-Ponce et al., 2019).
TRANSITIONS = [
    ("Ductal", "Ngn3 low EP"),
    ("Ngn3 low EP", "Ngn3 high EP"),
    ("Ngn3 high EP", "Pre-endocrine"),
    ("Pre-endocrine", "Alpha"),
    ("Pre-endocrine", "Beta"),
    ("Pre-endocrine", "Delta"),
    ("Pre-endocrine", "Epsilon"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("outputs/pancreas"))
    parser.add_argument(
        "--panel",
        default="reactome",
        help="Built-in offline panel ('reactome', 'hallmark', 'go_bp') or path to a local GMT.",
    )
    parser.add_argument("--epochs-vae", type=int, default=400)
    parser.add_argument("--epochs-velocity", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    adata = scv.datasets.pancreas()
    pv.pp.preprocess(adata, args.panel, n_top_genes=2000)
    print(f"{adata.n_obs} cells, {adata.n_vars} genes, {adata.varm['mask'].shape[1]} programs")

    # ----------------------------------------------------------------- model
    model = pv.PathVelo(adata, seed=args.seed)
    history = model.fit(
        epochs_vae=args.epochs_vae,
        epochs_velocity=args.epochs_velocity,
        seed=args.seed,
        verbose=True,
    )
    model.annotate()
    model.fit_residual_programs("auto")
    model.save(args.out / "model.pt")
    history.to_csv(args.out / "history.csv", index=False)
    pv.pl.loss_curves(history)
    plt.savefig(args.out / "loss_curves.png", dpi=150)

    # ------------------------------------------- does the flow make sense?
    for space, state, velocity in [
        ("genes", "Ms", "velocity"),
        ("programs", "X_pathvelo", "velocity_gp"),
    ]:
        scores = pv.metrics.cross_boundary_correctness(
            adata, "clusters", TRANSITIONS, state=state, velocity=velocity
        )
        scores.to_csv(args.out / f"cross_boundary_{space}.csv", index=False)
        print(f"\nCross-boundary direction ({space}); +1 forward, -1 backward")
        print(scores.to_string(index=False))

    # ------------------------- native root/terminal states & Hodge pseudotime
    sc.pp.neighbors(adata, use_rep="X_pathvelo", key_added="umap_neighbors")
    sc.tl.umap(adata, neighbors_key="umap_neighbors")
    pt_df = pv.tl.pseudotime(adata, space="program")
    pt_df.to_csv(args.out / "pseudotime.csv")

    differential = pv.tl.differential(adata, "clusters", key="velocity_gp")
    differential.to_csv(args.out / "differential_program_velocity.csv", index=False)

    top = differential.query("group == 'Beta' and difference > 0")["feature"].head(4).tolist()
    if not top:
        top = differential.query("group == 'Beta'")["feature"].head(4).tolist()
    pv.pl.program_trends(adata, top, time_key="pathvelo_pseudotime")
    plt.savefig(args.out / "program_trends_beta.png", dpi=150)
    pv.metrics.trend_consistency(adata, "pathvelo_pseudotime").to_csv(
        args.out / "trend_consistency.csv"
    )

    knockout = model.perturb_programs(top[0], mode="clamp_low")
    knockout.programs.to_csv(args.out / "top_beta_program_clamp.csv")

    uncertainty = model.velocity_uncertainty(space="program")
    uncertainty.to_csv(args.out / "velocity_uncertainty.csv")
    print(f"\nResults written to {args.out}/")


if __name__ == "__main__":
    main()
