"""End-to-end LineageVI analysis of mouse pancreatic endocrinogenesis.

Downloads the scVelo pancreas dataset and a GO gene-set library, trains the
model and writes the trained model, a few tables and figures to ``--out``.

    pip install "lineagevi[scvelo]"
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

import lineagevi as lvi  # noqa: E402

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
    parser.add_argument("--library", default="GO_Biological_Process_2025")
    parser.add_argument("--gmt", type=Path, help="use this GMT file instead of downloading one")
    parser.add_argument("--epochs-vae", type=int, default=400)
    parser.add_argument("--epochs-velocity", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    gmt = args.gmt or args.out / f"{args.library}.gmt"
    if not gmt.exists():
        lvi.pp.download_enrichr_library(args.library, gmt)
    adata = scv.datasets.pancreas()
    lvi.pp.preprocess(adata, gmt, n_top_genes=2000)
    sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False)
    print(f"{adata.n_obs} cells, {adata.n_vars} genes, {adata.varm['mask'].shape[1]} programs")

    # ----------------------------------------------------------------- model
    model = lvi.LineageVI(adata, cluster_key="leiden", seed=args.seed)
    history = model.fit(
        epochs_vae=args.epochs_vae,
        epochs_velocity=args.epochs_velocity,
        seed=args.seed,
        verbose=True,
    )
    model.annotate()
    model.save(args.out / "model.pt")
    history.to_csv(args.out / "history.csv", index=False)
    lvi.pl.loss_curves(history)
    plt.savefig(args.out / "loss_curves.png", dpi=150)

    # ------------------------------------------- does the flow make sense?
    for space, state, velocity in [
        ("genes", "Ms", "velocity"),
        ("programs", "X_lineagevi", "velocity_gp"),
    ]:
        scores = lvi.metrics.cross_boundary_correctness(
            adata, "clusters", TRANSITIONS, state=state, velocity=velocity
        )
        scores.to_csv(args.out / f"cross_boundary_{space}.csv", index=False)
        print(f"\nCross-boundary direction ({space}); +1 forward, -1 backward")
        print(scores.to_string(index=False))

    # ---------------------------------------------------------- stream plots
    sc.tl.umap(adata)
    scv.tl.velocity_graph(adata)
    scv.pl.velocity_embedding_stream(
        adata, color="clusters", show=False, save=str(args.out / "stream_genes.png")
    )
    programs = model.to_program_adata()
    programs.obsm["X_umap"] = adata.obsm["X_umap"]
    sc.pp.neighbors(programs, use_rep="X")
    scv.tl.velocity_graph(programs)
    scv.pl.velocity_embedding_stream(
        programs, color="clusters", show=False, save=str(args.out / "stream_programs.png")
    )

    # ----------------------------------------------------- program analysis
    differential = lvi.tl.differential(
        adata, "clusters", key="velocity_gp", feature_names=model.program_names
    )
    differential.to_csv(args.out / "differential_program_velocity.csv", index=False)

    # Programs with the most distinctive velocity in beta cells, along velocity pseudotime.
    scv.tl.velocity_pseudotime(adata)
    top = differential.query("group == 'Beta'")["feature"].head(4).tolist()
    lvi.pl.program_trends(adata, top, time_key="velocity_pseudotime")
    plt.savefig(args.out / "program_trends_beta.png", dpi=150)
    lvi.metrics.trend_consistency(adata, "velocity_pseudotime").to_csv(
        args.out / "trend_consistency.csv"
    )

    knockout = lvi.tl.perturb_genes(model, "Gcg", groupby="clusters", group="Alpha")
    knockout.programs.to_csv(args.out / "gcg_knockout_alpha_programs.csv")
    print("\nPrograms most affected by Gcg knock-out in alpha cells")
    print(knockout.programs.head(10).to_string())

    uncertainty = lvi.tl.velocity_uncertainty(model, space="program")
    uncertainty.to_csv(args.out / "velocity_uncertainty.csv")
    print(f"\nResults written to {args.out}/")


if __name__ == "__main__":
    main()
