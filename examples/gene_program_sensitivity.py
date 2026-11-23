"""How much do the results depend on the choice of gene programs?

Trains LineageVI on the pancreas dataset once per gene-set collection and, for
each collection, once more with a shuffled mask (same structure, random gene
membership). It then reports

* what each collection looks like once matched to the data (size, redundancy),
* reconstruction and direction of the annotated programs against their shuffled
  control: what the annotation contributes beyond its structure,
* how well the gene-level velocities of all runs agree with each other.

    pip install -e ".[examples]"
    python examples/gene_program_sensitivity.py \\
        --libraries MSigDB_Hallmark_2020 Reactome_Pathways_2024 GO_Biological_Process_2025

Use ``lineagevi.pp.list_enrichr_libraries()`` to see the available libraries, or
pass your own files with ``--gmt``.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import anndata as ad
import pandas as pd
import scvelo as scv

import lineagevi as lvi

TRANSITIONS = [
    ("Ductal", "Ngn3 low EP"),
    ("Ngn3 low EP", "Ngn3 high EP"),
    ("Ngn3 high EP", "Pre-endocrine"),
    ("Pre-endocrine", "Alpha"),
    ("Pre-endocrine", "Beta"),
    ("Pre-endocrine", "Delta"),
    ("Pre-endocrine", "Epsilon"),
]


def train_and_score(
    adata: ad.AnnData, mask_key: str, args: argparse.Namespace
) -> tuple[dict, ad.AnnData]:
    """Train one model and return its scores and a slim AnnData holding its gene velocity."""
    data = adata.copy()
    model = lvi.LineageVI(data, mask_key=mask_key, seed=args.seed)
    history = model.fit(
        epochs_vae=args.epochs_vae, epochs_velocity=args.epochs_velocity, seed=args.seed
    )
    model.annotate()

    def direction(**keys) -> float:
        table = lvi.metrics.cross_boundary_correctness(data, "clusters", TRANSITIONS, **keys)
        return float(table["score"].mean())

    last = history.groupby("regime").last()
    scores = {
        "validation_reconstruction": float(last.loc["vae", "val_reconstruction"]),
        "validation_velocity_loss": float(last.loc["velocity", "val_loss"]),
        "direction_genes": direction(),
        "direction_programs": direction(state="X_lineagevi", velocity="velocity_gp"),
    }
    velocity = ad.AnnData(
        obs=data.obs[[]], var=data.var[[]], layers={"velocity": data.layers["velocity"]}
    )
    return scores, velocity


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--libraries", nargs="*", default=[], help="Enrichr library names")
    parser.add_argument("--gmt", nargs="*", type=Path, default=[], help="local GMT files")
    parser.add_argument("--out", type=Path, default=Path("outputs/gene_program_sensitivity"))
    parser.add_argument("--max-program-overlap", type=float, default=None)
    parser.add_argument("--epochs-vae", type=int, default=400)
    parser.add_argument("--epochs-velocity", type=int, default=150)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    collections = {path.stem: path for path in args.gmt}
    for name in args.libraries:
        collections[name] = args.out / f"{name}.gmt"
        if not collections[name].exists():
            lvi.pp.download_enrichr_library(name, collections[name])
    if not collections:
        parser.error("give at least one collection with --libraries or --gmt")

    raw = scv.datasets.pancreas()
    rows, velocities = [], {}
    for name, gmt in collections.items():
        adata = lvi.pp.preprocess(raw.copy(), gmt, max_program_overlap=args.max_program_overlap)
        lvi.pp.shuffle_gene_programs(adata, seed=args.seed)
        summary = lvi.pp.program_summary(adata)
        print(f"\n{name}: {summary['n_genes']:.0f} genes, {summary['n_programs']:.0f} programs")
        for label, mask_key in [("annotated", "mask"), ("shuffled", "mask_shuffled")]:
            scores, velocities[f"{name} ({label})"] = train_and_score(adata, mask_key, args)
            rows.append({"collection": name, "programs": label, **summary, **scores})
            print(f"  {label:<9} " + "  ".join(f"{k}={v:.3f}" for k, v in scores.items()))

    table = pd.DataFrame(rows)
    table.to_csv(args.out / "collections.csv", index=False)

    agreement = pd.DataFrame(1.0, index=list(velocities), columns=list(velocities))
    for a, b in itertools.combinations(velocities, 2):
        value = lvi.metrics.velocity_agreement(velocities[a], velocities[b]).median()
        agreement.loc[a, b] = agreement.loc[b, a] = value
    agreement.to_csv(args.out / "velocity_agreement.csv")

    print("\nMedian per-cell agreement of gene velocity between runs (shared genes):")
    print(agreement.round(2).to_string())
    print(f"\nResults written to {args.out}/")


if __name__ == "__main__":
    main()
