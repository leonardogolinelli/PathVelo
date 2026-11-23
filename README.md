# LineageVI

[![CI](https://github.com/leonardogolinelli/LineageVI/actions/workflows/ci.yml/badge.svg)](https://github.com/leonardogolinelli/LineageVI/actions/workflows/ci.yml)

RNA velocity resolved at the level of **gene programs**.

Most RNA velocity methods return one number per gene and cell, which is hard to
read biologically. LineageVI learns a latent space in which every dimension is
a known gene set (a GO term, a pathway, ...) and estimates velocity both per
gene and per program, so that a question like *"which pathways are being
switched on as progenitors become beta cells?"* has a direct answer.

This is research code that grew out of my master's thesis.

## How it works

```mermaid
flowchart LR
    X["unspliced + spliced"] --> E["encoder"] --> Z["z<br/>gene-program activity"]
    Z --> D["masked linear decoder"] --> R["reconstruction"]
    Z --> K["rate decoder"] --> P["α, β, γ<br/>per cell and gene"]
    P --> V["gene velocity<br/>ds/dt = βu − γs"]
    V --> G["program velocity<br/>v · W"]
    D -. "weights W" .-> G
```

Training happens in two regimes:

1. **Gene-program VAE.** An encoder maps total expression to a latent vector
   with one dimension per gene program. The decoder is linear and *masked*:
   a gene can only be reconstructed from the programs it belongs to. This is
   what ties each latent dimension to one named program.
2. **Velocity.** With the VAE frozen, a second network predicts transcription,
   splicing and degradation rates for every cell and gene from the latent
   state. Velocity follows from the usual splicing kinetics, and the network is
   trained so that each cell's velocity points towards one of its neighbours.

Gene-program velocity is the gene velocity projected onto the decoder weights.
Freezing the VAE in the second regime keeps the velocity objective from
distorting the interpretable latent space.

## Installation

```bash
git clone https://github.com/leonardogolinelli/LineageVI.git
cd LineageVI
pip install -e .              # core package
pip install -e ".[scvelo]"    # + scVelo/scanpy for real-data preprocessing and stream plots
```

## Quick start

The package ships a small simulator with known ground truth, so this runs in a
few seconds on a laptop without downloading anything:

```python
import lineagevi as lvi

adata = lvi.datasets.simulate()
model = lvi.LineageVI(adata)
model.fit(epochs_vae=100, epochs_velocity=100)
model.annotate()  # adds layers["velocity"], obsm["X_lineagevi"], obsm["velocity_gp"], ...

# Does the velocity cross known boundaries in the right direction? (+1 forward, -1 backward)
lvi.metrics.cross_boundary_correctness(
    adata, "stage", [("early", "mid"), ("mid", "late"), ("late", "end")]
)

# In-silico knock-out of one gene in one group of cells
knockout = lvi.tl.perturb_genes(model, "gene_0", groupby="stage", group="mid")
knockout.programs.head()
```

For real data, [`examples/pancreas.py`](examples/pancreas.py) runs the whole
analysis on the scVelo pancreas dataset: preprocessing with GO gene sets,
training, direction metrics, stream plots in gene and program space,
differential program velocity, a perturbation and uncertainty.

```bash
python examples/pancreas.py --out outputs/pancreas
```

### Input

`LineageVI` expects an `AnnData` with

| where | what |
| --- | --- |
| `layers["Mu"]`, `layers["Ms"]` | smoothed unspliced and spliced abundances |
| `varm["mask"]` | binary gene × program membership matrix |
| `uns["terms"]` | program names (optional) |
| `obsm["knn_indices"]` | indices of each cell's nearest neighbours |

`lvi.pp.preprocess(adata, "gene_sets.gmt")` produces all of these from raw
spliced/unspliced counts. Gene sets can be any GMT file;
`lvi.pp.download_enrichr_library` fetches one from Enrichr.

## What is in the package

| module | contents |
| --- | --- |
| `lvi.LineageVI` | build, `fit`, `get_outputs`, `annotate`, `to_program_adata`, `program_weights`, `save` / `load` |
| `lvi.pp` | `read_gmt`, `add_gene_programs`, `knn_indices`, `preprocess`, `download_enrichr_library` |
| `lvi.tl` | `differential` (one-vs-rest test on any layer), `perturb_genes`, `perturb_programs`, `velocity_uncertainty` |
| `lvi.metrics` | `cross_boundary_correctness`, `in_cluster_coherence` |
| `lvi.pl` | `phase_plane`, `loss_curves` |
| `lvi.datasets` | `simulate`: toy trajectory with ground-truth velocity |
| `lvi.module`, `lvi.training` | the PyTorch network, losses and the two-regime training loop |

## Limitations

- **Check the direction on your data.** The velocity loss rewards pointing at
  *any* neighbour, ahead or behind, so the arrow of time is constrained only by
  the kinetic equations. On the simulated data the learned direction is correct
  (cross-boundary score ≈ 0.90 over five seeds, against 0.92 for the true
  velocity), but this is not guaranteed on real data. Use
  `lvi.metrics.cross_boundary_correctness` with transitions you trust.
- **Not benchmarked.** There is no systematic comparison with scVelo, veloVI,
  cellDancer or DeepVelo yet.
- **Program velocities are projections.** Their scale depends on the size and
  weights of each program, so compare one program across cells rather than
  different programs with each other.
- **Perturbations are model predictions**, not experimentally validated
  effects. With hundreds of cells the paired test makes almost everything
  significant; rank by effect size.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The test suite trains small models on simulated data and takes a few seconds.

## Related work

LineageVI combines ideas from several methods: the masked linear decoder of
VEGA (Seninge et al., 2021) and expiMap (Lotfollahi et al., 2023),
cell-specific kinetic rates trained with a neighbour-direction loss as in
cellDancer (Li et al., 2023), the posterior-sampling uncertainty of veloVI
(Gayoso et al., 2024), and the preprocessing and visualisation tools of scVelo
(Bergen et al., 2020).

## License

MIT
