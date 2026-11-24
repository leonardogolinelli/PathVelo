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
    Z --> K["rate decoder"] --> P["α, β per cell and gene<br/>γ per gene"]
    P --> V["gene velocity<br/>ds/dt = βu − γs"]
    V --> G["program velocity<br/>v · W"]
    D -. "weights W" .-> G
```

Training happens in two regimes:

1. **Gene-program VAE.** An encoder maps total expression to a latent vector
   with one dimension per gene program. The decoder is linear, *masked* and
   non-negative: a gene can only be reconstructed from the programs it belongs
   to, and a higher program activity can only raise its member genes. This is
   what ties each latent dimension to one named program and gives its sign a
   meaning.
2. **Velocity.** With the VAE frozen, a second network predicts a
   transcription and a splicing rate for every cell and gene from the latent
   state; the degradation rate is one learned value per gene
   ([why](#why-the-degradation-rate-is-shared-between-cells)). Velocity follows
   from the usual splicing kinetics, and the network is trained so that each
   cell's velocity points towards one of its neighbours.

Gene-program velocity is the total (unspliced + spliced) gene velocity projected
onto the decoder weights.
Freezing the VAE in the second regime keeps the velocity objective from
distorting the interpretable latent space.

## Why the degradation rate is shared between cells

Earlier versions predicted all three kinetic rates separately for every cell.
That gives the model so much freedom that a velocity field and its reversal fit
the training loss equally well. On human bone marrow, a model that is pointed
forwards during the first fifth of training and then left alone stays forwards,
and ends at the same loss as the backwards solution it reaches otherwise. Which
of the two a run ends in is then settled early in training, by chance, one
lineage at a time.

Measured during development on four datasets (mouse pancreas, human bone
marrow, mouse gastrulation at E7.5 and the mouse erythroid lineage from one
sequencing batch), over 30 transitions between cell types whose direction is
known, in 20 runs that differ only in their random seed:

| degradation rate | forwards in every run | backwards in every run | direction depends on the run |
| --- | --- | --- | --- |
| per cell and gene (`degradation="cell"`) | 8 | 6 | 16 |
| per gene (`degradation="gene"`, default) | 19 | 7 | 4 |

With one degradation rate per gene, no transition differs by more than 0.17
(on a scale from -1 to 1) between any two of the 20 runs, and the four
undecided ones are those where the score is about zero. A result that changes
with the seed cannot be reported, so this is the default.

What it costs, and what it does not:

- **Kinetics are still cell-specific.** Transcription and splicing rates are
  predicted per cell, and 78 to 97% of genes rise in some of the cells that
  express them and fall in others (95 to 98% with cell-specific degradation).
  The share of genes that fall in nearly every cell expressing them goes from
  2-3% to 3-21%, depending on the dataset.
- **They still add something over fixed rates.** Counting every gene equally,
  and only genes that scVelo's dynamical model fits, LineageVI gives the right
  sign for 72 to 90% of the changes genes undergo across the known transitions
  on three of the datasets, against 49 to 59% for scVelo's dynamical model,
  which has one set of rates per gene. On human bone marrow it is 42% against
  46%: better on the monocyte and dendritic-cell steps, worse on the steps
  where its lineage direction is backwards (next point).
- **Reproducible is not the same as right.** Seven transitions are backwards in
  every run. Six are in human bone marrow (the steps out of the earliest stem
  cells and into and along the red-cell lineage). There the splicing signal
  itself points backwards, a known limit of splicing-based velocity in
  erythroid maturation (Barile et al., 2021), and scVelo's dynamical model is
  backwards on the same six. The seventh is the step into pancreatic epsilon
  cells, which at the gene level is decided by one gene (Ghrl); at the
  gene-program level that step is forwards.
- **Not every dataset prefers it.** On the gastrulation data the two steps
  into blood progenitors are clearer with cell-specific degradation.
- **Rates are not measurements.** With degradation fixed per gene, a gene that
  falls in some cells does so through a low splicing rate there; read the
  sign and size of velocities, not the individual rates.

The shared degradation rate is meant to be used with the default starting
point, `rate_init="common_time_scale"`; with the classic starting point
(`"steady_state"`) the direction changes between runs on pancreas and bone
marrow and is backwards on two erythroid steps. `LineageVI(adata, degradation="cell")` restores cell-specific
degradation.

## Installation

```bash
git clone https://github.com/leonardogolinelli/LineageVI.git
cd LineageVI
pip install -e .              # core package
pip install -e ".[examples]"  # + scVelo for the stream plots in the examples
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
knockout = model.perturb_genes("gene_0", groupby="stage", group="mid")
knockout.programs.head()

# Program activity and program velocity along (pseudo)time
lvi.pl.program_trends(adata, ["program_1", "program_2"], time_key="time")
```

For real data, [`examples/pancreas.py`](examples/pancreas.py) runs the whole
analysis on the scVelo pancreas dataset: preprocessing with GO gene sets,
training, direction metrics, stream plots in gene and program space, program
trends along velocity pseudotime, differential program velocity, a perturbation
and uncertainty.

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
spliced/unspliced counts, using scanpy only. Gene sets can be any GMT file; see
[Choosing gene programs](#choosing-gene-programs).

## Choosing gene programs

The gene programs define the latent space, so everything reported per program
depends on which collection you use. There is no single right answer, but the
choice can be made deliberately:

```python
lvi.pp.list_enrichr_libraries()  # what Enrichr offers, with size and coverage
gmt = lvi.pp.download_enrichr_library("MSigDB_Hallmark_2020", "gene_sets/hallmark.gmt")

lvi.pp.preprocess(adata, gmt, max_genes_per_program=300, max_program_overlap=0.5)
lvi.pp.program_summary(adata)  # size, coverage and redundancy on your genes

lvi.pp.shuffle_gene_programs(adata)  # control: same structure, random membership
control = lvi.LineageVI(adata, mask_key="mask_shuffled")
```

- **Granularity.** A compact curated collection such as `MSigDB_Hallmark_2020`
  (50 sets) gives a coarse, readable view but leaves many genes uncovered, and
  uncovered genes are dropped. Large collections such as
  `GO_Biological_Process_2025` or `Reactome_Pathways_2024` cover more genes but
  contain many overlapping terms; limit program size and overlap, and check
  `program_summary` before training.
- **Species.** Most Enrichr libraries use human symbols. Matching ignores case,
  which works for mouse genes that share their name with the human orthologue
  and silently loses the others.
- **Always run the shuffled control.** It keeps the size and overlap of every
  program and randomises which genes belong together. On the simulated data,
  gene-level velocity is almost unaffected by shuffling (agreement 0.99), while
  the annotated programs reconstruct expression better (validation error 0.10
  against 0.68) and give program velocities that follow program activity more
  closely (trend consistency 0.98 against 0.88). Whatever your collection
  achieves beyond its control is what the annotation contributes.
- **Report robustness.**
  [`examples/gene_program_sensitivity.py`](examples/gene_program_sensitivity.py)
  repeats the analysis for several collections and their controls and compares
  the resulting velocities with `lvi.metrics.velocity_agreement`.

## What is in the package

| module | contents |
| --- | --- |
| `lvi.LineageVI` | build, `fit`, `get_outputs`, `annotate`, `to_program_adata`, `program_weights`, `program_contributions`, `perturb_genes`, `perturb_programs`, `velocity_uncertainty`, `save` / `load` |
| `lvi.pp` | `preprocess`, `add_gene_programs`, `moments`, `knn_indices`, `read_gmt`; gene programs: `list_enrichr_libraries`, `download_enrichr_library`, `program_summary`, `program_overlap`, `remove_redundant_programs`, `shuffle_gene_programs` |
| `lvi.tl` | `differential`: one-vs-rest test on any layer or program matrix |
| `lvi.metrics` | `cross_boundary_correctness`, `steady_state_agreement`, `in_cluster_coherence`, `trend_consistency`, `velocity_agreement` |
| `lvi.pl` | `phase_plane`, `program_trends`, `loss_curves` |
| `lvi.datasets` | `simulate`: toy trajectory with ground-truth velocity |
| `lvi.module`, `lvi.training` | the PyTorch network, losses and the two-regime training loop |

## Limitations

- **Check the direction of time on your data.** The velocity loss rewards
  pointing at *any* neighbour, ahead or behind, so it cannot tell a velocity
  field from its reversal; the starting point of the rate decoder and the
  shared degradation rate decide. With a constant initialisation, simulated
  trajectories in which every gene is switched on are learned backwards (net
  cross-boundary score -0.76). LineageVI therefore starts the rate decoder at
  the steady-state solution, which gives the right direction in every
  simulated setting (0.91 to 0.92, against 0.93 for the true velocity). This
  inherits the steady-state assumption that the most extreme cells of each
  gene are close to equilibrium, and on real data the direction is
  reproducible but not always right (see
  [above](#why-the-degradation-rate-is-shared-between-cells)). So check it:
  use `lvi.metrics.cross_boundary_correctness` with transitions you trust and
  read its `net` column, and `lvi.metrics.steady_state_agreement`, which
  needs no labels;
  [`examples/direction_of_time.py`](examples/direction_of_time.py) reproduces
  the simulated comparison.
- **Not benchmarked.** There is no systematic comparison with scVelo, veloVI,
  cellDancer or DeepVelo yet.
- **Program activities are relative.** The decoder weights are non-negative,
  so a higher activity means higher expression of the member genes, and a
  positive program velocity means they are, on weighted balance, being
  upregulated. Zero has no special meaning and activities can be negative. A
  member gene that moves against the rest of its program gets a weight near
  zero, which `model.program_weights()` shows. On the simulated data the
  constraint costs nothing in reconstruction or direction.
  `LineageVI(adata, positive_decoder=False)` lifts it and lets a program act
  as a contrast between two groups of genes, at the price of a sign that is
  set by a convention and can differ between runs.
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
The exact package versions of the environment used for development are pinned in
[`requirements-lock.txt`](requirements-lock.txt).

## Related work

LineageVI combines ideas from several methods: the masked linear decoder of
VEGA (Seninge et al., 2021) and expiMap (Lotfollahi et al., 2023),
cell-specific transcription and splicing rates trained with a
neighbour-direction loss as in cellDancer (Li et al., 2023), the posterior-sampling uncertainty of veloVI
(Gayoso et al., 2024), and the preprocessing and visualisation tools of scVelo
(Bergen et al., 2020).

## License

MIT
