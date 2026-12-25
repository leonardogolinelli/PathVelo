# PathVelo

[![CI](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml/badge.svg)](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/pathvelo.svg)](https://pypi.org/project/pathvelo/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/pancreas_quickstart.ipynb)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25304639-blue.svg)](https://doi.org/10.5281/zenodo.25304639)

RNA velocity resolved at the level of **gene programs**.

Most RNA velocity tools return one rate of change per gene and cell, leaving biological interpretation to post-hoc enrichment tests. PathVelo learns a pathway-structured latent space where each coordinate corresponds to an annotated gene set (a pathway, GO term, or custom signature) and estimates velocity at both the gene and program levels, directly answering questions such as *"which pathways turn on or shut down as progenitors commit to beta cells?"*

https://github.com/user-attachments/assets/2ccb1175-627b-4863-b6f3-89eb8b0d8eeb

## Overview & Capabilities

![Overview of PathVelo](https://raw.githubusercontent.com/leonardogolinelli/PathVelo/main/docs/overview.png)

PathVelo runs in three stages:

1. **Shared library-size normalization & local smoothing.** Unspliced and spliced (or newly synthesized and total) counts are scaled by the same per-cell library factor before neighbor smoothing, preserving developmental shifts in cellular intron or labeled-RNA fractions. When technical replicate batches exist, passing `batch_key` keeps neighbor graphs and kinetic calibration strictly within each batch.
2. **Signed gene-program VAE (`Convex1S`).** An encoder maps standardized expression into one latent activity per gene program, decoded through a pathway-masked linear layer whose `+1 / -1` member signs are fixed deterministically from expression covariance before training so both induced and repressed pathway members are modeled reproducibly across seeds.
3. **Direction-aware kinetics & program projection.** With the VAE frozen, a rate network predicts cell-specific kinetic rates from random initialization against an antisymmetric local splicing (or metabolic pulse-labeling) objective, without steady-state starting rates, post-hoc sign flips, or root/cluster labels. Total gene velocities are then projected onto the frozen pathway basis via its ridge pseudoinverse (`program_projection="pinv"`).

Key capabilities included out of the box (requiring only PyTorch, AnnData, Scanpy, SciPy, and scikit-learn):

- **Splicing, metabolic-labeling, and static modes (`mode="auto"` default):** classical `unspliced`/`spliced` (`mode="splicing"`), pulse-labeled `new`/`total` assays (`mode="labeling"`, with optional exact pulse-duration supervision via `labeling_time_key`), and static scRNA-seq matrices (`mode="static"`, using `adata.X` or a specified `layer`, with built-in multi-batch atlas integration via `batch_key`, depth-conditioned heteroscedastic precision, and frozen-reference query-to-reference mapping via `map_query()` and `PathVelo.load_reference()`). By default `mode="auto"` detects the mode from `adata.layers` (pass `mode=...` explicitly to override).
- **Bundled offline pathway panels:** ships `"reactome"` (default, CC0 1.0), `"hallmark"` (CC BY 4.0), and `"go_bp"` (CC BY 4.0), plus support for custom `.gmt` files or Python dictionaries.
- **Native root/terminal states & velocity pseudotime:** `pv.tl.pseudotime` computes velocity-tilted Markov root/terminal scores and global Helmholtz-Hodge pseudotime without `scVelo` or `CellRank`.
- **Orthogonal *de novo* residual discovery:** `model.fit_residual_programs("auto")` captures structured expression variance missing from the chosen pathway panel without altering the annotated programs.
- **Per-gene attributions & directional uncertainty:** exact additive gene contributions (`model.program_contributions`) and posterior directional uncertainty (`model.velocity_uncertainty`).
- **Headless CLI & agent interface:** `pathvelo` command-line tool (`panels`, `inspect`, `run`) emitting machine-readable JSON summaries alongside [`SKILL.md`](SKILL.md) and [`llms.txt`](llms.txt).

Reproducibility scripts and environment lockfiles for the companion benchmark suite live in [`PathVelo-benchmarks`](https://github.com/leonardogolinelli/PathVelo-benchmarks).

## Installation

```bash
# CPU-only laptops or Linux containers (optional — avoids PyPI's ~3 GB CUDA wheel):
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"

pip install pathvelo              # core package (includes offline gene-set panels)
pip install "pathvelo[examples]"  # + scVelo to download example datasets (e.g. mouse pancreas)
```

Or install from source for development:

```bash
git clone https://github.com/leonardogolinelli/PathVelo.git
cd PathVelo
pip install -e ".[dev]"
```

Or build a container image (CUDA 12.1 or lightweight CPU):

```bash
docker build --target cuda -t pathvelo:cuda .
docker build --target cpu  -t pathvelo:cpu  .
```

## Quick start

For single-cell datasets with raw `unspliced` and `spliced` count layers, `pv.pp.preprocess` uses the bundled offline `"reactome"` panel by default:

```python
import pathvelo as pv

pv.pp.preprocess(adata)  # expects raw integer counts; uses bundled "reactome" panel
model = pv.PathVelo(adata)
model.fit()
model.annotate()  # writes layers["velocity"], obsm["X_pathvelo"], obsm["velocity_gp"]
pv.tl.pseudotime(adata)  # writes obs["pathvelo_pseudotime"], "root_prob", "terminal_prob"
```

To test on a laptop in a few seconds without downloading any external files, use the built-in splicing simulator:

```python
import pathvelo as pv

adata = pv.datasets.simulate()
model = pv.PathVelo(adata)
model.fit(epochs_vae=100, epochs_velocity=100)
model.annotate()

# Net cross-boundary direction (+1 forward, -1 backward)
pv.metrics.cross_boundary_correctness(
    adata, "stage", [("early", "mid"), ("mid", "late"), ("late", "end")]
)

# Native root/terminal detection and Helmholtz-Hodge velocity pseudotime
pv.tl.pseudotime(adata)

# Gene attribution (filter contrib[contrib["member"]] for direct pathway members)
contrib = model.program_contributions("program_1")

# Plot program activity and velocity along pseudotime
pv.pl.program_trends(adata, ["program_1", "program_2"], color="stage")
```

For **metabolic-labeling data** (`new`/`total` raw count layers, e.g. scEU-seq, scNT-seq, sci-fate):

```python
pv.pp.preprocess(adata, mode="labeling", batch_key="Condition_Id")
model = pv.PathVelo(adata, mode="labeling", batch_key="Condition_Id", labeling_time_key="time")
model.fit()
model.annotate()
pv.tl.pseudotime(adata)

# Or test offline on synthetic multi-pulse metabolic-labeling data:
sim_lab = pv.datasets.simulate_labeling()
lab_model = pv.PathVelo(
    sim_lab, mode="labeling", batch_key="pulse_condition", labeling_time_key="labeling_time"
)
lab_model.fit(epochs_vae=50, epochs_velocity=50)
lab_model.annotate()
```

For **standard static scRNA-seq without splicing or labeling layers** (`mode="static"`, auto-detected by default when no splicing/labeling layers are present; accepts raw counts or already `log1p`-normalized `adata.X` / `layer="counts"`, single-cohort or multi-batch atlases via `batch_key`), including **query-to-reference mapping** onto frozen references:

```python
pv.pp.preprocess(
    adata, "reactome", mode="static", max_program_overlap=0.5
)  # mode="auto" also detects static
model = pv.PathVelo(adata, mode="static")  # pass batch_key="batch" for multi-batch atlases
model.fit()  # Regime 1 only (epochs_velocity defaults to 0)
model.annotate()  # writes obsm["X_pathvelo"] only

diff = pv.tl.differential(adata, "cell_type", key="X_pathvelo")
pv.pl.program_scatter(adata, prog_a, prog_b, color="cell_type")
pv.pl.program_hist(adata, [prog_a, prog_b], groupby="cell_type")

# Save a compact reference checkpoint and map an unseen query cohort (zero-shot or adapters):
model.save("ref.pt", include_residual_latent=False)
ref = pv.PathVelo.load_reference("ref.pt")
q_model = ref.map_query(
    query_adata, batch_key="sample", epochs=100
)  # epochs=0 for zero-shot; prior="standard_normal" for perturbed/disease queries on healthy atlases
q_model.annotate()

# Prior-guided de novo marker annotation in gene-program space (no labeled reference needed):
pv.pp.list_builtin_cell_type_priors()  # CC BY 4.0 (5 human + 4 mouse: *_mouse packs)
summary = pv.tl.annotate_cell_types(
    adata,
    prior="pbmc",  # or e.g. "immune_mouse", "broad_lineages_mouse", "pancreas_mouse", "brain_mouse"
)  # writes labels, status ('confident'/'ambiguous'/'unassigned'), runner_up
```

### Tutorials & CLI

Interactive notebooks with rendered figures:

- **Mouse pancreas quickstart (splicing):** [`tutorials/pancreas_quickstart.ipynb`](tutorials/pancreas_quickstart.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/pancreas_quickstart.ipynb)
- **Metabolic labeling (`mode="labeling"`):** [`tutorials/metabolic_labeling.ipynb`](tutorials/metabolic_labeling.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/metabolic_labeling.ipynb)
- **Static gene programs & marker annotation (PBMC 3k, `mode="static"`):** [`tutorials/expression_programs.ipynb`](tutorials/expression_programs.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/expression_programs.ipynb)
- **Multi-batch atlas integration, cross-platform query mapping, mouse annotation & signed TF regulons:** [`tutorials/atlas_integration_and_query_mapping.ipynb`](tutorials/atlas_integration_and_query_mapping.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/atlas_integration_and_query_mapping.ipynb)

Command-line interface and standalone scripts:

```bash
pathvelo panels --json                  # list bundled offline gene-set panels
pathvelo inspect data.h5ad --json       # pre-flight check (layers, rawness, panel coverage)
pathvelo run data.h5ad --out outputs/pancreas \
  --panel reactome --cluster-key clusters --json

python examples/pancreas.py --out outputs/pancreas
```

## Input & Gene-Program Panels

`pv.pp.preprocess(adata)` starts from raw integer count layers (`unspliced`/`spliced` or `new`/`total`) and populates the fields expected by `pv.PathVelo`:

| Slot | Description |
| --- | --- |
| `layers["Mu"]`, `layers["Ms"]` (or `"Mn"`, `"Mt"`) | shared-normalized, neighbor-smoothed abundances |
| `varm["mask"]` | binary gene x program membership matrix |
| `uns["terms"]` | program names |
| `obsm["knn_indices"]` | `k` nearest-neighbor indices per cell (self excluded) |

For datasets spanning multiple **technical batches or platforms** (lanes, plates, donors, studies, or pulse/chase conditions), pass the same `batch_key` to both `preprocess` and `PathVelo` (do not pass confounded developmental stages or timepoints as `batch_key`):

```python
# Kinetic modes: within-batch kNN smoothing and per-batch k_{g,b} calibration
pv.pp.preprocess(adata, batch_key="sample")
model = pv.PathVelo(adata, batch_key="sample")

# Static mode: batch-aware HVGs, additive batch bias, and batch-shared MoG prior
pv.pp.preprocess(adata, mode="static", batch_key="batch")
model = pv.PathVelo(adata, mode="static", batch_key="batch")
```

PathVelo bundles three offline pathway panels (case-insensitive symbol matching supports both human and mouse data):

- **`"reactome"`** *(default)*: Reactome Pathways 2024 (CC0 1.0).
- **`"hallmark"`**: MSigDB Hallmarks 2020 (CC BY 4.0).
- **`"go_bp"`**: Gene Ontology Biological Process 2025 (CC BY 4.0).

You can also pass any local `.gmt` file, Python `dict[str, list[str]]`, or signed regulator-target dictionary (`dict[str, dict[str, float]]`, e.g., via `pv.pp.regulons_from_dataframe(df, exclude_self=True)` for soft `Convex1S-MAP` prior signs), add `n_unannotated=16` when using narrow/sparse GMTs or TF regulon panels in splicing mode, and compare against a degree-preserving shuffled mask control:

```python
pv.pp.list_builtin_gene_sets()  # ['reactome', 'hallmark', 'go_bp']
pv.pp.preprocess(adata, "hallmark", max_genes_per_program=300, max_program_overlap=0.5)
pv.pp.program_summary(adata)

pv.pp.shuffle_gene_programs(adata)  # control: same sizes/overlaps, random membership
control = pv.PathVelo(adata, mask_key="mask_shuffled")
```

## Package layout

| Module | Contents |
| --- | --- |
| `pv.PathVelo` | `fit`, `map_query`, `fit_residual_programs`, `get_outputs`, `annotate`, `to_program_adata`, `program_weights`, `residual_weights`, `residual_summary`, `program_contributions`, `perturb_programs`, `velocity_uncertainty`, `diagnostics`, `save` / `load` / `load_reference` |
| `pv.convex_program_signs` | deterministic `Convex1S` per-membership `+1 / -1` decoder sign rule |
| `pv.pp` | `preprocess`, `list_builtin_gene_sets`, `load_builtin_gene_sets`, `regulons_from_dataframe`, `list_builtin_cell_type_priors`, `load_builtin_cell_type_prior`, `parse_asctb_json`, `splicing_signal_quality`, `add_gene_programs`, `moments`, `neighbor_graph`, `knn_indices`, `read_gmt`, Enrichr & redundancy/shuffle helpers |
| `pv.tl` | `pseudotime` (Markov roots/terminals + Helmholtz-Hodge potential + `gradient_fraction`), `differential` (one-vs-rest test), `annotate_cell_types` (prior-guided *de novo* marker annotation) |
| `pv.metrics` | `cross_boundary_correctness` (`score`, `reverse`, `net`), `steady_state_agreement`, `in_cluster_coherence`, `trend_consistency`, `velocity_agreement` |
| `pv.pl` | `phase_plane`, `program_trends`, `program_scatter`, `program_hist`, `loss_curves` |
| `pv.datasets` | `simulate` (splicing) and `simulate_labeling` (metabolic pulse labeling) with analytic ground truth |
| `pv.cli` | `pathvelo` CLI (`panels`, `inspect`, `run`) |
| `pv.module`, `pv.training` | PyTorch network, antisymmetric kinetic objectives, and two-stage training loop |

## Development

```bash
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest
```

Exact development package versions are pinned in [`requirements-lock.txt`](requirements-lock.txt).

## Related work

PathVelo builds on masked gene-program autoencoders from VEGA (Seninge et al., 2021) and expiMap (Lotfollahi et al., 2023), cell-specific kinetic modeling as in cellDancer (Li et al., 2024), posterior-sampling uncertainty from veloVI (Gayoso et al., 2024), and single-cell conventions from Scanpy and scVelo (Wolf et al., 2018; Bergen et al., 2020).

## Citation

If you use PathVelo in your research, please cite the preprint:

> Golinelli, L. (2026). *Mapping program-level transcriptional dynamics across development with PathVelo*. Zenodo. https://doi.org/10.5281/zenodo.25304639

```bibtex
@misc{golinelli2026pathvelo,
  author       = {Golinelli, Leonardo},
  title        = {Mapping program-level transcriptional dynamics across development with {PathVelo}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25304639},
  url          = {https://doi.org/10.5281/zenodo.25304639}
}
```

## License

MIT
