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
    X["shared-normalised<br/>unspliced + spliced"] --> E["encoder"] --> Z["z<br/>gene-program activity"]
    Z --> D["masked linear decoder<br/>(Convex1S fixed signs)"] --> R["reconstruction"]
    Z --> K["rate decoder<br/>(random init)"] --> P["capture-calibrated<br/>α, β, γ per cell & gene"]
    P --> V["gene velocity<br/>du/dt = c·α − βu<br/>ds/dt = (β/c)·u − γs"]
    V --> G["program velocity<br/>(v / σ) · W"]
    D -. "signed weights W" .-> G
```

Preprocessing and training happen in three clean steps:

1. **Shared `(u + s)` library-size normalisation.** Unspliced and spliced
   counts are normalised by the *same* per-cell total-count factor
   `median(U + S) / (U + S)` before kNN smoothing. Normalising `unspliced` and
   `spliced` separately rescales `u / s` upward whenever cellular intron
   fraction drops during maturation (such as erythropoiesis or CD34+ bone
   marrow differentiation), which can invert entire lineages.
2. **Regime 1 — Signed gene-program VAE (`Convex1S`).** An encoder maps
   standardised total expression to a latent vector with one dimension per gene
   program. The decoder is linear and masked. Rather than forcing every member
   gene to be non-negative (which drops repressed genes and lowers
   reconstruction $R^2$) or leaving weights free (which flips program signs
   between seeds), per-membership signs (`+1` / `-1`) are determined
   **deterministically before training** by a strictly convex two-step rule
   (`convex_program_signs`): canonical per-program PC1 activities followed by
   one closed-form ridge regression per gene ($\lambda = 0.10$). Weight
   magnitudes are learned via softplus, keeping each program's orientation
   fixed and reproducible across seeds.
3. **Regime 2 — Splicing-directed velocity from random initialisation.** With
   the VAE frozen, a rate decoder predicts positive, cell-specific kinetic
   rates $(\alpha, \beta, \gamma)$ from PyTorch's default random
   initialisation — **no steady-state starting rates, no post-hoc flips, no
   labels and no root**. Capture-scale differences between introns and exons
   are absorbed via the observed per-gene scale ratio $c_g = \sigma_{u,g} /
   \sigma_{s,g}$:
   $$\dot{u} = c_g \alpha - \beta u, \qquad \dot{s} = (\beta / c_g) u - \gamma s.$$
   Because a plain neighbour-cosine loss is time-reversal symmetric, the rate
   decoder is instead aligned to local directed displacement targets formed
   from the **antisymmetric midpoint splicing integral** on the kNN graph:
   $$\psi_{ij} = \sum_{g=1}^G w_g \left(\frac{u_{ig}+u_{jg}}{2 k_g} - \frac{s_{ig}+s_{jg}}{2}\right)(s_{jg} - s_{ig}), \qquad k_g = \frac{\langle u_g s_g \rangle}{\langle s_g^2 \rangle},$$
   with linear amplitude and signal-to-noise weights $w_g \propto q_{\min,g} / \sigma_{s,g}$.
   Since $\psi_{ji} = -\psi_{ij}$, time-reversal symmetry is broken cleanly
   across induction, repression and closed cell cycles without steady-state
   quantile assumptions.

Gene-program velocity is the scaled total (`unspliced + spliced`) gene velocity
projected onto the signed decoder weights. Freezing the VAE in Regime 2 keeps
the velocity objective from distorting the interpretable latent space.

## Benchmark summary (four development datasets)

Evaluated with **3 full independent seeds** per dataset (independent Regime-1
VAE and independent randomly initialised Regime-2 rate decoder per seed), with
zero per-dataset tuning, zero starting rates, zero flips and zero labels, over
the 30 curated lineage transitions across mouse pancreas, mouse erythroid
(batch 2), mouse gastrulation E7.5 and human CD34+ bone marrow:

| Dataset | Gene `net` fwd (bwd) | Gene mean (spread) | Program `net` fwd (bwd) | Program mean (spread) | Cross-seed agreement (gene / prog) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pancreas (`k=200`) | 5/7 (0 bwd) | `+0.455` (`0.04`) | 6/7 (0 bwd) | `+0.287` (`0.01`) | `0.987` / `0.996` |
| Pancreas (`k=30` stress) | 6/7 (0 bwd) | `+0.372` (`0.05`) | 7/7 (0 bwd) | `+0.364` (`0.02`) | `0.975` / `0.993` |
| Erythroid (batch 2) | 4/4 (0 bwd) | `+0.338` (`0.02`) | 4/4 (0 bwd) | `+0.115` (`0.00`) | `0.992` / `0.999` |
| Gastrulation E7.5 | 5/5 (0 bwd) | `+0.312` (`0.14`) | 5/5 (0 bwd) | `+0.190` (`0.11`) | `0.981` / `0.994` |
| Bone marrow (CD34+) | 11/14 (2 bwd) | `+0.249` (`0.05`) | 11/14 (2 bwd) | `+0.224` (`0.10`) | `0.986` / `0.995` |
| **4-dataset total (30)** | **25/30 (2 bwd)** | **`+0.338`** | **26/30 (2 bwd)** | **`+0.204`** | **`0.981–0.992` / `0.994–0.999`** |

- On pancreas, **100%** of `Ngn3 high EP` cells (`99%` at `k=30`) and **95%**
  of `Pre-endocrine` cells point forwards in every seed, with mature tips
  (`Alpha`, `Beta`, `Delta`, `Epsilon`) at `65–68%` forwards.
- On the 4-dataset Regime-1 audit, `Convex1S` achieves `98.1–99.4%` sign
  stability under 50% cell subsampling (`0.0–0.3%` program flips),
  `97.7–100%` strong-weight stability between `k=30` and `k=200` smoothing,
  and `0.996–1.000` cross-seed weight correlation while recovering 83% of the
  median $R^2$ gap between all-positive and unconstrained decoders.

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
analysis on the scVelo pancreas dataset:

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
spliced/unspliced counts using shared `(u + s)` library-size normalisation, and
keeps normalised `layers["unspliced"]` and `layers["spliced"]` so
`lvi.pp.splicing_signal_quality` can weight genes by signal-to-noise during
velocity training.

## Choosing gene programs

```python
lvi.pp.list_enrichr_libraries()
gmt = lvi.pp.download_enrichr_library("MSigDB_Hallmark_2020", "gene_sets/hallmark.gmt")

lvi.pp.preprocess(adata, gmt, max_genes_per_program=300, max_program_overlap=0.5)
lvi.pp.program_summary(adata)

lvi.pp.shuffle_gene_programs(adata)  # control: same structure, random membership
control = lvi.LineageVI(adata, mask_key="mask_shuffled")
```

- **Decoder weight signs.** By default `decoder_signs="convex"` fixes each
  membership's sign deterministically via `lvi.convex_program_signs` so
  repressed/opposing genes stay active without losing seed reproducibility.
  Pass `decoder_signs="positive"` for strictly non-negative (VEGA-style)
  weights or `decoder_signs="free"` for unconstrained weights.
- **Always run the shuffled control.** Whatever an annotated collection gains
  in reconstruction and program trend consistency beyond `mask_shuffled` is
  what the biological annotation contributes beyond mask structure.
- **Report robustness.**
  [`examples/gene_program_sensitivity.py`](examples/gene_program_sensitivity.py)
  repeats the analysis across collections and their shuffled controls.

## What is in the package

| module | contents |
| --- | --- |
| `lvi.LineageVI` | build, `fit`, `get_outputs`, `annotate`, `to_program_adata`, `program_weights`, `program_contributions`, `perturb_genes`, `perturb_programs`, `velocity_uncertainty`, `diagnostics`, `save` / `load` |
| `lvi.convex_program_signs` | strictly convex 1-step joint (`Convex1S`) deterministic decoder sign rule |
| `lvi.pp` | `preprocess` (shared `u+s` norm), `splicing_signal_quality`, `add_gene_programs`, `moments`, `neighbor_graph`, `knn_indices`, `read_gmt`, Enrichr & redundancy/shuffle controls |
| `lvi.tl` | `differential`: one-vs-rest test on any layer or program matrix |
| `lvi.metrics` | `cross_boundary_correctness` (`score`, `reverse`, `net`), `steady_state_agreement`, `in_cluster_coherence`, `trend_consistency`, `velocity_agreement` |
| `lvi.pl` | `phase_plane`, `program_trends`, `loss_curves` |
| `lvi.datasets` | `simulate`: toy trajectory with ground-truth velocity |
| `lvi.module`, `lvi.training` | PyTorch network, antisymmetric splicing-directed loss and two-regime training loop |

## Limitations

- **Check the direction of time on your data.** While the antisymmetric
  splicing-directed loss removes the time-reversal degeneracy without starting
  rates, splicing-based velocity can still be fooled locally by sharp
  transcriptional boosts or cell-cycle loops (e.g. `Ery_1→Ery_2` and
  `Mono_2→DCs` on human CD34+ bone marrow, and the cycling boundary
  `Ductal→Ngn3 low EP` on pancreas). Always inspect both `net` in
  `lvi.metrics.cross_boundary_correctness` and interior cluster flow, not
  one-way scores alone.
- **Held-out generalisation.** The four datasets above were used during method
  development; out-of-sample evaluation on held-out datasets (including FUCCI
  cell-cycle and mature PBMC negative controls) is tracked separately in the
  paper repository.
- **Program activities are relative and velocities are projections.** Zero has
  no special meaning, and program velocity scale depends on program size and
  weights — compare a program across cells rather than across programs.
- **Perturbations are correlational model predictions**, not causal claims.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
pytest
```

The test suite trains small models on simulated data and takes a few seconds.
The exact package versions of the development environment are pinned in
[`requirements-lock.txt`](requirements-lock.txt).

## Related work

LineageVI combines ideas from VEGA (Seninge et al., 2021) and expiMap
(Lotfollahi et al., 2023) for masked gene-program autoencoders, cell-specific
kinetics as in cellDancer (Li et al., 2023), posterior-sampling uncertainty as
in veloVI (Gayoso et al., 2024), and preprocessing/visualisation conventions
from scVelo (Bergen et al., 2020).

## License

MIT
