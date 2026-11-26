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
    V --> G["program velocity<br/>(v / σ) · W⁺ (primal pinv)"]
    D -. "signed weights W" .-> G
```

Preprocessing and training happen in three clean steps:

1. **Shared `(u + s)` library-size normalisation & local smoothing (`n_neighbors=30`).**
   Unspliced and spliced counts are normalised by the *same* per-cell total-count
   factor `median(U + S) / (U + S)` before kNN moment smoothing (default
   `n_neighbors=30`, avoiding over-smearing rare progenitor clusters).
   Normalising `unspliced` and `spliced` separately rescales `u / s` upward
   whenever cellular intron fraction drops during maturation (such as
   erythropoiesis or CD34+ bone marrow differentiation), which can invert entire
   lineages. When datasets combine technical replicate batches with different
   intron-capture efficiencies, passing `batch_key` keeps kNN smoothing and
   velocity calibration strictly within each batch.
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
   quantile assumptions. When `batch_key` is provided for technical replicate
   batches, cross-batch edges are masked and each batch uses conjugate
   empirical-Bayes shrunk $k_{g,b}$ (prior strength 20 cells).

Gene-program velocity is projected into the **primal latent tangent space** via
the ridge pseudoinverse of the linear masked decoder,
$\dot{z} = (\dot{x}/\sigma) W (W^\top W + \lambda I)^{-1}$
(`program_projection="pinv"`, default, $\lambda = 0.1$), matching the primal
basis of `X_lineagevi` and deconvolving overlapping programs while preserving
exact additive gene-level `program_contributions`. Exact encoder Jacobian
pushforward (`program_projection="jvp"`) and legacy covariant transpose
(`program_projection="dual"`) are also available. Freezing the VAE in Regime 2
keeps the velocity objective from distorting the interpretable latent space.

## Benchmark summary (14 datasets, zero per-dataset tuning)

Evaluated with **3 full independent seeds** per dataset (independent Regime-1
VAE and independent randomly initialised Regime-2 rate decoder per seed), with
identical `v0.11.0` defaults (`n_neighbors=30`, `decoder_signs="convex"`,
`program_projection="pinv"`, zero starting rates, zero flips, zero labels):

| Split / Dataset | Gene `net` fwd (bwd) | Gene mean (spread) | Program `pinv` fwd (bwd) | Program `pinv` mean (spread) | Program `jvp` mean | `AVG_BASE` mean | Cross-seed ag (g / pinv) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev:** Pancreas | **7/7 (0b)** | `+0.349` (`0.06`) | **7/7 (0b)** | **`+0.429`** (`0.03`) | `+0.463` | `+0.189` | `0.975` / `0.989` |
| **Dev:** Erythroid (batch 2) | **4/4 (0b)** | `+0.261` (`0.02`) | **4/4 (0b)** | **`+0.350`** (`0.04`) | `+0.366` | `+0.325` | `0.984` / `0.991` |
| **Dev:** Gastrulation E7.5 | 4/5 (0b) | `+0.131` (`0.02`) | **5/5 (0b)** | **`+0.256`** (`0.05`) | `+0.308` | `+0.204` | `0.961` / `0.963` |
| **Dev:** Bone marrow (CD34+) | 11/14 (2b) | `+0.161` (`0.13`) | **12/14 (2b)** | `+0.144` (`0.02`) | `+0.191` | `+0.141` | `0.985` / `0.981` |
| **4-Dev Total (30 trans)** | **26/30 (2b)** | `+0.225` | **28/30 (2b)** | **`+0.295`** | **`+0.332`** | `+0.215` | `0.961–0.985` |
| **Held-out:** Forebrain | **3/3 (0b)** | `+0.390` (`0.06`) | **3/3 (0b)** | **`+0.425`** (`0.03`) | `+0.553` | `+0.295` | `0.973` / `0.963` |
| **Held-out:** Retina | **4/4 (0b)** | `+0.317` (`0.01`) | **4/4 (0b)** | **`+0.341`** (`0.02`) | `+0.406` | `+0.278` | `0.983` / `0.978` |
| **Held-out:** Hindbrain pons | 1/2 (0b) | `+0.260` (`0.03`) | **2/2 (0b)** | **`+0.231`** (`0.01`) | `+0.249` | `+0.170` | `0.987` / `0.982` |
| **Held-out:** Small intestine (pooled) | **11/11 (0b)** | `+0.137` (`0.01`) | 8/11 (1b) | `+0.114` (`0.02`) | `+0.149` | `+0.063` | `0.975` / `0.961` |
| **Held-out:** Hematopoiesis | 5/7 (2b) | `+0.186` (`0.04`) | **6/7 (1b)** | **`+0.218`** (`0.04`) | `+0.252` | `+0.146` | `0.982` / `0.985` |
| **Held-out:** Dentate gyrus | 2/4 (2b) | `+0.097` (`0.03`) | 2/4 (1b) | **`+0.185`** (`0.03`) | `+0.263` | `+0.206` | `0.988` / `0.977` |
| **Held-out:** scNT-seq neurons | **3/4 (0b)** | `+0.106` (`0.00`) | **3/4 (0b)** | **`+0.093`** (`0.01`) | `+0.129` | `+0.048` | `0.980` / `0.983` |
| **Held-out:** FUCCI RPE1 (pooled) | **3/4 (0b)** | `+0.023` (`0.01`) | **3/4 (0b)** | `+0.051` (`0.01`) | `+0.056` | `+0.068` | `0.984` / `0.981` |
| **Held-out:** RPE cell cycle | 2/3 (1b) | `+0.043` (`0.01`) | **2/3 (0b)** | **`+0.054`** (`0.01`) | `+0.064` | `+0.024` | `0.976` / `0.985` |
| **9-Held-out Total (42 trans)** | **34/42 (5b)** | `+0.173` | **33/42 (3b)** | **`+0.190`** | **`+0.236`** | `+0.144` | `0.973–0.988` |
| **All 13 Directional (72 trans)** | **60/72 (7b)** | `+0.189` | **61/72 (5b)** | **`+0.222`** | **`+0.265`** | `+0.166` | **13/13 positive** |
| **Negative control:** PBMC 68k (34 pairs) | `mean\|net\|=0.023` | `max=0.090` | — | — | — | — | Clean null |

- **Within-batch replicate calibration (`batch_key`):** On 13-condition scEU-seq
  `fucci_rpe1`, passing `batch_key="Condition_Id"` raises `pinv` to **4/4 (0b)**
  (`+0.077`, `jvp +0.099`) and continuous circular phase alignment from `50.3%`
  to **`65.5%` gene / `66.9%` program**. On 10-batch `small_intestine`
  (`batch_key="Bamfile"`), mean `net` increases from `+0.137 / +0.114` to
  **`+0.190 / +0.176`**; on 2-batch `gastrulation_e75`
  (`batch_key="sequencing.batch"`), gene flow reaches **5/5 (0b)** (`+0.147`,
  `pinv +0.262`, `jvp +0.331`).
- **Pancreas interior flow:** `Ngn3 high EP` `96.6%` forwards and
  `Pre-endocrine` `90.0%` forwards across all seeds, with mature tips
  (`Alpha`, `Beta`, `Delta`, `Epsilon`) at `58–66%` forwards.
- **Biological program value:** Real gene programs beat size- and
  overlap-matched `mask_shuffled` controls on reconstruction $R^2$ in **13/13**
  directional datasets (`0.352` vs `0.316`), and primal `pinv` / `jvp`
  outperform both legacy covariant `dual` (`+0.163`) and unweighted gene-set
  velocity averaging `AVG_BASE` (`+0.166`).
- **Regime-1 sign robustness (`Convex1S`):** `98.1–99.4%` sign stability under
  50% cell subsampling (`0.0–0.3%` program flips), `97.7–100%` strong-weight
  stability between `k=30` and `k=200` smoothing, and `0.996–1.000` cross-seed
  weight correlation.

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
spliced/unspliced counts using shared `(u + s)` library-size normalisation and
`n_neighbors=30` local smoothing, and keeps normalised `layers["unspliced"]`
and `layers["spliced"]` so `lvi.pp.splicing_signal_quality` can weight genes
by signal-to-noise during velocity training.

For datasets spanning multiple **technical replicate batches** (plates, lanes,
or pulse/chase conditions with different intron-capture efficiencies), pass
`batch_key` to both preprocessing and model construction so smoothing and
splicing calibration stay strictly within each batch:

```python
lvi.pp.preprocess(adata, "gene_sets.gmt", batch_key="sample")
model = lvi.LineageVI(adata, batch_key="sample")
```

Do **not** pass confounded developmental timepoints as `batch_key`.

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
  transcriptional boosts or cell-type-specific intron-length shifts (e.g.
  `Ery_1→Ery_2` and `Mono_2→DCs` on human CD34+ bone marrow, and mature
  granule neurons on dentate gyrus). Always inspect both `net` in
  `lvi.metrics.cross_boundary_correctness` and interior cluster flow, not
  one-way scores alone.
- **Technical batches vs biological timepoints.** `batch_key` removes cross-batch
  intron-capture artefacts across technical replicates without altering raw
  `(u, s)` counts; avoid splitting single-timepoint biological stages into
  separate batches.
- **Program activities are relative and velocities are primal projections.**
  Zero has no special meaning, and program velocity scale depends on program
  weights — compare a program across cells rather than across programs.
  `program_projection="pinv"` (default) keeps contributions exact and linear;
  `program_projection="jvp"` uses the exact encoder Jacobian.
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
