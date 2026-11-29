# PathVelo

[![CI](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml/badge.svg)](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml)

RNA velocity resolved at the level of **gene programs**.

Most RNA velocity methods return one number per gene and cell, which is hard to
read biologically. PathVelo learns a latent space in which every dimension is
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
   $$\psi_{ij} = \sum_{g=1}^G w_g \left(\frac{u_{ig}+u_{jg}}{2 k_{ij,g}} - \frac{s_{ig}+s_{jg}}{2}\right)(s_{jg} - s_{ig}),$$
   with linear amplitude and signal-to-noise weights $w_g \propto q_{\min,g} / \sigma_{s,g}$.
   To support multi-organ atlases without losing calibration on single-organ
   datasets, $k_{ij,g}$ is formed by diffusing sufficient statistics
   $(u \odot s, s^2)$ for `k_diffusion_steps=50` random-walk steps on the
   symmetrised (within-batch) kNN graph and averaging symmetrically across each
   edge $(i, j)$ with shrinkage `k_diffusion_prior=0.05` toward the global (or
   per-batch) ratio. Because $k_{ij,g} = k_{ji,g}$ identically, exact
   antisymmetry $\psi_{ji} = -\psi_{ij}$ is preserved everywhere while letting
   calibration adapt smoothly across germ layers and lineages (collapsing
   automatically toward global $k_g$ on compact single-organ manifolds). A
   rare-lineage-safe leave-one-gene-out consensus gate (`consensus_gate=0.1`)
   then down-weights the small minority of genes whose individual splicing
   arrows systematically oppose the multi-gene consensus on their active edges
   without inflating null datasets. When `batch_key` is provided for technical
   replicate batches, cross-batch edges are stripped before diffusion and
   calibration stays strictly within each batch.

Gene-program velocity is projected into the **primal latent tangent space** via
the ridge pseudoinverse of the linear masked decoder,
$\dot{z} = (\dot{x}/\sigma) W (W^\top W + \lambda I)^{-1}$
(`program_projection="pinv"`, default, $\lambda = 0.1$), matching the primal
basis of `X_pathvelo` and deconvolving overlapping programs while preserving
exact additive gene-level `program_contributions`. Exact encoder Jacobian
pushforward (`program_projection="jvp"`) and legacy covariant transpose
(`program_projection="dual"`) are also available. Freezing the VAE in Regime 2
keeps the velocity objective from distorting the interpretable latent space.

## Benchmark summary (14 datasets + 89k atlas, zero per-dataset tuning)

Evaluated with **3 full independent seeds** per dataset (independent Regime-1
VAE and independent randomly initialised Regime-2 rate decoder per seed), with
identical `v0.14.0` defaults (`n_neighbors=30`, `Convex1S` fixed decoder signs,
`program_projection="pinv"`, `k_diffusion_steps=50`, `consensus_gate=0.1`,
zero starting rates, zero flips, zero labels):

| Split / Dataset | Gene `net` fwd (bwd) | Gene mean (spread) | Program `pinv` fwd (bwd) | Program `pinv` mean (spread) | Program `jvp` mean | `AVG_BASE` mean | Cross-seed ag (g / pinv) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev:** Pancreas | **7/7 (0b)** | `+0.356` (`0.03`) | **7/7 (0b)** | **`+0.443`** (`0.03`) | `+0.474` | `+0.205` | `0.974` / `0.987` |
| **Dev:** Erythroid (batch 2) | **4/4 (0b)** | `+0.210` (`0.02`) | **4/4 (0b)** | **`+0.271`** (`0.04`) | `+0.270` | `+0.227` | `0.984` / `0.991` |
| **Dev:** Gastrulation E7.5 | 4/5 (0b) | `+0.164` (`0.01`) | **5/5 (0b)** | **`+0.300`** (`0.01`) | `+0.354` | `+0.275` | `0.969` / `0.970` |
| **Dev:** Bone marrow (CD34+) | **13/14 (1b)** | `+0.222` (`0.03`) | 11/14 (1b) | `+0.193` (`0.03`) | `+0.250` | `+0.184` | `0.987` / `0.982` |
| **4-Dev Total (30 trans)** | **28/30 (1b)** | `+0.238` | **27/30 (1b)** | **`+0.302`** | **`+0.337`** | `+0.223` | `0.969–0.987` |
| **Held-out:** Forebrain | **3/3 (0b)** | `+0.408` (`0.05`) | **3/3 (0b)** | **`+0.436`** (`0.03`) | `+0.559` | `+0.310` | `0.975` / `0.965` |
| **Held-out:** Retina | **4/4 (0b)** | `+0.319` (`0.01`) | **4/4 (0b)** | **`+0.335`** (`0.02`) | `+0.400` | `+0.276` | `0.984` / `0.977` |
| **Held-out:** Hindbrain pons | **2/2 (0b)** | `+0.282` (`0.01`) | **2/2 (0b)** | **`+0.255`** (`0.01`) | `+0.289` | `+0.172` | `0.987` / `0.981` |
| **Held-out:** Small intestine (pooled) | 6/11 (1b) | `+0.103` (`0.03`) | 7/11 (3b) | `+0.074` (`0.02`) | `+0.103` | `+0.033` | `0.975` / `0.961` |
| **Held-out:** Hematopoiesis | **6/7 (1b)** | `+0.185` (`0.08`) | **6/7 (1b)** | **`+0.228`** (`0.03`) | `+0.264` | `+0.166` | `0.982` / `0.983` |
| **Held-out:** Dentate gyrus | 2/4 (2b) | `+0.088` (`0.04`) | 2/4 (1b) | **`+0.187`** (`0.06`) | `+0.248` | `+0.204` | `0.991` / `0.979` |
| **Held-out:** scNT-seq neurons | **3/4 (0b)** | `+0.110` (`0.01`) | **3/4 (0b)** | **`+0.096`** (`0.01`) | `+0.131` | `+0.051` | `0.982` / `0.985` |
| **Held-out:** FUCCI RPE1 (pooled) | **3/4 (0b)** | `+0.030` (`0.01`) | **3/4 (0b)** | `+0.055` (`0.01`) | `+0.061` | `+0.071` | `0.985` / `0.981` |
| **Held-out:** RPE cell cycle | 2/3 (1b) | `+0.043` (`0.01`) | **2/3 (0b)** | **`+0.054`** (`0.01`) | `+0.063` | `+0.024` | `0.976` / `0.985` |
| **9-Held-out Total (42 trans)** | **31/42 (5b)** | `+0.174` | **32/42 (5b)** | **`+0.191`** | **`+0.235`** | `+0.145` | `0.975–0.991` |
| **All 13 Directional (72 trans)** | **59/72 (6b)** | `+0.194` | **59/72 (6b)** | **`+0.225`** | **`+0.267`** | `+0.169` | **13/13 positive** |
| **Whole-embryo atlas:** Gastrulation (89,267 cells, `batch_key`) | **23/28 (3b)** | `+0.147` (`0.04`) | **25/28 (2b)** | **`+0.178`** (`0.04`) | **`+0.220`** | `+0.137` | `0.967` / `0.959` |
| **Negative control:** PBMC 68k (34 pairs) | `mean\|net\|=0.033` | `max=0.114` | — | — | — | — | Clean null |

- **Whole-embryo atlas scaling (`N = 89,267`, 34 cell types, E6.5–E8.5, 3 batches):**
  Trained in `<3 min/seed` on an 8 GB GPU (`batch_size=1024`). Diffused
  $k_{ij,g}$ + consensus gating lifts `batch_key="sequencing.batch"` from
  `19/28 (5b)` gene / `18/28 (6b)` `pinv` (`v0.11.0`) to **`23/28 (3b)` gene
  (`+0.147`) and `25/28 (2b)` `pinv` (`+0.178`) / `jvp` (`+0.220`)**, raising
  continuous `E6.5→E8.5` embryonic stage alignment to **`66.4%` gene / `64.1%`
  `pinv` / `65.7%` `jvp`** and resolving all 5 blood/erythroid transitions
  (`Haematoendothelial → BP1 → BP2 → Ery1 → Ery2 → Ery3`) plus endoderm
  (`APS → Def. endoderm → Gut`) and `Caudal epiblast → NMP` forward.
- **Within-batch replicate calibration (`batch_key`):** On 13-condition scEU-seq
  `fucci_rpe1`, passing `batch_key="Condition_Id"` raises continuous circular
  phase alignment from `52.5%` to **`66.2%` gene / `66.9%` program** (and
  `batch_key="exp_type"` hits **4/4 (0b)** `pinv +0.081` / `jvp +0.098`). On
  10-batch `small_intestine` (`batch_key="Bamfile"`), mean `net` increases from
  `+0.103 / +0.074` to **`+0.163 / +0.156`**; on 2-batch `gastrulation_e75`
  (`batch_key="sequencing.batch"`), all 5/5 transitions are forward across
  gene (`+0.182`), `pinv` (`+0.317`), and `jvp` (`+0.389`); on the full
  9,815-cell `erythroid_lineage` (all 3 batches), both pooled and `batch_key`
  achieve **4/4 (0b)** (`+0.244 / +0.308` pooled, `+0.241 / +0.273` batched).
- **Pancreas interior flow:** `Ngn3 high EP` **`96.9%`** forwards and
  `Pre-endocrine` **`89.5%`** forwards across all seeds, with mature tips
  (`Alpha`, `Beta`, `Delta`, `Epsilon`) at `55–67%` forwards.
- **Biological program value:** Real gene programs beat size- and
  overlap-matched `mask_shuffled` controls on reconstruction $R^2$ in **13/13**
  directional datasets (`0.352` vs `0.316`) plus the 89k atlas (`0.399` vs
  `0.296`, `+0.103`), and primal `pinv` / `jvp` outperform both legacy
  covariant `dual` (`+0.170`) and unweighted gene-set velocity averaging
  `AVG_BASE` (`+0.169`).
- **Native root/terminal states & Helmholtz–Hodge pseudotime (`pv.tl.pseudotime`):**
  Computes `root_prob`, `terminal_prob`, and global `pathvelo_pseudotime`
  directly in program space (or gene space) via a one-sided velocity-tilted
  Markov kernel with self-loop absorption and a weighted Helmholtz–Hodge graph
  potential — no scVelo or CellRank required. On the full 89,267-cell mouse
  gastrulation atlas, native Hodge pseudotime runs in ~17 s, orders `27/30`
  canonical transitions (`mean AUC = 0.826`), and correlates at Spearman
  **`ρ = +0.65`** with true experimental embryonic stage (`E6.5→E8.5`) with zero
  stage or root labels; on Pancreas (`7/7`, `AUC 0.935`, 4/4 endocrine fates),
  Erythroid (`4/4`, `ρ = +0.91`), Retina (`4/4`, `AUC 0.922`, 3/3 fates), Bone
  Marrow (`13/14`, `100%` top-50 `HSC_1` root purity), and Gastrulation E7.5
  (`5/5`, `AUC 0.901`), it outperforms diffusion pseudotime while flagging
  mature nulls via `gradient_fraction` (`0.382` on PBMC 68k vs `0.66–0.92` on
  developmental trajectories) and closed cycles via `wrap_fraction` /
  `backflow_fraction`.
- **Native metabolic-labelling mode (`mode="labeling"`, `v0.14.0`):** Supports
  time-resolved `new`/`total` RNA assays (scEU-seq, scNT-seq, sci-fate,
  scSLAM-seq) with one-step synthesis-degradation kinetics
  ($\dot{r} = \alpha - \gamma r$), shared total-count normalisation without
  double-counting `new + total`, and optional exact analytical pulse-ODE
  supervision (`labeling_time_key`) for physical inverse-time rates. Across
  three real metabolic-labelling datasets, native `mode="labeling"` outperforms
  splicing on the exact same cells: **scEU-seq RPE1-FUCCI** (`4/4 +0.250` gene /
  `+0.319` prog, `81.8%` circular FUCCI alignment vs `+0.203/+0.246` splicing),
  **scNT-seq KCl neurons** (exact 3,066 cells: CBDir doubled `+0.111/+0.097`
  $\to$ **`+0.221/+0.201`**, Hodge pseudotime `+0.310` $\to$ **`+0.556`**), and
  **scEU-seq intestinal organoids** (Hodge vs Monocle pseudotime `+0.058/+0.484`
  $\to$ **`+0.294/+0.684`**).
- **Orthogonal de novo residual gene programs (`fit_residual_programs`, `v0.15.0`):**
  With the annotated VAE frozen, `model.fit_residual_programs(n_residual="auto", max_residual=12)`
  learns a small set of sparse de novo gene programs constrained strictly
  orthogonal to the annotated decoder subspace ($W_{\text{ann}}^\top W_{\text{res}} = 0$,
  with Horn's parallel analysis + $\ge 1\%$ variance-share auto-selection) to
  capture unannotated biology without perturbing annotated coordinates or
  weights. Across 13 directional datasets, it lifts median reconstruction $R^2$
  from `0.360` to **`0.618`** (`+72%` relative) in `+1.7 s` median while
  retaining `13/13` positive velocity (`+0.201`), lifting the 89k atlas from
  `23/29` to **`24/29`** (`R² 0.40 → 0.62`, `+11.0 s`), collapsing to `r_auto=1`
  on PBMC 68k null, and recovering held-out modules (`z = 0.84–0.97`).
- **Sparse/focused GMT support (`n_unannotated > 0`, `v0.14.0`):** When working
  with narrow pathway collections (e.g. `WikiPathways`), passing
  `n_unannotated=16` to `pv.pp.preprocess` keeps all top HVGs via
  block-diagonal SVD-signed orphan factors (zero overlap with annotated
  programs), rescuing `Pancreas + WikiPathways` from `5/7 (2b) +0.130`
  (`R² = 0.362`) to **`7/7 (0b) +0.403`** (`R² = 0.825`, `AnnOnly 7/7 +0.403`).
- **Regime-1 sign robustness (`Convex1S`):** `98.1–99.4%` sign stability under
  50% cell subsampling (`0.0–0.3%` program flips), `97.7–100%` strong-weight
  stability between `k=30` and `k=200` smoothing, and `0.996–1.000` cross-seed
  weight correlation.

## Installation

```bash
git clone https://github.com/leonardogolinelli/PathVelo.git
cd PathVelo
pip install -e .              # core package (includes offline gene-set panels)
pip install -e ".[examples]"  # + scVelo for the stream plots in the examples
```

Or build a reproducible container image (CUDA or lightweight CPU):

```bash
docker build --target cuda -t pathvelo:cuda .   # PyTorch 2.5 + CUDA 12.1
docker build --target cpu  -t pathvelo:cpu  .   # lightweight CPU-only image
```

## Quick start

For real single-cell data with raw `unspliced`/`spliced` count layers, no
external GMT download or web API is required — `pv.pp.preprocess` defaults to
the bundled offline `"reactome"` panel (Reactome Pathways 2024, CC0 1.0):

```python
import pathvelo as pv

pv.pp.preprocess(adata)  # uses bundled offline "reactome" panel by default
model = pv.PathVelo(adata)
model.fit()
model.annotate()  # adds layers["velocity"], obsm["X_pathvelo"], obsm["velocity_gp"]
pv.tl.pseudotime(adata)  # native Markov roots/terminals + Helmholtz-Hodge pseudotime
```

The package also ships a small simulator with known ground truth, so this runs
in a few seconds on a laptop without downloading anything:

```python
import pathvelo as pv

adata = pv.datasets.simulate()
model = pv.PathVelo(adata)
model.fit(epochs_vae=100, epochs_velocity=100)
model.annotate()  # adds layers["velocity"], obsm["X_pathvelo"], obsm["velocity_gp"], ...

# Does the velocity cross known boundaries in the right direction? (+1 forward, -1 backward)
pv.metrics.cross_boundary_correctness(
    adata, "stage", [("early", "mid"), ("mid", "late"), ("late", "end")]
)

# Native root/terminal state detection and Helmholtz-Hodge velocity pseudotime
pv.tl.pseudotime(adata)  # adds pathvelo_pseudotime, root_prob, terminal_prob to adata.obs

# In-silico knock-out of one gene in one group of cells
knockout = model.perturb_genes("gene_0", groupby="stage", group="mid")
knockout.programs.head()

# Program activity and program velocity along inferred pseudotime (optional color= for clusters)
pv.pl.program_trends(adata, ["program_1", "program_2"], color="stage")
```

For **metabolic-labelling data** (`new`/`total` RNA layers, e.g. scEU-seq, scNT-seq, sci-fate):

```python
pv.pp.preprocess(adata, mode="labeling", batch_key="Condition_Id")
model = pv.PathVelo(adata, mode="labeling", batch_key="Condition_Id", labeling_time_key="time")
model.fit()
model.annotate()
pv.tl.pseudotime(adata)
```

For real data, [`examples/pancreas.py`](examples/pancreas.py) runs the whole
analysis on the scVelo pancreas dataset:

```bash
python examples/pancreas.py --out outputs/pancreas
```

### Input

`PathVelo` expects an `AnnData` with

| where | what |
| --- | --- |
| `layers["Mu"]`, `layers["Ms"]` | smoothed unspliced and spliced abundances |
| `varm["mask"]` | binary gene × program membership matrix |
| `uns["terms"]` | program names (optional) |
| `obsm["knn_indices"]` | indices of each cell's nearest neighbours |

`pv.pp.preprocess(adata)` (default `gene_sets="reactome"`, or pass `"hallmark"`,
`"go_bp"`, a custom GMT path, or a dict) produces all of these from raw
spliced/unspliced counts using shared `(u + s)` library-size normalisation and
`n_neighbors=30` local smoothing, and keeps normalised `layers["unspliced"]`
and `layers["spliced"]` so `pv.pp.splicing_signal_quality` can weight genes
by signal-to-noise during velocity training.

For datasets spanning multiple **technical replicate batches** (plates, lanes,
or pulse/chase conditions with different intron-capture efficiencies), pass
`batch_key` to both preprocessing and model construction so smoothing and
splicing calibration stay strictly within each batch:

```python
pv.pp.preprocess(adata, batch_key="sample")
model = pv.PathVelo(adata, batch_key="sample")
```

Do **not** pass confounded developmental timepoints as `batch_key`.

## Choosing gene programs

PathVelo ships three compact, commercial-safe (CC0 1.0 / CC BY 4.0) offline
gene-set panels directly inside the package (zero internet access required;
human symbols match mouse genes automatically):

- **`"reactome"`** *(default)* — Reactome Pathways 2024 (broad mechanistic pathway coverage; CC0 1.0 Public Domain, ~867 KB).
- **`"hallmark"`** — MSigDB Hallmarks 2020 (50 core signalling/metabolic/developmental pathways; CC BY 4.0, ~44 KB).
- **`"go_bp"`** — Gene Ontology Biological Process 2025 (comprehensive biological processes; CC BY 4.0, ~1.3 MB).

You can also pass any local `.gmt` file, Python `dict[str, list[str]]`, or
optionally fetch additional libraries from Enrichr:

```python
pv.pp.list_builtin_gene_sets()  # ['reactome', 'hallmark', 'go_bp']
pv.pp.preprocess(adata, "hallmark", max_genes_per_program=300, max_program_overlap=0.5)
pv.pp.program_summary(adata)

# Optional: download any additional library from Enrichr (when online)
# pv.pp.list_enrichr_libraries()
# gmt = pv.pp.download_enrichr_library("GO_Biological_Process_2023", "gene_sets/go_bp.gmt")

pv.pp.shuffle_gene_programs(adata)  # control: same structure, random membership
control = pv.PathVelo(adata, mask_key="mask_shuffled")
```

- **Deterministic decoder weight signs (`Convex1S`).** Every membership's
  `+1 / -1` sign is determined deterministically before training via
  `pv.convex_program_signs` so repressed/opposing genes stay active without
  losing cross-seed sign reproducibility.
- **Always run the shuffled control.** Whatever an annotated collection gains
  in reconstruction and program trend consistency beyond `mask_shuffled` is
  what the biological annotation contributes beyond mask structure.
- **Report robustness.**
  [`examples/gene_program_sensitivity.py`](examples/gene_program_sensitivity.py)
  repeats the analysis across collections and their shuffled controls.

## What is in the package

| module | contents |
| --- | --- |
| `pv.PathVelo` | build, `fit`, `fit_residual_programs`, `get_outputs`, `annotate`, `to_program_adata`, `program_weights`, `residual_weights`, `residual_summary`, `program_contributions`, `perturb_genes`, `perturb_programs`, `velocity_uncertainty`, `diagnostics`, `save` / `load` |
| `pv.convex_program_signs` | strictly convex 1-step joint (`Convex1S`) deterministic decoder sign rule |
| `pv.pp` | `preprocess` (shared `u+s` norm, default offline `"reactome"` panel), `list_builtin_gene_sets`, `load_builtin_gene_sets`, `splicing_signal_quality`, `add_gene_programs`, `moments`, `neighbor_graph`, `knn_indices`, `read_gmt`, Enrichr & redundancy/shuffle controls |
| `pv.tl` | `pseudotime` (native Markov roots/terminals + Helmholtz–Hodge pseudotime + `gradient_fraction` diagnostic), `differential` (one-vs-rest test on any layer or program matrix) |
| `pv.metrics` | `cross_boundary_correctness` (`score`, `reverse`, `net`), `steady_state_agreement`, `in_cluster_coherence`, `trend_consistency`, `velocity_agreement` |
| `pv.pl` | `phase_plane`, `program_trends`, `loss_curves` |
| `pv.datasets` | `simulate` (splicing) and `simulate_labeling` (pulse metabolic labelling) with ground-truth velocity |
| `pv.module`, `pv.training` | PyTorch network, antisymmetric splicing-directed loss and two-regime training loop |

## Limitations

- **Check the direction of time on your data.** While the antisymmetric
  splicing-directed loss removes the time-reversal degeneracy without starting
  rates, splicing-based velocity can still be fooled locally by sharp
  transcriptional boosts or cell-type-specific intron-length shifts (e.g.
  `Mono_2→DCs` on human CD34+ bone marrow, mature granule neurons on dentate
  gyrus, and `Paraxial→Somitic mesoderm` on the whole-embryo gastrulation
  atlas). Always inspect both `net` in `pv.metrics.cross_boundary_correctness`
  and interior cluster flow, not one-way scores alone.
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

PathVelo combines ideas from VEGA (Seninge et al., 2021) and expiMap
(Lotfollahi et al., 2023) for masked gene-program autoencoders, cell-specific
kinetics as in cellDancer (Li et al., 2023), posterior-sampling uncertainty as
in veloVI (Gayoso et al., 2024), and preprocessing/visualisation conventions
from scVelo (Bergen et al., 2020).

## License

MIT
