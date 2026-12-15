# PathVelo

[![CI](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml/badge.svg)](https://github.com/leonardogolinelli/PathVelo/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/pancreas_quickstart.ipynb)

RNA velocity resolved at the level of **gene programs**.

Most RNA velocity methods return one number per gene and cell, which is hard to
read biologically. PathVelo learns a latent space in which every dimension is
a known gene set (a GO term, a pathway, ...) and estimates velocity both per
gene and per program, so that a question like *"which pathways are being
switched on as progenitors become beta cells?"* has a direct answer.

## How it works

```mermaid
flowchart LR
    X["shared-normalized<br/>unspliced + spliced"] --> E["encoder"] --> Z["z<br/>gene-program activity"]
    Z --> D["masked linear decoder<br/>(Convex1S fixed signs)"] --> R["reconstruction"]
    Z --> K["rate decoder<br/>(random init)"] --> P["capture-calibrated<br/>α, β, γ per cell & gene"]
    P --> V["gene velocity<br/>du/dt = c·α − βu<br/>ds/dt = (β/c)·u − γs"]
    V --> G["program velocity<br/>(v / σ) · W⁺ (primal pinv)"]
    D -. "signed weights W" .-> G
```

Preprocessing and training happen in three clean steps:

1. **Shared `(u + s)` library-size normalization & local smoothing (`n_neighbors=30`).**
   Unspliced and spliced counts are normalized by the *same* per-cell total-count
   factor `median(U + S) / (U + S)` before kNN moment smoothing (default
   `n_neighbors=30`, avoiding over-smearing rare progenitor clusters).
   Normalizing `unspliced` and `spliced` separately rescales `u / s` upward
   whenever cellular intron fraction drops during maturation (such as
   erythropoiesis or CD34+ bone marrow differentiation), which can invert entire
   lineages. When datasets combine technical replicate batches with different
   intron-capture efficiencies, passing `batch_key` keeps kNN smoothing and
   velocity calibration strictly within each batch.
2. **Regime 1 — Signed gene-program VAE (`Convex1S`).** An encoder maps
   standardized total expression to a latent vector with one dimension per gene
   program. The decoder is linear and masked. Rather than forcing every member
   gene to be non-negative (which drops repressed genes and lowers
   reconstruction $R^2$) or leaving weights free (which flips program signs
   between seeds), per-membership signs (`+1` / `-1`) are determined
   **deterministically before training** by a strictly convex one-step ridge sign
   rule (`convex_program_signs`): canonical per-program PC1 activities followed by
   one closed-form ridge regression per gene ($\lambda = 0.10$). Weight
   magnitudes are learned via softplus, keeping each program's orientation
   fixed and reproducible across seeds.
3. **Regime 2 — Splicing-directed velocity from random initialization.** With
   the VAE frozen, a rate decoder predicts positive, cell-specific kinetic
   rates $(\alpha, \beta, \gamma)$ from PyTorch's default random
   initialization — **no steady-state starting rates, no post-hoc flips, no
   labels and no root**. Capture-scale differences between introns and exons
   are absorbed via the observed per-gene scale ratio $c_g = \sigma_{u,g} /
   \sigma_{s,g}$:
   $$\dot{u} = c_g \alpha - \beta u, \qquad \dot{s} = (\beta / c_g) u - \gamma s.$$
   Because a plain neighbor-cosine loss is time-reversal symmetric, the rate
   decoder is instead aligned to local directed displacement targets formed
   from the **antisymmetric midpoint splicing integral** on the kNN graph:
   $$\psi_{ij} = \sum_{g=1}^G w_g \left(\frac{u_{ig}+u_{jg}}{2 k_{ij,g}} - \frac{s_{ig}+s_{jg}}{2}\right)(s_{jg} - s_{ig}),$$
   with linear amplitude and signal-to-noise weights $w_g \propto q_{\min,g} / \sigma_{s,g}$.
   To support multi-organ atlases without losing calibration on single-organ
   datasets, $k_{ij,g}$ is formed by diffusing sufficient statistics
   $(u \odot s, s^2)$ for `k_diffusion_steps=50` random-walk steps on the
   symmetrized (within-batch) kNN graph and averaging symmetrically across each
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

## Benchmark summary (15 datasets, single 8 GB GPU, fixed global defaults)

Evaluated across **15 public datasets** (4 core developmental benchmarks, 9 external
Huang *et al.* multi-tissue datasets under fixed global defaults, a mature PBMC 68k
negative control, and the full 89,267-cell E6.5–E8.5 mouse gastrulation atlas) against
7 external peer families on a single consumer 8 GB GPU (RTX 2070 SUPER), using
identical `v0.15.0` defaults (`n_neighbors=30`, `Convex1S` fixed decoder signs,
`program_projection="pinv"`, `k_diffusion_steps=50`, `consensus_gate=0.1`, zero
starting rates, zero flips, zero labels; reproduction scripts and frozen
environment lockfiles live in the companion repository
[`PathVelo-benchmarks`](https://github.com/leonardogolinelli/PathVelo-benchmarks)):

| Method | 13-ds Net CBDir [95% CI] (`>0`) | One-way CBDir | Fixed Hodge AUC (11 acyclic) | $W^+$-proj. net (`>0`) | 3-seed stab. | Med. runtime |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **PathVelo (gene, like-for-like)** | **`+0.176`** `[0.122, 0.234]` (**13/13**) | **`+0.305`** | **`0.762`** | **`+0.180`** (**13/13**) | **`0.976`** | `32.6 s` |
| **PathVelo (`pinv`, default)** | **`+0.201`** `[0.139, 0.266]` (**13/13**) | **`+0.329`** | **`0.780`** | — | **`0.972`** | `32.6 s` |
| **PathVelo (`pinv` + orth. res.)** | **`+0.204`** (**13/13**) | — | **`0.776`** | — | `0.974` | `34.8 s` |
| **PathVelo (`jvp`)** | **`+0.239`** `[0.167, 0.317]` (**13/13**) | **`+0.355`** | **`0.776`** | — | `0.945` | `32.6 s` |
| **PathVelo (pooled + `general_panel`)** | **`+0.173` g / `+0.197` p** (**13/13**) | — | — | — | — | `32.6 s` |
| `cellDancer 1.1.7` | `+0.114` `[0.055, 0.179]` (12/13) | `+0.089` | `0.551` | `+0.006` (11/13) | det. (`seed=0`) | `660 s` |
| `UniTVelo` (unified) | `+0.056` `[-0.060, 0.164]` (8/13) | `+0.056` | `0.588` | `+0.045` (7/13) | det. | `474 s` |
| `RegVelo 1.0` ($W = \text{None}$) | `+0.032` `[-0.001, 0.065]` (9/13) | `+0.017` | `0.608` | `+0.020` (9/13) | 1-seed | `890 s` |
| `scVelo` dynamical | `+0.031` `[-0.012, 0.071]` (9/13) | `+0.053` | `0.687` | `+0.015` (8/13) | det. | `36.0 s` |
| `veloVI` | `+0.028` `[0.008, 0.045]` (11/13) | `+0.096` | `0.662` | `+0.026` (10/13) | `0.801` | `134 s` |
| `scVelo` stochastic | `+0.007` `[-0.011, 0.026]` (9/13) | `+0.036` | `0.570` | `+0.001` (5/13) | det. | **`3.9 s`** |
| `cell2fate` | `-0.031` `[-0.182, 0.123]` (7/13) | `-0.046` | `0.584` (10 ds) | `+0.032` (7/12) | `0.141` | `857 s` |

- **Fairness & shuffled-mask controls:** Running PathVelo strictly pooled (`batch_key=None`)
  with the single `general_panel.gmt` across all 13 datasets preserves `13/13 > 0`
  (`+0.173` gene / `+0.197` `pinv`). Projecting every external peer's standardized gene
  velocity through PathVelo's exact trained $W^+$ yields `+0.180` (`13/13`) for PathVelo
  spliced velocity versus `<= +0.045` for all 7 peers (`cellDancer` erythroid collapses
  from `+0.367` unscaled to `-0.123`); even when PathVelo is restricted to each peer's
  exact `shared_p` gene subset (`median 341–958`), PathVelo maintains `+0.169–+0.196` vs.
  `+0.015–+0.066` for every peer. Across all 13 datasets, real pathway masks beat
  size- and overlap-matched `mask_shuffled` controls on reconstruction $R^2$ in **13/13**
  datasets (`0.360` vs `0.324`), while gene-space velocity direction is invariant to mask
  shuffling (`median cos = 0.986`, confirming Regime 2's splicing integral sets direction
  and Regime 1's annotation provides the biological coordinate basis).
- **Whole-embryo atlas scaling (`N = 89,267`, 34 cell types, E6.5–E8.5, 3 batches, unified 29-edge evaluator):**
  PathVelo completes all three velocity spaces in **`4.8 min`** on an 8 GB GPU:
  **`21/29`** forward (`+0.103`, fixed Hodge AUC `0.799`, E6.5–E8.5 Spearman `ρ = +0.631`)
  in gene space, **`23/29` (1b)** (`+0.125`, AUC **`0.829`**, `ρ = +0.643`) in `pinv`,
  and **`23/29` (2b)** (`+0.158`, AUC **`0.832`**, `ρ = +0.656`) in `jvp`, resolving all
  five hematopoietic/erythroid transitions simultaneously. By contrast, `veloVI` takes
  `27.9 min` (`4/29`, `+0.018`, fixed Hodge AUC `0.730`, `ρ = +0.651`), `scVelo`
  stochastic takes `1.1 min` (`1/29`, `+0.009`, AUC `0.711`, `ρ = +0.611`), `UniTVelo`
  hits GPU OOM at `77 s`, and `cell2fate` ran at `45.5 s/epoch` (~6.3 h projected +
  `>31 GB` export RAM).
- **Mature blood negative control (PBMC 68k, `N = 5,000`):** At default
  `min_shared_counts=20`, only 106 genes survive overall (`G=13, K=1` for PathVelo,
  yielding gene `|net|=0.027`, `ICVCoh=0.059`, fixed `R²_grad=0.550` [shuffled `0.506`],
  but degenerate 1D program space). Re-evaluating at `min_shared_counts=2` across three
  broad panels (`GO_BP` `G=713/K=200`, `Reactome` `G=687/K=287`, `general_panel`
  `G=437/K=66`) selects `r_auto=0` on all three panels and yields low boundary drift and
  coherence in both spaces (`|net|=0.024–0.045` gene / `0.033–0.040` `pinv`;
  `ICVCoh=0.247–0.272` gene / `0.300–0.327` `pinv` vs `scVelo` `0.632–0.686` on the
  same cells). Because unit-cosine Hodge `R²_grad` is scale-invariant to small residual
  biases (yielding `0.74–0.95` vs shuffled `0.51–0.73` for PathVelo on expanded PBMC,
  while returning `0.0` identically for zero velocity), `R²_grad` should always be read
  alongside `|net|`, `ICVCoh`, and shuffled controls.
- **Native root/terminal states & Helmholtz–Hodge pseudotime (`pv.tl.pseudotime`):**
  Computes `root_prob`, `terminal_prob`, and global `pathvelo_pseudotime` directly in
  program space (or gene space) using a velocity-tilted Markov kernel and exact
  antisymmetric edge flow $\omega_{ij}=(c_{ij}-c_{ji})/(2\tau)\,d_{ij}$ — no `scVelo`
  or `CellRank` required. Across the 11 acyclic benchmarks, PathVelo ranks first on
  mean fixed Hodge AUC (`0.780` `pinv`, `0.776` `jvp`, `0.762` `gene` vs `0.687`
  `scVelo` dynamical and `0.662` `veloVI`), with optional Dirichlet root pinning
  (`root_cells` / `root_groupby`+`root_group`).
- **Native metabolic-labeling mode (`mode="labeling"`):** Supports time-resolved
  `new`/`total` RNA assays (scEU-seq, scNT-seq, sci-fate, scSLAM-seq) with one-step
  synthesis–degradation kinetics ($\dot{r} = \alpha - \gamma r$), shared total-count
  normalization, and optional exact analytical pulse-ODE supervision
  (`labeling_time_key`). Under a single shared reference-graph and post-fix Hodge
  evaluator across three physical-clock assays, PathVelo clearly outperforms `Dynamo 1.4.1`
  on **scEU-seq RPE1-FUCCI Pulse** (`+0.149/+0.151` batch [`+0.165/+0.195` pooled] vs.
  `+0.003` net; `80.0–80.4%` vs. `66.6–67.3%` pos-cos circular alignment [`73.3–76.5%` vs.
  `56.5–57.0%` signed]) and **scNT-seq KCl neurons** (`+0.161/+0.144` vs. `-0.079` Dynamo
  stochastic and `+0.049/+0.037` matched splicing; post-fix Hodge AUC `0.599` `pinv` vs.
  `0.471` Dynamo stochastic; `Dynamo` deterministic hits a 98 GB `MemoryError`). On
  **scEU-seq intestinal organoids (`Pulse_120`)**, `Dynamo` deterministic hits a 44 GB
  `MemoryError` and `Dynamo` stochastic leads on Monocle correlation (`+0.566` vs.
  `+0.345/+0.288` batch-corrected PathVelo labeling and `+0.519` splicing), whereas
  PathVelo `mode="labeling"` achieves the strongest positive alignment with independent
  FACS `−log10 Lgr5-GFP` (`+0.171/+0.200` pooled, `+0.084` `pinv` batch vs. `-0.035`
  Dynamo and `-0.053/-0.040` batch-corrected splicing).
- **Orthogonal de novo residual gene programs (`fit_residual_programs`):** With the
  annotated VAE frozen, `model.fit_residual_programs(n_residual="auto", max_residual=12)`
  proposes candidate singular vectors on the centered orthogonal residual and verifies
  their unsmoothed raw projection against Horn's parallel analysis, fitting L1-penalized
  residual programs strictly orthogonal to the annotated decoder subspace
  ($W_{\text{ann}}^\top W_{\text{res}} = 0$). It selects **`r_auto = 0`** on pure
  kNN-smoothed Poisson noise and all PBMC 68k panels (and `r_auto = 5` on the 89k atlas,
  lifting $R^2_{\mathrm{val}}$ `0.40 → 0.52`), lifts 13-dataset mean 80/20 cell + 2-fold
  gene bi-CV $R^2_{\mathrm{val}}$ from `0.360` to **`0.466`** (`0.41 → 0.59` mean
  [`0.42 → 0.59` median] on the 8 datasets with `r_auto > 0`; confirmed under a
  separate-kNN pancreas control at `0.300 → 0.549`), preserves `13/13` positive direction
  (`+0.204`, fixed Hodge AUC `0.776`), and recovers major held-out modules
  (`z = 0.94–0.99`, $p \le 1.5 \times 10^{-5}$).
- **Experimental CRISPR & pathway perturbation (`perturb_programs`):** On RegVelo's
  zebrafish neural crest CRISPR benchmark (19 shared single/combinatorial TF KOs),
  downward-clamped `perturb_programs(mode="clamp_low")` approaches official hard-GRN
  `RegVelo 1.0` (`MITF/TFE AUROC 0.914` vs `0.886`, `Pigment ρ = +0.666` [`+0.718` in
  $\dot{u}+\dot{s}$] vs `+0.719`, `pooled AUROC 0.611` vs `0.632`) in `8 s` vs `20.1 min`.
- **Sparse/focused GMT support (`n_unannotated > 0`):** When working with sparse
  collections (e.g. `WikiPathways`), passing `n_unannotated=16` retains all top HVGs
  via block-diagonal SVD-signed orphan factors (lifting `Pancreas + WikiPathways` from
  matched `n_unannotated=0` `+0.054` to `+0.351` gene / `+0.403` annotated-only).
- **Regime-1 sign robustness (`Convex1S`):** `98.1–99.4%` sign stability under 50%
  cell subsampling (`0.0–0.3%` program flips), `97.7–100%` strong-weight stability
  between `k=30` and `k=200` smoothing, and `0.996–1.000` cross-seed weight correlation.

## Installation

```bash
git clone https://github.com/leonardogolinelli/PathVelo.git
cd PathVelo

# CPU-only laptops or Linux containers (avoids PyPI's ~3 GB CUDA wheel download):
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.1"

pip install -e .              # core package (includes offline gene-set panels)
pip install -e ".[examples]"  # + scVelo to download example datasets (e.g. mouse pancreas)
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

For **metabolic-labeling data** (`new`/`total` RNA layers, e.g. scEU-seq, scNT-seq, sci-fate):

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

For interactive walkthroughs with rendered outputs and figures, start with the
notebook tutorials:

- **Pancreas quickstart (splicing):**
  [`tutorials/pancreas_quickstart.ipynb`](tutorials/pancreas_quickstart.ipynb)
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/pancreas_quickstart.ipynb)
- **Metabolic labeling (`mode="labeling"`):**
  [`tutorials/metabolic_labeling.ipynb`](tutorials/metabolic_labeling.ipynb)
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonardogolinelli/PathVelo/blob/main/tutorials/metabolic_labeling.ipynb)

For headless scripts, pipelines, or AI coding agents, PathVelo also provides a
command-line interface (`pathvelo`) emitting machine-readable JSON summaries,
along with [`SKILL.md`](SKILL.md) and [`llms.txt`](llms.txt) documenting the
AnnData contract and scientific guardrails:

```bash
pathvelo panels --json                  # list bundled offline gene-set panels
pathvelo inspect data.h5ad --json       # pre-flight check (layers, rawness, panel coverage)
pathvelo run data.h5ad --out outputs/pancreas \
  --panel reactome --cluster-key clusters --json
```

Or run the standalone script [`examples/pancreas.py`](examples/pancreas.py):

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
| `obsm["knn_indices"]` | indices of each cell's nearest neighbors |

`pv.pp.preprocess(adata)` (default `gene_sets="reactome"`, or pass `"hallmark"`,
`"go_bp"`, a custom GMT path, or a dict) produces all of these from raw
spliced/unspliced counts using shared `(u + s)` library-size normalization and
`n_neighbors=30` local smoothing, and keeps normalized `layers["unspliced"]`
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
- **`"hallmark"`** — MSigDB Hallmarks 2020 (50 core signaling/metabolic/developmental pathways; CC BY 4.0, ~44 KB).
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
| `pv.datasets` | `simulate` (splicing) and `simulate_labeling` (pulse metabolic labeling) with ground-truth velocity |
| `pv.cli` | `pathvelo` CLI (`panels`, `inspect`, `run` emitting `summary.json`, CSVs, and plots) |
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
  intron-capture artifacts across technical replicates without altering raw
  `(u, s)` counts; avoid splitting single-timepoint biological stages into
  separate batches.
- **Program activities are relative and `pinv` carries non-member deconvolution terms.**
  Zero has no special meaning, and program velocity scale depends on program
  weights — compare a program across cells rather than across programs.
  `program_projection="pinv"` (default) keeps contributions exact and linear,
  assigning non-negligible deconvolution weights to overlapping non-member genes
  (median `30.0%` of total `|contribution|` on mouse pancreas, flagged explicitly
  via `member=False` in `program_contributions`).
- **Perturbations are associative counterfactuals, not causal interventions.**
  Downward-clamped `perturb_programs` reflects manifold-learned covariation and
  should always be calibrated against an empirical single-program clamp null.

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
in veloVI (Gayoso et al., 2024), and preprocessing/visualization conventions
from scVelo (Bergen et al., 2020).

## License

MIT
