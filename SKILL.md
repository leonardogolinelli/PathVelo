---
name: pathvelo
description: Run and interpret PathVelo gene-program RNA velocity (splicing or metabolic-labeling) or static Regime-1 gene-program models on AnnData datasets via CLI or Python API, while respecting raw-count normalization, batching, deconvolution, and negative-control guardrails.
---

# PathVelo Agent Skill

Use this skill whenever analyzing single-cell RNA velocity at the level of **gene programs** with `pathvelo` (`pip install pathvelo`; `import pathvelo as pv` or the `pathvelo` CLI).

## 1. Pre-flight inspection (always run first)

Before fitting a model on an `.h5ad` file, inspect layers, rawness, candidate `obs` keys, and panel coverage:

```bash
pathvelo inspect data.h5ad --json
```

Check the JSON fields:
- `detected_mode`: `"splicing"` (`unspliced`/`spliced`), `"labeling"` (`new`/`total`), `"static"` (`adata.X` only, no kinetic layers), or `"preprocessed_*"`.
- `raw_counts_check.looks_raw`: must be `true` before calling `pv.pp.preprocess` in kinetic modes (`mode="static"` automatically handles raw counts, `layer="counts"`, and already-`log1p` matrices).
- `panel_coverage`: compare `"reactome"` (default, CC0 1.0), `"hallmark"` (CC BY 4.0), and `"go_bp"` (CC BY 4.0). If `matched_expressed_gene_fraction < 0.25` (or using a small custom GMT), pass `n_unannotated=16`.
- `obs_columns`: pick `--cluster-key` (cell types) and — **only if technical replicates exist** — `--batch-key`.

## 2. Standard workflows

### Fast CLI end-to-end run (emits `summary.json` + CSVs + plots)

```bash
pathvelo run data.h5ad --out outputs/run1 \
  --panel reactome \
  --cluster-key clusters \
  --json
```

Useful flags:
- `--mode auto` (default) detects `"splicing"`, `"labeling"`, or `"static"` from `adata.layers`; pass `--mode splicing|labeling|static` explicitly to override (legacy `--mode expression` emits a `FutureWarning`).
- `--mode labeling --labeling-time-key time` for metabolic-labeling assays (scEU-seq, scNT-seq, sci-fate).
- `--mode static` (with optional `--layer counts` and `--batch-key batch`) for standard single-cohort or multi-batch scRNA-seq without splicing or labeling layers (Regime 1 only; writes `differential_program_activity.csv`, `program_hist.png`, `program_scatter.png`).
- `--batch-key sample` for technical replicate batches / pulse-chase conditions in kinetic modes, or multi-batch/multi-platform integration in `mode="static"`.
- `--transitions "Ductal->Ngn3 low EP" "Pre-endocrine->Beta"` to score net cross-boundary direction in both gene and program spaces.
- `--n-unannotated 16` for sparse/focused GMTs (e.g., WikiPathways).
- `--skip-preprocess` if `Mu`/`Ms` (or `Mn`/`Mt`), `varm["mask"]`, and `obsm["knn_indices"]` already exist.
- `--no-save-adata` (and `--no-plots`) to skip writing `annotated.h5ad` on disk-constrained batch sweeps.

### Python API — Splicing mode (`unspliced` / `spliced`, auto-detected)

```python
import pathvelo as pv

# Keep raw copy if you will compare panels or shuffled controls
raw_copy = adata.copy()

pv.pp.preprocess(adata, "reactome", n_top_genes=2000)  # mutates adata in place
print(pv.pp.program_summary(adata))

model = pv.PathVelo(adata, seed=0)
history = model.fit(epochs_vae=400, epochs_velocity=150, seed=0)
model.annotate()
model.fit_residual_programs("auto")  # strictly orthogonal (W_ann^T W_res = 0)
pv.tl.pseudotime(adata, space="program")

diag = model.diagnostics(cluster_key="clusters")
diff = pv.tl.differential(adata, "clusters", key="velocity_gp")
```

### Python API — Metabolic-labeling mode (`new` / `total`)

```python
pv.pp.preprocess(adata, "reactome", mode="labeling", batch_key="Condition_Id")
model = pv.PathVelo(
    adata,
    mode="labeling",
    batch_key="Condition_Id",
    labeling_time_key="time",
    seed=0,
)
model.fit()
model.annotate()
pv.tl.pseudotime(adata, space="program")
```

### Python API — Static mode (`mode="static"`, auto-detected when no kinetic layers) & query-to-reference mapping

```python
# Single-cohort or multi-batch atlas (pass batch_key="batch" to both calls for batch integration)
pv.pp.preprocess(adata, "reactome", mode="static", max_program_overlap=0.5)
model = pv.PathVelo(adata, mode="static", seed=0)
model.fit(seed=0)  # epochs_velocity defaults to 0; uses RMS scaling & depth-conditioned precision
model.annotate()  # writes obsm["X_pathvelo"] only
model.fit_residual_programs("auto")

diff = pv.tl.differential(adata, "clusters", key="X_pathvelo")
pv.pl.program_scatter(adata, prog_a, prog_b, color="clusters")
pv.pl.program_hist(adata, [prog_a, prog_b], groupby="clusters")

# Map an unseen query cohort onto a frozen reference (pass unsubsetted raw counts or matching log1p)
model.save("ref.pt", include_residual_latent=False)
ref = pv.PathVelo.load_reference("ref.pt")
q_model = ref.map_query(
    query_adata, batch_key="sample", epochs=100, ridge_in_subspace=0.5
)  # pass prior="standard_normal" for strongly perturbed/disease queries onto healthy atlases
q_model.annotate()  # writes obsm["X_pathvelo"] and uns["terms"]

# Unsupervised prior-guided marker annotation in gene-program space (zero labeled reference needed)
pv.pp.list_builtin_cell_type_priors()  # CC BY 4.0: 5 human + 4 mouse (*_mouse); filter with species="mouse"
summary = pv.tl.annotate_cell_types(
    adata,
    prior="pbmc",  # or e.g. "immune_mouse", "broad_lineages_mouse", "pancreas_mouse", "brain_mouse"
)  # writes labels, status ('confident'/'ambiguous'/'unassigned'), runner_up
```

### Exact additive per-gene attribution

```python
# Exact additive gene contributions to a program's velocity
contrib = model.program_contributions("My Program", groupby="clusters", group="Beta")
member_only = contrib[contrib["member"]]  # separate direct members from pinv deconvolution terms
```

### Shuffled-mask control (recommended for every new dataset)

```python
pv.pp.shuffle_gene_programs(adata, seed=0)
ctrl = pv.PathVelo(adata, mask_key="mask_shuffled", seed=0)
ctrl.fit()
# Compare validation reconstruction R^2 and trend_consistency against the real panel.
```

## 3. AnnData I/O contract

| Stage | Slot | Key(s) | Meaning |
| --- | --- | --- | --- |
| Input (`splicing`) | `layers` | `unspliced`, `spliced` | Raw integer counts |
| Input (`labeling`) | `layers` | `new`, `total` | Raw integer counts (`total = new + old`) |
| Input (`static`) | `X` or `layers[layer]` | `adata.X` (or `layer="counts"`) | Raw counts or already-`log1p` normalized expression |
| `pp.preprocess` | `layers` | `Mu`, `Ms` (or `Mn`, `Mt`) | Shared-normalized, kNN-smoothed abundances |
| `pp.preprocess` | `varm` / `uns` | `varm["mask"]`, `uns["terms"]` | Binary `n_vars × n_programs` mask and program names |
| `pp.preprocess` | `obsm` / `obsp` | `obsm["knn_indices"]`, `obsm["X_pca"]`, `obsp["distances"]`, `obsp["connectivities"]` | Exact kNN graph (`knn_indices` excludes self) |
| `model.annotate` | `layers` | `velocity`, `velocity_u`, `alpha`, `beta`, `gamma` | Gene spliced/unspliced velocities and kinetic rates |
| `model.annotate` | `obsm` | `X_pathvelo`, `velocity_gp` | Program activities and program velocities |
| `fit_residual_programs` | `obsm` / `varm` / `uns` | `X_pathvelo_residual`, `velocity_gp_residual`, `X_pathvelo_full`, `velocity_gp_full`, `varm["residual_loadings"]`, `uns["residual_programs"]` | Orthogonal de novo residual programs |
| `tl.pseudotime` | `obs` / `uns` | `pathvelo_pseudotime`, `root_prob`, `terminal_prob`, `uns["pathvelo_pseudotime"]` | Helmholtz–Hodge pseudotime, root/terminal scores, `gradient_fraction`, `backflow_fraction`, `wrap_fraction` |
| `tl.annotate_cell_types` | `obs` / `obsm` / `uns` | `pathvelo_cell_type`, `*_status`, `*_runner_up`, `*_confidence`, `*_margin`, `*_probs`, `*_scores` | Unsupervised prior-guided marker annotation (`confident`/`ambiguous`/`unassigned` tiers, dual-lineage `runner_up`, OOD abstention) |
| `velocity_uncertainty` | `obs` | `velocity_uncertainty` | Posterior directional cosine variance |

## 4. Scientific guardrails (DO NOT violate)

1. **Raw counts only.** Never run `scv.pp.normalize_per_cell`, `sc.pp.normalize_total`, or `log1p` on `unspliced`/`spliced` (or `new`/`total`) before `pv.pp.preprocess`. Separate per-layer normalization destroys cellular `u / (u + s)` shifts and can invert entire lineages.
2. **Never pass developmental timepoints or biological stages as `batch_key`.** Use `batch_key` strictly for technical replicate batches (lanes, plates, donors, or pulse/chase conditions).
3. **`pv.pp.preprocess` mutates `adata` in place and subsets `adata.var`.** Always `.copy()` first if comparing multiple gene-set panels.
4. **Check `member` in `program_contributions()`.** Under the default primal pseudoinverse (`program_projection="pinv"`), overlapping non-member genes carry exact deconvolution weights (`member == False`, typically ~20–35% of `|contribution|`). Never report a `member == False` gene as a pathway member; report `member=True` genes separately or explicitly label deconvolution terms.
5. **Do not trust one-way `score` or `gradient_fraction` alone.** Always read `net` in `cross_boundary_correctness`, `coherence_gene`/`coherence_program` (`in_cluster_coherence`), `backflow_fraction`, `wrap_fraction`, and compare against a cell-shuffled velocity null on potentially steady-state tissues (e.g., mature PBMCs).
6. **Sparse/focused GMTs, TF regulons, and sparse mature datasets.** Use `n_unannotated=16` with narrow GMTs (e.g., WikiPathways) or TF-regulon panels (`pv.pp.regulons_from_dataframe(df, exclude_self=True)`, which automatically feeds signed `+1/-1` priors into `Convex1S-MAP` across all three modes) when `n_unannotated=0` drops below ~1,600 dynamic HVGs in splicing mode. On sparse mature populations where default `min_shared_counts=20` leaves very few genes, lower `min_shared_counts` (e.g., `2`–`5`) and verify `r_auto` and null coherence.
7. **Relative program scale.** `X_pathvelo` is roughly zero-centered (`0` is population mean, not biological "off"). Compare a program across cells/clusters rather than comparing raw magnitudes across different programs.
8. **Latent clamping is associative sensitivity, not causal perturbation prediction.** PathVelo trains on observational scRNA-seq without Perturb-seq supervision or directed GRNs. `perturb_programs(mode="clamp_low")` is kept strictly as an exploratory associative sensitivity helper (calibrate against single-program clamp nulls); `perturb_genes()` is deprecated in `v0.19.0`.
9. **Offline smoke tests.** Use `pv.datasets.simulate()` (splicing) or `pv.datasets.simulate_labeling()` (metabolic labeling) to verify pipelines in seconds without network access.
