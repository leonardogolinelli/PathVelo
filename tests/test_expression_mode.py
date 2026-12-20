"""Tests for Regime-1 expression-only mode, plotting ergonomics, and CLI support."""

from __future__ import annotations

import json

import anndata as ad
import matplotlib
import numpy as np
import pytest
import scipy.sparse as sp
from matplotlib import pyplot as plt

import pathvelo as pv
from pathvelo import cli

matplotlib.use("Agg")


def _make_raw_expression_adata(
    *,
    n_cells: int = 120,
    n_programs: int = 4,
    genes_per_program: int = 15,
    extra_genes: int = 20,
    seed: int = 0,
) -> tuple[ad.AnnData, dict[str, list[str]]]:
    """Synthetic raw-count scRNA-seq AnnData with zero kinetic layers and two clear cell states."""
    rng = np.random.default_rng(seed)
    n_prog_genes = n_programs * genes_per_program
    n_genes = n_prog_genes + extra_genes
    gene_names = [f"G{i}" for i in range(n_genes)]

    # Two groups + one latent orthogonal factor on extra_genes for residual discovery
    groups = np.array(["state_A"] * (n_cells // 2) + ["state_B"] * (n_cells - n_cells // 2))
    is_b = (groups == "state_B").astype(np.float64)
    z_prog = rng.normal(0.0, 0.5, size=(n_cells, n_programs))
    z_prog[:, 0] += 1.6 * is_b - 0.8
    z_prog[:, 1] -= 1.4 * is_b - 0.7
    z_hidden = rng.normal(0.0, 1.0, size=(n_cells, 1))

    rates = np.full((n_cells, n_genes), 2.5, dtype=np.float64)
    gene_sets: dict[str, list[str]] = {}
    for p in range(n_programs):
        start = p * genes_per_program
        stop = start + genes_per_program
        gene_sets[f"prog_{p}"] = gene_names[start:stop]
        signs = np.ones(genes_per_program)
        signs[-3:] = -1.0  # repressed member genes for Convex1S
        rates[:, start:stop] *= np.exp(0.6 * np.outer(z_prog[:, p], signs))

    # Structured variance on extra_genes (and overlapping unannotated pattern)
    rates[:, n_prog_genes:] *= np.exp(0.8 * z_hidden)

    # Heterogeneous library sizes per cell
    lib_scale = rng.lognormal(mean=0.0, sigma=0.35, size=(n_cells, 1))
    counts = rng.poisson(np.clip(rates * lib_scale, 0.05, 500.0)).astype(np.float32)

    adata = ad.AnnData(
        X=sp.csr_matrix(counts),
        obs={
            "cell_type": groups,
            "score": rng.normal(0.0, 1.0, size=n_cells).astype(np.float32),
        },
    )
    adata.var_names = gene_names
    adata.obsm["X_umap"] = rng.normal(size=(n_cells, 2)).astype(np.float32)
    adata.uns["cell_type_colors"] = ["#d95f02", "#7570b3"]
    return adata, gene_sets


def test_preprocess_expression_scales_and_layers():
    """pp.preprocess(..., mode='static') handles raw, layer='counts', log1p, CP10K, scaled."""
    raw, gsets = _make_raw_expression_adata(seed=1)

    # 1. Raw integer counts in adata.X
    a_raw = raw.copy()
    pv.pp.preprocess(
        a_raw, gsets, mode="static", n_top_genes=None, min_counts=5, min_genes_per_program=10
    )
    meta = a_raw.uns["pathvelo_preprocess"]
    assert meta["mode"] == "static"
    assert meta["input_scale"] == "raw_counts"
    assert meta["normalized"] is True and meta["logged"] is True
    assert "mask" in a_raw.varm
    assert "Mu" not in a_raw.layers and "Ms" not in a_raw.layers
    assert "knn_indices" not in a_raw.obsm
    assert float(a_raw.X.max()) < 15.0  # log1p scale

    # 2. CellxGene-style: already log1p X (with uns['log1p']) + raw layers['counts']
    a_layer = raw.copy()
    a_layer.layers["counts"] = a_layer.X.copy()
    x_dense = a_layer.X.toarray()
    rs = x_dense.sum(axis=1, keepdims=True)
    a_layer.X = np.log1p(x_dense / np.maximum(rs, 1.0) * 1e4).astype(np.float32)
    a_layer.uns["log1p"] = {"base": None}
    raw_counts_before = a_layer.layers["counts"].toarray().copy()
    pv.pp.preprocess(
        a_layer,
        gsets,
        mode="static",
        layer="counts",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    assert a_layer.uns["pathvelo_preprocess"]["input_scale"] == "raw_counts"
    assert a_layer.uns["pathvelo_preprocess"]["source_layer"] == "counts"
    assert a_layer.uns["pathvelo_preprocess"]["normalized"] is True
    assert a_layer.uns["pathvelo_preprocess"]["logged"] is True
    # layers['counts'] preserved as raw integer counts (subsetted to kept vars)
    kept_idx = [raw.var_names.get_loc(g) for g in a_layer.var_names]
    np.testing.assert_array_equal(
        a_layer.layers["counts"].toarray(), raw_counts_before[:, kept_idx]
    )

    # 3. Already log1p adata.X (without uns['log1p']) must NOT be double-normalized or double-logged
    a_log = raw.copy()
    x_log = np.log1p(x_dense / np.maximum(rs, 1.0) * 1e4).astype(np.float32)
    a_log.X = x_log.copy()
    pv.pp.preprocess(
        a_log, gsets, mode="static", n_top_genes=None, min_cells=3, min_genes_per_program=10
    )
    assert a_log.uns["pathvelo_preprocess"]["input_scale"] == "log1p"
    assert a_log.uns["pathvelo_preprocess"]["normalized"] is False
    assert a_log.uns["pathvelo_preprocess"]["logged"] is False
    kept_log = [raw.var_names.get_loc(g) for g in a_log.var_names]
    np.testing.assert_allclose(a_log.X, x_log[:, kept_log], rtol=1e-6, atol=1e-6)

    # 4. Already library-normalized linear counts (CP10K) -> skip norm, apply log1p
    a_cp10k = raw.copy()
    x_cp10k = (x_dense / np.maximum(rs, 1.0) * 1e4).astype(np.float32)
    a_cp10k.X = x_cp10k.copy()
    pv.pp.preprocess(
        a_cp10k, gsets, mode="static", n_top_genes=None, min_cells=3, min_genes_per_program=10
    )
    assert a_cp10k.uns["pathvelo_preprocess"]["input_scale"] == "normalized_linear"
    assert a_cp10k.uns["pathvelo_preprocess"]["normalized"] is False
    assert a_cp10k.uns["pathvelo_preprocess"]["logged"] is True
    kept_cp = [raw.var_names.get_loc(g) for g in a_cp10k.var_names]
    np.testing.assert_allclose(a_cp10k.X, np.log1p(x_cp10k[:, kept_cp]), rtol=1e-5, atol=1e-5)

    # 5. Scaled/negative matrix -> warns, skips norm & log1p, top-var HVG selection works
    a_scaled = raw.copy()
    a_scaled.X = ((x_log - x_log.mean(axis=0)) / np.maximum(x_log.std(axis=0), 1e-6)).astype(
        np.float32
    )
    with pytest.warns(UserWarning, match="negative values"):
        pv.pp.preprocess(
            a_scaled,
            gsets,
            mode="static",
            n_top_genes=50,
            min_genes_per_program=8,
            n_unannotated=2,
        )
    assert a_scaled.uns["pathvelo_preprocess"]["input_scale"] == "scaled_negative"
    assert a_scaled.uns["pathvelo_preprocess"]["logged"] is False
    assert any(t.startswith("unannotated_") for t in a_scaled.uns["terms"])


def test_expression_mode_end_to_end_residual_diagnostics_and_persistence(tmp_path):
    """Full Regime-1 lifecycle: zero RateDecoder/u copy, residual discovery, diagnostics, save."""
    raw, gsets = _make_raw_expression_adata(n_cells=140, seed=2)
    # Keep extra_genes unannotated via partial panel + n_unannotated=0 vs manual mask for residual
    adata = raw.copy()
    pv.pp.preprocess(
        adata,
        gsets,
        mode="static",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    # Drop one program from the mask to create real structured orthogonal residual variance
    adata.varm["mask"] = adata.varm["mask"][:, :-1].copy()
    adata.uns["terms"] = list(adata.uns["terms"][:-1])

    with pytest.warns(UserWarning, match="belong to no program"):
        model = pv.PathVelo(adata, mode="static", n_hidden=32, seed=0, device="cpu")

    # Memory efficiency checks: no RateDecoder, no dummy u matrix
    assert model.module.rate_decoder is None
    assert model.module.cluster_embedding is None
    assert model.module.logit_capture is None
    u_arr, s_arr, cl_arr = model._arrays(adata)
    assert u_arr is None and cl_arr is None and s_arr.shape == adata.shape

    # Velocity epochs > 0 rejected in expression mode
    with pytest.raises(ValueError, match="mode='static'"):
        model.fit(epochs_vae=5, epochs_velocity=5)

    # Default epochs_velocity resolves to 0 cleanly
    history = model.fit(epochs_vae=30, batch_size=64, seed=0)
    assert list(history["regime"].unique()) == ["vae"]
    assert history["loss"].iloc[-1] < history["loss"].iloc[0]

    # Outputs & annotate contain only VAE outputs (no bogus random-init velocity layers)
    out = model.get_outputs()
    assert set(out.keys()) == {"latent", "latent_logvar", "reconstruction"}
    out_sampled = model.get_outputs(n_samples=3, seed=0)
    assert set(out_sampled.keys()) == {"latent", "latent_logvar", "reconstruction"}
    assert not np.allclose(out_sampled["reconstruction"], out["reconstruction"])

    model.annotate()
    assert "X_pathvelo" in adata.obsm
    assert "velocity_gp" not in adata.obsm
    for vel_layer in ("velocity", "velocity_u", "alpha", "beta", "gamma"):
        assert vel_layer not in adata.layers

    # to_program_adata propagates embeddings + obs colors and omits velocity layer
    prog_adata = model.to_program_adata()
    assert prog_adata.shape == (adata.n_obs, len(model.program_names))
    assert "velocity" not in prog_adata.layers
    assert "X_umap" in prog_adata.obsm
    np.testing.assert_array_equal(prog_adata.obsm["X_umap"], adata.obsm["X_umap"])
    assert prog_adata.uns["cell_type_colors"] == ["#d95f02", "#7570b3"]

    # Differential program activity works directly on X_pathvelo
    diff = pv.tl.differential(adata, "cell_type", key="X_pathvelo")
    assert len(diff) > 0 and set(diff["group"]) == {"state_A", "state_B"}

    # Residual program discovery works without knn_indices or velocity
    res = model.fit_residual_programs("auto", steps=100, seed=0)
    assert res["n_residual"] >= 1
    assert res["velocity_gp"] is None
    assert res["velocity_coherence"] is None
    assert res["max_orth_err"] < 1e-4
    assert res["r2_after"] > res["r2_before"]
    assert "X_pathvelo_residual" in adata.obsm
    assert "X_pathvelo_full" in adata.obsm
    assert "velocity_gp_residual" not in adata.obsm
    assert "velocity_gp_full" not in adata.obsm
    res_df = model.residual_summary()
    assert "velocity_coherence" not in res_df.columns
    assert list(res_df.columns) == ["variance_explained", "top_pos_genes", "top_neg_genes"]

    # Diagnostics reports VAE + residual health without kinetic metrics
    diag = model.diagnostics(cluster_key="cell_type")
    assert "median_gene_r2" in diag
    assert "r2_after_residual" in diag
    assert "steady_state_agreement" not in diag
    assert "coherence_gene" not in diag
    with pytest.raises(ValueError, match="kinetic model"):
        model.diagnostics(cluster_key="cell_type", transitions=[("state_A", "state_B")])

    # Velocity-only APIs raise clear RuntimeError
    with pytest.raises(RuntimeError, match="kinetic mode"):
        model.program_contributions("prog_0")
    with pytest.raises(RuntimeError, match="kinetic mode"):
        model.perturb_genes("G0")
    with pytest.raises(RuntimeError, match="kinetic mode"):
        model.perturb_programs("prog_0")
    with pytest.raises(RuntimeError, match="kinetic mode"):
        model.velocity_uncertainty()

    # Save / load roundtrip preserves weights, residual, and expression mode
    ckpt = tmp_path / "expr_model.pt"
    model.save(ckpt)
    loaded = pv.PathVelo.load(ckpt, adata, device="cpu")
    assert loaded.module.mode == "static"
    assert loaded.module.rate_decoder is None
    assert loaded._has_velocity is False
    np.testing.assert_array_equal(loaded.get_outputs()["latent"], out["latent"])
    assert loaded.residual_ is not None and loaded.residual_["n_residual"] == res["n_residual"]

    # Custom layer= in PathVelo(..., mode='static', layer=...)
    adata.layers["log_expr"] = adata.X.copy()
    adata.X = np.zeros(adata.shape, dtype=np.float32)
    with pytest.warns(UserWarning, match="belong to no program"):
        m_layer = pv.PathVelo(
            adata, mode="static", layer="log_expr", n_hidden=16, seed=0, device="cpu"
        )
    m_layer.fit(epochs_vae=5, batch_size=64)
    m_layer.save(tmp_path / "layer_model.pt")
    m_layer_loaded = pv.PathVelo.load(tmp_path / "layer_model.pt", adata, device="cpu")
    np.testing.assert_array_equal(
        m_layer_loaded.get_outputs()["latent"], m_layer.get_outputs()["latent"]
    )


def test_kinetic_mode_epochs_velocity_zero_omits_untrained_velocity():
    """In mode='splicing', epochs_velocity=0 must not write untrained random-init velocity."""
    sim = pv.datasets.simulate(n_cells=80, n_genes=36, n_programs=3, seed=0)
    model = pv.PathVelo(sim, n_hidden=24, seed=0, device="cpu")
    model.fit(epochs_vae=8, epochs_velocity=0, batch_size=64)

    assert model._has_velocity is False
    out = model.get_outputs()
    assert set(out.keys()) == {"latent", "latent_logvar", "reconstruction"}
    model.annotate()
    assert "X_pathvelo" in sim.obsm
    assert "velocity" not in sim.layers and "velocity_gp" not in sim.obsm
    with pytest.raises(RuntimeError, match="fitted velocity weights"):
        model.perturb_programs("program_0")
    with pytest.raises(RuntimeError, match="fitted velocity weights"):
        model.program_contributions("program_0")

    # After training Regime 2, velocity outputs become available cleanly
    model.fit(epochs_vae=0, epochs_velocity=8, batch_size=64)
    assert model._has_velocity is True
    model.annotate()
    assert "velocity" in sim.layers and "velocity_gp" in sim.obsm
    res = model.perturb_programs("program_0")
    assert res.programs.shape[0] == 3


def test_program_scatter_and_program_hist_ergonomics():
    """program_scatter & program_hist support keys, obs/program/gene colors, palettes, density."""
    raw, gsets = _make_raw_expression_adata(n_cells=100, seed=3)
    pv.pp.preprocess(
        raw, gsets, mode="static", n_top_genes=None, min_counts=5, min_genes_per_program=10
    )
    raw.varm["mask"] = raw.varm["mask"][:, :-1].copy()
    raw.uns["terms"] = list(raw.uns["terms"][:-1])
    with pytest.warns(UserWarning, match="belong to no program"):
        model = pv.PathVelo(raw, mode="static", n_hidden=24, seed=0, device="cpu")
    model.fit(epochs_vae=10, batch_size=64)
    model.annotate()
    model.fit_residual_programs(2, steps=40, seed=0)

    # program_scatter: None, categorical obs (with custom palette), numeric obs, program, gene
    for color in (None, "cell_type", "score", "prog_2", raw.var_names[0]):
        ax = pv.pl.program_scatter(raw, "prog_0", "prog_1", color=color)
        assert ax.get_xlabel() == "prog_0" and ax.get_ylabel() == "prog_1"
        plt.close(ax.figure)

    # Works on X_pathvelo_full and X_pathvelo_residual
    ax_full = pv.pl.program_scatter(raw, "prog_0", "residual_0", key="X_pathvelo_full")
    assert ax_full.get_ylabel() == "residual_0"
    plt.close(ax_full.figure)

    with pytest.raises(KeyError, match="Unknown feature"):
        pv.pl.program_scatter(raw, "not_a_program", "prog_1")
    with pytest.raises(KeyError, match="not found"):
        pv.pl.program_scatter(raw, "prog_0", "prog_1", color="missing_col")

    # program_hist: single (counts by default) vs groupby (density=True by default + subset)
    axes_single = pv.pl.program_hist(raw, "prog_0")
    assert len(axes_single) == 1
    assert axes_single[0].get_ylabel() == "cells"
    plt.close(axes_single[0].figure)

    axes_grp = pv.pl.program_hist(
        raw,
        ["prog_0", "prog_1", "residual_0"],
        key="X_pathvelo_full",
        groupby="cell_type",
        groups=["state_A", "state_B"],
        ncols=2,
    )
    assert len(axes_grp) == 3
    assert axes_grp[0].get_ylabel() == "density"
    plt.close(axes_grp[0].figure)

    with pytest.raises(ValueError, match="requires groupby"):
        pv.pl.program_hist(raw, "prog_0", groups=["state_A"])


def test_cli_inspect_and_run_expression_mode(tmp_path, capsys):
    """CLI inspect detects expression mode and CLI run completes end-to-end."""
    raw, gsets = _make_raw_expression_adata(n_cells=100, seed=4)
    # Write a small local GMT matching synthetic genes
    gmt_path = tmp_path / "panel.gmt"
    gmt_path.write_text(
        "\n".join(f"{name}\t\t" + "\t".join(genes) for name, genes in gsets.items()) + "\n",
        encoding="utf-8",
    )
    in_path = tmp_path / "expr_raw.h5ad"
    raw.write_h5ad(in_path)

    assert cli.main(["inspect", str(in_path), "--panel", str(gmt_path), "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["detected_mode"] == "static"
    assert insp["raw_counts_check"]["looks_raw"] is True
    assert "--mode static" in insp["recommended_command"]

    out_dir = tmp_path / "out_expr"
    rc = cli.main(
        [
            "run",
            str(in_path),
            "--out",
            str(out_dir),
            "--mode",
            "static",
            "--panel",
            str(gmt_path),
            "--cluster-key",
            "cell_type",
            "--min-shared-counts",
            "5",
            "--min-genes-per-program",
            "10",
            "--epochs-vae",
            "10",
            "--batch-size",
            "64",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["params"]["mode"] == "static"
    assert summary["params"]["layer"] is None
    assert summary["params"]["epochs_velocity"] == 0
    assert summary["pseudotime"] is None
    assert "steady_state_agreement" not in summary["diagnostics"]
    assert "differential_program_activity" in summary["artifacts"]
    assert "program_hist" in summary["artifacts"]
    assert "program_scatter" in summary["artifacts"]
    assert "pseudotime" not in summary["artifacts"]
    assert (out_dir / "program_hist.png").is_file()
    assert (out_dir / "program_scatter.png").is_file()
    assert (out_dir / "differential_program_activity.csv").is_file()

    # inspect --layer counts reports static mode + recommends --layer counts
    raw_with_layer = raw.copy()
    raw_with_layer.layers["counts"] = raw_with_layer.X.copy()
    raw_with_layer.X = np.log1p(raw_with_layer.X.toarray()).astype(np.float32)
    layer_path = tmp_path / "expr_counts_layer.h5ad"
    raw_with_layer.write_h5ad(layer_path)
    assert cli.main(["inspect", str(layer_path), "--layer", "counts", "--json"]) == 0
    insp_layer = json.loads(capsys.readouterr().out)
    assert insp_layer["detected_mode"] == "static"
    assert insp_layer["raw_counts_check"]["looks_raw"] is True
    assert "--mode static --layer counts" in insp_layer["recommended_command"]


def test_review_defensive_guards(tmp_path):
    """Regression tests for train_velocity guard, layer warning, load rate fp, and plot nits."""
    import torch

    from pathvelo import training

    raw, gsets = _make_raw_expression_adata(n_cells=80, seed=5)
    raw.layers["counts"] = raw.X.copy()
    pv.pp.preprocess(
        raw,
        gsets,
        mode="static",
        layer="counts",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )

    # 1. Passing layer='counts' to PathVelo right after preprocess(..., layer='counts') warns
    with pytest.warns(UserWarning, match="wrote log1p-normalized expression to adata.X"):
        m_expr = pv.PathVelo(raw, mode="static", layer="counts", n_hidden=16, seed=0, device="cpu")

    # 2. Direct training.fit with neighbors=None raises RuntimeError, not AttributeError
    data_no_nb = training.TrainingData(
        unspliced=None,
        spliced=torch.zeros((raw.n_obs, raw.n_vars), dtype=torch.float32),
        neighbors=None,
    )
    with pytest.raises(RuntimeError, match="kinetic mode"):
        training.fit(m_expr.module, data_no_nb, epochs_vae=0, epochs_velocity=2)

    # 3. Loading a kinetic checkpoint saved with velocity_fitted=False stays _has_velocity=False
    #    even if the saved rate_decoder weights differ slightly from fresh random init (1-ULP).
    sim = pv.datasets.simulate(n_cells=60, n_genes=36, n_programs=3, seed=0)
    m_kin = pv.PathVelo(sim, n_hidden=16, seed=0, device="cpu")
    m_kin.fit(epochs_vae=5, epochs_velocity=0, batch_size=64)
    ckpt = tmp_path / "vae_only_kinetic.pt"
    m_kin.save(ckpt)
    payload = torch.load(ckpt, map_location="cpu", weights_only=True)
    for k, v in payload["state_dict"].items():
        if k.startswith("rate_decoder."):
            payload["state_dict"][k] = v + 1e-5
            break
    torch.save(payload, ckpt)
    loaded_kin = pv.PathVelo.load(ckpt, sim, device="cpu")
    assert loaded_kin._velocity_fitted is False
    assert loaded_kin._has_velocity is False
    assert "velocity" not in loaded_kin.get_outputs()

    # 4a. program_scatter handles duplicate var_names when coloring by gene
    m_clean = pv.PathVelo(raw, mode="static", n_hidden=16, seed=0, device="cpu")
    m_clean.fit(epochs_vae=5, batch_size=64)
    m_clean.annotate()
    dup = raw.copy()
    names_dup = list(dup.var_names)
    names_dup[1] = names_dup[0]
    dup.var_names = names_dup
    ax = pv.pl.program_scatter(dup, "prog_0", "prog_1", color=names_dup[0])
    plt.close(ax.figure)

    # 4b. program_hist raises clean ValueError on an all-NaN groupby column
    raw.obs["all_nan"] = np.nan
    with pytest.raises(ValueError, match="No non-empty groups"):
        pv.pl.program_hist(raw, "prog_0", groupby="all_nan")


def _make_batched_expression_adata(
    b_counts: list[tuple[int, ...]],
    *,
    shift_scale: float = 1.8,
    seed: int = 42,
) -> tuple[ad.AnnData, np.ndarray, np.ndarray, np.ndarray]:
    """Synthetic multi-batch expression AnnData with signed programs & strong per-gene shifts."""
    rng = np.random.default_rng(seed)
    n_genes, n_prog = 60, 4
    mask = np.zeros((n_genes, n_prog), dtype=np.float32)
    w_true = np.zeros((n_genes, n_prog), dtype=np.float32)
    for k in range(n_prog):
        mask[k * 15 : (k + 1) * 15, k] = 1.0
        w_true[k * 15 : k * 15 + 10, k] = rng.uniform(0.7, 1.3, size=10)
        w_true[k * 15 + 10 : (k + 1) * 15, k] = -rng.uniform(0.6, 1.1, size=5)
    centers = np.array(
        [
            [2.0, -1.5, 0.0, 0.5],
            [-1.8, 2.0, -0.5, 0.0],
            [0.0, -0.5, 2.2, -1.8],
        ],
        dtype=np.float32,
    )
    zs, c_labels, b_labels = [], [], []
    for b_idx, cnts in enumerate(b_counts):
        for c_idx, n_c in enumerate(cnts):
            if n_c == 0:
                continue
            zs.append(centers[c_idx] + rng.normal(0.0, 0.35, size=(n_c, n_prog)).astype(np.float32))
            c_labels.extend([f"T{c_idx}"] * n_c)
            b_labels.extend([f"B{b_idx}"] * n_c)
    z_true = np.vstack(zs)
    b_codes = np.array([int(b[1:]) for b in b_labels])
    x_bio = (z_true @ w_true.T + 2.0 + rng.normal(0.0, 0.25, size=(len(z_true), n_genes))).astype(
        np.float32
    )
    offsets = rng.normal(0.0, shift_scale, size=(len(b_counts), n_genes)).astype(np.float32)
    offsets -= offsets.mean(axis=0, keepdims=True)
    x_obs = (x_bio + offsets[b_codes]).astype(np.float32)
    adata = ad.AnnData(
        X=x_obs,
        obs={"cell_type": c_labels, "batch": b_labels},
        varm={"mask": mask},
        uns={"terms": [f"P{i}" for i in range(n_prog)]},
    )
    adata.var_names = [f"G{i}" for i in range(n_genes)]
    return adata, x_bio, np.array(c_labels), np.array(b_labels)


def test_expression_batch_conditioning_unbalanced_and_missing_types():
    """Batch conditioning aligns shared types without over-correcting 85/15 or missing-type data."""
    from scipy.spatial.distance import cdist

    def _metrics(z: np.ndarray, c_arr: np.ndarray, b_arr: np.ndarray) -> tuple[float, float, float]:
        same_d, diff_d = [], []
        for ct in sorted(set(c_arr)):
            bs = sorted(set(b_arr[c_arr == ct]))
            cents = [z[(c_arr == ct) & (b_arr == b)].mean(0) for b in bs]
            for i in range(len(cents)):
                for j in range(i + 1, len(cents)):
                    same_d.append(float(np.linalg.norm(cents[i] - cents[j])))
        cts = sorted(set(c_arr))
        for i in range(len(cts)):
            for j in range(i + 1, len(cts)):
                diff_d.append(
                    float(np.linalg.norm(z[c_arr == cts[i]].mean(0) - z[c_arr == cts[j]].mean(0)))
                )
        dist = cdist(z, z)
        np.fill_diagonal(dist, np.inf)
        nn15 = np.argsort(dist, axis=1)[:, :15]
        ct_pur = float((c_arr[nn15] == c_arr[:, None]).mean())
        t0 = np.flatnonzero(c_arr == "T0")
        cb_t0 = float((b_arr[nn15[t0]] != b_arr[t0, None]).mean())
        return float(np.mean(same_d) / np.mean(diff_d)), ct_pur, cb_t0

    # 1. Strong 85/15 vs 15/85 imbalance (would collapse/flip under unimodal N(0,I))
    ad_unbal, x_bio_u, c_u, b_u = _make_batched_expression_adata([(255, 45), (45, 255)], seed=42)
    m_nb = pv.PathVelo(ad_unbal, mode="static", n_hidden=64, seed=0, device="cpu")
    m_nb.fit(epochs_vae=120, batch_size=128, seed=0)
    r_nb, _, cb_nb = _metrics(m_nb.get_outputs()["latent"], c_u, b_u)

    m_b = pv.PathVelo(ad_unbal, mode="static", batch_key="batch", n_hidden=64, seed=0, device="cpu")
    m_b.fit(epochs_vae=120, batch_size=128, seed=0)
    r_b, pur_b, cb_b = _metrics(m_b.get_outputs()["latent"], c_u, b_u)

    assert pur_b >= 0.98
    assert r_b < 0.20 and r_b < r_nb * 0.3
    assert cb_b >= 0.10 and cb_b > cb_nb + 0.10
    assert m_b.batch_bias is not None
    assert float(np.max(np.abs(m_b.batch_bias.mean(axis=0)))) < 1e-5

    # Convex1S within-batch signs recover batch-free ground truth
    mask_u = ad_unbal.varm["mask"]
    true_signs = pv.convex_program_signs(x_bio_u, mask_u)
    active = mask_u > 0
    assert float((m_b.decoder_signs[active] == true_signs[active]).mean()) >= 0.95

    # Diagnostics includes biological within-batch R^2
    diag = m_b.diagnostics()
    assert "median_within_batch_gene_r2" in diag
    assert float(diag["median_within_batch_gene_r2"]) > 0.7

    # 2. Missing cell types (B2 has only T0, mirroring smarter endocrine-only batch)
    ad_miss, _, c_m, b_m = _make_batched_expression_adata(
        [(120, 120, 120), (150, 150, 0), (180, 0, 0)], seed=42
    )
    m_miss = pv.PathVelo(
        ad_miss, mode="static", batch_key="batch", n_hidden=64, seed=0, device="cpu"
    )
    m_miss.fit(epochs_vae=120, batch_size=128, seed=0)
    r_m, pur_m, cb_m = _metrics(m_miss.get_outputs()["latent"], c_m, b_m)
    assert pur_m >= 0.98
    assert r_m < 0.10
    assert cb_m >= 0.45


def test_expression_batch_residual_discovery_recovers_biology_not_batch():
    """fit_residual_programs() subtracts batch offsets so residuals capture biology, not batch."""
    rng = np.random.default_rng(7)
    n_cells = 240
    n_prog, g_per = 3, 12
    n_extra = 30
    n_genes = n_prog * g_per + n_extra

    batch = np.array(["B0"] * (n_cells // 2) + ["B1"] * (n_cells - n_cells // 2))
    b_code = (batch == "B1").astype(np.int64)
    z_ann = rng.normal(0.0, 1.0, size=(n_cells, n_prog)).astype(np.float32)
    z_hidden = rng.normal(0.0, 1.4, size=(n_cells, 1)).astype(np.float32)

    mask = np.zeros((n_genes, n_prog), dtype=np.float32)
    w_ann = np.zeros((n_genes, n_prog), dtype=np.float32)
    for k in range(n_prog):
        mask[k * g_per : (k + 1) * g_per, k] = 1.0
        w_ann[k * g_per : (k + 1) * g_per, k] = rng.uniform(0.6, 1.1, size=g_per)
    w_hid = np.zeros((n_genes, 1), dtype=np.float32)
    w_hid[n_prog * g_per :, 0] = rng.uniform(0.7, 1.2, size=n_extra)

    x_bio = (
        z_ann @ w_ann.T + z_hidden @ w_hid.T + 2.0 + rng.normal(0.0, 0.25, size=(n_cells, n_genes))
    ).astype(np.float32)
    offsets = rng.normal(0.0, 2.5, size=(2, n_genes)).astype(np.float32)
    offsets -= offsets.mean(axis=0, keepdims=True)
    x_obs = (x_bio + offsets[b_code]).astype(np.float32)

    adata = ad.AnnData(
        X=x_obs,
        obs={"batch": batch},
        varm={"mask": mask},
        uns={"terms": [f"P{i}" for i in range(n_prog)]},
    )
    adata.var_names = [f"G{i}" for i in range(n_genes)]

    with pytest.warns(UserWarning, match="belong to no program"):
        model = pv.PathVelo(
            adata, mode="static", batch_key="batch", n_hidden=48, seed=0, device="cpu"
        )
    model.fit(epochs_vae=100, batch_size=64, seed=0)
    res = model.fit_residual_programs("auto", steps=150, seed=0)

    assert res["n_residual"] >= 1
    assert res["max_orth_err"] < 1e-4
    assert res["r2_after"] > res["r2_before"] + 0.05
    # r2_before must match batch-adjusted biological R^2, not raw batch-inflated R^2
    diag = model.diagnostics()
    assert abs(float(res["r2_before"]) - float(diag["median_within_batch_gene_r2"])) < 0.05
    # Top residual factor correlates with hidden biology and NOT technical batch
    z_res0 = np.asarray(res["latent"])[:, 0]
    corr_bio = abs(float(np.corrcoef(z_res0, z_hidden.ravel())[0, 1]))
    corr_batch = abs(float(np.corrcoef(z_res0, b_code.astype(np.float64))[0, 1]))
    assert corr_bio > 0.85
    assert corr_batch < 0.20


def test_expression_batch_preprocess_and_edge_case_guards():
    """NaN batch rejection, unused Categorical categories, tiny-batch HVG & stratified split."""
    import pandas as pd

    raw, gsets = _make_raw_expression_adata(n_cells=120, seed=11)

    # 1. NaN in batch_key raises ValueError in both preprocess and PathVelo
    a_nan = raw.copy()
    b_nan = np.array(["b0"] * 60 + ["b1"] * 59 + [None], dtype=object)
    a_nan.obs["batch"] = b_nan
    with pytest.raises(ValueError, match="missing \\(NaN\\)"):
        pv.pp.preprocess(
            a_nan, gsets, mode="static", batch_key="batch", n_top_genes=None, min_counts=5
        )

    # 2. Unused Categorical categories (from subsetting) do not crash Scanpy batch HVG
    a_cat = raw.copy()
    a_cat.obs["batch"] = pd.Categorical(
        ["b0"] * 60 + ["b1"] * 60, categories=["b0", "b1", "empty_batch"]
    )
    pv.pp.preprocess(
        a_cat,
        gsets,
        mode="static",
        batch_key="batch",
        n_top_genes=50,
        min_counts=5,
        min_genes_per_program=6,
    )
    assert a_cat.uns["pathvelo_preprocess"]["batch_aware_hvg"] is True
    assert "_pathvelo_hvg_batch" not in a_cat.obs

    # 3. Forgetting batch_key in PathVelo after batch-aware preprocess emits mismatch warning
    with pytest.warns(UserWarning, match="preprocessed with batch_key='batch'"):
        pv.PathVelo(a_cat, mode="static", n_hidden=16, seed=0, device="cpu")

    # 4. Tiny batch (< 10 cells) falls back to pooled within-batch variance + stratified split
    a_tiny = raw.copy()
    a_tiny.obs["batch"] = ["b0"] * 115 + ["tiny_b"] * 5
    pv.pp.preprocess(
        a_tiny,
        gsets,
        mode="static",
        batch_key="batch",
        n_top_genes=50,
        min_counts=5,
        min_genes_per_program=6,
    )
    assert a_tiny.uns["pathvelo_preprocess"]["batch_aware_hvg"] is True
    m_tiny = pv.PathVelo(
        a_tiny, mode="static", batch_key="batch", n_hidden=24, seed=0, device="cpu"
    )
    hist = m_tiny.fit(epochs_vae=15, batch_size=64, seed=0)
    assert np.isfinite(hist["val_reconstruction"]).all()
    assert float(hist["val_reconstruction"].iloc[-1]) < 10.0

    # 5. scaled_negative with batch_key selects HVGs by pooled within-batch variance
    a_neg = raw.copy()
    x_log = np.log1p(a_neg.X.toarray()).astype(np.float32)
    a_neg.X = (x_log - x_log.mean(axis=0)).astype(np.float32)
    a_neg.obs["batch"] = ["b0"] * 60 + ["b1"] * 60
    with pytest.warns(UserWarning, match="negative values"):
        pv.pp.preprocess(
            a_neg,
            gsets,
            mode="static",
            batch_key="batch",
            n_top_genes=50,
            min_genes_per_program=6,
        )
    assert a_neg.uns["pathvelo_preprocess"]["batch_aware_hvg"] is True

    # 6. NaN batch label passed directly to PathVelo raises ValueError
    a_cat_nan = a_cat.copy()
    a_cat_nan.obs["batch"] = a_cat_nan.obs["batch"].astype(object)
    a_cat_nan.obs.iloc[0, a_cat_nan.obs.columns.get_loc("batch")] = None
    with pytest.raises(ValueError, match="missing \\(NaN\\)"):
        pv.PathVelo(a_cat_nan, mode="static", batch_key="batch", device="cpu")


def test_expression_batch_persistence_query_legacy_and_cli(tmp_path, capsys):
    """Single-batch fallback, 1-batch query load, unknown-batch error, v0.16 compat, and CLI."""
    import torch

    # 1. Single unique batch warns and disables batch conditioning
    ad_1b, _, _, _ = _make_batched_expression_adata([(60, 60)], seed=12)
    with pytest.warns(UserWarning, match="only 1 unique batch"):
        m_1b = pv.PathVelo(
            ad_1b, mode="static", batch_key="batch", n_hidden=24, seed=0, device="cpu"
        )
    assert m_1b.batch_categories is None
    assert m_1b.module.n_batches == 0
    assert m_1b.batch_bias is None
    m_1b.fit(epochs_vae=5, batch_size=64, seed=0)
    ckpt_1b = tmp_path / "one_batch.pt"
    m_1b.save(ckpt_1b)

    # 2. Simulate pre-v0.17.0 checkpoint: batch_key='batch' in hparams, no 'batch_categories' key,
    #    loaded onto a 2-batch adata must NOT crash load_state_dict()
    ad_2b, _, _, _ = _make_batched_expression_adata([(50, 50), (50, 50)], seed=13)
    payload = torch.load(ckpt_1b, map_location="cpu", weights_only=True)
    payload.pop("batch_categories", None)
    payload["hparams"].pop("n_prior_components", None)
    legacy_ckpt = tmp_path / "legacy_v016_expr.pt"
    torch.save(payload, legacy_ckpt)
    loaded_legacy = pv.PathVelo.load(legacy_ckpt, ad_2b, device="cpu")
    assert loaded_legacy.batch_categories is None
    assert loaded_legacy.module.n_batches == 0
    assert loaded_legacy.get_outputs()["latent"].shape == (ad_2b.n_obs, 4)

    # 3. 3-batch checkpoint roundtrip + 1-batch query AnnData + unseen batch rejection
    ad_3b, _, _, _ = _make_batched_expression_adata([(40, 40), (40, 40), (40, 40)], seed=14)
    m_3b = pv.PathVelo(ad_3b, mode="static", batch_key="batch", n_hidden=32, seed=0, device="cpu")
    m_3b.fit(epochs_vae=15, batch_size=64, seed=0)
    out_3b = m_3b.get_outputs()
    ckpt_3b = tmp_path / "three_batch.pt"
    m_3b.save(ckpt_3b)

    loaded_3b = pv.PathVelo.load(ckpt_3b, ad_3b, device="cpu")
    assert loaded_3b.batch_categories == ["B0", "B1", "B2"]
    np.testing.assert_array_equal(loaded_3b.get_outputs()["latent"], out_3b["latent"])

    # Load 3-batch checkpoint onto a 1-batch query subset (only 'B1')
    mask_b1 = ad_3b.obs["batch"].to_numpy() == "B1"
    q_1b = ad_3b[mask_b1].copy()
    loaded_q1 = pv.PathVelo.load(ckpt_3b, q_1b, device="cpu")
    assert loaded_q1.module.n_batches == 3
    np.testing.assert_allclose(
        loaded_q1.get_outputs()["latent"], out_3b["latent"][mask_b1], rtol=1e-5, atol=1e-5
    )

    # Unseen batch raises ValueError in both get_outputs() and load()
    q_bad = q_1b.copy()
    q_bad.obs["batch"] = "B_unseen"
    with pytest.raises(ValueError, match="Batches not seen"):
        loaded_3b.get_outputs(q_bad)
    with pytest.raises(ValueError, match="Batches not seen"):
        pv.PathVelo.load(ckpt_3b, q_bad, device="cpu")

    # Missing batch_key column raises KeyError
    q_missing = q_1b.copy()
    del q_missing.obs["batch"]
    with pytest.raises(KeyError, match="batch"):
        loaded_3b.get_outputs(q_missing)

    # 4. End-to-end CLI run with --mode static --batch-key batch
    raw, gsets = _make_raw_expression_adata(n_cells=100, seed=15)
    raw.obs["batch"] = ["B0"] * 50 + ["B1"] * 50
    gmt_path = tmp_path / "panel.gmt"
    gmt_path.write_text(
        "\n".join(f"{name}\t\t" + "\t".join(genes) for name, genes in gsets.items()) + "\n",
        encoding="utf-8",
    )
    in_path = tmp_path / "expr_batched.h5ad"
    raw.write_h5ad(in_path)
    out_dir = tmp_path / "cli_batched"
    rc = cli.main(
        [
            "run",
            str(in_path),
            "--out",
            str(out_dir),
            "--mode",
            "static",
            "--batch-key",
            "batch",
            "--cluster-key",
            "cell_type",
            "--panel",
            str(gmt_path),
            "--min-shared-counts",
            "5",
            "--min-genes-per-program",
            "10",
            "--epochs-vae",
            "10",
            "--batch-size",
            "64",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["params"]["batch_key"] == "batch"
    assert "median_within_batch_gene_r2" in summary["diagnostics"]


def test_kinetic_modes_untouched_by_expression_batch_conditioning():
    """Expression batch conditioning must leave kinetic Regime-1 VAE bit-for-bit untouched."""
    sim = pv.datasets.simulate(n_cells=90, n_genes=36, n_programs=3, seed=0)
    sim.obs["rep"] = ["b0"] * 45 + ["b1"] * 45

    m_plain = pv.PathVelo(sim, n_hidden=24, seed=0, device="cpu")
    m_plain.fit(epochs_vae=8, epochs_velocity=8, batch_size=64, seed=0)
    out_plain = m_plain.get_outputs()

    m_batched = pv.PathVelo(sim, batch_key="rep", n_hidden=24, seed=0, device="cpu")
    m_batched.fit(epochs_vae=8, epochs_velocity=8, batch_size=64, seed=0)
    out_batched = m_batched.get_outputs()

    assert m_batched.batch_categories is None
    assert m_batched.module.n_batches == 0
    assert m_batched.module.batch_bias is None
    assert m_batched.module.prior_means is None
    assert m_batched.module.encoder.body[0].in_features == sim.n_vars
    # Regime-1 VAE outputs must be bit-for-bit identical whether or not batch_key is set
    np.testing.assert_array_equal(out_batched["latent"], out_plain["latent"])
    np.testing.assert_array_equal(out_batched["reconstruction"], out_plain["reconstruction"])
    # Regime-2 velocity still uses per-batch k_{g,b} calibration
    assert not np.allclose(out_batched["velocity"], out_plain["velocity"])

    # Same isolation guarantee for mode='labeling'
    lab = pv.datasets.simulate_labeling(n_cells=90, n_genes=36, n_programs=3, seed=0)
    lab.obs["rep"] = ["b0"] * 45 + ["b1"] * 45
    ml_plain = pv.PathVelo(lab, mode="labeling", n_hidden=24, seed=0, device="cpu")
    ml_plain.fit(epochs_vae=8, epochs_velocity=0, batch_size=64, seed=0)
    ml_batch = pv.PathVelo(lab, mode="labeling", batch_key="rep", n_hidden=24, seed=0, device="cpu")
    ml_batch.fit(epochs_vae=8, epochs_velocity=0, batch_size=64, seed=0)
    assert ml_batch.module.n_batches == 0
    assert ml_batch.module.batch_bias is None
    np.testing.assert_array_equal(
        ml_batch.get_outputs()["latent"], ml_plain.get_outputs()["latent"]
    )


def test_expression_mode_aware_defaults_scale_modes_and_mog_sparsity(tmp_path):
    """Mode-aware defaults, scale_genes variants, save/load roundtrip, and Group-L1 MoG sparsity."""
    ad_expr, _, _, _ = _make_batched_expression_adata([(60, 60), (60, 60)], seed=21)
    m_expr = pv.PathVelo(ad_expr, mode="static", batch_key="batch", seed=0, device="cpu")
    assert m_expr._hparams["n_hidden"] == 256
    assert m_expr._hparams["n_layers"] == 2
    assert m_expr._hparams["scale_genes"] == "rms"
    assert m_expr._hparams["n_prior_components"] == 32
    assert m_expr.module.n_prior_components == 32
    # RMS scale assigns one shared constant > 0 across all genes
    assert float(np.ptp(m_expr.gene_scale)) == 0.0 and float(m_expr.gene_scale[0]) > 0.0

    # Explicit overrides and validation for scale_genes
    m_gene = pv.PathVelo(ad_expr, mode="static", scale_genes="gene", seed=0, device="cpu")
    m_true = pv.PathVelo(ad_expr, mode="static", scale_genes=True, seed=0, device="cpu")
    assert m_gene._hparams["scale_genes"] is True
    np.testing.assert_array_equal(m_gene.gene_scale, m_true.gene_scale)
    assert float(np.ptp(m_gene.gene_scale)) > 0.0

    m_none = pv.PathVelo(ad_expr, mode="static", scale_genes="none", seed=0, device="cpu")
    assert m_none._hparams["scale_genes"] is False
    np.testing.assert_array_equal(m_none.gene_scale, np.ones(ad_expr.n_vars, dtype=np.float32))

    with pytest.raises(ValueError, match="scale_genes"):
        pv.PathVelo(ad_expr, mode="static", scale_genes="invalid", device="cpu")
    with pytest.raises(ValueError, match="scale_genes"):
        pv.PathVelo(ad_expr, mode="static", scale_genes=1, device="cpu")  # type: ignore[arg-type]

    # Save / load roundtrip preserves scale_genes='rms' and n_prior_components=32
    m_expr.fit(epochs_vae=10, batch_size=64, seed=0)
    ckpt = tmp_path / "rms_k32.pt"
    m_expr.save(ckpt)
    loaded = pv.PathVelo.load(ckpt, ad_expr, device="cpu")
    assert loaded._hparams["scale_genes"] == "rms"
    assert loaded._hparams["n_hidden"] == 256
    assert loaded._hparams["n_layers"] == 2
    assert loaded._hparams["n_prior_components"] == 32
    np.testing.assert_array_equal(loaded.gene_scale, m_expr.gene_scale)
    np.testing.assert_array_equal(loaded.get_outputs()["latent"], m_expr.get_outputs()["latent"])

    # Kinetic modes keep exact legacy defaults (128, 1, True)
    sim = pv.datasets.simulate(n_cells=60, n_genes=36, n_programs=3, seed=0)
    m_spl = pv.PathVelo(sim, seed=0, device="cpu")
    assert m_spl._hparams["n_hidden"] == 128
    assert m_spl._hparams["n_layers"] == 1
    assert m_spl._hparams["scale_genes"] is True

    lab = pv.datasets.simulate_labeling(n_cells=60, n_genes=36, n_programs=3, seed=0)
    m_lab = pv.PathVelo(lab, mode="labeling", seed=0, device="cpu")
    assert m_lab._hparams["n_hidden"] == 128
    assert m_lab._hparams["n_layers"] == 1
    assert m_lab._hparams["scale_genes"] is True

    # Group-L1 MoG prior shrinks pure-noise programs while preserving active biology
    rng = np.random.default_rng(31)
    n_cells, n_active, n_noise, g_per = 320, 3, 17, 6
    n_prog = n_active + n_noise
    n_genes = n_prog * g_per
    mask = np.zeros((n_genes, n_prog), dtype=np.float32)
    w_true = np.zeros((n_genes, n_prog), dtype=np.float32)
    for k in range(n_prog):
        mask[k * g_per : (k + 1) * g_per, k] = 1.0
        if k < n_active:
            w_true[k * g_per : (k + 1) * g_per, k] = rng.uniform(0.8, 1.3, size=g_per)
    z_sig = np.zeros((n_cells, n_prog), dtype=np.float32)
    is_b = np.arange(n_cells) >= (n_cells // 2)
    ct = np.where(
        (np.arange(n_cells) % 2 == 0),
        0,
        1,
    )
    z_sig[ct == 0, :n_active] = np.array([1.8, -1.5, 1.2], dtype=np.float32)
    z_sig[ct == 1, :n_active] = np.array([-1.8, 1.5, -1.2], dtype=np.float32)
    z_sig[:, :n_active] += rng.normal(0.0, 0.3, size=(n_cells, n_active)).astype(np.float32)
    offsets = rng.normal(0.0, 1.5, size=(2, n_genes)).astype(np.float32)
    offsets -= offsets.mean(axis=0, keepdims=True)
    x_obs = (
        z_sig @ w_true.T
        + 2.0
        + rng.normal(0.0, 0.25, size=(n_cells, n_genes))
        + offsets[is_b.astype(np.int64)]
    ).astype(np.float32)
    ad_sparse = ad.AnnData(
        X=x_obs,
        obs={"batch": np.where(is_b, "B1", "B0")},
        varm={"mask": mask},
        uns={"terms": [f"P{i}" for i in range(n_prog)]},
    )
    ad_sparse.var_names = [f"G{i}" for i in range(n_genes)]
    m_sp = pv.PathVelo(
        ad_sparse, mode="static", batch_key="batch", n_hidden=64, seed=0, device="cpu"
    )
    m_sp.fit(epochs_vae=100, batch_size=128, seed=0)
    z_hat = m_sp.get_outputs()["latent"]
    z_std = z_hat.std(axis=0)
    assert float(z_std[:n_active].mean()) > 0.5
    assert float(np.median(z_std[n_active:])) < 0.35
    assert float(z_std.max()) < 2.5
    assert m_sp.module.prior_means is not None
    assert float(m_sp.module.prior_means.detach().abs().max()) < 5.0


def test_expression_depth_conditioning_auto_gate_query_invariance_and_legacy_load(tmp_path):
    """Depth conditioning auto-gates on sparse non-negative inputs and preserves 1-cell queries."""
    import torch

    from pathvelo.module import _cell_positive_q25_torch

    # 1. Exact agreement of _cell_positive_q25_torch with np.quantile including 0/1/2-nnz edge rows
    arr = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 2.5, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 3.0, 0.0],
            [0.5, 0.0, 2.0, 4.0, 1.0],
            [1.0, 2.0, 3.0, 4.0, 5.0],
        ],
        dtype=np.float32,
    )
    got = _cell_positive_q25_torch(torch.from_numpy(arr)).numpy()
    expected = np.array(
        [float(np.quantile(r[r > 0], 0.25)) if np.any(r > 0) else 0.0 for r in arr],
        dtype=np.float32,
    )
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-6)

    # 2. Dense / negative synthetic data auto-disables depth_conditioning
    ad_dense, _, _, _ = _make_batched_expression_adata([(50, 50), (50, 50)], seed=40)
    m_dense = pv.PathVelo(ad_dense, mode="static", batch_key="batch", seed=0, device="cpu")
    assert m_dense.module.depth_conditioning is False
    assert m_dense.module.depth_stats is None
    assert m_dense.module.encoder.body[0].in_features == ad_dense.n_vars + 2

    # 3. Sparse non-negative log1p scRNA-seq with depth variation auto-enables depth_conditioning
    rng = np.random.default_rng(41)
    n_cells, n_genes, n_prog = 160, 60, 4
    mask = np.zeros((n_genes, n_prog), dtype=np.float32)
    for k in range(n_prog):
        mask[k * 15 : (k + 1) * 15, k] = 1.0
    # Vary cell depths across batches (shallow B0 vs deeper B1) with genuine zero-inflation (~70%)
    depths = np.concatenate([rng.uniform(40, 100, 80), rng.uniform(250, 500, 80)])
    probs = rng.uniform(0.0005, 0.004, size=(n_cells, n_genes))
    counts = rng.poisson(depths[:, None] * probs).astype(np.float32)
    assert float((counts == 0).mean()) > 0.50
    row_sum = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    x_log = np.log1p(counts / row_sum * 1e4).astype(np.float32)
    ad_sp = ad.AnnData(
        X=x_log,
        obs={"batch": ["B0"] * 80 + ["B1"] * 80},
        varm={"mask": mask},
        uns={"terms": [f"P{k}" for k in range(n_prog)]},
    )
    ad_sp.var_names = [f"G{i}" for i in range(n_genes)]

    m_sp = pv.PathVelo(ad_sp, mode="static", batch_key="batch", n_hidden=32, seed=0, device="cpu")
    assert m_sp.module.depth_conditioning is True
    assert m_sp.module.depth_stats is not None
    assert m_sp.module.encoder.body[0].in_features == n_genes + 2 + 1
    m_sp.fit(epochs_vae=15, batch_size=64, seed=0)
    out_full = m_sp.get_outputs()

    # Save / load roundtrip + 1-cell and 1-batch query invariance (buffers must not re-normalize)
    ckpt = tmp_path / "depth_cond.pt"
    m_sp.save(ckpt)
    loaded = pv.PathVelo.load(ckpt, ad_sp, device="cpu")
    np.testing.assert_array_equal(loaded.get_outputs()["latent"], out_full["latent"])

    q_1cell = ad_sp[[17]].copy()
    np.testing.assert_allclose(
        loaded.get_outputs(q_1cell)["latent"], out_full["latent"][[17]], rtol=1e-5, atol=1e-5
    )
    loaded_1cell = pv.PathVelo.load(ckpt, q_1cell, device="cpu")
    np.testing.assert_allclose(
        loaded_1cell.get_outputs()["latent"], out_full["latent"][[17]], rtol=1e-5, atol=1e-5
    )

    q_1batch = ad_sp[ad_sp.obs["batch"] == "B0"].copy()
    loaded_1b = pv.PathVelo.load(ckpt, q_1batch, device="cpu")
    np.testing.assert_allclose(
        loaded_1b.get_outputs()["latent"], out_full["latent"][:80], rtol=1e-5, atol=1e-5
    )

    # 4. Legacy v0.16.0 checkpoint (no depth_conditioning/depth_stats) loads onto sparse adata
    m_nod = pv.PathVelo(
        ad_sp,
        mode="static",
        depth_conditioning=False,
        n_hidden=32,
        seed=0,
        device="cpu",
    )
    m_nod.fit(epochs_vae=5, batch_size=64, seed=0)
    legacy_path = tmp_path / "legacy_v016_sparse.pt"
    m_nod.save(legacy_path)
    payload = torch.load(legacy_path, map_location="cpu", weights_only=True)
    payload.pop("batch_categories", None)
    payload["hparams"].pop("depth_conditioning", None)
    payload["hparams"].pop("n_prior_components", None)
    payload["hparams"].pop("scale_genes", None)
    torch.save(payload, legacy_path)
    loaded_legacy = pv.PathVelo.load(legacy_path, ad_sp, device="cpu")
    assert loaded_legacy.module.depth_conditioning is False
    assert loaded_legacy.module.encoder.body[0].in_features == n_genes
    np.testing.assert_array_equal(
        loaded_legacy.get_outputs()["latent"], m_nod.get_outputs()["latent"]
    )

    # 5. Kinetic modes reject depth_conditioning=True
    sim = pv.datasets.simulate(n_cells=60, n_genes=36, n_programs=3, seed=0)
    with pytest.raises(ValueError, match="mode='static'"):
        pv.PathVelo(sim, mode="splicing", depth_conditioning=True, device="cpu")


def test_mode_auto_resolution_and_expression_deprecation(tmp_path, capsys):
    """mode='auto' default resolves static/splicing/labeling safely; 'expression' warns cleanly."""
    import warnings

    import torch

    from pathvelo.module import PathVeloModule

    raw, gsets = _make_raw_expression_adata(n_cells=90, seed=21)

    # 1. Default mode='auto' on standard scRNA-seq resolves to 'static' end-to-end
    ad_auto = raw.copy()
    pv.pp.preprocess(ad_auto, gsets, n_top_genes=None, min_counts=5, min_genes_per_program=10)
    assert ad_auto.uns["pathvelo_preprocess"]["mode"] == "static"
    m_auto = pv.PathVelo(ad_auto, n_hidden=24, seed=0, device="cpu")
    assert m_auto.module.mode == "static"
    assert m_auto._hparams["mode"] == "static"
    m_auto.fit(epochs_vae=5, batch_size=64, seed=0)

    # 2. Default mode='auto' on raw splicing AnnData resolves to 'splicing'
    rng = np.random.default_rng(7)
    u = rng.poisson(2.0, size=(70, 40)).astype(np.float32)
    s = rng.poisson(4.0, size=(70, 40)).astype(np.float32)
    ad_spl = ad.AnnData(X=s.copy(), layers={"unspliced": u, "spliced": s})
    ad_spl.var_names = [f"G{i}" for i in range(40)]
    g_kin = {f"P{p}": [f"G{i}" for i in range(p * 10, (p + 1) * 10)] for p in range(4)}

    # Guardrail #1: un-preprocessed splicing AnnData straight into PathVelo(adata) must NOT
    # silently fall back to 'static' — it must resolve to 'splicing' and ask for Mu/Ms.
    ad_unpre = ad_spl.copy()
    pv.pp.add_gene_programs(ad_unpre, g_kin, min_genes=5)
    with pytest.raises(KeyError, match="'Mu'"):
        pv.PathVelo(ad_unpre, n_hidden=16, seed=0, device="cpu")

    # Explicit override mode='static' on a dataset that still has unspliced/spliced layers:
    # subsequent PathVelo(adata) inherits 'static' from uns['pathvelo_preprocess'].
    ad_override = ad_spl.copy()
    pv.pp.preprocess(
        ad_override,
        g_kin,
        mode="static",
        n_top_genes=None,
        min_counts=1,
        min_genes_per_program=5,
    )
    assert ad_override.uns["pathvelo_preprocess"]["mode"] == "static"
    assert "unspliced" in ad_override.layers and "spliced" in ad_override.layers
    m_ov = pv.PathVelo(ad_override, n_hidden=16, seed=0, device="cpu")
    assert m_ov.module.mode == "static"

    # Normal splicing auto-detection
    ad_spl_ok = ad_spl.copy()
    pv.pp.preprocess(
        ad_spl_ok, g_kin, n_top_genes=None, min_shared_counts=1, min_genes_per_program=5
    )
    assert ad_spl_ok.uns["pathvelo_preprocess"]["mode"] == "splicing"
    m_spl = pv.PathVelo(ad_spl_ok, n_hidden=16, seed=0, device="cpu")
    assert m_spl.module.mode == "splicing"

    # 3. Labeling auto-detection + custom new_layer/total_layer guardrail (#2)
    ad_lab = ad.AnnData(X=s.copy(), layers={"new_rna": u, "tot_rna": u + s})
    ad_lab.var_names = [f"G{i}" for i in range(40)]
    pv.pp.preprocess(
        ad_lab,
        g_kin,
        new_layer="new_rna",
        total_layer="tot_rna",
        n_top_genes=None,
        min_shared_counts=1,
        min_genes_per_program=5,
    )
    assert ad_lab.uns["pathvelo_preprocess"]["mode"] == "labeling"
    m_lab = pv.PathVelo(ad_lab, n_hidden=16, seed=0, device="cpu")
    assert m_lab.module.mode == "labeling"

    # Typo in custom new_layer raises KeyError instead of silently falling back to static
    with pytest.raises(KeyError, match="missing_new"):
        pv.pp.preprocess(
            ad_spl.copy(),
            g_kin,
            new_layer="missing_new",
            total_layer="spliced",
            n_top_genes=None,
            min_genes_per_program=5,
        )

    # Dual splicing + labeling layers raises ValueError under mode='auto'
    ad_dual = ad.AnnData(
        X=s.copy(), layers={"unspliced": u, "spliced": s, "new": u, "total": u + s}
    )
    ad_dual.var_names = [f"G{i}" for i in range(40)]
    with pytest.raises(ValueError, match="specify mode"):
        pv.pp.preprocess(ad_dual, g_kin, n_top_genes=None, min_genes_per_program=5)

    # 4. Deprecated mode='expression' emits FutureWarning and normalizes to 'static'
    ad_dep = raw.copy()
    with pytest.warns(FutureWarning, match="mode='expression' is deprecated"):
        pv.pp.preprocess(
            ad_dep,
            gsets,
            mode="expression",
            n_top_genes=None,
            min_counts=5,
            min_genes_per_program=10,
        )
    assert ad_dep.uns["pathvelo_preprocess"]["mode"] == "static"
    with pytest.warns(FutureWarning, match="mode='expression' is deprecated"):
        m_dep = pv.PathVelo(ad_dep, mode="expression", n_hidden=24, seed=0, device="cpu")
    assert m_dep.module.mode == "static"
    with pytest.warns(FutureWarning, match="mode='expression' is deprecated"):
        mod_dep = PathVeloModule(torch.ones(12, 3), mode="expression")
    assert mod_dep.mode == "static"

    # 5. Legacy v0.18 checkpoint (hparams['mode'] == 'expression') loads with ZERO warnings
    ckpt_legacy = tmp_path / "legacy_v018_mode_expr.pt"
    m_auto.save(ckpt_legacy)
    payload = torch.load(ckpt_legacy, map_location="cpu", weights_only=True)
    payload["hparams"]["mode"] = "expression"
    torch.save(payload, ckpt_legacy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded_full = pv.PathVelo.load(ckpt_legacy, ad_auto, device="cpu")
        loaded_ref = pv.PathVelo.load_reference(ckpt_legacy, device="cpu")
    assert caught == []
    assert loaded_full.module.mode == "static"
    assert loaded_ref.module.mode == "static"

    # Legacy .h5ad metadata (uns['pathvelo_preprocess']['mode'] == 'expression') also quiet
    ad_legacy_meta = ad_auto.copy()
    ad_legacy_meta.uns["pathvelo_preprocess"]["mode"] = "expression"
    with warnings.catch_warnings(record=True) as caught_meta:
        warnings.simplefilter("always")
        m_leg = pv.PathVelo(ad_legacy_meta, n_hidden=24, seed=0, device="cpu")
    assert caught_meta == []
    assert m_leg.module.mode == "static"

    # 6. CLI default --mode auto resolves to 'static' (both normal and --skip-preprocess)
    gmt_path = tmp_path / "panel_auto.gmt"
    gmt_path.write_text(
        "\n".join(f"{name}\t\t" + "\t".join(genes) for name, genes in gsets.items()) + "\n",
        encoding="utf-8",
    )
    raw_path = tmp_path / "raw_auto.h5ad"
    raw.write_h5ad(raw_path)
    out_auto = tmp_path / "cli_auto"
    rc = cli.main(
        [
            "run",
            str(raw_path),
            "--out",
            str(out_auto),
            "--panel",
            str(gmt_path),
            "--cluster-key",
            "cell_type",
            "--min-shared-counts",
            "5",
            "--min-genes-per-program",
            "10",
            "--epochs-vae",
            "5",
            "--batch-size",
            "64",
            "--no-plots",
            "--json",
        ]
    )
    assert rc == 0
    s_auto = json.loads(capsys.readouterr().out)
    assert s_auto["params"]["mode"] == "static"
    assert s_auto["params"]["epochs_velocity"] == 0

    # CLI --skip-preprocess with --cluster-key on static preprocessed .h5ad resolves to 'static'
    pre_path = tmp_path / "pre_static.h5ad"
    ad_auto.write_h5ad(pre_path)
    out_skip = tmp_path / "cli_skip_auto"
    rc_skip = cli.main(
        [
            "run",
            str(pre_path),
            "--out",
            str(out_skip),
            "--skip-preprocess",
            "--cluster-key",
            "cell_type",
            "--epochs-vae",
            "5",
            "--batch-size",
            "64",
            "--no-plots",
            "--json",
        ]
    )
    assert rc_skip == 0
    s_skip = json.loads(capsys.readouterr().out)
    assert s_skip["params"]["mode"] == "static"
    assert s_skip["params"]["epochs_velocity"] == 0

    # CLI legacy --mode expression emits FutureWarning and resolves to 'static'
    out_leg = tmp_path / "cli_legacy_expr"
    with pytest.warns(FutureWarning, match="mode='expression' is deprecated"):
        rc_leg = cli.main(
            [
                "run",
                str(pre_path),
                "--out",
                str(out_leg),
                "--skip-preprocess",
                "--mode",
                "expression",
                "--epochs-vae",
                "5",
                "--batch-size",
                "64",
                "--no-plots",
                "--json",
            ]
        )
    assert rc_leg == 0
    s_leg = json.loads(capsys.readouterr().out)
    assert s_leg["params"]["mode"] == "static"


def test_signed_regulons_and_convex1s_map(tmp_path):
    """Signed regulon helper, mask_signs sync across n_unannotated/pruning, and Convex1S-MAP."""
    import pandas as pd
    import torch

    # 1. regulons_from_dataframe: exclude_self, unit-sign dedup, exact-0 tie drop, unsigned mode
    df_reg = pd.DataFrame(
        {
            "source": ["TF1", "TF1", "TF1", "TF1", "TF1", "TF1", "TF2", "TF2"],
            "target": ["tf1", "G0", "G0", "G1", "G1", "G2", "G3", "G4"],
            "weight": [1.0, 1.0, 1.0, 1.0, -1.0, -2.5, 1.0, -1.0],
        }
    )
    reg_no_self = pv.pp.regulons_from_dataframe(df_reg, exclude_self=True)
    assert "tf1" not in reg_no_self["TF1"]
    assert reg_no_self["TF1"]["G0"] == 1.0  # +1 + +1 -> unit +1.0 (not 2.0)
    assert "G1" not in reg_no_self["TF1"]  # +1 + -1 == 0 tie dropped
    assert reg_no_self["TF1"]["G2"] == -1.0
    reg_with_self = pv.pp.regulons_from_dataframe(df_reg, exclude_self=False)
    assert reg_with_self["TF1"]["tf1"] == 1.0
    reg_unsigned = pv.pp.regulons_from_dataframe(df_reg, weight_col=None, exclude_self=True)
    assert isinstance(reg_unsigned["TF1"], list) and "G0" in reg_unsigned["TF1"]
    with pytest.raises(ValueError, match="NaN or infinite"):
        pv.pp.regulons_from_dataframe(
            pd.DataFrame({"source": ["TF1"], "target": ["G0"], "weight": [np.nan]})
        )

    # 2. Convex1S-MAP math: pure repressor, single-gene negative prior, soft override vs inf clamp
    rng = np.random.default_rng(42)
    n_cells, n_genes = 200, 16
    lat = rng.normal(size=(n_cells, 3))
    # Program 0 (pure repressor: G0..G4 negatively driven by lat[:, 0])
    # Program 1 (mixed activator: G5..G9 driven by lat[:, 1]; G9 opposes +1 prior)
    # Program 2 (single-gene repressor: G10)
    # Program 3 (unsigned: G11..G14)
    x = rng.normal(scale=0.15, size=(n_cells, n_genes)).astype(np.float32)
    for g in range(5):
        x[:, g] += (-1.5 * lat[:, 0]).astype(np.float32)
    for g in range(5, 9):
        x[:, g] += (1.5 * lat[:, 1]).astype(np.float32)
    x[:, 9] += (-2.5 * lat[:, 1]).astype(np.float32)  # strong opposite empirical signal
    x[:, 10] += (-1.5 * lat[:, 2]).astype(np.float32)
    for g in range(11, 15):
        x[:, g] += (1.2 * lat[:, 2]).astype(np.float32)

    mask = np.zeros((n_genes, 4), dtype=np.int8)
    mask[0:5, 0] = 1
    mask[5:10, 1] = 1
    mask[10, 2] = 1
    mask[11:15, 3] = 1
    prior = np.zeros((n_genes, 4), dtype=np.int8)
    prior[0:5, 0] = -1  # pure repressor
    prior[5:10, 1] = +1  # G9 has out-of-context +1 literature sign
    prior[10, 2] = -1  # single-gene negative prior (Guard 2)

    s_base = pv.convex_program_signs(x, mask, ridge=0.10)
    s_zero = pv.convex_program_signs(x, mask, ridge=0.10, prior_signs=prior, prior_weight=0.0)
    np.testing.assert_array_equal(s_base, s_zero)

    s_map = pv.convex_program_signs(x, mask, ridge=0.10, prior_signs=prior, prior_weight=0.10)
    s_inf = pv.convex_program_signs(
        x, mask, ridge=0.10, prior_signs=prior, prior_weight=float("inf")
    )
    # Unsigned column 3 stays bit-for-bit identical to baseline Convex1S
    np.testing.assert_array_equal(s_map[:, 3], s_base[:, 3])
    # Pure repressor (col 0) oriented as all -1 under MAP (baseline Convex1S flipped it to +1)
    assert np.all(s_base[0:5, 0] == 1.0)
    assert np.all(s_map[0:5, 0] == -1.0)
    # Single-gene negative prior (col 2, Guard 2) gets -1
    assert s_map[10, 2] == -1.0
    # Strong opposite empirical signal on G9 overrides soft prior (+1 -> -1), while inf clamps to +1
    assert np.all(s_map[5:9, 1] == 1.0)
    assert s_map[9, 1] == -1.0
    assert s_inf[9, 1] == 1.0

    # 3. Signed add_gene_programs + mask_signs sync across n_unannotated > 0, pruning, shuffle
    raw, gsets = _make_raw_expression_adata(n_cells=100, seed=31)
    signed_sets = {
        "TF_rep": {g: -1.0 for g in gsets["prog_0"]},
        "TF_act": {g: 1.0 for g in gsets["prog_1"]},
        "TF_dup": {g: 1.0 for g in gsets["prog_1"][:-1]},  # high overlap -> pruned by dedup
        "Path_unsigned": list(gsets["prog_2"]),
    }
    ad_s = raw.copy()
    pv.pp.add_gene_programs(ad_s, signed_sets, min_genes=10, n_unannotated=2)
    assert ad_s.varm["mask_signs"].shape == ad_s.varm["mask"].shape
    assert np.all(ad_s.varm["mask_signs"][:, -2:] == 0)  # trailing unannotated zero-padded
    pv.pp.shuffle_gene_programs(ad_s, seed=0)
    assert ad_s.varm["mask_shuffled_signs"].shape == ad_s.varm["mask_shuffled"].shape

    # Full preprocess with n_unannotated=2 + max_program_overlap=0.5 (Guard 1 two-step sync)
    ad_pre = raw.copy()
    pv.pp.preprocess(
        ad_pre,
        signed_sets,
        mode="static",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
        max_program_overlap=0.5,
        n_unannotated=2,
    )
    assert ad_pre.varm["mask_signs"].shape == ad_pre.varm["mask"].shape
    assert "TF_dup" not in ad_pre.uns["terms"]
    assert np.all(ad_pre.varm["mask_signs"][:, -2:] == 0)
    rep_col = ad_pre.uns["terms"].index("TF_rep")
    uns_col = ad_pre.uns["terms"].index("Path_unsigned")
    assert np.all(ad_pre.varm["mask_signs"][ad_pre.varm["mask"][:, rep_col] == 1, rep_col] == -1)
    assert np.all(ad_pre.varm["mask_signs"][:, uns_col] == 0)

    # PathVelo auto-uses mask_signs in static mode, respects sign_prior_weight=0.0, saves/loads
    m_signed = pv.PathVelo(ad_pre, mode="static", n_hidden=24, seed=0, device="cpu")
    m_uns = pv.PathVelo(
        ad_pre, mode="static", n_hidden=24, sign_prior_weight=0.0, seed=0, device="cpu"
    )
    rep_rows = ad_pre.varm["mask"][:, rep_col] == 1
    assert float(m_signed.module.decoder.signs[rep_rows, rep_col].mean()) < 0.0
    assert float(m_uns.module.decoder.signs[rep_rows, rep_col].mean()) > 0.0
    m_signed.fit(epochs_vae=5, batch_size=64, seed=0)
    ckpt = tmp_path / "signed_static.pt"
    m_signed.save(ckpt)
    ad_no_signs = ad_pre.copy()
    del ad_no_signs.varm["mask_signs"]
    loaded = pv.PathVelo.load(ckpt, ad_no_signs, device="cpu")
    loaded_ref = pv.PathVelo.load_reference(ckpt, device="cpu")
    assert torch.equal(loaded.module.decoder.signs, m_signed.module.decoder.signs)
    assert torch.equal(loaded_ref.module.decoder.signs, m_signed.module.decoder.signs)

    # Re-calling add_gene_programs with unsigned sets clears stale mask_signs
    pv.pp.add_gene_programs(ad_pre, gsets, min_genes=10)
    assert "mask_signs" not in ad_pre.varm

    # 4. Unconditional Regime 1: signed TF regulons + n_unannotated=2 work in splicing mode
    u_kin = rng.poisson(2.0, size=(70, 50)).astype(np.float32)
    s_kin = rng.poisson(4.0, size=(70, 50)).astype(np.float32)
    ad_kin = ad.AnnData(X=s_kin.copy(), layers={"unspliced": u_kin, "spliced": s_kin})
    ad_kin.var_names = [f"G{i}" for i in range(50)]
    kin_reg = {
        "TF_A": {f"G{i}": -1.0 for i in range(0, 15)},
        "TF_B": {f"G{i}": 1.0 for i in range(15, 30)},
    }
    pv.pp.preprocess(
        ad_kin,
        kin_reg,
        mode="splicing",
        n_top_genes=None,
        min_shared_counts=1,
        min_genes_per_program=10,
        n_unannotated=2,
    )
    assert ad_kin.varm["mask_signs"].shape == ad_kin.varm["mask"].shape
    m_kin = pv.PathVelo(ad_kin, mode="splicing", n_hidden=16, seed=0, device="cpu")
    m_kin.fit(epochs_vae=5, epochs_velocity=5, batch_size=32, seed=0)
    m_kin.annotate()
    assert "velocity_gp" in ad_kin.obsm
    assert ad_kin.obsm["velocity_gp"].shape == (70, ad_kin.varm["mask"].shape[1])
