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
    """pp.preprocess(..., mode='expression') handles raw, layer='counts', log1p, CP10K, scaled."""
    raw, gsets = _make_raw_expression_adata(seed=1)

    # 1. Raw integer counts in adata.X
    a_raw = raw.copy()
    pv.pp.preprocess(
        a_raw, gsets, mode="expression", n_top_genes=None, min_counts=5, min_genes_per_program=10
    )
    meta = a_raw.uns["pathvelo_preprocess"]
    assert meta["mode"] == "expression"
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
        mode="expression",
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
        a_log, gsets, mode="expression", n_top_genes=None, min_cells=3, min_genes_per_program=10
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
        a_cp10k, gsets, mode="expression", n_top_genes=None, min_cells=3, min_genes_per_program=10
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
            mode="expression",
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
        mode="expression",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    # Drop one program from the mask to create real structured orthogonal residual variance
    adata.varm["mask"] = adata.varm["mask"][:, :-1].copy()
    adata.uns["terms"] = list(adata.uns["terms"][:-1])

    with pytest.warns(UserWarning, match="belong to no program"):
        model = pv.PathVelo(adata, mode="expression", n_hidden=32, seed=0, device="cpu")

    # Memory efficiency checks: no RateDecoder, no dummy u matrix
    assert model.module.rate_decoder is None
    assert model.module.cluster_embedding is None
    assert model.module.logit_capture is None
    u_arr, s_arr, cl_arr = model._arrays(adata)
    assert u_arr is None and cl_arr is None and s_arr.shape == adata.shape

    # Velocity epochs > 0 rejected in expression mode
    with pytest.raises(ValueError, match="mode='expression'"):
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
    assert loaded.module.mode == "expression"
    assert loaded.module.rate_decoder is None
    assert loaded._has_velocity is False
    np.testing.assert_array_equal(loaded.get_outputs()["latent"], out["latent"])
    assert loaded.residual_ is not None and loaded.residual_["n_residual"] == res["n_residual"]

    # Custom layer= in PathVelo(..., mode='expression', layer=...)
    adata.layers["log_expr"] = adata.X.copy()
    adata.X = np.zeros(adata.shape, dtype=np.float32)
    with pytest.warns(UserWarning, match="belong to no program"):
        m_layer = pv.PathVelo(
            adata, mode="expression", layer="log_expr", n_hidden=16, seed=0, device="cpu"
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
        raw, gsets, mode="expression", n_top_genes=None, min_counts=5, min_genes_per_program=10
    )
    raw.varm["mask"] = raw.varm["mask"][:, :-1].copy()
    raw.uns["terms"] = list(raw.uns["terms"][:-1])
    with pytest.warns(UserWarning, match="belong to no program"):
        model = pv.PathVelo(raw, mode="expression", n_hidden=24, seed=0, device="cpu")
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
    assert insp["detected_mode"] == "expression"
    assert insp["raw_counts_check"]["looks_raw"] is True
    assert "--mode expression" in insp["recommended_command"]

    out_dir = tmp_path / "out_expr"
    rc = cli.main(
        [
            "run",
            str(in_path),
            "--out",
            str(out_dir),
            "--mode",
            "expression",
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
    assert summary["params"]["mode"] == "expression"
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

    # inspect --layer counts reports expression mode + recommends --layer counts
    raw_with_layer = raw.copy()
    raw_with_layer.layers["counts"] = raw_with_layer.X.copy()
    raw_with_layer.X = np.log1p(raw_with_layer.X.toarray()).astype(np.float32)
    layer_path = tmp_path / "expr_counts_layer.h5ad"
    raw_with_layer.write_h5ad(layer_path)
    assert cli.main(["inspect", str(layer_path), "--layer", "counts", "--json"]) == 0
    insp_layer = json.loads(capsys.readouterr().out)
    assert insp_layer["detected_mode"] == "expression"
    assert insp_layer["raw_counts_check"]["looks_raw"] is True
    assert "--mode expression --layer counts" in insp_layer["recommended_command"]


def test_review_defensive_guards(tmp_path):
    """Regression tests for train_velocity guard, layer warning, load rate fp, and plot nits."""
    import torch

    from pathvelo import training

    raw, gsets = _make_raw_expression_adata(n_cells=80, seed=5)
    raw.layers["counts"] = raw.X.copy()
    pv.pp.preprocess(
        raw,
        gsets,
        mode="expression",
        layer="counts",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )

    # 1. Passing layer='counts' to PathVelo right after preprocess(..., layer='counts') warns
    with pytest.warns(UserWarning, match="wrote log1p-normalized expression to adata.X"):
        m_expr = pv.PathVelo(
            raw, mode="expression", layer="counts", n_hidden=16, seed=0, device="cpu"
        )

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
    m_clean = pv.PathVelo(raw, mode="expression", n_hidden=16, seed=0, device="cpu")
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
