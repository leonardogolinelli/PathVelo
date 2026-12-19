"""Tests for v0.18.0 query-to-reference mapping (`map_query`) and `load_reference`."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sp
import torch
from matplotlib import pyplot as plt

import pathvelo as pv

matplotlib.use("Agg")


def _make_multibatch_raw_adata(
    *,
    batches: list[str],
    cells_per_batch: int | list[int] = 60,
    state_b_fracs: list[float] | None = None,
    batch_shifts: dict[str, np.ndarray] | None = None,
    n_programs: int = 4,
    genes_per_program: int = 15,
    extra_genes: int = 20,
    lib_mult: float = 1.0,
    seed: int = 0,
) -> tuple[ad.AnnData, dict[str, list[str]]]:
    """Synthetic multi-batch raw-count scRNA-seq AnnData with zero kinetic layers."""
    rng = np.random.default_rng(seed)
    n_prog_genes = n_programs * genes_per_program
    n_genes = n_prog_genes + extra_genes
    gene_names = [f"G{i}" for i in range(n_genes)]

    gene_sets: dict[str, list[str]] = {}
    prog_signs: list[np.ndarray] = []
    for p in range(n_programs):
        start = p * genes_per_program
        stop = start + genes_per_program
        gene_sets[f"prog_{p}"] = gene_names[start:stop]
        signs = np.ones(genes_per_program)
        signs[-3:] = -1.0
        prog_signs.append(signs)

    counts_list = []
    cell_types = []
    batch_labels = []
    n_list = (
        [cells_per_batch] * len(batches)
        if isinstance(cells_per_batch, int)
        else list(cells_per_batch)
    )
    fracs = [0.5] * len(batches) if state_b_fracs is None else list(state_b_fracs)

    for b_idx, (b_name, n_b, frac_b) in enumerate(zip(batches, n_list, fracs, strict=True)):
        n_state_b = int(round(n_b * frac_b))
        n_state_a = n_b - n_state_b
        groups = np.array(["state_A"] * n_state_a + ["state_B"] * n_state_b)
        is_b = (groups == "state_B").astype(np.float64)

        z_prog = rng.normal(0.0, 0.45, size=(n_b, n_programs))
        z_prog[:, 0] += 1.8 * is_b - 0.9
        z_prog[:, 1] -= 1.5 * is_b - 0.75
        z_hidden = rng.normal(0.0, 1.0, size=(n_b, 1))

        log_rates = np.full((n_b, n_genes), np.log(2.5), dtype=np.float64)
        for p in range(n_programs):
            start = p * genes_per_program
            stop = start + genes_per_program
            log_rates[:, start:stop] += 0.65 * np.outer(z_prog[:, p], prog_signs[p])
        log_rates[:, n_prog_genes:] += 0.75 * z_hidden

        if batch_shifts is not None and b_name in batch_shifts:
            log_rates += batch_shifts[b_name][None, :]
        else:
            b_rng = np.random.default_rng(1000 + b_idx)
            log_rates += b_rng.normal(0.0, 0.35, size=(1, n_genes))

        lib_scale = lib_mult * rng.lognormal(mean=0.0, sigma=0.45, size=(n_b, 1))
        rates = np.clip(np.exp(log_rates) * lib_scale, 0.02, 500.0)
        c_b = rng.poisson(rates).astype(np.float32)
        # Introduce realistic zero inflation so depth conditioning triggers naturally.
        drop = rng.random(c_b.shape) < 0.35
        c_b[drop] = 0.0
        counts_list.append(c_b)
        cell_types.extend(groups.tolist())
        batch_labels.extend([b_name] * n_b)

    counts = np.vstack(counts_list)
    adata = ad.AnnData(
        X=sp.csr_matrix(counts),
        obs=pd.DataFrame({"cell_type": cell_types, "batch": batch_labels}),
    )
    adata.var_names = gene_names
    return adata, gene_sets


def _fit_reference(
    *, batch_key: str | None = "batch", seed: int = 0
) -> tuple[pv.PathVelo, ad.AnnData, dict[str, list[str]]]:
    batches = ["B0", "B1", "B2"] if batch_key is not None else ["B0"]
    ref_raw, gsets = _make_multibatch_raw_adata(
        batches=batches,
        cells_per_batch=70 if batch_key is not None else 150,
        seed=seed,
    )
    ref_adata = ref_raw.copy()
    pv.pp.preprocess(
        ref_adata,
        gsets,
        mode="expression",
        batch_key=batch_key,
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    ref = pv.PathVelo(
        ref_adata,
        mode="expression",
        batch_key=batch_key,
        n_hidden=32,
        n_layers=1,
        n_prior_components=4,
        seed=seed,
        device="cpu",
    )
    ref.fit(epochs_vae=60, batch_size=64, seed=seed)
    return ref, ref_adata, gsets


def test_map_query_immutability_and_zero_shot_vs_adapters():
    """map_query() never mutates ref; epochs=0 zero-shot and epochs>0 adapters both work."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=1)
    fp_before = ref._weights_fingerprint()
    out_before = ref.get_outputs()

    rng = np.random.default_rng(7)
    n_genes = 80
    shifts = {
        "Q0": rng.normal(0.0, 0.8, size=n_genes),
        "Q1": rng.normal(0.0, 0.8, size=n_genes),
    }
    qry_raw, _ = _make_multibatch_raw_adata(
        batches=["Q0", "Q1"],
        cells_per_batch=[60, 60],
        state_b_fracs=[0.85, 0.15],
        batch_shifts=shifts,
        seed=11,
    )

    q_zero = ref.map_query(qry_raw, batch_key="batch", epochs=0, seed=0)
    q_adapt = ref.map_query(qry_raw, batch_key="batch", epochs=40, ridge_in_subspace=0.5, seed=0)
    q_single = ref.map_query(qry_raw, batch_key=None, epochs=25, seed=0)

    # Reference is 100% untouched.
    assert ref._weights_fingerprint() == fp_before
    out_after = ref.get_outputs()
    np.testing.assert_array_equal(out_after["latent"], out_before["latent"])
    np.testing.assert_array_equal(out_after["reconstruction"], out_before["reconstruction"])

    # Zero-shot warm-start is orthogonal to W and has empty training history.
    assert len(q_zero.history) == 0
    w_ref = ref.module.decoder.weight.detach().cpu().numpy()
    dq0 = q_zero.module.effective_query_bias().detach().cpu().numpy()
    assert dq0.shape == (2, ref.module.n_genes)
    assert np.linalg.norm(dq0) > 1e-3
    assert float(np.max(np.abs(dq0 @ w_ref))) < 1e-4

    # Adapter fine-tuning runs the requested epochs and separates cell states accurately.
    assert len(q_adapt.history) == 40
    assert list(q_adapt.query_batch_categories or ()) == ["Q0", "Q1"]
    assert list(q_single.query_batch_categories or ()) == ["_query_0"]

    z_ref = out_before["latent"]
    z_q = q_adapt.get_outputs()["latent"]
    y_ref = ref.adata.obs["cell_type"].to_numpy()
    y_q = qry_raw.obs["cell_type"].to_numpy()
    c_a = z_ref[y_ref == "state_A"].mean(axis=0)
    c_b = z_ref[y_ref == "state_B"].mean(axis=0)
    pred = np.where(
        np.linalg.norm(z_q - c_a, axis=1) < np.linalg.norm(z_q - c_b, axis=1),
        "state_A",
        "state_B",
    )
    assert float((pred == y_q).mean()) >= 0.85


def test_map_query_strict_orthogonality_missing_genes_and_downstream():
    """Missing genes + extra genes + ridge=inf preserve exact orthogonality and downstream APIs."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=2)
    qry_raw, _ = _make_multibatch_raw_adata(batches=["Q0", "Q1"], cells_per_batch=60, seed=12)

    # Drop 15% of reference genes, shuffle order, and add 25 extra non-reference genes.
    rng = np.random.default_rng(13)
    drop_n = max(3, int(round(0.15 * len(ref.var_names))))
    dropped = set(ref.var_names[:drop_n])
    kept = [g for g in qry_raw.var_names if g not in dropped]
    rng.shuffle(kept)
    qry_sub = qry_raw[:, kept].copy()
    extra_x = sp.csr_matrix(rng.poisson(1.5, size=(qry_sub.n_obs, 25)).astype(np.float32))
    qry_ext = ad.AnnData(
        X=sp.hstack([qry_sub.X, extra_x], format="csr"),
        obs=qry_sub.obs.copy(),
        var=pd.DataFrame(index=kept + [f"EXTRA_{i}" for i in range(25)]),
    )

    with pytest.warns(UserWarning, match="missing genes"):
        q_strict = ref.map_query(
            qry_ext,
            batch_key="batch",
            epochs=35,
            ridge_in_subspace=float("inf"),
            seed=2,
        )

    obs_mask = q_strict._query_obs_mask
    assert obs_mask is not None
    assert int(obs_mask.sum()) == len(ref.var_names) - drop_n

    # Hard mask on ~obs_mask and strict orthogonality on obs_mask.
    dq = q_strict.module.effective_query_bias().detach().cpu().numpy()
    assert float(np.max(np.abs(dq[:, ~obs_mask]))) == 0.0
    w_obs = ref.module.decoder.weight.detach().cpu().numpy() * obs_mask[:, None]
    assert float(np.max(np.abs(dq @ w_obs))) < 1e-4

    # annotate() writes uns['terms'] so differential & plotting work seamlessly.
    q_strict.annotate()
    assert "X_pathvelo" in qry_ext.obsm
    assert qry_ext.uns["terms"] == ref.program_names
    diff = pv.tl.differential(qry_ext, groupby="cell_type", key="X_pathvelo")
    assert len(diff) == 2 * len(ref.program_names)
    assert set(diff["feature"]) == set(ref.program_names)

    ax_s = pv.pl.program_scatter(
        qry_ext, ref.program_names[0], ref.program_names[1], color="cell_type"
    )
    ax_h = pv.pl.program_hist(qry_ext, ref.program_names[0], groupby="cell_type")
    plt.close(ax_s.figure)
    plt.close(np.asarray(ax_h).ravel()[0].figure)

    prog_ad = q_strict.to_program_adata()
    assert prog_ad.shape == (qry_ext.n_obs, len(ref.program_names))

    # diagnostics() evaluates strictly on observed genes and reports finite R^2.
    diag = q_strict.diagnostics()
    assert int(diag["n_observed_genes"]) == int(obs_mask.sum())
    assert np.isfinite(diag["median_gene_r2"])
    assert np.isfinite(diag["median_within_batch_gene_r2"])
    assert diag["median_gene_r2"] > -1.0

    # fit_residual_programs() runs strictly on observed genes, enforces W_ann^T W_res == 0,
    # and maps loadings cleanly into query_adata.var_names (including extra genes).
    res_fixed = q_strict.fit_residual_programs(n_residual=2, steps=60, seed=0)
    assert res_fixed["n_residual"] == 2
    assert res_fixed["max_orth_err"] < 1e-4
    w_res = np.asarray(res_fixed["loadings"])
    assert w_res.shape == (len(ref.var_names), 2)
    assert float(np.max(np.abs(w_res[~obs_mask]))) == 0.0
    w_ann_full = ref.module.decoder.weight.detach().cpu().numpy()
    assert float(np.max(np.abs(w_ann_full.T @ w_res))) < 1e-4
    assert qry_ext.varm["residual_loadings"].shape == (qry_ext.n_vars, 2)
    # Extra non-reference genes receive zero residual loadings.
    extra_idx = [qry_ext.var_names.get_loc(f"EXTRA_{i}") for i in range(25)]
    assert float(np.max(np.abs(qry_ext.varm["residual_loadings"][extra_idx]))) == 0.0
    assert len(q_strict.residual_summary()) == 2

    res_auto = q_strict.fit_residual_programs("auto", steps=40, seed=0)
    assert res_auto["n_residual"] >= 0
    assert qry_ext.varm["residual_loadings"].shape[0] == qry_ext.n_vars


def test_map_query_batch_collision_and_reuse_reference_batches():
    """Default reuse_reference_batches=False avoids name collisions; True supports mixed/seen."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=3)
    qry_mixed, _ = _make_multibatch_raw_adata(
        batches=["B0", "Q_new"],
        cells_per_batch=[40, 40],
        seed=15,
    )

    # Default: "B0" in external query is NOT conflated with reference batch "B0".
    q_default = ref.map_query(qry_mixed, batch_key="batch", epochs=15, seed=0)
    assert q_default.query_batch_categories == ["B0", "Q_new"]
    assert q_default._batch_codes(qry_mixed) is None
    assert q_default.module.n_query_batches == 2

    # Opt-in reuse_reference_batches=True: "B0" uses reference row, only "Q_new" gets adapter.
    q_reuse = ref.map_query(
        qry_mixed, batch_key="batch", epochs=15, reuse_reference_batches=True, seed=0
    )
    assert q_reuse.query_batch_categories == ["Q_new"]
    assert q_reuse.module.n_query_batches == 1
    out_reuse = q_reuse.get_outputs()
    assert out_reuse["latent"].shape == (qry_mixed.n_obs, len(ref.program_names))
    assert np.isfinite(q_reuse.diagnostics()["median_within_batch_gene_r2"])
    res_mixed = q_reuse.fit_residual_programs(n_residual=1, steps=30, seed=0)
    assert res_mixed["max_orth_err"] < 1e-4

    # All-seen query (n_qb == 0) with missing genes still masks depth stats & diagnostics cleanly.
    qry_seen_only = qry_mixed[qry_mixed.obs["batch"] == "B0", ref.var_names[5:]].copy()
    with pytest.warns(UserWarning, match="missing genes"):
        q_seen = ref.map_query(
            qry_seen_only, batch_key="batch", epochs=10, reuse_reference_batches=True, seed=0
        )
    assert q_seen.module.n_query_batches == 0
    assert q_seen.module.query_obs_mask is not None
    assert int(q_seen.diagnostics()["n_observed_genes"]) == len(ref.var_names) - 5


def test_map_query_batch_bundling_invariance_and_tiny_batch_shrinkage():
    """Zero-shot warm-start is invariant to bundling batches; tiny batches get EB shrinkage."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=4)
    qa, _ = _make_multibatch_raw_adata(batches=["QA"], cells_per_batch=45, seed=21)
    qb, _ = _make_multibatch_raw_adata(batches=["QB"], cells_per_batch=5, seed=22)
    q_cat = ad.concat([qa, qb], join="outer", index_unique="-")

    m_a = ref.map_query(qa, batch_key="batch", epochs=0)
    m_b = ref.map_query(qb, batch_key="batch", epochs=0)
    m_cat = ref.map_query(q_cat, batch_key="batch", epochs=0)

    z_a = m_a.get_outputs()["latent"]
    z_b = m_b.get_outputs()["latent"]
    z_cat = m_cat.get_outputs()["latent"]
    np.testing.assert_allclose(z_cat[: qa.n_obs], z_a, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(z_cat[qa.n_obs :], z_b, rtol=1e-5, atol=1e-5)

    # EB shrinkage for n=5 with prior_cells=10 scales delta_q^perp by 5 / (5 + 10) = 1/3.
    m_b_unshrunk = ref.map_query(qb, batch_key="batch", epochs=0, prior_cells=0.0)
    dq_shrunk = m_b.module.effective_query_bias().detach().cpu().numpy()
    dq_unshrunk = m_b_unshrunk.module.effective_query_bias().detach().cpu().numpy()
    np.testing.assert_allclose(dq_shrunk, dq_unshrunk * (5.0 / 15.0), rtol=1e-5, atol=1e-5)

    # Tiny batch still trains stably with adapters without NaNs.
    m_b_fit = ref.map_query(qb, batch_key="batch", epochs=25, seed=0)
    assert np.isfinite(m_b_fit.get_outputs()["latent"]).all()


def test_map_query_unbatched_ref_and_raw_target_sum_normalization():
    """Unbatched references (B_ref=0) work and raw queries normalize to ref_target_sum."""
    ref, ref_adata, _ = _fit_reference(batch_key=None, seed=5)
    assert ref.module.n_batches == 0
    assert ref._ref_target_sum is not None
    assert ref._ref_target_sum == pytest.approx(
        float(ref_adata.uns["pathvelo_preprocess"]["target_sum"])
    )

    # Query with 4x deeper library size and extra genes.
    qry_raw, _ = _make_multibatch_raw_adata(
        batches=["Q0"], cells_per_batch=60, lib_mult=4.0, seed=25
    )

    # Manually normalize raw counts to ref._ref_target_sum + log1p before subsetting.
    x_raw = qry_raw.X.toarray().astype(np.float64)
    tot = x_raw.sum(axis=1, keepdims=True)
    x_log = np.log1p(x_raw / np.where(tot > 0, tot, 1.0) * ref._ref_target_sum).astype(np.float32)
    qry_log = ad.AnnData(X=x_log, obs=qry_raw.obs.copy(), var=qry_raw.var.copy())

    q_from_raw = ref.map_query(qry_raw, epochs=20, seed=0)
    q_from_log = ref.map_query(qry_log, epochs=20, normalize=False, seed=0)
    np.testing.assert_allclose(
        q_from_raw.get_outputs()["latent"],
        q_from_log.get_outputs()["latent"],
        rtol=1e-5,
        atol=1e-5,
    )


def test_load_reference_and_mapped_query_save_load_roundtrip(tmp_path):
    """load_reference() needs no ref_adata; q_model.save()/load() preserves 1-cell invariance."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=6)
    ref.fit_residual_programs(n_residual=1, steps=20, seed=0)

    ref_ckpt = tmp_path / "ref_only.pt"
    lic = {"dataset": "synthetic_test", "license": "MIT", "version": "0.18.0"}
    ref.save(ref_ckpt, include_residual_latent=False, license_metadata=lic)

    # Verify cell-level residual latent was omitted from the saved reference checkpoint.
    raw_ckpt = pv.model.torch.load(ref_ckpt, map_location="cpu", weights_only=True)
    assert raw_ckpt["residual"] is not None
    assert "latent" not in raw_ckpt["residual"]
    assert "loadings" in raw_ckpt["residual"]

    ref_loaded = pv.PathVelo.load_reference(ref_ckpt, device="cpu")
    assert ref_loaded.license_metadata == lic
    assert ref_loaded._ref_target_sum == pytest.approx(ref._ref_target_sum)
    pd.testing.assert_frame_equal(
        ref_loaded.program_weights(), ref.program_weights(), rtol=1e-6, atol=1e-6
    )
    with pytest.raises(RuntimeError, match="(?i)reference-only"):
        ref_loaded.fit()
    with pytest.raises(RuntimeError, match="(?i)reference-only"):
        ref_loaded.diagnostics()
    with pytest.raises(RuntimeError, match="(?i)reference-only"):
        ref_loaded.get_outputs()

    # Query with missing genes and raw counts.
    qry_raw, _ = _make_multibatch_raw_adata(batches=["Q0", "Q1"], cells_per_batch=40, seed=31)
    qry_miss = qry_raw[:, ref.var_names[6:]].copy()

    with pytest.warns(UserWarning, match="missing genes"):
        q_mem = ref.map_query(qry_miss, batch_key="batch", epochs=25, seed=9)
    with pytest.warns(UserWarning, match="missing genes"):
        q_disk = ref_loaded.map_query(qry_miss, batch_key="batch", epochs=25, seed=9)

    out_mem = q_mem.get_outputs()
    out_disk = q_disk.get_outputs()
    np.testing.assert_allclose(out_disk["latent"], out_mem["latent"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        out_disk["reconstruction"], out_mem["reconstruction"], rtol=1e-6, atol=1e-6
    )

    # Save & reload mapped query model.
    q_ckpt = tmp_path / "mapped_query.pt"
    q_disk.save(q_ckpt)
    with pytest.raises(ValueError, match="mapped query"):
        pv.PathVelo.load_reference(q_ckpt, device="cpu")

    q_reloaded = pv.PathVelo.load(q_ckpt, qry_miss, device="cpu")
    out_rel = q_reloaded.get_outputs()
    np.testing.assert_allclose(out_rel["latent"], out_disk["latent"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(
        out_rel["reconstruction"], out_disk["reconstruction"], rtol=1e-6, atol=1e-6
    )

    # 1-cell slice invariance after save/load (raw counts + depth conditioning + missing genes).
    out_one = q_reloaded.get_outputs(qry_miss[:1])
    np.testing.assert_allclose(out_one["latent"], out_rel["latent"][:1], rtol=1e-5, atol=1e-5)

    # Reloaded query model rejects fit() and nested map_query().
    with pytest.raises(RuntimeError, match="mapped query"):
        q_reloaded.fit()
    with pytest.raises(RuntimeError, match="reference model"):
        q_reloaded.map_query(qry_miss)

    # Reload rejects missing required observed genes or unknown query batch.
    with pytest.raises(ValueError, match="missing"):
        pv.PathVelo.load(q_ckpt, qry_miss[:, 2:].copy(), device="cpu")
    qry_bad_b = qry_miss.copy()
    qry_bad_b.obs["batch"] = "UNKNOWN_BATCH"
    with pytest.raises(ValueError, match="Query batches not seen"):
        pv.PathVelo.load(q_ckpt, qry_bad_b, device="cpu")


def test_map_query_validation_and_kinetic_rejection(tmp_path):
    """Kinetic references reject map_query/load_reference; invalid query inputs fail fast."""
    rng = np.random.default_rng(42)
    n_cells, n_genes = 60, 40
    u = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    s = rng.poisson(4.0, size=(n_cells, n_genes)).astype(np.float32)
    kin_adata = ad.AnnData(X=s.copy(), layers={"unspliced": u, "spliced": s})
    kin_adata.var_names = [f"G{i}" for i in range(n_genes)]
    gsets = {f"P{p}": [f"G{i}" for i in range(p * 10, (p + 1) * 10)] for p in range(4)}
    pv.pp.preprocess(kin_adata, gsets, n_top_genes=None, min_counts=1, min_genes_per_program=5)
    kin_model = pv.PathVelo(kin_adata, mode="splicing", n_hidden=16, n_layers=1, seed=0)
    kin_model.fit(epochs_vae=5, epochs_velocity=5, batch_size=32, seed=0)

    with pytest.raises(RuntimeError, match="mode='expression'"):
        kin_model.map_query(kin_adata)
    kin_ckpt = tmp_path / "kin.pt"
    kin_model.save(kin_ckpt)
    with pytest.raises(ValueError, match="mode='expression'"):
        pv.PathVelo.load_reference(kin_ckpt, device="cpu")

    # Input validation on expression reference.
    ref, ref_adata, _ = _fit_reference(batch_key="batch", seed=7)
    qry_raw, _ = _make_multibatch_raw_adata(batches=["Q0"], cells_per_batch=30, seed=35)

    with pytest.raises(ValueError, match="0 cells"):
        ref.map_query(qry_raw[:0].copy())
    with pytest.raises(ValueError, match="epochs"):
        ref.map_query(qry_raw, epochs=-1)
    with pytest.raises(ValueError, match="ridge_in_subspace"):
        ref.map_query(qry_raw, ridge_in_subspace=-0.1)
    with pytest.raises(ValueError, match="min_gene_overlap"):
        ref.map_query(qry_raw[:, :5].copy(), min_gene_overlap=0.5)

    qry_nan = qry_raw.copy()
    qry_nan.obs["batch"] = [np.nan] + ["Q0"] * (qry_nan.n_obs - 1)
    with pytest.raises(ValueError, match="NaN"):
        ref.map_query(qry_nan, batch_key="batch")

    qry_dup = qry_raw.copy()
    qry_dup.var_names = ["G0", "G0"] + list(qry_dup.var_names[2:])
    with pytest.raises(ValueError, match="duplicate"):
        ref.map_query(qry_dup)

    # Preprocessed query triggers a helpful UserWarning.
    with pytest.warns(UserWarning, match="pp.preprocess"):
        ref.map_query(ref_adata, batch_key="batch", epochs=0)


def test_map_query_targeted_panel_and_presubsetted_scaling(tmp_path):
    """Pre-subsetted and targeted raw-count panels rescale to reference observed-gene mass."""
    # Reference transcriptome has 300 genes (60 in 4 programs + 240 background => f_ref ~ 0.20).
    ref_raw, gsets = _make_multibatch_raw_adata(
        batches=["B0", "B1"],
        cells_per_batch=60,
        n_programs=4,
        genes_per_program=15,
        extra_genes=240,
        seed=50,
    )
    ref_ad = ref_raw.copy()
    pv.pp.preprocess(
        ref_ad,
        gsets,
        mode="expression",
        batch_key="batch",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    ref = pv.PathVelo(
        ref_ad,
        mode="expression",
        batch_key="batch",
        n_hidden=32,
        n_layers=1,
        n_prior_components=4,
        seed=50,
    )
    ref.fit(epochs_vae=40, batch_size=64, seed=50)
    assert ref._ref_gene_lin_mean is not None
    assert ref._ref_target_sum is not None
    f_ref_all = float(ref._ref_gene_lin_mean.sum() / ref._ref_target_sum)
    assert f_ref_all < 0.35

    qry_full, _ = _make_multibatch_raw_adata(
        batches=["Q0"],
        cells_per_batch=60,
        n_programs=4,
        genes_per_program=15,
        extra_genes=240,
        seed=51,
    )
    # 1. Whole-transcriptome query uses full ref_target_sum (no panel rescaling warning).
    q_full = ref.map_query(qry_full, batch_key="batch", epochs=0)
    assert q_full._query_effective_target_sum == pytest.approx(ref._ref_target_sum)
    _, s_full, _ = q_full._arrays(qry_full)

    # 2. Pre-subsetted query (strictly ref.var_names) must NOT blow up by ~5x.
    qry_sub = qry_full[:, ref.var_names].copy()
    with pytest.warns(UserWarning, match="targeted or pre-subsetted"):
        q_sub = ref.map_query(qry_sub, batch_key="batch", epochs=0)
    assert q_sub._query_effective_target_sum is not None
    assert q_sub._query_effective_target_sum < 0.4 * ref._ref_target_sum
    _, s_sub, _ = q_sub._arrays(qry_sub)
    assert abs(float(s_sub.mean()) - float(s_full.mean())) < 0.15

    # 3. Targeted 80-gene panel (50 reference genes + 30 background genes) also rescales cleanly.
    bg_genes = [g for g in qry_full.var_names if g not in set(ref.var_names)][:30]
    qry_panel = qry_full[:, list(ref.var_names[:50]) + bg_genes].copy()
    with pytest.warns(UserWarning, match="targeted or pre-subsetted"):
        q_panel = ref.map_query(qry_panel, batch_key="batch", epochs=15, seed=0)
    assert q_panel._query_effective_target_sum is not None
    assert q_panel._query_effective_target_sum < 0.5 * ref._ref_target_sum
    _, s_panel, _ = q_panel._arrays(qry_panel)
    obs_50 = q_panel._query_obs_mask
    assert obs_50 is not None
    assert abs(float(s_panel[:, obs_50].mean()) - float(s_full[:, obs_50].mean())) < 0.15

    # 4. Save/load preserves exact pinned effective_target_sum and 1-cell slice invariance.
    q_ckpt = tmp_path / "panel_q.pt"
    q_panel.save(q_ckpt)
    q_rel = pv.PathVelo.load(q_ckpt, qry_panel, device="cpu")
    z_all = q_rel.get_outputs()["latent"]
    z_one = q_rel.get_outputs(qry_panel[:1])["latent"]
    np.testing.assert_allclose(z_one, z_all[:1], rtol=1e-5, atol=1e-5)


def test_map_query_post_inplace_log1p_guard_and_nested_metadata(tmp_path):
    """In-place log1p/norm after map_query fails fast; nested numpy metadata & query_bias work."""
    ref, _, _ = _fit_reference(batch_key="batch", seed=8)
    assert ref.query_bias is None

    # Nested numpy scalars + Path in license_metadata must reload cleanly under weights_only=True.
    ref_ckpt = tmp_path / "ref_nested_meta.pt"
    nested_lic = {
        "counts": {"n_cells": np.int64(210), "scales": [np.float32(1.5), np.bool_(True)]},
        "source_path": Path("/data/reference.h5ad"),
    }
    ref.save(ref_ckpt, include_residual_latent=False, license_metadata=nested_lic)
    ref_loaded = pv.PathVelo.load_reference(ref_ckpt, device="cpu")
    assert ref_loaded.license_metadata == {
        "counts": {"n_cells": 210, "scales": [1.5, True]},
        "source_path": "/data/reference.h5ad",
    }

    qry_raw, _ = _make_multibatch_raw_adata(batches=["Q0"], cells_per_batch=40, seed=55)
    q = ref_loaded.map_query(qry_raw, batch_key="batch", epochs=10, seed=0)
    assert q.query_bias is not None
    np.testing.assert_allclose(
        q.query_bias,
        q.module.effective_query_bias().detach().cpu().numpy(),
        rtol=1e-6,
        atol=1e-6,
    )
    q.annotate()

    # Mutating qry_raw in place via Scanpy normalize_total + log1p must raise ValueError.
    qry_mut1 = qry_raw.copy()
    q_mut1 = ref_loaded.map_query(qry_mut1, batch_key="batch", epochs=5, seed=0)
    sc.pp.normalize_total(qry_mut1, target_sum=1e4)
    sc.pp.log1p(qry_mut1)
    with pytest.raises(ValueError, match="log1p-transformed in place"):
        q_mut1.diagnostics()

    # Mutating qry_raw.X to non-integer floats even without uns['log1p'] also fails fast.
    qry_mut2 = qry_raw.copy()
    q_mut2 = ref_loaded.map_query(qry_mut2, batch_key="batch", epochs=5, seed=0)
    qry_mut2.X = np.log1p(qry_mut2.X.toarray()).astype(np.float32)
    with pytest.raises(ValueError, match="no longer integer counts"):
        q_mut2.get_outputs()


def test_map_query_prior_option():
    """prior='standard_normal' bypasses MoG attractors on multi-batch refs & matches unbatched."""
    # Multi-batch reference (has learned MoG prior_means).
    ref_mb, _, _ = _fit_reference(batch_key="batch", seed=9)
    assert ref_mb.module.prior_means is not None
    prior_means_before = ref_mb.module.prior_means.detach().clone()

    qry_raw, _ = _make_multibatch_raw_adata(batches=["Q0"], cells_per_batch=50, seed=71)
    # Perturb the first program's genes strongly so MoG vs N(0, I) priors diverge cleanly.
    x_pert = qry_raw.X.toarray().astype(np.float32)
    x_pert[:, :10] *= 4.0
    qry_raw.X = sp.csr_matrix(np.rint(x_pert))

    with pytest.raises(ValueError, match="prior must be one of"):
        ref_mb.map_query(qry_raw, batch_key="batch", epochs=5, prior="invalid")  # type: ignore[arg-type]

    q_ref = ref_mb.map_query(qry_raw, batch_key="batch", epochs=25, prior="reference", seed=0)
    q_std = ref_mb.map_query(qry_raw, batch_key="batch", epochs=25, prior="standard_normal", seed=0)
    z_ref = q_ref.get_outputs()["latent"]
    z_std = q_std.get_outputs()["latent"]
    assert np.all(np.isfinite(z_ref)) and np.all(np.isfinite(z_std))
    assert float(np.abs(z_ref - z_std).max()) > 1e-3
    # Frozen reference prior_means must remain bit-for-bit untouched.
    assert torch.equal(ref_mb.module.prior_means, prior_means_before)
    assert torch.equal(q_std.module.prior_means, prior_means_before)

    # Unbatched reference (prior_means is None): 'reference' and 'standard_normal' are identical.
    ref_ub, _, _ = _fit_reference(batch_key=None, seed=9)
    assert ref_ub.module.prior_means is None
    q_ub_ref = ref_ub.map_query(qry_raw, batch_key="batch", epochs=15, prior="reference", seed=0)
    q_ub_std = ref_ub.map_query(
        qry_raw, batch_key="batch", epochs=15, prior="standard_normal", seed=0
    )
    np.testing.assert_allclose(
        q_ub_ref.get_outputs()["latent"],
        q_ub_std.get_outputs()["latent"],
        rtol=0.0,
        atol=0.0,
    )
