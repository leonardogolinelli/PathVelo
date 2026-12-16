"""Regression tests covering code-review findings B1-B9 and edge-case guards."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
import torch

import pathvelo as pv
from pathvelo.module import labeling_directed_loss, splicing_directed_loss


def test_b1_fit_residual_programs_ignores_stale_annotations():
    """fit_residual_programs must not reuse another model's or pre-refit annotations."""
    adata = pv.datasets.simulate(n_cells=120, n_genes=60, n_programs=6, seed=0)
    adata.varm["mask"] = adata.varm["mask"][:, :4].copy()
    adata.uns["terms"] = list(adata.uns["terms"][:4])

    m1 = pv.PathVelo(adata, n_hidden=16, seed=0, device="cpu")
    m1.fit(epochs_vae=10, epochs_velocity=5, seed=0)
    m1.annotate()

    # Corrupt stored annotations with another model's (or zeroed) arrays and refit m2
    m2 = pv.PathVelo(adata, n_hidden=16, seed=7, device="cpu")
    m2.fit(epochs_vae=10, epochs_velocity=5, seed=7)
    res_stale = m2.fit_residual_programs(n_residual=2, steps=30, seed=0, annotate=False)

    m2.annotate()
    res_fresh = m2.fit_residual_programs(n_residual=2, steps=30, seed=0, annotate=False)
    assert res_stale["r2_before"] == pytest.approx(res_fresh["r2_before"], abs=1e-5)
    np.testing.assert_allclose(res_stale["loadings"], res_fresh["loadings"], atol=1e-4)

    # n_samples > 0 annotation must clear fingerprint so sampled noise does not leak in
    m2.annotate(n_samples=3, seed=1)
    assert "_pathvelo_annot_fp" not in adata.uns


def test_b2_b3_checkpoints_self_contained_and_reject_legacy_free(tmp_path):
    """Checkpoints keep names, clusters, residuals, numpy scalars, and reject free decoders."""
    adata = pv.datasets.simulate(n_cells=120, n_genes=60, n_programs=6, seed=0)
    adata.varm["mask"] = adata.varm["mask"][:, :4].copy()
    adata.uns["terms"] = ["P_A", "P_B", "P_C", "P_D"]

    model = pv.PathVelo(
        adata,
        n_hidden=16,
        cluster_key="stage",
        seed=np.int64(3),
        projection_ridge=np.float64(0.1),
        device="cpu",
    )
    model.fit(epochs_vae=8, epochs_velocity=5)
    res = model.fit_residual_programs(n_residual=2, steps=20)
    ckpt = tmp_path / "full.pt"
    model.save(ckpt)

    # Loading with reordered uns['terms'] keeps the saved program names
    ad_reordered_terms = adata.copy()
    ad_reordered_terms.uns["terms"] = ["P_D", "P_C", "P_B", "P_A"]
    loaded = pv.PathVelo.load(ckpt, ad_reordered_terms, device="cpu")
    assert loaded.program_names == ["P_A", "P_B", "P_C", "P_D"]
    assert loaded.cluster_categories == model.cluster_categories
    assert loaded.residual_ is not None
    assert loaded.residual_["n_residual"] == 2
    np.testing.assert_allclose(loaded.residual_["loadings"], res["loadings"], atol=1e-6)

    # Subset missing one cluster loads cleanly and preserves cluster embeddings
    sub = adata[adata.obs["stage"] != "end"].copy()
    loaded_sub = pv.PathVelo.load(ckpt, sub, device="cpu")
    assert loaded_sub.cluster_categories == model.cluster_categories
    out_sub = loaded_sub.get_outputs(sub)
    assert out_sub["velocity"].shape == (sub.n_obs, sub.n_vars)

    # Renamed/unknown cluster raises ValueError instead of silently remapping embeddings
    ad_renamed = adata.copy()
    ad_renamed.obs["stage"] = "renamed_" + ad_renamed.obs["stage"].astype(str)
    with pytest.raises(ValueError, match="Clusters not seen"):
        pv.PathVelo.load(ckpt, ad_renamed, device="cpu")

    # Different mask raises ValueError
    ad_bad_mask = adata.copy()
    ad_bad_mask.varm["mask"] = ad_bad_mask.varm["mask"][:, ::-1].copy()
    with pytest.raises(ValueError, match="mask"):
        pv.PathVelo.load(ckpt, ad_bad_mask, device="cpu")

    # Legacy unconstrained ("free") decoder checkpoint raises ValueError (B3)
    raw = torch.load(ckpt, weights_only=True)
    raw["hparams"]["decoder_signs"] = "free"
    free_ckpt = tmp_path / "legacy_free.pt"
    torch.save(raw, free_ckpt)
    with pytest.raises(ValueError, match="free"):
        pv.PathVelo.load(free_ckpt, adata, device="cpu")


def test_b4_dirichlet_root_pinning_and_b5_zero_velocity_gradient_fraction():
    """Pinning roots anchors them to 0; zero velocity gives exact gradient_fraction == 0."""
    n = 120
    t = np.linspace(0.0, 2.0, n)
    x = np.column_stack([t, np.zeros(n)]).astype(np.float32)
    v_fwd = np.tile([1.0, 0.0], (n, 1)).astype(np.float32)
    v_zero = np.zeros_like(v_fwd)

    toy = ad.AnnData(X=np.zeros((n, 2), dtype=np.float32))
    toy.obsm["X_pathvelo"] = x
    toy.obsm["velocity_gp"] = v_zero
    toy.obs["grp_int"] = np.repeat([0, 1, 2], n // 3)

    # B5: zero velocity must give exact 0.0 gradient_fraction (no density-normalizer artifact)
    pv.tl.pseudotime(toy, n_neighbors=12)
    assert toy.uns["pathvelo_pseudotime"]["gradient_fraction"] == 0.0

    # B4: pinning the true end of a forward line anchors pinned cells near 0 and warns
    toy.obsm["velocity_gp"] = v_fwd
    end_cells = np.arange(n - 10, n)
    with pytest.warns(UserWarning, match="flows predominantly into pinned root"):
        res_end = pv.tl.pseudotime(toy, n_neighbors=12, root_cells=end_cells)
    assert res_end["pathvelo_pseudotime"].iloc[end_cells].mean() < 0.05
    assert res_end["pathvelo_pseudotime"].iloc[:10].mean() > 0.90

    # Scalar integer root_group works cleanly
    res_int = pv.tl.pseudotime(toy, n_neighbors=12, root_groupby="grp_int", root_group=0)
    assert res_int["pathvelo_pseudotime"].iloc[:10].mean() < 0.15


def test_b6_labeling_guards_and_rate_reg_with_pulse():
    """Labeling keeps rate_reg active with pulse ODE, rejects strings, warns on mixed pulses."""
    vr = torch.ones((8, 4))
    dr = torch.ones((8, 4))
    scale = torch.ones(4)
    gamma = torch.full((8, 4), 100.0)
    n_obs = torch.ones((8, 4))
    valid = torch.ones(8, dtype=torch.bool)
    total, direction, reg, pulse = labeling_directed_loss(
        vr,
        dr,
        scale,
        gamma,
        n_obs=n_obs,
        n_hat=n_obs,
        n_scale=scale,
        valid_pulse=valid,
        pulse_ode_weight=0.5,
        rate_reg=1.0,
    )
    assert reg.item() > 10.0
    assert pulse.item() == pytest.approx(0.0, abs=1e-6)
    assert total.item() > 10.0

    # Non-numeric pulse durations like "30min" raise ValueError instead of silent NaN
    a = pv.datasets.simulate(n_cells=80, n_genes=40, n_programs=4, seed=0)
    a.layers["Mn"] = a.layers["Mu"].copy()
    a.layers["Mt"] = (a.layers["Mu"] + a.layers["Ms"]).copy()
    a.obs["lt_bad"] = "30min"
    with pytest.raises(ValueError, match="non-numeric"):
        pv.PathVelo(a, mode="labeling", labeling_time_key="lt_bad", device="cpu")

    # Multiple pulse durations with batch_key=None emit a clear UserWarning
    a.obs["lt_mix"] = np.where(np.arange(80) < 40, 0.5, 2.0)
    with pytest.warns(UserWarning, match="Multiple distinct pulse durations"):
        pv.PathVelo(a, mode="labeling", labeling_time_key="lt_mix", device="cpu")


def test_b7_auto_residual_rank_zero_on_smoothed_pure_noise():
    """Unsmoothed-residual Horn gate selects r_auto == 0 on smoothed pure Poisson noise."""
    rng = np.random.default_rng(0)
    n_cells, n_genes = 600, 120
    u = rng.poisson(2.0, size=(n_cells, n_genes)).astype(np.float32)
    s = rng.poisson(5.0, size=(n_cells, n_genes)).astype(np.float32)
    genes = [f"G{i}" for i in range(n_genes)]
    a = ad.AnnData(X=s.copy(), layers={"unspliced": u, "spliced": s})
    a.var_names = genes
    gsets = {f"P{k}": genes[k * 15 : (k + 1) * 15] for k in range(6)}
    pv.pp.preprocess(
        a, gene_sets=gsets, min_shared_counts=1, n_top_genes=120, min_genes_per_program=10
    )
    m = pv.PathVelo(a, n_hidden=16, seed=0, device="cpu")
    m.fit(epochs_vae=10, epochs_velocity=5)
    res = m.fit_residual_programs("auto", max_residual=6, steps=30)
    assert res["n_residual"] == 0
    assert res["r2_val_before"] is not None


def test_b8_n_annotated_tracks_filter_and_dedup():
    """Filter and dedup keep n_annotated accurate and preserve trailing orphan columns."""
    rng = np.random.default_rng(1)
    n_cells, n_genes = 40, 60
    a = ad.AnnData(X=rng.poisson(3, size=(n_cells, n_genes)).astype(np.float32))
    a.var_names = [f"G{i}" for i in range(n_genes)]
    gsets = {
        "P0": [f"G{i}" for i in range(15)],
        "P1_dup": [f"G{i}" for i in range(14)],  # near-duplicate of P0
        "P2_small": [f"G{i}" for i in range(15, 22)],  # 7 genes, dropped at min_genes=10
    }
    pv.pp.add_gene_programs(a, gsets, min_genes=5, n_unannotated=3)
    assert a.uns["n_annotated_programs"] == 3
    assert a.varm["mask"].shape[1] == 6

    # Adding a second mask under another key must not delete mask's n_annotated_programs
    pv.pp.add_gene_programs(a, gsets, min_genes=5, mask_key="mask_alt", names_key="terms_alt")
    assert a.uns["n_annotated_programs"] == 3

    # remove_redundant_programs drops P1_dup but preserves all 3 identical unannotated_* columns
    removed = pv.pp.remove_redundant_programs(a, max_overlap=0.5)
    assert removed == ["P1_dup"]
    assert a.uns["n_annotated_programs"] == 2
    assert a.varm["mask"].shape[1] == 5

    # filter_genes_in_programs drops P2_small and updates n_annotated_programs to 1
    pv.pp.filter_genes_in_programs(a, min_genes=10)
    assert a.uns["n_annotated_programs"] == 1
    assert a.varm["mask"].shape[1] == 4


def test_edge_cases_scale_invariant_loss_reordered_adata_and_tl_guards(tmp_path, monkeypatch):
    """Verify scale-invariant loss, reordered-adata guard, duplicate cells, and dir clash."""
    # Scale invariance of splicing_directed_loss at 1e-3 magnitude
    vu = torch.tensor([[1.0, -2.0]])
    vs = torch.tensor([[3.0, 4.0]])
    scale = torch.ones(2)
    beta = torch.ones_like(vs)
    gamma = torch.ones_like(vs)
    l1, _, _ = splicing_directed_loss(vu, vs, vu, vs, scale, scale, beta, gamma, rate_reg=0.0)
    l2, _, _ = splicing_directed_loss(
        vu * 1e-3, vs * 1e-3, vu * 1e-3, vs * 1e-3, scale, scale, beta, gamma, rate_reg=0.0
    )
    assert abs(l1.item() - l2.item()) < 1e-6

    # Reordered adata triggers knn_indices vs distances mismatch error
    a = pv.datasets.simulate(n_cells=60, n_genes=30, n_programs=4, seed=0)
    # Attach matching distances matrix then permute cells without rebuilding knn_indices
    pv.pp.neighbor_graph(a, n_neighbors=15, use_rep="X_pca") if "X_pca" in a.obsm else None
    a.obsm["X_pca"] = np.column_stack([a.layers["Ms"], a.layers["Mu"]])[:, :10]
    pv.pp.neighbor_graph(a, n_neighbors=25, use_rep="X_pca")
    pv.pp.knn_indices(a, k=15)
    a_perm = a[np.arange(60)[::-1]].copy()
    m_perm = pv.PathVelo(a_perm, n_hidden=12, device="cpu")
    with pytest.raises(ValueError, match="inconsistent"):
        m_perm.fit(epochs_vae=1, epochs_velocity=1)

    # Duplicate cells & constant gene in tl.pseudotime, plus single-group tl.differential
    n = 60
    t = np.linspace(0.0, 1.0, n)
    x = np.column_stack([t, np.ones(n) * 5.0]).astype(np.float32)  # col 1 constant
    x[:10] = x[0]  # 10 identical cells
    v = np.column_stack([np.ones(n), np.full(n, 0.05)]).astype(np.float32)
    ad_edge = ad.AnnData(
        X=x.copy(),
        layers={"Ms": x, "velocity": v},
        obs=pd.DataFrame({"only_one": ["A"] * n}),
    )
    res_pt = pv.tl.pseudotime(
        ad_edge,
        space="gene",
        state_key="Ms",
        velocity_key="velocity",
        n_neighbors=15,
        copy_transitions=True,
    )
    assert np.isfinite(res_pt["pathvelo_pseudotime"]).all()
    row_sums = np.asarray(ad_edge.obsp["velocity_transitions"].sum(axis=1)).ravel()
    np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)
    diff_empty = pv.tl.differential(ad_edge, "only_one", key="velocity")
    assert len(diff_empty) == 0 and list(diff_empty.columns) == [
        "group",
        "feature",
        "difference",
        "pval",
        "padj",
    ]

    # get_outputs(n_samples > 0) preserves velocity_total; fit(seed=None) uses model seed
    m_s = pv.PathVelo(a, n_hidden=12, seed=5, device="cpu")
    m_s.fit(epochs_vae=2, epochs_velocity=2)
    out_samp = m_s.get_outputs(n_samples=2)
    assert "velocity_total" in out_samp

    # Directory named 'reactome' in cwd must not break built-in 'reactome' panel
    (tmp_path / "reactome").mkdir()
    monkeypatch.chdir(tmp_path)
    gs = pv.pp._resolve_gene_sets("reactome")
    assert len(gs) > 100

    # Sparse mask is accepted cleanly
    a_sp = a.copy()
    a_sp.varm["mask"] = sp.csr_matrix(a_sp.varm["mask"])
    m_sp = pv.PathVelo(a_sp, n_hidden=12, device="cpu")
    assert m_sp.module.n_latent == a.varm["mask"].shape[1]


def test_pinned_middle_group_preserves_forward_orientation():
    """Pinning an interior group on a forward line must not flip pseudotime."""
    from scipy.stats import spearmanr

    n = 120
    t = np.linspace(0.0, 10.0, n)
    x = np.column_stack([t, np.sin(t) * 0.01]).astype(np.float32)
    v = np.column_stack([np.ones(n), np.zeros(n)]).astype(np.float32)
    groups = np.where(t < 6.0, "early", np.where(t < 8.0, "late_mid", "end"))
    toy = ad.AnnData(X=x.copy(), obs=pd.DataFrame({"stage": groups}))
    toy.obsm["X_pathvelo"] = x
    toy.obsm["velocity_gp"] = v

    with pytest.warns(UserWarning, match="preserving velocity-aligned"):
        res = pv.tl.pseudotime(toy, root_groupby="stage", root_group="late_mid", n_neighbors=15)
    assert spearmanr(res["pathvelo_pseudotime"].to_numpy(), t).statistic > 0.95


def test_fit_residual_programs_keeps_exact_passing_raw_candidates():
    """When a middle smoothed candidate fails the raw Horn check, select only passing factors."""
    rng = np.random.default_rng(7)
    n_cells, n_genes = 400, 66
    # Construct 3 disjoint orthogonal residual blocks with strictly distinct standardized
    # singular values via block size (16 > 12 > 8 genes) so SVD aligns to each block:
    #   factor 0 (genes 30..45, 16 genes): real in both raw and smoothed
    #   factor 1 (genes 46..57, 12 genes): ONLY in smoothed (pure noise in raw) -> middle fails!
    #   factor 2 (genes 58..65,  8 genes): real in both raw and smoothed
    # Orthogonalize latent drivers so finite-sample correlation doesn't mix SVD blocks
    q_lat, _ = np.linalg.qr(rng.standard_normal((n_cells, 6)))
    z_ann = q_lat[:, :3] * np.sqrt(n_cells)
    z0, z1, z2 = (q_lat[:, 3 + k] * np.sqrt(n_cells) for k in range(3))
    u_raw = np.abs(rng.normal(2.0, 0.3, size=(n_cells, n_genes))).astype(np.float32)
    s_raw = np.abs(rng.normal(4.0, 0.3, size=(n_cells, n_genes))).astype(np.float32)
    for p in range(3):
        s_raw[:, p * 10 : (p + 1) * 10] += 3.0 * z_ann[:, p : p + 1]
    s_raw[:, 30:46] += 4.0 * z0[:, None]
    s_raw[:, 58:66] += 4.0 * z2[:, None]

    s_sm = s_raw.copy()
    s_sm[:, 46:58] += 4.0 * z1[:, None]
    u_sm = u_raw.copy()

    genes = [f"G{i}" for i in range(n_genes)]
    mask = np.zeros((n_genes, 3), dtype=np.float32)
    mask[0:10, 0] = 1.0
    mask[10:20, 1] = 1.0
    mask[20:30, 2] = 1.0

    a = ad.AnnData(
        X=(u_sm + s_sm).copy(),
        layers={"unspliced": u_raw, "spliced": s_raw, "Mu": u_sm, "Ms": s_sm},
    )
    a.var_names = genes
    a.varm["mask"] = mask
    a.uns["terms"] = ["P0", "P1", "P2"]
    a.uns["pathvelo_raw_layers"] = {
        "mode": "splicing",
        "unspliced": "unspliced",
        "spliced": "spliced",
    }
    knn = np.tile(np.arange(1, 11, dtype=np.int64), (n_cells, 1))
    a.obsm["knn_indices"] = knn

    m = pv.PathVelo(a, n_hidden=16, seed=0, device="cpu")
    m.fit(epochs_vae=40, epochs_velocity=5)
    res = m.fit_residual_programs("auto", max_residual=6, steps=0, seed=0, annotate=False)
    assert res["n_residual"] == 2
    # The two selected factors must load on genes 30..45 and 58..65, NOT smoothed-only 46..57
    w = np.abs(res["loadings"])
    energy_blk0 = float(w[30:46].mean())
    energy_blk1_sm_only = float(w[46:58].mean())
    energy_blk2 = float(w[58:66].mean())
    assert energy_blk0 > 3.0 * energy_blk1_sm_only
    assert energy_blk2 > 3.0 * energy_blk1_sm_only


def test_residual_bicv_nonpositive_on_unsmoothed_pure_noise():
    """Train-only SVD and raw gene halves prevent positive bi-CV lift on pure noise."""
    rng = np.random.default_rng(123)
    n_cells, n_genes = 400, 120
    u = np.abs(rng.normal(2.0, 0.5, size=(n_cells, n_genes))).astype(np.float32)
    s = np.abs(rng.normal(4.0, 0.5, size=(n_cells, n_genes))).astype(np.float32)
    mask = np.zeros((n_genes, 12), dtype=np.float32)
    for p in range(12):
        mask[p * 10 : (p + 1) * 10, p] = 1.0
        # Add cross-program overlap so Q spans overlapping blocks
        mask[((p + 1) % 12) * 10 : ((p + 1) % 12) * 10 + 4, p] = 1.0
    a = ad.AnnData(
        X=(u + s).copy(),
        layers={"unspliced": u, "spliced": s, "Mu": u, "Ms": s},
    )
    a.var_names = [f"G{i}" for i in range(n_genes)]
    a.varm["mask"] = mask
    a.uns["terms"] = [f"P{i}" for i in range(12)]
    a.obsm["knn_indices"] = np.tile(np.arange(1, 11, dtype=np.int64), (n_cells, 1))
    m = pv.PathVelo(a, n_hidden=16, seed=0, device="cpu")
    m.fit(epochs_vae=60, epochs_velocity=2)
    res0 = m.fit_residual_programs(n_residual=8, steps=0, seed=0, annotate=False)
    assert res0["r2_val_after"] <= res0["r2_val_before"] + 1e-4
    res40 = m.fit_residual_programs(n_residual=8, steps=40, seed=0, annotate=False)
    assert res40["r2_val_after"] <= res40["r2_val_before"] + 1e-4


def test_preprocess_sparse_dense_and_labeling_perturb_warning():
    """Sparse+dense layers return ndarray; labeling perturb_genes warns on spliced=False."""
    rng = np.random.default_rng(42)
    n_cells, n_genes = 80, 60
    u = sp.csr_matrix(rng.poisson(3, size=(n_cells, n_genes)).astype(np.float32))
    s = rng.poisson(6, size=(n_cells, n_genes)).astype(np.float32)
    a = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32), layers={"unspliced": u, "spliced": s}
    )
    a.var_names = [f"G{i}" for i in range(n_genes)]
    gmt = {f"P{p}": [f"G{i}" for i in range(p * 15, (p + 1) * 15)] for p in range(4)}
    pv.pp.preprocess(a, gmt, min_shared_counts=1, min_genes_per_program=10, n_neighbors=15, k=10)
    assert isinstance(a.X, np.ndarray) and not isinstance(a.X, np.matrix)

    # Labeling mode perturb_genes(unspliced=True, spliced=False) warns clearly
    a_lab = ad.AnnData(
        X=s.copy(),
        layers={
            "new": rng.poisson(2, size=(n_cells, n_genes)).astype(np.float32),
            "total": s.copy(),
        },
    )
    a_lab.var_names = [f"G{i}" for i in range(n_genes)]
    pv.pp.preprocess(
        a_lab,
        gmt,
        mode="labeling",
        min_shared_counts=1,
        min_genes_per_program=10,
        n_neighbors=15,
        k=10,
    )
    m_lab = pv.PathVelo(a_lab, mode="labeling", n_hidden=12, seed=0, device="cpu")
    m_lab.fit(epochs_vae=2, epochs_velocity=2)
    with pytest.warns(UserWarning, match="total RNA"):
        m_lab.perturb_genes(a_lab.var_names[0], unspliced=True, spliced=False)


def test_user_audit_guardrails_raw_counts_unfitted_mismatches_and_ux():
    """Verify log1p/negative raw-count warnings, unfitted guards, mismatch warnings, and UX."""
    import matplotlib

    matplotlib.use("Agg")

    rng = np.random.default_rng(9)
    n_cells, n_genes = 100, 40
    u_raw = rng.poisson(4, size=(n_cells, n_genes)).astype(np.float32) + 1.0
    s_raw = rng.poisson(8, size=(n_cells, n_genes)).astype(np.float32) + 1.0
    genes = [f"G{i}" for i in range(n_genes)]
    gmt = {"P0": genes[:20], "P1": genes[20:]}

    # 1. log1p-transformed layers trigger raw-count UserWarning and min_shared_counts hint
    ad_log = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32),
        obs=pd.DataFrame({"batch": ["b0"] * 50 + ["b1"] * 50, "stage": ["A"] * 50 + ["B"] * 50}),
        var=pd.DataFrame(index=genes),
        layers={"unspliced": np.log1p(u_raw), "spliced": np.log1p(s_raw)},
    )
    with (
        pytest.warns(UserWarning, match="does not look like raw integer counts"),
        pytest.raises(ValueError, match="raw counts"),
    ):
        pv.pp.preprocess(ad_log, gmt, min_shared_counts=5000, n_neighbors=15, k=10)

    # Negative (centered/scaled) values also trigger raw-count UserWarning
    ad_neg = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32),
        var=pd.DataFrame(index=genes),
        layers={"unspliced": u_raw - 5.0, "spliced": s_raw},
    )
    with (
        pytest.warns(UserWarning, match="negative values"),
        pytest.raises(ValueError),
    ):
        pv.pp.preprocess(ad_neg, gmt, min_shared_counts=5000, n_neighbors=15, k=10)

    # 2. batch_key mismatch between pp.preprocess and PathVelo emits UserWarning
    ad_ok = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32),
        obs=pd.DataFrame({"batch": ["b0"] * 50 + ["b1"] * 50, "stage": ["A"] * 50 + ["B"] * 50}),
        var=pd.DataFrame(index=genes),
        layers={"unspliced": u_raw, "spliced": s_raw},
    )
    pv.pp.preprocess(
        ad_ok,
        gmt,
        batch_key="batch",
        min_shared_counts=1,
        min_genes_per_program=10,
        n_neighbors=15,
        k=10,
    )
    with pytest.warns(UserWarning, match="batch_key='batch'"):
        unfitted = pv.PathVelo(ad_ok, batch_key=None, n_hidden=16, device="cpu")

    # 3. Post-fit methods (including get_outputs, program_weights, and save) raise RuntimeError
    for call in (
        lambda: unfitted.get_outputs(),
        lambda: unfitted.program_weights(),
        lambda: unfitted.save(ad_ok.uns.get("_nonexistent", "/tmp/pv_unfitted_should_fail.pt")),
        lambda: unfitted.annotate(),
        lambda: unfitted.to_program_adata(),
        lambda: unfitted.fit_residual_programs(1),
        lambda: unfitted.program_contributions("P0"),
        lambda: unfitted.perturb_genes(ad_ok.var_names[0]),
        lambda: unfitted.perturb_programs("P0"),
        lambda: unfitted.velocity_uncertainty(n_samples=4),
        lambda: unfitted.diagnostics(),
    ):
        with pytest.raises(RuntimeError, match="not been fitted"):
            call()

    # Running preprocess() a second time on already-preprocessed data emits an explicit warning
    with pytest.warns(UserWarning, match="already been preprocessed"):
        pv.pp.preprocess(
            ad_ok.copy(),
            gmt,
            batch_key="batch",
            min_shared_counts=1,
            min_genes_per_program=10,
            n_neighbors=15,
            k=10,
        )

    # Out-of-order plot/metric calls before annotate() hint to run model.annotate()
    with pytest.raises(KeyError, match="annotate"):
        pv.pl.phase_plane(ad_ok, ad_ok.var_names[0])
    with pytest.raises(KeyError, match="pseudotime"):
        pv.pl.program_trends(ad_ok, "P0")

    # 4. After fit() and annotate(), unknown cluster names warn, differential(direction=...)
    #    filters, and phase_plane accepts a sequence of genes.
    model = pv.PathVelo(ad_ok, batch_key="batch", n_hidden=16, device="cpu")
    model.fit(epochs_vae=2, epochs_velocity=2)
    model.annotate()

    with pytest.warns(UserWarning, match="not present in adata.obs"):
        cb = pv.metrics.cross_boundary_correctness(ad_ok, "stage", [("A", "TYPO_CLUSTER")])
    assert np.isnan(cb["net"].iloc[0])

    with pytest.raises(KeyError, match="missing_obs"):
        model.diagnostics(cluster_key="missing_obs")

    diff_both = pv.tl.differential(ad_ok, "stage", key="velocity")
    diff_up = pv.tl.differential(ad_ok, "stage", key="velocity", direction="up")
    diff_down = pv.tl.differential(ad_ok, "stage", key="velocity", direction="down")
    assert (diff_up["difference"] > 0).all()
    assert (diff_down["difference"] < 0).all()
    merged = diff_both[diff_both["difference"] > 0].reset_index(drop=True)
    pd.testing.assert_frame_equal(diff_up, merged)
    with pytest.raises(ValueError, match="direction"):
        pv.tl.differential(ad_ok, "stage", direction="sideways")

    axes_multi = pv.pl.phase_plane(ad_ok, list(ad_ok.var_names[:2]), color="stage")
    assert len(axes_multi) == 2
    with pytest.raises(KeyError, match="Unknown gene"):
        pv.pl.phase_plane(ad_ok, "NO_SUCH_GENE")

    # 5. simulate(..., raw_counts=True) and labeling-mode default layer fallback in metrics & pl
    sim_raw = pv.datasets.simulate(n_cells=60, n_genes=30, n_programs=3, raw_counts=True, seed=0)
    assert "unspliced" in sim_raw.layers and "spliced" in sim_raw.layers

    sim_lab = pv.datasets.simulate_labeling(n_cells=90, n_genes=30, n_programs=3, seed=0)
    m_l = pv.PathVelo(
        sim_lab,
        mode="labeling",
        batch_key="pulse_condition",
        labeling_time_key="labeling_time",
        n_hidden=16,
        device="cpu",
    )
    m_l.fit(epochs_vae=2, epochs_velocity=2)
    m_l.annotate()
    cb_lab = pv.metrics.cross_boundary_correctness(sim_lab, "stage", [("early", "mid")])
    assert np.isfinite(cb_lab["net"].iloc[0])
    ax_lab = pv.pl.phase_plane(sim_lab, "gene_0")
    assert ax_lab.get_xlabel() == "total" and ax_lab.get_ylabel() == "new"


def test_usability_polish_n_top_genes_none_repr_and_hints():
    """n_top_genes=None skips HVG filtering, PerturbationResult repr is concise, hints are clear."""
    sim = pv.datasets.simulate(n_cells=80, n_genes=36, n_programs=3, raw_counts=True, seed=7)
    gene_sets = {f"p{k}": list(sim.var_names[k * 12 : (k + 1) * 12]) for k in range(3)}
    ad_raw = ad.AnnData(
        X=sim.layers["spliced"].copy(),
        obs=sim.obs.copy(),
        var=sim.var.copy(),
        layers={
            "unspliced": sim.layers["unspliced"].copy(),
            "spliced": sim.layers["spliced"].copy(),
        },
    )
    ad_bad = ad_raw.copy()
    pv.pp.preprocess(
        ad_raw,
        gene_sets,
        n_top_genes=None,
        min_shared_counts=1,
        min_genes_per_program=6,
        n_pcs=10,
        n_neighbors=10,
        k=8,
    )
    assert "Mu" in ad_raw.layers and ad_raw.n_vars == 36

    with pytest.raises(ValueError, match="n_top_genes"):
        pv.pp.preprocess(
            ad_bad,
            gene_sets,
            n_top_genes=0,
            min_shared_counts=1,
            min_genes_per_program=6,
        )

    with pytest.raises(FileNotFoundError, match="reactome"):
        pv.pp.add_gene_programs(ad_bad, "kegg_nonexistent")

    with pytest.raises(KeyError, match="mode='labeling'"):
        pv.PathVelo(ad_raw, mode="labeling", n_hidden=16, device="cpu")

    model = pv.PathVelo(ad_raw, n_hidden=16, device="cpu")
    model.fit(epochs_vae=2, epochs_velocity=2)
    res = model.perturb_genes(ad_raw.var_names[0], 0.0)
    n_prog = ad_raw.varm["mask"].shape[1]
    assert repr(res) == f"PerturbationResult(n_cells=80, n_programs={n_prog}, n_genes=36)"
