import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import lineagevi as lvi


def test_gmt_and_gene_program_mask(adata, tmp_path):
    gmt = tmp_path / "sets.gmt"
    gmt.write_text(
        "small\t\tGENE_0\tGENE_1\n"
        "big\tdescription\t" + "\t".join(f"GENE_{i}" for i in range(20)) + "\tNOT_A_GENE\n"
    )
    assert list(lvi.pp.read_gmt(gmt)) == ["small", "big"]

    lvi.pp.add_gene_programs(adata, gmt, min_genes=5)  # upper-case symbols still match
    assert adata.uns["terms"] == ["big"]
    assert adata.varm["mask"][:, 0].tolist() == [1] * 20 + [0] * 40

    lvi.pp.filter_genes_in_programs(adata, min_genes=5)
    assert adata.n_vars == 20
    with pytest.raises(ValueError, match="No gene set"):
        lvi.pp.add_gene_programs(adata, gmt, min_genes=500)


def test_knn_indices_are_nearest_first_and_exclude_self(adata):
    points = np.array([[0.0], [1.0], [3.0], [7.0]])
    distances = np.abs(points - points.T)
    small = adata[:4].copy()
    small.obsp["distances"] = sp.csr_matrix(distances)
    lvi.pp.knn_indices(small, k=2)
    assert small.obsm["knn_indices"].tolist() == [[1, 2], [0, 2], [1, 0], [2, 1]]
    with pytest.raises(ValueError, match="neighbours"):
        lvi.pp.knn_indices(small, k=4)


def test_differential_finds_a_planted_shift(adata):
    adata.layers["signal"] = np.random.default_rng(0).normal(size=adata.shape)
    late = (adata.obs["stage"] == "late").to_numpy()
    adata.layers["signal"][late, 3] += 5
    table = lvi.tl.differential(adata, "stage", key="signal")
    top = table.query("group == 'late'").iloc[0]
    assert top["feature"] == "gene_3" and top["difference"] > 3 and top["padj"] < 1e-6
    assert set(table["group"]) == set(adata.obs["stage"].astype(str))


def test_gene_perturbation(trained):
    result = trained.perturb_genes(["gene_0", "gene_6"], groupby="stage", group="late")
    n_late = (trained.adata.obs["stage"] == "late").sum()
    assert len(result.cells) == n_late
    assert result.after["velocity"].shape == (n_late, trained.adata.n_vars)
    assert list(result.genes.columns) == [
        "velocity_before",
        "velocity_after",
        "difference",
        "pval",
        "padj",
    ]
    assert result.genes["padj"].is_monotonic_increasing
    assert np.abs(result.genes["difference"]).max() > 0
    assert result.programs.index.isin(trained.program_names).all()
    with pytest.raises(KeyError, match="Unknown genes"):
        trained.perturb_genes("not_a_gene")


def test_perturbing_to_the_observed_value_changes_nothing(trained):
    """A no-op edit must give exactly zero effect, i.e. the comparison is noise-free."""
    adata = trained.adata.copy()
    adata.layers["Mu"][:, 0] = 0.0
    adata.layers["Ms"][:, 0] = 0.0
    model = lvi.LineageVI(adata, n_hidden=32, cluster_key="stage", device="cpu")
    model.module.load_state_dict(trained.module.state_dict())
    result = model.perturb_genes("gene_0", value=0.0)
    assert (result.genes["difference"] == 0).all()
    assert (result.genes["pval"] == 1).all()


def test_program_perturbation_only_edits_latent_state(trained):
    result = trained.perturb_programs("program_2", value=3.0)
    assert (result.after["latent"][:, 2] == 3.0).all()
    np.testing.assert_array_equal(
        np.delete(result.after["latent"], 2, axis=1), np.delete(result.before["latent"], 2, axis=1)
    )
    assert np.abs(result.programs["difference"]).max() > 0
    np.testing.assert_allclose(
        result.after["velocity_total"],
        result.after["velocity"] + result.after["velocity_u"],
        rtol=1e-5,
    )


def test_program_perturbation_clamp_and_shift_modes(trained):
    ko = trained.perturb_programs("program_2")
    z_before = ko.before["latent"][:, 2]
    z_after = ko.after["latent"][:, 2]
    floor = float(np.quantile(z_before, 0.01))
    assert (z_after <= z_before + 1e-6).all()
    assert np.isclose(z_after.max(), floor, atol=1e-5)

    hi = trained.perturb_programs("program_2", mode="clamp_high", quantile=0.05)
    assert (hi.after["latent"][:, 2] >= hi.before["latent"][:, 2] - 1e-6).all()

    sh = trained.perturb_programs("program_2", value=-1.5, mode="shift")
    np.testing.assert_allclose(sh.after["latent"][:, 2], sh.before["latent"][:, 2] - 1.5, atol=1e-5)

    with pytest.raises(ValueError, match="mode"):
        trained.perturb_programs("program_2", mode="invalid")


def test_velocity_uncertainty(trained):
    table = trained.velocity_uncertainty(n_samples=8, space="program")
    assert len(table) == trained.adata.n_obs
    assert table["cosine_mean"].between(-1, 1).all()
    assert (table["cosine_variance"] >= 0).all()
    assert "velocity_uncertainty" in trained.adata.obs
    again = trained.velocity_uncertainty(n_samples=8, space="program", key_added=None)
    pd.testing.assert_frame_equal(table, again)


def test_cross_boundary_correctness_on_ground_truth(adata):
    """With the true velocity, flow must cross stage boundaries forwards, not backwards."""
    transitions = [("early", "mid"), ("mid", "late"), ("late", "end")]
    forward = lvi.metrics.cross_boundary_correctness(
        adata, "stage", transitions, velocity="true_velocity"
    )
    backward = lvi.metrics.cross_boundary_correctness(
        adata, "stage", [(b, a) for a, b in transitions], velocity="true_velocity"
    )
    assert (forward["n_cells"] > 0).all()
    assert (forward["score"] > 0.2).all()
    assert (backward["score"] < -0.2).all()
    # the table carries its own control: the same transition the wrong way round, and the net
    assert np.allclose(forward["reverse"], backward["score"])
    assert np.allclose(forward["net"], (forward["score"] - forward["reverse"]) / 2)
    assert (forward["net"] > 0.2).all()


def test_cross_boundary_net_is_not_fooled_by_pointing_at_neighbours(adata):
    """A velocity that points across the boundary from both sides has no direction: net near 0."""
    x = np.asarray(adata.layers["Ms"])
    labels = adata.obs["stage"].astype(str).to_numpy()
    neighbors = np.asarray(adata.obsm["knn_indices"])
    fake = np.zeros_like(x)
    for own, other in (("early", "mid"), ("mid", "early")):
        for i in np.flatnonzero(labels == own):
            across = neighbors[i][labels[neighbors[i]] == other]
            if len(across):
                fake[i] = (x[across] - x[i]).mean(0)
    adata.layers["fake"] = fake
    row = lvi.metrics.cross_boundary_correctness(
        adata, "stage", [("early", "mid")], velocity="fake"
    ).iloc[0]
    assert row["score"] > 0.5 and row["reverse"] > 0.5
    assert abs(row["net"]) < 0.2


def test_in_cluster_coherence(adata):
    coherence = lvi.metrics.in_cluster_coherence(adata, "stage", velocity="true_velocity")
    assert set(coherence.index) == {"early", "mid", "late", "end"}
    assert (coherence > 0.5).all()


def test_plots_run(trained):
    import matplotlib

    matplotlib.use("Agg")
    assert len(lvi.pl.loss_curves(trained.history)) == 2
    ax = lvi.pl.phase_plane(trained.adata, "gene_0", color="stage")
    assert ax.get_xlabel() == "spliced"


def test_trend_consistency_on_ground_truth(adata):
    """The true velocity is the time derivative of spliced abundance, so it must agree."""
    scores = lvi.metrics.trend_consistency(adata, "time", activity="Ms", velocity="true_velocity")
    assert list(scores.index) == list(adata.var_names)
    assert scores.median() > 0.9
    adata.layers["backwards"] = -adata.layers["true_velocity"]
    flipped = lvi.metrics.trend_consistency(adata, "time", activity="Ms", velocity="backwards")
    assert flipped.median() < -0.9


def test_program_trends_plot(trained):
    import matplotlib

    matplotlib.use("Agg")
    axes = lvi.pl.program_trends(trained.adata, ["program_0", "program_3"], "time")
    assert axes.shape == (2, 2)
    axes_cat = lvi.pl.program_trends(
        trained.adata, ["program_0", "program_3"], "time", color="stage"
    )
    assert axes_cat.shape == (2, 2)
    assert len(axes_cat[0, 0].figure.legends) == 1
    axes_num = lvi.pl.program_trends(trained.adata, "program_0", "time", color="time")
    assert axes_num.shape == (2, 1)
    with pytest.raises(KeyError, match="Unknown programs"):
        lvi.pl.program_trends(trained.adata, "nope", "time")
    with pytest.raises(KeyError, match="not found"):
        lvi.pl.program_trends(trained.adata, "program_0", "time", color="missing_col")


def test_simulated_velocities_are_the_time_derivatives_of_the_abundances():
    adata = lvi.datasets.simulate(n_cells=4000, n_genes=40, n_programs=4, noise=0.0)
    time = adata.obs["time"].to_numpy()
    for abundance, velocity in [("Ms", "true_velocity"), ("Mu", "true_velocity_u")]:
        slope = np.gradient(adata.layers[abundance].astype(float), time, axis=0)
        truth = adata.layers[velocity]
        assert np.corrcoef(slope.ravel(), truth.ravel())[0, 1] > 0.99


def test_preprocess_from_raw_counts():
    """The full pipeline runs on raw counts with scanpy only and yields a trainable AnnData."""
    import anndata as ad

    source = lvi.datasets.simulate(n_cells=300, n_genes=80, n_programs=4)
    rng = np.random.default_rng(0)
    raw = ad.AnnData(
        X=np.zeros(source.shape, dtype=np.float32),
        obs=source.obs.copy(),
        var=source.var.copy(),
        layers={
            "unspliced": sp.csr_matrix(rng.poisson(10 * source.layers["Mu"]).astype(np.float32)),
            "spliced": sp.csr_matrix(rng.poisson(10 * source.layers["Ms"]).astype(np.float32)),
        },
    )
    gene_sets = {
        f"set_{p}": list(source.var_names[source.varm["mask"][:, p] == 1]) for p in range(4)
    }
    gene_sets["tiny"] = ["gene_0", "gene_1"]

    out = lvi.pp.preprocess(raw, gene_sets, n_top_genes=60, n_pcs=10, n_neighbors=15, k=10)
    assert out is raw
    assert raw.n_vars <= 60 and "tiny" not in raw.uns["terms"]
    assert raw.varm["mask"].shape == (raw.n_vars, len(raw.uns["terms"]))
    assert (raw.varm["mask"].sum(1) > 0).all()
    assert raw.obsm["knn_indices"].shape == (300, 10)
    assert raw.layers["Ms"].shape == raw.shape and (raw.layers["Mu"] >= 0).all()
    # smoothing averages over neighbours, so it must reduce cell-to-cell variance
    assert raw.layers["Ms"].var(0).mean() < raw.layers["spliced"].toarray().var(0).mean()

    model = lvi.LineageVI(raw, n_hidden=16, device="cpu")
    model.fit(epochs_vae=2, epochs_velocity=2)
    assert np.isfinite(model.get_outputs()["velocity"]).all()


def test_shared_normalization_preserves_cellular_unspliced_fraction():
    """Shared (u+s) normalisation preserves drops in cellular u/(u+s); separate norm erases them."""
    import anndata as ad

    rng = np.random.default_rng(7)
    n_cells, n_genes = 200, 40
    # Half progenitors (high u fraction 0.5), half mature cells (low u fraction 0.2).
    u_frac = np.concatenate([np.full(100, 0.5), np.full(100, 0.2)])
    depth = rng.uniform(500, 1500, size=n_cells)
    profiles = rng.dirichlet(np.ones(n_genes), size=n_cells)
    total_counts = np.round(depth[:, None] * profiles)
    u_counts = np.round(total_counts * u_frac[:, None]).astype(np.float32) + 1.0
    s_counts = np.maximum(total_counts - u_counts, 0.0).astype(np.float32) + 1.0
    gene_names = [f"g{i}" for i in range(n_genes)]
    gene_sets = {"prog_a": gene_names[:20], "prog_b": gene_names[20:]}

    def build():
        return ad.AnnData(
            X=np.zeros((n_cells, n_genes), dtype=np.float32),
            var={"gene": gene_names},
            layers={"unspliced": sp.csr_matrix(u_counts), "spliced": sp.csr_matrix(s_counts)},
        )

    shared = build()
    shared.var_names = gene_names
    lvi.pp.preprocess(
        shared, gene_sets, n_top_genes=40, n_pcs=5, n_neighbors=15, k=10, shared_normalization=True
    )
    sep = build()
    sep.var_names = gene_names
    lvi.pp.preprocess(
        sep, gene_sets, n_top_genes=40, n_pcs=5, n_neighbors=15, k=10, shared_normalization=False
    )

    u_sh = shared.layers["unspliced"].toarray().sum(1)
    s_sh = shared.layers["spliced"].toarray().sum(1)
    ratio_sh = u_sh / (u_sh + s_sh)
    assert ratio_sh[:100].mean() > ratio_sh[100:].mean() + 0.2

    u_sp = sep.layers["unspliced"].toarray().sum(1)
    s_sp = sep.layers["spliced"].toarray().sum(1)
    ratio_sp = u_sp / (u_sp + s_sp)
    # Separate normalisation forces every cell to the same unspliced and spliced totals.
    assert abs(ratio_sp[:100].mean() - ratio_sp[100:].mean()) < 0.05

    q = lvi.pp.splicing_signal_quality(shared)
    assert q.shape == (shared.n_vars,) and (q >= 0).all() and (q <= 1).all()


def test_moments_average_over_graph_neighbours(adata):
    small = adata[:3].copy()
    small.layers["unspliced"] = np.array([[3.0], [6.0], [9.0]]) * np.ones((3, small.n_vars))
    small.layers["spliced"] = small.layers["unspliced"] * 2
    small.obsp["connectivities"] = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.0]]))
    lvi.pp.moments(small)
    assert small.layers["Mu"][:, 0].tolist() == [4.5, 4.5, 9.0]  # cells 0, 1 pooled; cell 2 alone
    assert small.layers["Ms"][:, 0].tolist() == [9.0, 9.0, 18.0]


def _toy_programs(adata):
    """Four programs on 60 genes: A and B nearly identical, C disjoint, D a small subset of C."""
    mask = np.zeros((adata.n_vars, 4), dtype=np.int8)
    mask[0:20, 0] = 1  # A: genes 0-19
    mask[0:19, 1] = 1  # B: genes 0-18, Jaccard with A = 19/20
    mask[30:50, 2] = 1  # C: genes 30-49
    mask[30:35, 3] = 1  # D: genes 30-34, Jaccard with C = 5/20
    adata.varm["mask"] = mask
    adata.uns["terms"] = ["A", "B", "C", "D"]
    return adata


def test_program_overlap_and_summary(adata):
    _toy_programs(adata)
    overlap = lvi.pp.program_overlap(adata)
    assert overlap.loc["A", "B"] == pytest.approx(19 / 20)
    assert overlap.loc["C", "D"] == pytest.approx(5 / 20)
    assert overlap.loc["A", "C"] == 0 and (np.diag(overlap) == 1).all()

    summary = lvi.pp.program_summary(adata)
    assert summary["n_programs"] == 4 and summary["n_genes"] == 60
    assert summary["genes_without_program"] == 20  # genes 20-29 and 50-59
    assert summary["max_genes_per_program"] == 20
    assert summary["programs_with_overlap_above_0.5"] == 2  # A and B
    assert summary["mask_density"] == pytest.approx(64 / 240)


def test_remove_redundant_programs_keeps_the_larger_one(adata):
    _toy_programs(adata)
    removed = lvi.pp.remove_redundant_programs(adata, max_overlap=0.5)
    assert removed == ["B"]
    assert adata.uns["terms"] == ["A", "C", "D"]
    assert adata.varm["mask"].shape == (60, 3)
    assert lvi.pp.remove_redundant_programs(adata, max_overlap=0.2) == ["D"]


def test_shuffled_programs_keep_structure_but_not_membership(adata):
    lvi.pp.shuffle_gene_programs(adata, seed=1)
    original, shuffled = adata.varm["mask"], adata.varm["mask_shuffled"]
    assert not np.array_equal(original, shuffled)
    np.testing.assert_array_equal(original.sum(0), shuffled.sum(0))  # program sizes
    np.testing.assert_array_equal(np.sort(original.sum(1)), np.sort(shuffled.sum(1)))
    np.testing.assert_array_equal(original.T @ original, shuffled.T @ shuffled)  # overlaps
    model = lvi.LineageVI(adata, mask_key="mask_shuffled", n_hidden=16, device="cpu")
    assert model.module.decoder.mask.sum().item() == original.sum()


def test_velocity_agreement(adata):
    other = adata[:, ::2].copy()  # half of the genes, to check the alignment
    other.layers["true_velocity"] = -other.layers["true_velocity"]
    same = lvi.metrics.velocity_agreement(adata, adata, velocity="true_velocity")
    flipped = lvi.metrics.velocity_agreement(adata, other, velocity="true_velocity")
    assert len(same) == adata.n_obs
    moving = np.linalg.norm(adata.layers["true_velocity"], axis=1) > 0
    assert 0 < moving.sum() and same[~moving].isna().all()  # cells at rest have no direction
    np.testing.assert_allclose(same[moving], 1.0, atol=1e-6)
    np.testing.assert_allclose(flipped.dropna(), -1.0, atol=1e-6)


def test_enrichr_helpers_parse_the_service_responses(monkeypatch, tmp_path):
    import io
    import json
    import urllib.request

    def fake_urlopen(url, timeout=None):
        if "datasetStatistics" in url:
            body = {
                "statistics": [{"libraryName": "B_lib", "numTerms": 2}, {"libraryName": "A_lib"}]
            }
            return io.BytesIO(json.dumps(body).encode())
        assert "libraryName=A_lib" in url
        return io.BytesIO(b"set_1\t\tGENE_0\tGENE_1\n")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert list(lvi.pp.list_enrichr_libraries()["libraryName"]) == ["A_lib", "B_lib"]
    path = lvi.pp.download_enrichr_library("A_lib", tmp_path / "sets" / "a.gmt")
    assert lvi.pp.read_gmt(path) == {"set_1": ["GENE_0", "GENE_1"]}


def test_steady_state_agreement_separates_forward_from_reversed(adata):
    adata.layers["backwards"] = -adata.layers["true_velocity"]
    forward = lvi.metrics.steady_state_agreement(adata, velocity="true_velocity")
    backward = lvi.metrics.steady_state_agreement(adata, velocity="backwards")
    assert list(forward.index) == list(adata.obs_names)
    assert forward.median() > 0.7 and backward.median() < -0.7


def test_neighbor_graph_is_exact_and_usable_by_knn_indices(adata):
    rng = np.random.default_rng(0)
    adata.obsm["X_pca"] = rng.normal(size=(adata.n_obs, 5)).astype(np.float32)
    lvi.pp.neighbor_graph(adata, n_neighbors=16)
    distances, linked = adata.obsp["distances"], adata.obsp["connectivities"]
    assert (np.diff(distances.indptr) == 15).all()  # 15 neighbours each, the cell itself excluded
    assert (linked != linked.T).nnz == 0 and linked.diagonal().sum() == 0
    lvi.pp.knn_indices(adata, k=10)
    x = adata.obsm["X_pca"]
    brute = np.argsort(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1), axis=1)[:, 1:11]
    np.testing.assert_array_equal(adata.obsm["knn_indices"], brute)


def test_preprocess_with_batch_key_keeps_graph_and_training_within_batch():
    import anndata as ad

    source = lvi.datasets.simulate(n_cells=120, n_genes=60, n_programs=4)
    rng = np.random.default_rng(3)
    raw = ad.AnnData(
        X=np.zeros(source.shape, dtype=np.float32),
        obs=source.obs.copy(),
        var=source.var.copy(),
        layers={
            "unspliced": sp.csr_matrix(rng.poisson(10 * source.layers["Mu"]).astype(np.float32)),
            "spliced": sp.csr_matrix(rng.poisson(10 * source.layers["Ms"]).astype(np.float32)),
        },
    )
    # Two normal replicate batches plus one tiny 5-cell batch to exercise allow_pad.
    batches = np.array(["b0"] * 60 + ["b1"] * 55 + ["tiny"] * 5)
    raw.obs["batch"] = batches
    gene_sets = {
        f"set_{p}": list(source.var_names[source.varm["mask"][:, p] == 1]) for p in range(4)
    }

    lvi.pp.preprocess(
        raw, gene_sets, n_top_genes=60, n_pcs=8, n_neighbors=15, k=10, batch_key="batch"
    )
    # Zero cross-batch edges in connectivities, distances, and knn_indices.
    rows, cols = raw.obsp["connectivities"].nonzero()
    assert (batches[rows] == batches[cols]).all()
    rows_d, cols_d = raw.obsp["distances"].nonzero()
    assert (batches[rows_d] == batches[cols_d]).all()
    nb = raw.obsm["knn_indices"]
    assert nb.shape == (120, 10)
    assert (batches[nb] == batches[:, None]).all()

    q = lvi.pp.splicing_signal_quality(raw, batch_key="batch")
    assert q.shape == (raw.n_vars,) and (q >= 0).all() and (q <= 1).all()

    model = lvi.LineageVI(raw, n_hidden=16, batch_key="batch", device="cpu")
    model.fit(epochs_vae=2, epochs_velocity=2)
    assert np.isfinite(model.get_outputs()["velocity"]).all()
    with pytest.raises(KeyError, match="missing_batch"):
        lvi.LineageVI(raw, batch_key="missing_batch")


def test_pseudotime_recovers_roots_terminals_and_ordering(adata, trained):
    """Native Hodge pseudotime orders true trajectories, flips on reversed flow, and flags nulls."""
    from scipy.stats import spearmanr

    # Gene space with known analytic velocity
    res = lvi.tl.pseudotime(
        adata, space="gene", velocity_key="true_velocity", n_neighbors=15, copy_transitions=True
    )
    assert list(res.columns) == ["lineagevi_pseudotime", "root_prob", "terminal_prob"]
    assert res["lineagevi_pseudotime"].between(0.0, 1.0).all()
    assert res["root_prob"].between(0.0, 1.0).all()
    assert res["terminal_prob"].between(0.0, 1.0).all()
    assert spearmanr(res["lineagevi_pseudotime"], adata.obs["time"]).statistic > 0.9
    assert (
        res.loc[adata.obs["stage"] == "early", "root_prob"].mean()
        > res.loc[adata.obs["stage"] == "end", "root_prob"].mean()
    )
    assert (
        res.loc[adata.obs["stage"] == "end", "terminal_prob"].mean()
        > res.loc[adata.obs["stage"] == "early", "terminal_prob"].mean()
    )
    meta = adata.uns["lineagevi_pseudotime"]
    assert meta["gradient_fraction"] > 0.7
    assert meta["n_components"] == 1
    assert len(meta["root_cells"]) > 0 and len(meta["terminal_cells"]) > 0

    # Transition matrices are row-stochastic
    for obsp_key in ("velocity_transitions", "velocity_transitions_backward"):
        t_mat = adata.obsp[obsp_key]
        np.testing.assert_allclose(np.asarray(t_mat.sum(axis=1)).ravel(), 1.0, atol=1e-6)

    # Reversing velocity flips pseudotime and swaps root/terminal enrichment
    adata.layers["rev_velocity"] = -adata.layers["true_velocity"]
    rev = lvi.tl.pseudotime(adata, space="gene", velocity_key="rev_velocity", n_neighbors=15)
    assert spearmanr(rev["lineagevi_pseudotime"], adata.obs["time"]).statistic < -0.9
    assert (
        rev.loc[adata.obs["stage"] == "end", "root_prob"].mean()
        > rev.loc[adata.obs["stage"] == "early", "root_prob"].mean()
    )

    # Random incoherent velocities produce a much lower Hodge gradient fraction
    rng = np.random.default_rng(42)
    adata.layers["noise_velocity"] = rng.normal(size=adata.shape).astype(np.float32)
    lvi.tl.pseudotime(adata, space="gene", velocity_key="noise_velocity", n_neighbors=15)
    assert adata.uns["lineagevi_pseudotime"]["gradient_fraction"] < 0.35

    # Default program-space call on trained model plugs directly into pl.program_trends
    import matplotlib

    matplotlib.use("Agg")
    prog_res = lvi.tl.pseudotime(trained.adata, n_neighbors=15)
    assert np.isfinite(prog_res["lineagevi_pseudotime"]).all()
    axes = lvi.pl.program_trends(trained.adata, ["program_0"])
    assert axes.shape == (2, 1)


def test_pseudotime_handles_branching_disconnected_components_and_root_overrides():
    """Handles a Y-branch + disconnected island, DPT mode, pinned roots, and bad arguments."""
    import anndata as ad
    from scipy.stats import spearmanr

    rng = np.random.default_rng(7)
    # Stem (t in [0, 1]) splitting into branch A (+y) and branch B (-y) for t in [1, 2], plus island
    t_stem = np.linspace(0.0, 1.0, 50)
    t_a = np.linspace(1.05, 2.0, 45)
    t_b = np.linspace(1.05, 2.0, 45)
    x_stem = np.column_stack([t_stem, np.zeros_like(t_stem)])
    x_a = np.column_stack([t_a, t_a - 1.0])
    x_b = np.column_stack([t_b, -(t_b - 1.0)])
    x_isl = np.column_stack([np.full(15, 20.0), np.linspace(0.0, 0.5, 15)])
    x = np.vstack([x_stem, x_a, x_b, x_isl]) + rng.normal(scale=0.015, size=(155, 2))
    v = np.vstack(
        [
            np.tile([1.0, 0.0], (50, 1)),
            np.tile([1.0, 1.0], (45, 1)),
            np.tile([1.0, -1.0], (45, 1)),
            np.tile([0.0, 1.0], (15, 1)),
        ]
    )
    t_true = np.concatenate([t_stem, t_a, t_b])
    groups = ["root"] * 10 + ["stem"] * 40 + ["branch_a"] * 45 + ["branch_b"] * 45 + ["island"] * 15
    toy = ad.AnnData(
        X=np.zeros((155, 4), dtype=np.float32),
        obs=pd.DataFrame({"group": groups}, index=[f"c{i}" for i in range(155)]),
    )
    toy.obsm["X_lineagevi"] = x.astype(np.float32)
    toy.obsm["velocity_gp"] = v.astype(np.float32)

    hodge = lvi.tl.pseudotime(toy, n_neighbors=12)
    assert toy.uns["lineagevi_pseudotime"]["n_components"] == 2
    assert spearmanr(hodge["lineagevi_pseudotime"].to_numpy()[:140], t_true).statistic > 0.95

    pinned_grp = lvi.tl.pseudotime(toy, n_neighbors=12, root_groupby="group", root_group="root")
    assert spearmanr(pinned_grp["lineagevi_pseudotime"].to_numpy()[:140], t_true).statistic > 0.95

    pinned_cells = lvi.tl.pseudotime(toy, n_neighbors=12, root_cells=["c0", "c1", "c2"])
    assert spearmanr(pinned_cells["lineagevi_pseudotime"].to_numpy()[:140], t_true).statistic > 0.95

    with pytest.raises(ValueError, match="space"):
        lvi.tl.pseudotime(toy, space="bad")
    with pytest.raises(ValueError, match="not both"):
        lvi.tl.pseudotime(toy, root_cells=[0], root_groupby="group", root_group="root")
    with pytest.raises(KeyError, match="Unknown root cell"):
        lvi.tl.pseudotime(toy, root_cells=["missing_cell"])
    with pytest.raises(IndexError, match="out of range"):
        lvi.tl.pseudotime(toy, root_cells=[999])


def test_unannotated_orphan_factors_preserve_hvgs_and_block_diagonal_mask():
    """n_unannotated > 0 keeps orphan HVGs with block-diagonal SVD-signed residual factors."""
    import anndata as ad

    source = lvi.datasets.simulate(n_cells=200, n_genes=80, n_programs=4, seed=3)
    rng = np.random.default_rng(3)
    raw = ad.AnnData(
        X=np.zeros(source.shape, dtype=np.float32),
        obs=source.obs.copy(),
        var=source.var.copy(),
        layers={
            "unspliced": sp.csr_matrix(rng.poisson(10 * source.layers["Mu"]).astype(np.float32)),
            "spliced": sp.csr_matrix(rng.poisson(10 * source.layers["Ms"]).astype(np.float32)),
        },
    )
    # Sparse GMT covering only 2 of the 4 programs (40 of 80 genes)
    sparse_sets = {
        f"set_{p}": list(source.var_names[source.varm["mask"][:, p] == 1]) for p in range(2)
    }
    lvi.pp.preprocess(
        raw,
        sparse_sets,
        n_top_genes=70,
        min_shared_counts=1,
        min_genes_per_program=10,
        n_unannotated=4,
        n_pcs=10,
        n_neighbors=15,
        k=10,
    )
    n_ann = raw.uns["n_annotated_programs"]
    mask = np.asarray(raw.varm["mask"])
    assert n_ann == 2
    assert mask.shape[1] == 6  # 2 annotated + 4 unannotated
    assert raw.uns["terms"][-4:] == [f"unannotated_{i}" for i in range(4)]
    # Strictly block-diagonal: no gene belongs to both an annotated and an unannotated program
    ann_genes = mask[:, :n_ann].sum(axis=1) > 0
    unann_genes = mask[:, n_ann:].sum(axis=1) > 0
    assert unann_genes.sum() > 0
    assert not np.any(ann_genes & unann_genes)

    model = lvi.LineageVI(raw, n_hidden=16, device="cpu", seed=0)
    # Trailing SVD columns should carry distinct sign vectors rather than identical copies
    unann_signs = model.decoder_signs[unann_genes, n_ann:]
    assert not np.allclose(unann_signs[:, 0], unann_signs[:, 1])
    model.fit(epochs_vae=5, epochs_velocity=5)
    model.annotate()
    assert np.isfinite(raw.obsm["velocity_gp"]).all()


def test_metabolic_labeling_mode_end_to_end(tmp_path):
    """Metabolic-labelling mode trains on Mn/Mt without double-counting, fits pulse ODE,
    recovers velocity direction, preserves exact program contributions, and round-trips save/load.
    """
    import anndata as ad
    from scipy.stats import spearmanr

    sim = lvi.datasets.simulate_labeling(n_cells=320, n_genes=60, n_programs=4, noise=0.01, seed=1)
    model = lvi.LineageVI(
        sim,
        mode="labeling",
        labeling_time_key="labeling_time",
        n_hidden=32,
        device="cpu",
        seed=0,
    )
    model.fit(epochs_vae=30, epochs_velocity=40, batch_size=64, seed=0)
    model.annotate()

    # Velocity direction should strongly agree with ground-truth dr/dt
    v_pred = sim.layers["velocity"]
    v_true = sim.layers["true_velocity"]
    cos = (v_pred * v_true).sum(1) / (
        np.linalg.norm(v_pred, axis=1) * np.linalg.norm(v_true, axis=1) + 1e-12
    )
    assert float(np.median(cos)) > 0.7
    assert np.allclose(sim.layers["velocity_u"], 0.0)

    # Exact additive gene contributions hold in both pinv and jvp modes
    contrib = model.program_contributions("program_0")
    assert np.isclose(
        contrib["contribution"].sum(), sim.obsm["velocity_gp"][:, 0].mean(), atol=1e-4
    )

    # Native pseudotime auto-detects Mt in gene space and orders latent time
    pt_gene = lvi.tl.pseudotime(sim, space="gene", n_neighbors=15)
    assert sim.uns["lineagevi_pseudotime"]["state_key"] == "Mt"
    assert spearmanr(pt_gene["lineagevi_pseudotime"], sim.obs["time"]).statistic > 0.85

    # Save/load round-trip reproduces identical outputs
    ckpt = tmp_path / "labeling_model.pt"
    model.save(ckpt)
    loaded = lvi.LineageVI.load(ckpt, sim, device="cpu")
    assert np.allclose(loaded.get_outputs()["velocity"], v_pred, atol=1e-5)

    # Also test raw-count labeling preprocessing pipeline (`new`/`total` -> `Mn`/`Mt`)
    rng = np.random.default_rng(2)
    raw = ad.AnnData(
        X=np.zeros(sim.shape, dtype=np.float32),
        obs=sim.obs.copy(),
        var=sim.var.copy(),
        layers={
            "new": sp.csr_matrix(rng.poisson(12 * sim.layers["Mn"]).astype(np.float32)),
            "total": sp.csr_matrix(rng.poisson(12 * sim.layers["Mt"]).astype(np.float32)),
        },
    )
    gene_sets = {f"set_{p}": list(sim.var_names[sim.varm["mask"][:, p] == 1]) for p in range(4)}
    lvi.pp.preprocess(
        raw,
        gene_sets,
        mode="labeling",
        n_top_genes=60,
        min_shared_counts=1,
        min_genes_per_program=8,
        n_pcs=10,
        n_neighbors=15,
        k=10,
    )
    assert "Mn" in raw.layers and "Mt" in raw.layers
    m2 = lvi.LineageVI(raw, mode="labeling", n_hidden=16, device="cpu")
    m2.fit(epochs_vae=3, epochs_velocity=3)
    assert np.isfinite(m2.get_outputs()["velocity"]).all()


def test_pseudotime_cycle_and_backflow_diagnostics():
    """wrap_fraction and backflow_fraction separate directed cycles from trees."""
    import anndata as ad

    # Linear trajectory (tree)
    t = np.linspace(0.0, 2.0, 120)
    x_lin = np.column_stack([t, np.zeros_like(t)])
    v_lin = np.tile([1.0, 0.0], (120, 1))
    ad_lin = ad.AnnData(X=np.zeros((120, 2), dtype=np.float32))
    ad_lin.obsm["X_lineagevi"] = x_lin.astype(np.float32)
    ad_lin.obsm["velocity_gp"] = v_lin.astype(np.float32)
    lvi.tl.pseudotime(ad_lin, n_neighbors=12)
    meta_lin = ad_lin.uns["lineagevi_pseudotime"]
    assert meta_lin["wrap_fraction"] < 0.01
    assert meta_lin["backflow_fraction"] < 0.05

    # Closed 2D unit circle with tangential counterclockwise velocity
    theta = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    x_cyc = np.column_stack([np.cos(theta), np.sin(theta)])
    v_cyc = np.column_stack([-np.sin(theta), np.cos(theta)])
    ad_cyc = ad.AnnData(X=np.zeros((160, 2), dtype=np.float32))
    ad_cyc.obsm["X_lineagevi"] = x_cyc.astype(np.float32)
    ad_cyc.obsm["velocity_gp"] = v_cyc.astype(np.float32)
    lvi.tl.pseudotime(ad_cyc, n_neighbors=12)
    meta_cyc = ad_cyc.uns["lineagevi_pseudotime"]
    assert meta_cyc["wrap_fraction"] > meta_lin["wrap_fraction"] + 0.02
    assert meta_cyc["gradient_fraction"] < 0.5


def test_builtin_gene_sets_load_offline_and_drive_default_preprocess(tmp_path):
    """Bundled offline panels load without network and drive default pp.preprocess."""
    import anndata as ad

    names = lvi.pp.list_builtin_gene_sets()
    assert names == ["reactome", "hallmark", "go_bp"]

    reactome = lvi.pp.load_builtin_gene_sets("reactome")
    hallmark = lvi.pp.load_builtin_gene_sets("hallmark")
    go_bp = lvi.pp.load_builtin_gene_sets("go_bp")
    assert len(hallmark) == 50
    assert len(reactome) > 500
    assert len(go_bp) > 1000
    assert all(len(v) > 0 for v in hallmark.values())

    with pytest.raises(ValueError, match="Unknown built-in gene set"):
        lvi.pp.load_builtin_gene_sets("does_not_exist")

    # End-to-end default `lvi.pp.preprocess(raw)` with zero GMT argument uses bundled "reactome".
    picked_genes = sorted({g for genes in list(reactome.values())[:10] for g in genes})[:80]
    rng = np.random.default_rng(11)
    n_cells, n_genes = 160, len(picked_genes)
    u = rng.poisson(6.0, size=(n_cells, n_genes)).astype(np.float32) + 1.0
    s = rng.poisson(10.0, size=(n_cells, n_genes)).astype(np.float32) + 1.0
    raw = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32),
        var=pd.DataFrame(index=picked_genes),
        layers={"unspliced": sp.csr_matrix(u), "spliced": sp.csr_matrix(s)},
    )
    # Default gene_sets="reactome" works completely offline
    lvi.pp.preprocess(
        raw,
        n_top_genes=n_genes,
        min_shared_counts=1,
        min_genes_per_program=5,
        n_pcs=8,
        n_neighbors=12,
        k=8,
    )
    assert len(raw.uns["terms"]) >= 1
    assert raw.varm["mask"].shape == (raw.n_vars, len(raw.uns["terms"]))
    assert "Mu" in raw.layers and "Ms" in raw.layers

    # Named built-in panel ("go_bp") also resolves cleanly on mouse-case symbols
    raw_mouse = ad.AnnData(
        X=np.zeros((n_cells, n_genes), dtype=np.float32),
        var=pd.DataFrame(index=[g.capitalize() for g in picked_genes]),
        layers={"unspliced": sp.csr_matrix(u), "spliced": sp.csr_matrix(s)},
    )
    lvi.pp.add_gene_programs(raw_mouse, "go_bp", min_genes=5)
    assert len(raw_mouse.uns["terms"]) >= 1

    # Passing a Path object always reads the local file rather than a built-in alias
    local_gmt = tmp_path / "hallmark"
    local_gmt.write_text("CUSTOM_PROG\t\t" + "\t".join(picked_genes[:15]) + "\n")
    raw_local = ad.AnnData(
        X=np.zeros((20, n_genes), dtype=np.float32),
        var=pd.DataFrame(index=picked_genes),
    )
    lvi.pp.add_gene_programs(raw_local, local_gmt, min_genes=5)
    assert raw_local.uns["terms"] == ["CUSTOM_PROG"]


def test_fit_residual_programs_orthogonality_scale_and_auto():
    """Two-stage orthogonal residual GPs have zero leakage, matched scale, and auto-r."""
    ad = lvi.datasets.simulate(n_cells=320, n_genes=80, n_programs=6, seed=0)
    # Drop the last 2 programs from the mask so real structured residual variance exists
    ad.varm["mask"] = ad.varm["mask"][:, :4].copy()
    ad.uns["terms"] = list(ad.uns["terms"][:4])
    model = lvi.LineageVI(ad, n_hidden=24, seed=0, device="cpu")
    model.fit(epochs_vae=15, epochs_velocity=15, seed=0)
    model.annotate()
    x_ann_before = ad.obsm["X_lineagevi"].copy()
    v_ann_before = ad.obsm["velocity_gp"].copy()

    with pytest.raises(RuntimeError, match="fit_residual_programs"):
        model.residual_summary()
    with pytest.raises(ValueError, match="n_residual"):
        model.fit_residual_programs("bad")

    # 1. Fixed n_residual=3
    res1 = model.fit_residual_programs(n_residual=3, steps=120, seed=0)
    assert res1["n_residual"] == 3
    assert res1["n_residual_mode"] == "fixed"
    assert res1["max_orth_err"] < 1e-5
    assert res1["r2_after"] > res1["r2_before"]
    assert res1["latent"].shape == (320, 3)
    assert res1["velocity_gp"].shape == (320, 3)
    assert res1["loadings"].shape == (80, 3)
    # Annotated outputs must remain untouched
    np.testing.assert_array_equal(ad.obsm["X_lineagevi"], x_ann_before)
    np.testing.assert_array_equal(ad.obsm["velocity_gp"], v_ann_before)
    assert ad.obsm["X_lineagevi_full"].shape == (320, 7)
    assert ad.obsm["velocity_gp_full"].shape == (320, 7)
    assert ad.varm["residual_loadings"].shape == (80, 3)
    assert "residual_programs" in ad.uns
    # Latent scale matches Z_ann median std
    target_std = max(float(np.median(np.std(x_ann_before, axis=0))), 0.25)
    np.testing.assert_allclose(res1["latent"].std(axis=0), target_std, rtol=1e-2)
    # Deterministic with same seed
    res2 = model.fit_residual_programs(n_residual=3, steps=120, seed=0, annotate=False)
    np.testing.assert_allclose(res1["latent"], res2["latent"], atol=1e-5)
    np.testing.assert_allclose(res1["loadings"], res2["loadings"], atol=1e-5)
    # Helper tables
    w_df = model.residual_weights()
    assert w_df.shape == (80, 3)
    s_df = model.residual_summary(n_top_genes=5)
    assert list(s_df.index) == ["residual_0", "residual_1", "residual_2"]
    assert {"variance_explained", "velocity_coherence", "top_pos_genes", "top_neg_genes"} <= set(
        s_df.columns
    )

    # 2. Automatic parallel-analysis selection ('auto')
    res_auto = model.fit_residual_programs("auto", max_residual=6, steps=80, seed=0)
    assert res_auto["n_residual_mode"] == "auto"
    assert 1 <= res_auto["n_residual"] <= 6
    assert res_auto["sigma_null"] is not None and res_auto["sigma_null"] > 0
    assert res_auto["max_orth_err"] < 1e-5

    # 3. Zero residual programs edge case
    res_zero = model.fit_residual_programs(0)
    assert res_zero["n_residual"] == 0
    assert res_zero["latent"].shape == (320, 0)
    assert len(model.residual_summary()) == 0


def test_fit_residual_programs_labeling_mode():
    """fit_residual_programs works seamlessly with mode='labeling' (Mn/Mt)."""
    ad = lvi.datasets.simulate(n_cells=200, n_genes=60, n_programs=4, seed=2)
    ad.layers["Mn"] = ad.layers["Mu"].copy()
    ad.layers["Mt"] = (ad.layers["Mu"] + ad.layers["Ms"]).copy()
    ad.varm["mask"] = ad.varm["mask"][:, :2].copy()
    ad.uns["terms"] = list(ad.uns["terms"][:2])
    model = lvi.LineageVI(ad, mode="labeling", n_hidden=16, seed=0, device="cpu")
    model.fit(epochs_vae=10, epochs_velocity=10, seed=0)
    res = model.fit_residual_programs(n_residual=2, steps=80, seed=0)
    assert res["n_residual"] == 2
    assert res["max_orth_err"] < 1e-5
    assert np.isfinite(res["velocity_gp"]).all()
