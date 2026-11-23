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
    with pytest.raises(KeyError, match="Unknown programs"):
        lvi.pl.program_trends(trained.adata, "nope", "time")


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


def test_moments_average_over_graph_neighbours(adata):
    small = adata[:3].copy()
    small.layers["unspliced"] = np.array([[3.0], [6.0], [9.0]]) * np.ones((3, small.n_vars))
    small.layers["spliced"] = small.layers["unspliced"] * 2
    small.obsp["connectivities"] = sp.csr_matrix(np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.0]]))
    lvi.pp.moments(small)
    assert small.layers["Mu"][:, 0].tolist() == [4.5, 4.5, 9.0]  # cells 0, 1 pooled; cell 2 alone
    assert small.layers["Ms"][:, 0].tolist() == [9.0, 9.0, 18.0]
