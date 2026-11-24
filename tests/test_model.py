import numpy as np
import pytest
import torch

import lineagevi as lvi
from lineagevi.module import MaskedLinearDecoder, neighbor_cosine_loss

from .conftest import FAST


@pytest.mark.parametrize("positive", [True, False])
def test_masked_decoder_ignores_weights_outside_mask(positive):
    mask = torch.tensor([[1, 0], [0, 1], [1, 1]])
    decoder = MaskedLinearDecoder(mask, positive=positive)
    z = torch.randn(4, 2)
    before = decoder(z)
    with torch.no_grad():
        decoder.linear.weight[0, 1] = 100.0  # gene 0 is not in program 1
    assert torch.equal(decoder(z), before)


def test_neighbor_cosine_loss_is_zero_when_pointing_at_a_neighbor():
    x = torch.zeros(1, 3)
    neighbors = torch.tensor([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]])
    assert neighbor_cosine_loss(torch.tensor([[0.0, 2.0, 0.0]]), x, neighbors).item() == 0
    assert neighbor_cosine_loss(torch.tensor([[0.0, -2.0, 0.0]]), x, neighbors).item() == 1


def test_velocity_obeys_the_kinetic_equations(trained):
    adata, out = trained.adata, trained.get_outputs()
    u, s = adata.layers["Mu"], adata.layers["Ms"]
    assert (out["alpha"] > 0).all() and (out["beta"] > 0).all() and (out["gamma"] > 0).all()
    np.testing.assert_allclose(out["velocity_u"], out["alpha"] - out["beta"] * u, atol=1e-5)
    np.testing.assert_allclose(out["velocity"], out["beta"] * u - out["gamma"] * s, atol=1e-5)


def test_program_velocity_is_projection_onto_decoder_weights(trained):
    out = trained.get_outputs()
    weights = trained.program_weights().to_numpy()
    total = (out["velocity_u"] + out["velocity"]) / trained.gene_scale  # programs see scaled genes
    np.testing.assert_allclose(out["velocity_gp"], total @ weights, rtol=1e-4, atol=1e-4)
    assert (weights[trained.adata.varm["mask"] == 0] == 0).all()


def test_training_reduces_both_losses(trained):
    history = trained.history
    for regime in ("vae", "velocity"):
        loss = history.loc[history["regime"] == regime, "loss"].to_numpy()
        assert loss[-1] < loss[0]
    assert {"val_loss", "reconstruction", "kl", "gene_loss"} <= set(trained.history.columns)


def test_velocity_regime_leaves_the_vae_untouched(adata):
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    model.fit(**FAST | {"epochs_velocity": 0})
    latent = model.get_outputs()["latent"]
    model.fit(**FAST | {"epochs_vae": 0})
    np.testing.assert_array_equal(model.get_outputs()["latent"], latent)
    assert list(model.history["regime"].unique()) == ["vae", "velocity"]


def test_training_is_reproducible(adata):
    def run():
        model = lvi.LineageVI(adata, n_hidden=32, seed=1, device="cpu")
        model.fit(**FAST, seed=1)
        return model.get_outputs()["velocity"]

    np.testing.assert_array_equal(run(), run())


def test_outputs_are_deterministic_unless_sampled(trained):
    a, b = trained.get_outputs(), trained.get_outputs()
    np.testing.assert_array_equal(a["velocity"], b["velocity"])
    sampled = trained.get_outputs(n_samples=3, seed=0)
    assert sampled["velocity"].shape == a["velocity"].shape
    assert not np.allclose(sampled["velocity"], a["velocity"])
    np.testing.assert_array_equal(sampled["latent"], a["latent"])


def test_annotate_and_program_adata(trained):
    adata = trained.adata
    assert adata.layers["velocity"].shape == adata.shape
    assert adata.obsm["X_lineagevi"].shape == (adata.n_obs, 6)
    programs = trained.to_program_adata()
    assert programs.shape == (adata.n_obs, 6)
    assert list(programs.var_names) == adata.uns["terms"]
    np.testing.assert_array_equal(programs.layers["velocity"], adata.obsm["velocity_gp"])


def test_save_and_load_roundtrip(trained, tmp_path):
    trained.save(tmp_path / "model.pt")
    loaded = lvi.LineageVI.load(tmp_path / "model.pt", trained.adata, device="cpu")
    np.testing.assert_array_equal(
        loaded.get_outputs()["velocity"], trained.get_outputs()["velocity"]
    )
    assert len(loaded.history) == len(trained.history)
    with pytest.raises(ValueError, match="var_names"):
        lvi.LineageVI.load(tmp_path / "model.pt", trained.adata[:, ::-1].copy())


def test_missing_inputs_give_clear_errors(adata):
    del adata.obsm["knn_indices"]
    with pytest.raises(KeyError, match="knn_indices"):
        lvi.LineageVI(adata)


def test_too_many_neighbors_requested(adata):
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    with pytest.raises(ValueError, match="n_neighbors"):
        model.fit(**FAST, n_neighbors=50)


def test_rate_decoder_starts_at_the_steady_state_model(adata):
    _, _, slope = lvi.model.steady_state_rates(adata.layers["Mu"], adata.layers["Ms"])

    # Default: every gene is degraded at rate one, splicing carries the steady-state ratio.
    # The output weights are not shrunk here, so compare the typical cell.
    out = lvi.LineageVI(adata, n_hidden=32, device="cpu").get_outputs()
    np.testing.assert_allclose(out["gamma"], 1.0, rtol=1e-5)
    ratio = np.median(out["beta"], axis=0) * slope
    assert abs(np.median(ratio) - 1.0) < 0.1 and (np.abs(ratio - 1.0) < 1.0).all()

    # Classic convention: every gene is spliced at rate one.
    classic = lvi.LineageVI(adata, n_hidden=32, rate_init="steady_state", device="cpu")
    out = classic.get_outputs()
    np.testing.assert_allclose(out["beta"], 1.0, atol=0.2)
    np.testing.assert_allclose(out["gamma"][0], slope, rtol=1e-4)

    constant = lvi.LineageVI(adata, n_hidden=32, rate_init="constant", device="cpu")
    assert abs(np.median(constant.get_outputs()["beta"]) - np.log(2)) < 0.1
    with pytest.raises(ValueError, match="rate_init"):
        lvi.LineageVI(adata, rate_init="random")


def test_degradation_is_shared_between_cells_by_default(adata):
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    before = model.get_outputs()["gamma"]
    model.fit(**FAST)
    out = model.get_outputs()
    assert out["gamma"].shape == adata.shape
    np.testing.assert_array_equal(out["gamma"], np.broadcast_to(out["gamma"][0], adata.shape))
    assert not np.allclose(out["gamma"], before)  # the shared rate is trained
    assert out["beta"].std(axis=0).max() > 0  # splicing stays specific to each cell
    assert out["alpha"].std(axis=0).max() > 0


def test_degradation_can_be_cell_specific(adata, tmp_path):
    model = lvi.LineageVI(adata, n_hidden=32, degradation="cell", device="cpu")
    model.fit(**FAST)
    out = model.get_outputs()
    assert out["gamma"].std(axis=0).max() > 0
    model.save(tmp_path / "cell.pt")
    loaded = lvi.LineageVI.load(tmp_path / "cell.pt", adata, device="cpu")
    np.testing.assert_array_equal(loaded.get_outputs()["velocity"], out["velocity"])
    with pytest.raises(ValueError, match="degradation"):
        lvi.LineageVI(adata, degradation="program")


def test_checkpoints_from_before_the_degradation_option_still_load(adata, tmp_path):
    """Up to version 0.8 every model had cell-specific degradation and did not record it."""
    model = lvi.LineageVI(
        adata, n_hidden=32, degradation="cell", rate_init="steady_state", device="cpu"
    )
    model.save(tmp_path / "old.pt")
    checkpoint = torch.load(tmp_path / "old.pt", weights_only=True)
    del checkpoint["hparams"]["degradation"]
    torch.save(checkpoint, tmp_path / "old.pt")
    loaded = lvi.LineageVI.load(tmp_path / "old.pt", adata, device="cpu")
    np.testing.assert_array_equal(loaded.get_outputs()["velocity"], model.get_outputs()["velocity"])


def test_direction_is_right_when_every_gene_is_induced():
    """Regression test: with a constant initialisation this trajectory is learned backwards."""
    adata = lvi.datasets.simulate(n_cells=400, induced_fraction=1.0)
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    model.fit(epochs_vae=60, epochs_velocity=60)
    model.annotate()
    transitions = [("early", "mid"), ("mid", "late"), ("late", "end")]
    scores = lvi.metrics.cross_boundary_correctness(adata, "stage", transitions)
    assert (scores["score"] > 0.5).all()


def test_fit_documents_the_same_defaults_as_the_training_loop():
    import inspect

    from lineagevi import training

    def defaults(function):
        signature = inspect.signature(function)
        return {
            name: p.default for name, p in signature.parameters.items() if p.default is not p.empty
        }

    assert defaults(lvi.LineageVI.fit) == defaults(training.fit)


def test_free_decoder_is_oriented_towards_higher_expression(adata):
    trained = lvi.LineageVI(adata, n_hidden=32, positive_decoder=False, device="cpu")
    trained.fit(**FAST)
    weights = trained.program_weights()
    assert (weights.sum(axis=0) >= 0).all()
    programs = trained.to_program_adata()
    assert programs.var["sign_coherence"].between(0.5, 1.0).all()
    # with this orientation, activity follows the expression of the member genes
    # (allow one exception: a nearly inactive program has no meaningful direction)
    total = trained.adata.layers["Mu"] + trained.adata.layers["Ms"]
    masks = trained.adata.varm["mask"] == 1
    follows = [
        np.corrcoef(programs.X[:, p], total[:, masks[:, p]].mean(1))[0, 1] > 0
        for p in range(programs.n_vars)
    ]
    assert sum(follows) >= programs.n_vars - 1


def test_orienting_programs_does_not_change_the_model(adata):
    model = lvi.LineageVI(adata, n_hidden=32, positive_decoder=False, device="cpu")
    model.fit(**FAST)
    before = model.get_outputs()
    with torch.no_grad():  # undo the orientation of two programs by hand, then redo it
        flip = torch.ones(model.module.n_latent)
        flip[[1, 4]] = -1
        model.module.decoder.linear.weight.mul_(flip)
        model.module.encoder.mean.weight.mul_(flip[:, None])
        model.module.encoder.mean.bias.mul_(flip)
        model.module.rate_decoder.body[0].weight[:, : model.module.n_latent].mul_(flip)
    flipped = model.get_outputs()
    np.testing.assert_allclose(flipped["latent"], before["latent"] * flip.numpy(), atol=1e-5)
    np.testing.assert_allclose(flipped["velocity"], before["velocity"], atol=1e-4)
    np.testing.assert_allclose(flipped["reconstruction"], before["reconstruction"], atol=1e-4)

    signs = model.module.orient_programs()
    assert signs.tolist() == flip.tolist()
    after = model.get_outputs()
    for key in ("latent", "velocity", "velocity_gp", "reconstruction"):
        np.testing.assert_allclose(after[key], before[key], atol=1e-4)


def test_decoder_weights_are_non_negative_by_default(adata, tmp_path):
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    model.fit(**FAST)
    weights = model.program_weights().to_numpy()
    assert (weights >= 0).all() and (weights[adata.varm["mask"] == 0] == 0).all()
    assert (model.to_program_adata().var["sign_coherence"] == 1).all()
    model.save(tmp_path / "positive.pt")
    loaded = lvi.LineageVI.load(tmp_path / "positive.pt", adata, device="cpu")
    np.testing.assert_array_equal(
        loaded.get_outputs()["velocity_gp"], model.get_outputs()["velocity_gp"]
    )


def test_activity_follows_member_gene_expression(trained):
    """With non-negative weights a higher activity cannot lower any member gene."""
    programs = trained.to_program_adata()
    total = trained.adata.layers["Mu"] + trained.adata.layers["Ms"]
    masks = trained.adata.varm["mask"] == 1
    active = programs.X.std(0) > 0.05  # an inactive program has no direction to check
    assert active.sum() >= programs.n_vars - 1
    for p in np.flatnonzero(active):
        assert np.corrcoef(programs.X[:, p], total[:, masks[:, p]].mean(1))[0, 1] > 0


def test_autoencoder_sees_every_gene_on_the_same_scale(adata):
    rescaled = adata.copy()
    rescaled.layers["Mu"][:, 0] *= 50  # one gene on a much larger scale
    rescaled.layers["Ms"][:, 0] *= 50
    a = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    b = lvi.LineageVI(rescaled, n_hidden=32, device="cpu")
    total = adata.layers["Mu"] + adata.layers["Ms"]
    np.testing.assert_allclose(a.gene_scale, total.std(0), rtol=1e-5)
    assert b.gene_scale[0] == pytest.approx(50 * a.gene_scale[0], rel=1e-4)
    # the encoder input is identical, so the untrained models give the same latent state
    np.testing.assert_allclose(a.get_outputs()["latent"], b.get_outputs()["latent"], atol=1e-4)
    # reconstruction comes back in the units of the data
    ratio = b.get_outputs()["reconstruction"][:, 0] / a.get_outputs()["reconstruction"][:, 0]
    np.testing.assert_allclose(ratio, 50, rtol=1e-3)

    unscaled = lvi.LineageVI(adata, n_hidden=32, scale_genes=False, device="cpu")
    assert (unscaled.gene_scale == 1).all()


def test_diagnostics_report(trained):
    transitions = [("early", "mid"), ("mid", "late"), ("late", "end")]
    report = trained.diagnostics(cluster_key="stage", transitions=transitions)
    assert report["n_programs"] == 6 and 0 <= report["programs_in_use"] <= 6
    assert report["median_gene_r2"] <= 1 and 0 <= report["genes_r2_above_0.5"] <= 1
    assert -1 <= report["steady_state_agreement"] <= 1
    assert report["direction_min"] <= report["direction_mean"] <= 1
    assert {"val_reconstruction", "val_velocity_loss"} <= set(report.index)
    assert "direction_mean" not in trained.diagnostics().index


def test_program_contributions_add_up_to_program_velocity(trained):
    late = (trained.adata.obs["stage"] == "late").to_numpy()
    table = trained.program_contributions("program_2", groupby="stage", group="late")
    members = trained.adata.var_names[trained.adata.varm["mask"][:, 2] == 1]
    assert set(table.index) == set(members)
    expected = trained.get_outputs()["velocity_gp"][late, 2].mean()
    assert table["contribution"].sum() == pytest.approx(expected, rel=1e-3, abs=1e-4)
    assert table["share"].sum() == pytest.approx(1.0) and table["share"].is_monotonic_decreasing
    assert (table["weight"] >= 0).all()
