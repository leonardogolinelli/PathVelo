import numpy as np
import pytest
import torch

import lineagevi as lvi
from lineagevi.module import (
    MaskedLinearDecoder,
    splicing_directed_loss,
    splicing_directed_targets,
)

from .conftest import FAST


@pytest.mark.parametrize("positive", [True, False])
def test_masked_decoder_ignores_weights_outside_mask(positive):
    mask = torch.tensor([[1, 0], [0, 1], [1, 1]])
    signs = torch.tensor([[1, 1], [1, -1], [1, -1]])
    decoder = MaskedLinearDecoder(mask, positive=positive, signs=signs)
    z = torch.randn(4, 2)
    before = decoder(z)
    with torch.no_grad():
        decoder.linear.weight[0, 1] = 100.0  # gene 0 is not in program 1
    assert torch.equal(decoder(z), before)
    if positive:
        assert decoder.weight[1, 1] < 0 and decoder.weight[2, 0] > 0 and decoder.weight[2, 1] < 0


def test_splicing_directed_targets_are_antisymmetric_and_forward_on_cycle():
    t = np.linspace(0.0, 2 * np.pi, 120, endpoint=False)
    # Exact harmonic splicing cycle: ds/dt = u - s, u leads s by pi/4
    s = (2.0 + np.sin(t))[:, None].astype(np.float32)
    u = (2.0 + np.sin(t) + np.cos(t))[:, None].astype(np.float32)
    true_vs = np.cos(t)[:, None]
    idx = np.arange(len(t))
    neighbors = np.stack([(idx - 1) % len(t), (idx + 1) % len(t)], axis=1)
    du, ds = splicing_directed_targets(
        torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(neighbors)
    )
    assert du.shape == u.shape and ds.shape == s.shape
    assert (np.sign(ds.numpy().ravel()) == np.sign(true_vs.ravel())).mean() > 0.95


def test_splicing_directed_loss_is_zero_at_exact_target_without_reg():
    vu = torch.tensor([[1.0, -2.0]])
    vs = torch.tensor([[3.0, 4.0]])
    scale = torch.ones(2)
    beta = torch.ones_like(vs)
    gamma = torch.ones_like(vs)
    total, direction, reg = splicing_directed_loss(
        vu, vs, vu, vs, scale, scale, beta, gamma, rate_reg=0.0
    )
    assert total.item() == pytest.approx(0.0, abs=1e-6)
    assert direction.item() == pytest.approx(0.0, abs=1e-6)
    assert reg.item() == 0.0


def test_velocity_obeys_the_capture_calibrated_kinetic_equations(trained):
    adata, out = trained.adata, trained.get_outputs()
    u, s = adata.layers["Mu"], adata.layers["Ms"]
    c = trained.capture_ratio
    assert (out["alpha"] > 0).all() and (out["beta"] > 0).all() and (out["gamma"] > 0).all()
    np.testing.assert_allclose(out["velocity_u"], c * out["alpha"] - out["beta"] * u, atol=1e-5)
    np.testing.assert_allclose(out["velocity"], (out["beta"] / c) * u - out["gamma"] * s, atol=1e-5)


def test_program_velocity_is_projection_onto_decoder_weights(trained):
    out = trained.get_outputs()
    weights = trained.program_weights().to_numpy()
    proj = trained.module.program_projection_matrix().detach().cpu().numpy()
    total = (out["velocity_u"] + out["velocity"]) / trained.gene_scale  # programs see scaled genes
    np.testing.assert_allclose(out["velocity_gp"], total @ proj, rtol=1e-4, atol=1e-4)
    # Default projection is primal ridge pseudoinverse W (W^T W + lam I)^{-1}
    lam = trained._hparams["projection_ridge"]
    expected_proj = weights @ np.linalg.inv(weights.T @ weights + lam * np.eye(weights.shape[1]))
    np.testing.assert_allclose(proj, expected_proj, rtol=1e-4, atol=1e-4)
    assert (weights[trained.adata.varm["mask"] == 0] == 0).all()


@pytest.mark.parametrize("projection", ["pinv", "jvp", "dual"])
def test_program_projection_modes_and_overlapping_contributions(adata, projection, tmp_path):
    # Create overlapping gene programs to verify primal deconvolution and exact additivity.
    ov = adata.copy()
    mask = ov.varm["mask"].copy()
    mask[:15, 1] = 1  # program 1 overlaps program 0 on genes 0..14
    ov.varm["mask"] = mask
    model = lvi.LineageVI(ov, n_hidden=32, program_projection=projection, device="cpu")
    model.fit(**FAST)
    out = model.get_outputs()
    total = (out["velocity_u"] + out["velocity"]) / model.gene_scale
    if projection == "dual":
        np.testing.assert_allclose(
            out["velocity_gp"], total @ model.program_weights().to_numpy(), rtol=1e-4, atol=1e-4
        )
    elif projection == "jvp":
        # Verify JVP matches finite-difference directional derivative of the encoder mean
        # (allowing rare ReLU boundary crossings at finite step size eps).
        eps = 1e-4
        u = ov.layers["Mu"]
        s = ov.layers["Ms"]
        x = (u + s) / model.gene_scale
        x_p = torch.from_numpy((x + eps * total).astype(np.float32))
        x_m = torch.from_numpy((x - eps * total).astype(np.float32))
        with torch.no_grad():
            fd = (model.module.encoder(x_p)[0] - model.module.encoder(x_m)[0]).numpy() / (2 * eps)
        diff = np.abs(out["velocity_gp"] - fd)
        assert np.median(diff) < 1e-3 and (diff < 1e-2).mean() > 0.98

    late = (ov.obs["stage"] == "late").to_numpy()
    table = model.program_contributions("program_0", groupby="stage", group="late")
    expected = out["velocity_gp"][late, 0].mean()
    assert "member" in table.columns and table["member"].dtype == bool
    assert table["contribution"].sum() == pytest.approx(expected, rel=1e-3, abs=1e-4)
    assert table["share"].sum() == pytest.approx(1.0)
    if projection == "dual":
        assert table["member"].all()

    model.save(tmp_path / f"{projection}.pt")
    loaded = lvi.LineageVI.load(tmp_path / f"{projection}.pt", ov, device="cpu")
    np.testing.assert_allclose(loaded.get_outputs()["velocity_gp"], out["velocity_gp"], atol=1e-5)

    with pytest.raises(ValueError, match="program_projection"):
        lvi.LineageVI(ov, program_projection="diag")


def test_batch_key_absorbs_intron_capture_shift_between_replicates():
    # Two replicate batches with identical forward cycle dynamics, but batch 1 has 3x unspliced
    # capture efficiency. Pooling breaks calibration; batch_key restores >95% forward sign.
    t = np.linspace(0.0, 2 * np.pi, 400, endpoint=False)
    s0 = (2.0 + np.sin(t))[:, None].astype(np.float32)
    u0 = (2.0 + np.sin(t) + np.cos(t))[:, None].astype(np.float32)
    true_vs = np.concatenate([np.cos(t), np.cos(t)])
    u = np.concatenate([u0, 3.0 * u0], axis=0)
    s = np.concatenate([s0, s0], axis=0)
    n = len(t)
    idx = np.arange(n)
    nb0 = np.stack([(idx - 1) % n, (idx + 1) % n], axis=1)
    neighbors = np.concatenate([nb0, nb0 + n], axis=0)
    batch = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])

    _, ds_pooled = splicing_directed_targets(
        torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(neighbors)
    )
    _, ds_batched = splicing_directed_targets(
        torch.from_numpy(u),
        torch.from_numpy(s),
        torch.from_numpy(neighbors),
        batch=torch.from_numpy(batch),
    )
    acc_pooled = (np.sign(ds_pooled.numpy().ravel()) == np.sign(true_vs)).mean()
    acc_batched = (np.sign(ds_batched.numpy().ravel()) == np.sign(true_vs)).mean()
    assert acc_batched > 0.95
    assert acc_batched > acc_pooled + 0.15


def test_diffused_k_adapts_across_lineages_and_respects_batches():
    import scipy.sparse as sp

    # Two lineages with identical forward harmonic cycle, but lineage 1 has 4x higher u/s ratio
    # (mimicking different splicing/degradation rates across germ layers in a multi-organ atlas).
    t = np.linspace(0.0, 2 * np.pi, 120, endpoint=False)
    s0 = (2.0 + np.sin(t))[:, None].astype(np.float32)
    u0 = (2.0 + np.sin(t) + np.cos(t))[:, None].astype(np.float32)
    true_vs = np.concatenate([np.cos(t), np.cos(t)])
    u = np.concatenate([u0, 4.0 * u0], axis=0)
    s = np.concatenate([s0, s0], axis=0)
    n = len(t)
    idx = np.arange(n)
    # 30-NN graph within each lineage (matching pp.neighbor_graph default) so 50 random-walk
    # steps mix smoothly within each lineage while staying separated across the weak bridge.
    offsets = np.concatenate([np.arange(-15, 0), np.arange(1, 16)])
    nb0 = (idx[:, None] + offsets[None, :]) % n
    neighbors = np.concatenate([nb0, nb0 + n], axis=0)
    rows = np.repeat(np.arange(2 * n), len(offsets))
    cols = neighbors.ravel()
    # Add a weak 2-edge bridge between lineages (like a progenitor neck in an atlas).
    bridge_r = np.array([0, n])
    bridge_c = np.array([n, 0])
    graph = sp.csr_matrix(
        (
            np.ones(len(rows) + 2, dtype=np.float32),
            (np.concatenate([rows, bridge_r]), np.concatenate([cols, bridge_c])),
        ),
        shape=(2 * n, 2 * n),
    )

    _, ds_global = splicing_directed_targets(
        torch.from_numpy(u),
        torch.from_numpy(s),
        torch.from_numpy(neighbors),
        graph=graph,
        k_diffusion_steps=0,
    )
    _, ds_diff = splicing_directed_targets(
        torch.from_numpy(u),
        torch.from_numpy(s),
        torch.from_numpy(neighbors),
        graph=graph,
        k_diffusion_steps=50,
    )
    acc_global = (np.sign(ds_global.numpy().ravel()) == np.sign(true_vs)).mean()
    acc_diff = (np.sign(ds_diff.numpy().ravel()) == np.sign(true_vs)).mean()
    assert acc_diff > 0.95
    assert acc_diff > acc_global + 0.10

    # Even with cross-batch bridge edges in `graph`, passing `batch` isolates diffusion per batch.
    batch = np.concatenate([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
    _, ds_batch_diff = splicing_directed_targets(
        torch.from_numpy(u),
        torch.from_numpy(s),
        torch.from_numpy(neighbors),
        batch=torch.from_numpy(batch),
        graph=graph,
        k_diffusion_steps=50,
    )
    assert (np.sign(ds_batch_diff.numpy().ravel()) == np.sign(true_vs)).mean() > 0.95


def test_consensus_gate_suppresses_opposing_genes_and_validates_args():
    t = np.linspace(0.0, 2 * np.pi, 200, endpoint=False)
    s_fwd = (2.0 + np.sin(t))[:, None].astype(np.float32)
    u_fwd = (2.0 + np.sin(t) + np.cos(t))[:, None].astype(np.float32)
    # Opposing (reverse-phase) genes where u lags s instead of leading s.
    u_rev = (2.0 + np.sin(t) - np.cos(t))[:, None].astype(np.float32)
    # 8 forward genes + 5 strong reverse-kinetics genes + 2 rare-window forward genes.
    rare_mask = ((t >= 0.5) & (t <= 1.5))[:, None].astype(np.float32)
    u = np.concatenate(
        [
            np.repeat(u_fwd, 8, axis=1),
            np.repeat(u_rev, 5, axis=1),
            np.repeat(u_fwd * rare_mask, 2, axis=1),
        ],
        axis=1,
    )
    s = np.concatenate(
        [
            np.repeat(s_fwd, 8, axis=1),
            np.repeat(s_fwd, 5, axis=1),
            np.repeat(s_fwd * rare_mask, 2, axis=1),
        ],
        axis=1,
    )
    n = len(t)
    idx = np.arange(n)
    neighbors = np.stack([(idx - 1) % n, (idx + 1) % n], axis=1)
    true_vs = np.cos(t)

    _, ds_raw = splicing_directed_targets(
        torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(neighbors), consensus_gate=0.0
    )
    _, ds_gated = splicing_directed_targets(
        torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(neighbors), consensus_gate=0.1
    )
    # Forward-gene velocity should sharpen substantially once opposing genes are gated out.
    cos_raw = float((ds_raw.numpy()[:, :8].mean(1) * true_vs).mean())
    cos_gated = float((ds_gated.numpy()[:, :8].mean(1) * true_vs).mean())
    assert cos_gated > cos_raw * 1.5

    for bad in ({"k_diffusion_steps": -1}, {"k_diffusion_prior": -0.1}, {"consensus_gate": -0.1}):
        with pytest.raises(ValueError):
            splicing_directed_targets(
                torch.from_numpy(u), torch.from_numpy(s), torch.from_numpy(neighbors), **bad
            )


def test_training_reduces_both_losses(trained):
    history = trained.history
    for regime in ("vae", "velocity"):
        loss = history.loc[history["regime"] == regime, "loss"].to_numpy()
        assert loss[-1] < loss[0]
    assert {"val_loss", "reconstruction", "kl", "gene_loss", "rate_reg"} <= set(history.columns)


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
    # Binary mask keeps n_genes exact even when member weights carry both +1 and -1 signs.
    np.testing.assert_array_equal(
        programs.var["n_genes"].to_numpy(), adata.varm["mask"].sum(0).astype(int)
    )


def test_save_and_load_roundtrip(trained, tmp_path):
    trained.save(tmp_path / "model.pt")
    loaded = lvi.LineageVI.load(tmp_path / "model.pt", trained.adata, device="cpu")
    np.testing.assert_array_equal(
        loaded.get_outputs()["velocity"], trained.get_outputs()["velocity"]
    )
    np.testing.assert_array_equal(loaded.decoder_signs, trained.decoder_signs)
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


def test_degradation_is_cell_specific_by_default_and_can_be_shared(adata, tmp_path):
    cell_model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    cell_model.fit(**FAST)
    cell_out = cell_model.get_outputs()
    assert cell_out["gamma"].std(axis=0).max() > 0

    gene_model = lvi.LineageVI(adata, n_hidden=32, degradation="gene", device="cpu")
    before = gene_model.get_outputs()["gamma"]
    gene_model.fit(**FAST)
    gene_out = gene_model.get_outputs()
    assert gene_out["gamma"].shape == adata.shape
    np.testing.assert_array_equal(
        gene_out["gamma"], np.broadcast_to(gene_out["gamma"][0], adata.shape)
    )
    assert not np.allclose(gene_out["gamma"], before)
    assert gene_out["beta"].std(axis=0).max() > 0

    gene_model.save(tmp_path / "gene.pt")
    loaded = lvi.LineageVI.load(tmp_path / "gene.pt", adata, device="cpu")
    np.testing.assert_array_equal(loaded.get_outputs()["velocity"], gene_out["velocity"])
    with pytest.raises(ValueError, match="degradation"):
        lvi.LineageVI(adata, degradation="program")


def test_legacy_pre_v010_checkpoints_still_load(adata, tmp_path):
    """Checkpoints saved before v0.10.0 lacked decoder.signs, u_scale, s_scale and decoder_signs."""
    model = lvi.LineageVI(adata, n_hidden=32, decoder_signs="positive", device="cpu")
    model.save(tmp_path / "legacy.pt")
    checkpoint = torch.load(tmp_path / "legacy.pt", weights_only=True)
    del checkpoint["hparams"]["decoder_signs"]
    del checkpoint["hparams"]["sign_ridge"]
    del checkpoint["hparams"]["program_projection"]
    del checkpoint["hparams"]["projection_ridge"]
    del checkpoint["hparams"]["batch_key"]
    checkpoint["hparams"]["positive_decoder"] = True
    checkpoint["hparams"]["rate_init"] = "common_time_scale"
    del checkpoint["state_dict"]["decoder.signs"]
    del checkpoint["state_dict"]["u_scale"]
    del checkpoint["state_dict"]["s_scale"]
    torch.save(checkpoint, tmp_path / "legacy.pt")
    loaded = lvi.LineageVI.load(tmp_path / "legacy.pt", adata, device="cpu")
    assert loaded._hparams["decoder_signs"] == "positive"
    assert loaded._hparams["program_projection"] == "dual"
    assert (loaded.decoder_signs == 1).all()


@pytest.mark.parametrize("induced_fraction", [1.0, 0.5, 0.0])
def test_direction_is_right_from_random_init_across_regimes(induced_fraction):
    """Zero starting rates: forward flow on induced, mixed and repressed trajectories."""
    adata = lvi.datasets.simulate(n_cells=400, induced_fraction=induced_fraction)
    model = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    model.fit(epochs_vae=60, epochs_velocity=60)
    model.annotate()
    transitions = [("early", "mid"), ("mid", "late"), ("late", "end")]
    scores = lvi.metrics.cross_boundary_correctness(adata, "stage", transitions)
    assert (scores["net"] > 0.3).all()


def test_fit_documents_the_same_defaults_as_the_training_loop():
    import inspect

    from lineagevi import training

    def defaults(function):
        signature = inspect.signature(function)
        return {
            name: p.default for name, p in signature.parameters.items() if p.default is not p.empty
        }

    assert defaults(lvi.LineageVI.fit) == defaults(training.fit)


def test_convex_program_signs_recovers_opposing_members_deterministically():
    rng = np.random.default_rng(0)
    n_cells = 300
    a1 = rng.normal(size=n_cells)
    a2 = rng.normal(size=n_cells)
    # Program 0: genes 0-2 positive, gene 3 negative. Program 1: genes 3-6 positive.
    x = np.column_stack(
        [
            a1 + 0.1 * rng.normal(size=n_cells),
            a1 + 0.1 * rng.normal(size=n_cells),
            a1 + 0.1 * rng.normal(size=n_cells),
            -a1 + a2 + 0.1 * rng.normal(size=n_cells),
            a2 + 0.1 * rng.normal(size=n_cells),
            a2 + 0.1 * rng.normal(size=n_cells),
            a2 + 0.1 * rng.normal(size=n_cells),
        ]
    )
    mask = np.array([[1, 0], [1, 0], [1, 0], [1, 1], [0, 1], [0, 1], [0, 1]])
    signs = lvi.convex_program_signs(x, mask, ridge=0.10)
    # Deterministic and invariant to cell ordering.
    perm = rng.permutation(n_cells)
    np.testing.assert_array_equal(signs, lvi.convex_program_signs(x[perm], mask, ridge=0.10))
    assert signs[0, 0] == 1 and signs[1, 0] == 1 and signs[2, 0] == 1
    assert signs[3, 0] == -1 and signs[3, 1] == 1
    assert signs[4, 1] == 1 and signs[5, 1] == 1 and signs[6, 1] == 1
    with pytest.raises(ValueError, match="ridge"):
        lvi.convex_program_signs(x, mask, ridge=0.0)


def test_free_decoder_is_oriented_towards_higher_expression(adata):
    trained = lvi.LineageVI(adata, n_hidden=32, decoder_signs="free", device="cpu")
    trained.fit(**FAST)
    weights = trained.program_weights()
    assert (weights.sum(axis=0) >= 0).all()
    programs = trained.to_program_adata()
    assert programs.var["sign_coherence"].between(0.5, 1.0).all()


def test_orienting_programs_does_not_change_the_model(adata):
    model = lvi.LineageVI(adata, n_hidden=32, decoder_signs="free", device="cpu")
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


def test_decoder_sign_modes_and_positive_option(adata, tmp_path):
    pos = lvi.LineageVI(adata, n_hidden=32, decoder_signs="positive", device="cpu")
    pos.fit(**FAST)
    weights = pos.program_weights().to_numpy()
    assert (weights >= 0).all() and (weights[adata.varm["mask"] == 0] == 0).all()
    assert (pos.to_program_adata().var["sign_coherence"] == 1).all()
    pos.save(tmp_path / "positive.pt")
    loaded = lvi.LineageVI.load(tmp_path / "positive.pt", adata, device="cpu")
    np.testing.assert_array_equal(
        loaded.get_outputs()["velocity_gp"], pos.get_outputs()["velocity_gp"]
    )

    conv = lvi.LineageVI(adata, n_hidden=32, decoder_signs="convex", device="cpu")
    conv.fit(**FAST)
    cw = conv.program_weights().to_numpy()
    active = adata.varm["mask"] == 1
    np.testing.assert_array_equal(np.sign(cw[active]), conv.decoder_signs[active])
    assert (cw[~active] == 0).all()

    with pytest.raises(ValueError, match="decoder_signs"):
        lvi.LineageVI(adata, decoder_signs="als")


def test_autoencoder_sees_every_gene_on_the_same_scale(adata):
    rescaled = adata.copy()
    rescaled.layers["Mu"][:, 0] *= 50  # one gene on a much larger scale
    rescaled.layers["Ms"][:, 0] *= 50
    a = lvi.LineageVI(adata, n_hidden=32, device="cpu")
    b = lvi.LineageVI(rescaled, n_hidden=32, device="cpu")
    total = adata.layers["Mu"] + adata.layers["Ms"]
    np.testing.assert_allclose(a.gene_scale, total.std(0), rtol=1e-5)
    assert b.gene_scale[0] == pytest.approx(50 * a.gene_scale[0], rel=1e-4)
    np.testing.assert_allclose(a.get_outputs()["latent"], b.get_outputs()["latent"], atol=1e-4)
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


def test_program_contributions_include_signed_members_and_sum_to_velocity(trained):
    late = (trained.adata.obs["stage"] == "late").to_numpy()
    for p_idx, name in enumerate(trained.program_names):
        table = trained.program_contributions(name, groupby="stage", group="late")
        members = trained.adata.var_names[trained.adata.varm["mask"][:, p_idx] == 1]
        assert set(table.index[table["member"]]) == set(members)
        expected = trained.get_outputs()["velocity_gp"][late, p_idx].mean()
        assert table["contribution"].sum() == pytest.approx(expected, rel=1e-3, abs=1e-4)
        assert table["share"].sum() == pytest.approx(1.0) and table["share"].is_monotonic_decreasing
