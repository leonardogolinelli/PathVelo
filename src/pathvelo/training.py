"""Two-regime training loop.

Regime 1 fits the gene-program VAE (encoder + masked decoder) on total
expression. Regime 2 freezes it and fits the rate decoder from random
initialisation against local splicing-directed displacement targets computed
from the antisymmetric midpoint splicing integral. Keeping the regimes separate
means the velocity objective cannot distort the interpretable latent space.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Literal

import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from .module import (
    PathVeloModule,
    kl_divergence,
    labeling_directed_loss,
    splicing_directed_loss,
    splicing_directed_targets,
)


@dataclass
class TrainingData:
    """Tensors needed for training, all on the same device."""

    unspliced: torch.Tensor | None  #: (n_cells, n_genes) unspliced/new RNA (None in expression)
    spliced: torch.Tensor  #: (n_cells, n_genes) spliced, total (labeling), or expression matrix
    neighbors: torch.Tensor | None = None  #: (n_cells, k) neighbour indices (kinetic modes)
    cluster: torch.Tensor | None = None  #: (n_cells,) cluster index per cell
    gene_quality: torch.Tensor | None = None  #: (n_genes,) signal-to-noise weight in [0, 1]
    batch: torch.Tensor | None = None  #: (n_cells,) replicate batch index per cell
    connectivities: sp.spmatrix | None = None  #: (n_cells, n_cells) graph for diffused k_{ij,g}
    labeling_time: torch.Tensor | None = None  #: (n_cells,) normalised pulse duration (labeling)
    cell_weight: torch.Tensor | None = None  #: (n_cells,) heteroscedastic MSE precision weight
    cell_logw: torch.Tensor | None = None  #: (n_cells,) standardized log precision weight

    @property
    def n_cells(self) -> int:
        return self.spliced.shape[0]

    def cluster_of(self, idx: torch.Tensor) -> torch.Tensor | None:
        return None if self.cluster is None else self.cluster[idx]


def _batches(
    indices: torch.Tensor, batch_size: int, generator: torch.Generator | None
) -> Iterator[torch.Tensor]:
    """Yield mini-batches of ``indices``; shuffled when a generator is given."""
    if generator is not None:
        indices = indices[torch.randperm(len(indices), generator=generator)]
    yield from indices.split(batch_size)


def _set_trainable(module: torch.nn.Module | None, trainable: bool) -> None:
    if module is None:
        return
    module.train(trainable)
    for p in module.parameters():
        p.requires_grad_(trainable)


def _kl_weight(epoch: int, n_epochs: int, max_weight: float, warmup_frac: float) -> float:
    """Linear warm-up from 0 to ``max_weight`` over the first ``warmup_frac`` of epochs."""
    warmup_epochs = max(1, int(n_epochs * warmup_frac))
    if warmup_epochs == 1:
        return max_weight
    return max_weight * min(1.0, epoch / (warmup_epochs - 1))


def _weighted_mean(rows: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    total = sum(n for n, _ in rows)
    return {key: sum(n * m[key] for n, m in rows) / total for key in rows[0][1]}


def train_vae(
    module: PathVeloModule,
    data: TrainingData,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    kl_weight: float,
    kl_warmup_frac: float,
    generator: torch.Generator,
    noise_generator: torch.Generator,
    verbose: bool = False,
) -> list[dict]:
    """Regime 1: fit encoder and masked decoder to reconstruct ``u + s``."""
    _set_trainable(module.encoder, True)
    _set_trainable(module.decoder, True)
    _set_trainable(module.rate_decoder, False)
    _set_trainable(module.cluster_embedding, False)
    if module.logit_capture is not None:
        module.logit_capture.requires_grad_(False)
    params = [*module.encoder.parameters(), *module.decoder.parameters()]
    if module.batch_bias is not None:
        module.batch_bias.requires_grad_(True)
        # On a fresh model (all-zero batch_bias), warm-start strictly in the subspace orthogonal
        # to the initial signed pathway mask using training cells only so large platform offsets
        # outside col(W) never distort early encoder LayerNorm or decoder weights.
        if (
            data.batch is not None
            and len(train_idx) > 0
            and float(module.batch_bias.detach().abs().max().item()) == 0.0
        ):
            with torch.no_grad():
                b_tr = data.batch[train_idx]
                b_means = torch.zeros_like(module.batch_bias)
                for b_id in range(module.n_batches):
                    sub_idx = train_idx[b_tr == b_id]
                    if len(sub_idx) > 0:
                        u_sub = None if data.unspliced is None else data.unspliced[sub_idx]
                        s_sub = data.spliced[sub_idx]
                        b_means[b_id] = (
                            module.total_expression(u_sub, s_sub).mean(dim=0) / module.gene_scale
                        )
                b_means = b_means - b_means.mean(dim=0, keepdim=True)
                w0_cpu = (module.decoder.signs * module.decoder.mask).detach().cpu()
                u_q, s_q, _ = torch.linalg.svd(w0_cpu, full_matrices=False)
                tol = 1e-5 * max(float(s_q[0].item()), 1.0) if len(s_q) else 0.0
                q_mat = u_q[:, s_q > tol].to(device=b_means.device, dtype=b_means.dtype)
                b_orth = b_means - (b_means @ q_mat) @ q_mat.T if q_mat.shape[1] > 0 else b_means
                module.batch_bias.copy_(b_orth)
    for prior_p in (module.prior_logits, module.prior_means):
        if prior_p is not None:
            prior_p.requires_grad_(True)
            params.append(prior_p)
    if module.batch_bias is not None:
        optimizer = torch.optim.Adam(
            [
                {"params": params, "lr": lr},
                {"params": [module.batch_bias], "lr": lr * 2.0},
            ]
        )
    else:
        optimizer = torch.optim.Adam(params, lr=lr)

    cell_weight = data.cell_weight
    cell_logw = data.cell_logw
    if module.depth_conditioning and (cell_weight is None or cell_logw is None):
        with torch.no_grad():
            ws, lws = [], []
            for start in range(0, data.n_cells, 4096):
                w_c, lw_c = module.cell_depth_features(data.spliced[start : start + 4096])
                ws.append(w_c)
                lws.append(lw_c)
            cell_weight = torch.cat(ws, dim=0)
            cell_logw = torch.cat(lws, dim=0)

    def step(idx: torch.Tensor, weight: float) -> tuple[torch.Tensor, dict[str, float]]:
        u = None if data.unspliced is None else data.unspliced[idx]
        s = data.spliced[idx]
        b = data.batch[idx] if (module.n_batches > 0 and data.batch is not None) else None
        lw = cell_logw[idx] if (module.depth_conditioning and cell_logw is not None) else None
        mean, logvar = module.encode(u, s, batch=b, cell_logw=lw)
        z = module.sample(mean, logvar, noise_generator)
        target = module.total_expression(u, s) / module.gene_scale
        pred = module.decode(z, batch=b)
        if module.depth_conditioning and cell_weight is not None:
            reconstruction = (cell_weight[idx] * (pred - target).pow(2).mean(dim=-1)).mean()
        else:
            reconstruction = F.mse_loss(pred, target)
        kl = module.kl_loss(mean, logvar, z)
        # Averaging the squared error over genes divides a unit-variance Gaussian log-likelihood
        # by n_genes / 2, so the KL term gets the same factor: kl_weight = 1 is a standard VAE.
        loss = reconstruction + weight * 2.0 / module.n_genes * kl
        if module.prior_means is not None and module.prior_logits is not None:
            # Group-L1 + weak L2 hyperprior (with detached mixture weights) shrinks inactive
            # programs toward 0 while keeping active shared MoG modes well separated and
            # anchoring unused components near 0 without pulling unbalanced batches.
            pi_d = torch.softmax(module.prior_logits, dim=0).detach()
            m2_p = (pi_d.unsqueeze(-1) * module.prior_means.pow(2)).sum(dim=0)
            m_reg = (
                0.10 * torch.sqrt(m2_p + 1e-6).sum()
                + 0.05 * 0.5 * m2_p.sum()
                + 0.01 * 0.5 * module.prior_means.pow(2).mean(dim=0).sum()
            )
            loss = loss + weight * 2.0 / module.n_genes * m_reg
        return loss, {
            "loss": loss.item(),
            "reconstruction": reconstruction.item(),
            "kl": kl.item(),
        }

    history = []
    for epoch in range(epochs):
        weight = _kl_weight(epoch, epochs, kl_weight, kl_warmup_frac)
        module.encoder.train()
        rows = []
        for idx in _batches(train_idx, batch_size, generator):
            loss, metrics = step(idx, weight)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            rows.append((len(idx), metrics))
        record = {"regime": "vae", "epoch": epoch, "kl_weight": weight, **_weighted_mean(rows)}

        if len(val_idx):
            module.encoder.eval()
            with torch.no_grad():
                rows = [(len(i), step(i, weight)[1]) for i in _batches(val_idx, batch_size, None)]
            record |= {f"val_{k}": v for k, v in _weighted_mean(rows).items()}

        history.append(record)
        if verbose:
            _log(record, epochs)
    return history


def train_velocity(
    module: PathVeloModule,
    data: TrainingData,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    n_neighbors: int | None,
    rate_reg: float,
    pulse_ode_weight: float = 0.5,
    k_diffusion_steps: int,
    k_diffusion_prior: float,
    consensus_gate: float,
    generator: torch.Generator,
    noise_generator: torch.Generator,
    verbose: bool = False,
) -> list[dict]:
    """Regime 2: fit the rate decoder with the VAE frozen.

    Local directed targets ``(du_target, ds_target)`` are computed once from
    the antisymmetric midpoint splicing integral over each cell's
    ``n_neighbors`` nearest neighbours. The rate decoder is trained from its
    random initialisation to align its capture-calibrated kinetic velocities
    with those targets in both gene-equal (scale-normalised) and raw units.
    """
    if module.rate_decoder is None or data.unspliced is None or data.neighbors is None:
        raise RuntimeError(
            "Velocity training requires a kinetic mode ('splicing' or 'labeling') with "
            "unspliced/new abundances and neighbor indices."
        )
    k_available = data.neighbors.shape[1]
    k_use = min(20, k_available) if n_neighbors is None else n_neighbors
    if k_use < 1 or k_use > k_available:
        raise ValueError(
            f"n_neighbors={k_use} must be between 1 and {k_available} stored neighbours."
        )
    _set_trainable(module.encoder, False)
    _set_trainable(module.decoder, False)
    _set_trainable(module.rate_decoder, True)
    _set_trainable(module.cluster_embedding, True)
    params = list(module.rate_decoder.parameters())
    if module.cluster_embedding is not None:
        params += list(module.cluster_embedding.parameters())
    if module.logit_capture is not None:
        module.logit_capture.requires_grad_(True)
        params.append(module.logit_capture)
    optimizer = torch.optim.Adam(params, lr=lr)

    neighbors = data.neighbors[:, :k_use]
    du_target, ds_target = splicing_directed_targets(
        data.unspliced,
        data.spliced,
        neighbors,
        gene_quality=data.gene_quality,
        batch=data.batch,
        graph=data.connectivities,
        k_diffusion_steps=k_diffusion_steps,
        k_diffusion_prior=k_diffusion_prior,
        consensus_gate=consensus_gate,
    )

    def step(idx: torch.Tensor) -> tuple[torch.Tensor, dict[str, float]]:
        u, s = data.unspliced[idx], data.spliced[idx]
        with torch.no_grad():
            z = module.sample(*module.encode(u, s), noise_generator)
        v = module.velocity(u, s, z, data.cluster_of(idx))
        if module.mode == "labeling":
            tl = None if data.labeling_time is None else data.labeling_time[idx]
            valid = None if tl is None else (tl > 0)
            n_hat = (
                module.predicted_new(v.alpha, v.gamma, tl)
                if tl is not None and valid is not None and bool(valid.any())
                else None
            )
            loss, gene_loss, reg, pulse = labeling_directed_loss(
                v.spliced,
                ds_target[idx],
                module.s_scale,
                v.gamma,
                n_obs=u,
                n_hat=n_hat,
                n_scale=module.u_scale,
                valid_pulse=valid,
                pulse_ode_weight=pulse_ode_weight,
                rate_reg=rate_reg,
            )
            metrics = {
                "loss": loss.item(),
                "gene_loss": gene_loss.item(),
                "rate_reg": reg.item(),
                "pulse_loss": pulse.item(),
            }
        else:
            loss, gene_loss, reg = splicing_directed_loss(
                v.unspliced,
                v.spliced,
                du_target[idx],
                ds_target[idx],
                module.u_scale,
                module.s_scale,
                v.beta,
                v.gamma,
                rate_reg=rate_reg,
            )
            metrics = {
                "loss": loss.item(),
                "gene_loss": gene_loss.item(),
                "rate_reg": reg.item(),
            }
        return loss, metrics

    history = []
    for epoch in range(epochs):
        module.rate_decoder.train()
        rows = []
        for idx in _batches(train_idx, batch_size, generator):
            loss, metrics = step(idx)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            rows.append((len(idx), metrics))
        record = {"regime": "velocity", "epoch": epoch, **_weighted_mean(rows)}

        if len(val_idx):
            module.rate_decoder.eval()
            with torch.no_grad():
                rows = [(len(i), step(i)[1]) for i in _batches(val_idx, batch_size, None)]
            record |= {f"val_{k}": v for k, v in _weighted_mean(rows).items()}

        history.append(record)
        if verbose:
            _log(record, epochs)
    return history


def fit(
    module: PathVeloModule,
    data: TrainingData,
    *,
    epochs_vae: int = 400,
    epochs_velocity: int | None = None,
    batch_size: int = 256,
    lr_vae: float = 1e-2,
    lr_velocity: float = 5e-3,
    kl_weight: float = 1.0,
    kl_warmup_frac: float = 0.2,
    n_neighbors: int | None = None,
    rate_reg: float = 1e-2,
    pulse_ode_weight: float = 0.5,
    k_diffusion_steps: int = 50,
    k_diffusion_prior: float = 0.05,
    consensus_gate: float = 0.1,
    train_size: float = 0.9,
    seed: int = 0,
    verbose: bool = False,
) -> pd.DataFrame:
    """Run both training regimes and return the per-epoch loss history.

    Either regime can be skipped by setting its number of epochs to zero, for
    example to retrain only the velocity head on top of an existing VAE.
    When ``epochs_velocity`` is ``None`` it defaults to ``0`` in
    ``mode='expression'`` and ``150`` in kinetic modes.
    """
    if not 0 < train_size <= 1:
        raise ValueError("train_size must be in (0, 1].")
    if epochs_velocity is None:
        epochs_velocity = 0 if module.mode == "expression" else 150
    device = data.spliced.device
    generator = torch.Generator().manual_seed(seed)
    noise_generator = torch.Generator(device=device).manual_seed(seed)

    if train_size == 1:
        train_idx = torch.randperm(data.n_cells, generator=generator).to(device)
        val_idx = torch.empty(0, dtype=torch.long, device=device)
    elif module.n_batches > 0 and data.batch is not None:
        # Stratify train/val by batch so no batch lands 100% in val_idx (which would let
        # zero-mean batch_bias centering drive Adam updates on an unobserved batch row).
        b_cpu = data.batch.detach().cpu()
        train_parts, val_parts = [], []
        for b_val in torch.unique(b_cpu, sorted=True):
            members = torch.nonzero(b_cpu == b_val, as_tuple=False).ravel()
            perm_b = members[torch.randperm(len(members), generator=generator)]
            n_b = len(perm_b)
            n_tr_b = n_b if n_b == 1 else max(1, min(n_b - 1, int(round(n_b * train_size))))
            train_parts.append(perm_b[:n_tr_b])
            val_parts.append(perm_b[n_tr_b:])
        train_idx = torch.cat(train_parts).to(device)
        val_idx = torch.cat(val_parts).to(device)
    else:
        permutation = torch.randperm(data.n_cells, generator=generator).to(device)
        n_train = max(1, int(data.n_cells * train_size))
        train_idx, val_idx = permutation[:n_train], permutation[n_train:]

    history: list[dict] = []
    if epochs_vae > 0:
        history += train_vae(
            module,
            data,
            train_idx,
            val_idx,
            epochs=epochs_vae,
            batch_size=batch_size,
            lr=lr_vae,
            kl_weight=kl_weight,
            kl_warmup_frac=kl_warmup_frac,
            generator=generator,
            noise_generator=noise_generator,
            verbose=verbose,
        )
    if epochs_velocity > 0:
        history += train_velocity(
            module,
            data,
            train_idx,
            val_idx,
            epochs=epochs_velocity,
            batch_size=batch_size,
            lr=lr_velocity,
            n_neighbors=n_neighbors,
            rate_reg=rate_reg,
            pulse_ode_weight=pulse_ode_weight,
            k_diffusion_steps=k_diffusion_steps,
            k_diffusion_prior=k_diffusion_prior,
            consensus_gate=consensus_gate,
            generator=generator,
            noise_generator=noise_generator,
            verbose=verbose,
        )
    module.eval()
    return pd.DataFrame(history)


def train_query_adapters(
    module: PathVeloModule,
    s: torch.Tensor,
    query_batch: torch.Tensor,
    *,
    ref_batch: torch.Tensor | None = None,
    obs_mask: torch.Tensor,
    q_basis: torch.Tensor,
    cell_weight: torch.Tensor | None = None,
    cell_logw: torch.Tensor | None = None,
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-2,
    kl_weight: float = 1.0,
    prior: Literal["reference", "standard_normal"] = "reference",
    ridge_in_subspace: float = 0.5,
    prior_cells: float = 10.0,
    seed: int = 0,
    verbose: bool = False,
) -> pd.DataFrame:
    """Fit lightweight query-batch adapters on a strictly frozen expression reference."""
    if module.query_bias is None or module.query_enc_bias is None:
        raise RuntimeError("train_query_adapters() requires query adapters on PathVeloModule.")
    if prior not in ("reference", "standard_normal"):
        raise ValueError(f"prior must be 'reference' or 'standard_normal', got {prior!r}.")

    # Freeze 100% of reference parameters; train strictly query_bias and query_enc_bias.
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    module.query_bias.requires_grad_(True)
    module.query_enc_bias.requires_grad_(True)

    obs_bool = obs_mask > 0.5
    g_obs = int(obs_bool.sum().item())
    if g_obs == 0:
        raise ValueError("Query has zero observed reference genes.")
    n_cells = int(s.shape[0])

    if cell_weight is None or (module.depth_conditioning and cell_logw is None):
        with torch.no_grad():
            ws, lws = [], []
            for start in range(0, n_cells, 4096):
                w_c, lw_c = module.cell_depth_features(s[start : start + 4096], obs_mask=obs_bool)
                ws.append(w_c)
                lws.append(lw_c)
            cell_weight = torch.cat(ws, dim=0)
            cell_logw = torch.cat(lws, dim=0) if module.depth_conditioning else None

    # Closed-form precision-weighted orthogonal warm-start with Empirical-Bayes shrinkage.
    with torch.no_grad():
        b_ref = module.decoder.linear.bias.detach()
        obs_f = obs_bool.to(dtype=s.dtype)
        delta_init = torch.zeros_like(module.query_bias)
        for bi in range(module.n_query_batches):
            idx_b = torch.nonzero(query_batch == bi, as_tuple=False).ravel()
            n_b = len(idx_b)
            if n_b == 0:
                continue
            wb = cell_weight[idx_b]
            mu_sc = (wb.unsqueeze(-1) * (s[idx_b] / module.gene_scale)).sum(dim=0) / (
                wb.sum().clamp_min(1e-6)
            )
            r_q = obs_f * (mu_sc - b_ref)
            d_orth = r_q - (r_q @ q_basis) @ q_basis.T if q_basis.shape[1] > 0 else r_q
            shrink = float(n_b) / (float(n_b) + float(prior_cells))
            delta_init[bi] = shrink * d_orth
        module.query_bias.copy_(delta_init)
        module.query_enc_bias.zero_()

    if epochs <= 0:
        module.query_bias.requires_grad_(False)
        module.query_enc_bias.requires_grad_(False)
        return pd.DataFrame()

    unseen_idx = torch.nonzero(query_batch >= 0, as_tuple=False).ravel()
    if len(unseen_idx) == 0:
        module.query_bias.requires_grad_(False)
        module.query_enc_bias.requires_grad_(False)
        return pd.DataFrame()

    strict_orth = math.isinf(float(ridge_in_subspace))
    optimizer = torch.optim.Adam(
        [
            {"params": [module.query_enc_bias], "lr": lr},
            {"params": [module.query_bias], "lr": lr * 2.0},
        ]
    )
    generator = torch.Generator().manual_seed(seed)
    noise_generator = torch.Generator(device=s.device).manual_seed(seed)

    history: list[dict] = []
    for epoch in range(epochs):
        rows = []
        for idx in _batches(unseen_idx, batch_size, generator):
            si = s[idx]
            qbi = query_batch[idx]
            rbi = None if ref_batch is None else ref_batch[idx]
            wi = cell_weight[idx]
            lwi = None if cell_logw is None else cell_logw[idx]
            mean, logvar = module.encode(None, si, batch=rbi, cell_logw=lwi, query_batch=qbi)
            z = module.sample(mean, logvar, noise_generator)
            pred = module.decode(z, batch=rbi, query_batch=qbi)
            target = si / module.gene_scale
            mse_cell = (pred[:, obs_bool] - target[:, obs_bool]).pow(2).mean(dim=-1)
            reconstruction = (wi * mse_cell).mean()
            kl = (
                kl_divergence(mean, logvar)
                if prior == "standard_normal"
                else module.kl_loss(mean, logvar, z)
            )
            loss = reconstruction + float(kl_weight) * 2.0 / float(g_obs) * kl
            # Per-cell averaged regularization preserves batch-bundling invariance.
            delta_eff = module.effective_query_bias()
            assert delta_eff is not None
            if not strict_orth and float(ridge_in_subspace) > 0.0 and q_basis.shape[1] > 0:
                proj_sq = (delta_eff @ q_basis).pow(2).sum(dim=-1) / float(g_obs)
                loss = loss + float(ridge_in_subspace) * proj_sq[qbi].mean()
            loss = loss + 1e-3 * module.query_enc_bias.pow(2).mean(dim=-1)[qbi].mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            rows.append(
                (
                    len(idx),
                    {
                        "loss": loss.item(),
                        "reconstruction": reconstruction.item(),
                        "kl": kl.item(),
                    },
                )
            )
        record = {
            "regime": "query",
            "epoch": epoch,
            "kl_weight": float(kl_weight),
            **_weighted_mean(rows),
        }
        history.append(record)
        if verbose:
            _log(record, epochs)

    module.query_bias.requires_grad_(False)
    module.query_enc_bias.requires_grad_(False)
    module.eval()
    return pd.DataFrame(history)


def _log(record: dict, n_epochs: int) -> None:
    epoch = record["epoch"] + 1
    if epoch == 1 or epoch % 25 == 0 or epoch == n_epochs:
        shown = {k: v for k, v in record.items() if k not in ("regime", "epoch", "kl_weight")}
        metrics = "  ".join(f"{k}={v:.4f}" for k, v in shown.items())
        print(f"[{record['regime']}] epoch {epoch:>4}/{n_epochs}  {metrics}")
