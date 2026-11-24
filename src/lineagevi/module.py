"""Neural network components of LineageVI.

The network has three parts:

* an :class:`Encoder` that maps total expression (unspliced + spliced) to a
  Gaussian posterior over gene-program activities,
* a :class:`MaskedLinearDecoder` whose weights are constrained by a binary
  gene x program membership mask, which is what makes each latent dimension
  readable as one gene program,
* a :class:`RateDecoder` that predicts cell- and gene-specific kinetic rates
  from the latent state, from which RNA velocity follows.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn


def mlp(n_in: int, n_hidden: int, n_layers: int, dropout: float = 0.0) -> nn.Sequential:
    """Stack of ``Linear -> LayerNorm -> ReLU [-> Dropout]`` blocks."""
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")
    layers: list[nn.Module] = []
    for i in range(n_layers):
        layers += [
            nn.Linear(n_in if i == 0 else n_hidden, n_hidden),
            nn.LayerNorm(n_hidden),
            nn.ReLU(),
        ]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class Encoder(nn.Module):
    """Amortised Gaussian posterior ``q(z | u + s)`` over gene-program activities."""

    def __init__(
        self,
        n_genes: int,
        n_latent: int,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.body = mlp(n_genes, n_hidden, n_layers, dropout)
        self.mean = nn.Linear(n_hidden, n_latent)
        self.logvar = nn.Linear(n_hidden, n_latent)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.mean(h), self.logvar(h)


class MaskedLinearDecoder(nn.Module):
    """Linear decoder in which gene ``g`` only receives input from its programs.

    Parameters
    ----------
    mask
        Binary tensor of shape ``(n_genes, n_programs)``; ``mask[g, p] = 1`` if
        gene ``g`` belongs to program ``p``.
    positive
        Constrain the weights to be non-negative (through a softplus), as in
        VEGA. A higher program activity then raises the expression of every
        member gene, so the sign of an activity needs no convention. Genes that
        move against the rest of their program end up with a weight near zero.
        With ``False`` the weights are free and the sign of each latent
        dimension is arbitrary until :meth:`LineageVIModule.orient_programs`
        is applied.
    """

    def __init__(self, mask: torch.Tensor, positive: bool = True):
        super().__init__()
        n_genes, n_programs = mask.shape
        self.positive = positive
        self.register_buffer("mask", mask.to(torch.float32))
        self.linear = nn.Linear(n_programs, n_genes)
        if positive:
            # Start every weight at softplus(0). Starting lower leaves the softplus in its flat
            # region, where gradients are small and the autoencoder trains several times slower.
            nn.init.zeros_(self.linear.weight)

    @property
    def weight(self) -> torch.Tensor:
        """Effective ``(n_genes, n_programs)`` weights, zero outside the mask."""
        raw = F.softplus(self.linear.weight) if self.positive else self.linear.weight
        return raw * self.mask

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.weight, self.linear.bias)


class RateDecoder(nn.Module):
    """Predict positive transcription, splicing and degradation rates per gene.

    Transcription and splicing rates are predicted for every cell. With
    ``degradation="gene"`` the degradation rate is one learned value per gene,
    shared by all cells; with ``"cell"`` it is predicted per cell like the
    other two.
    """

    def __init__(
        self,
        n_input: int,
        n_genes: int,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
        degradation: str = "gene",
    ):
        super().__init__()
        if degradation not in ("gene", "cell"):
            raise ValueError("degradation must be 'gene' or 'cell'.")
        self.degradation = degradation
        self.body = mlp(n_input, n_hidden, n_layers, dropout)
        self.head = nn.Linear(n_hidden, (3 if degradation == "cell" else 2) * n_genes)
        # One degradation rate per gene, kept as a logarithm so that it stays positive.
        self.log_gamma = nn.Parameter(torch.zeros(n_genes)) if degradation == "gene" else None

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rates = F.softplus(self.head(self.body(h)))
        if self.log_gamma is None:
            alpha, beta, gamma = rates.chunk(3, dim=-1)
            return alpha, beta, gamma
        alpha, beta = rates.chunk(2, dim=-1)
        return alpha, beta, self.log_gamma.exp().expand_as(beta)

    @torch.no_grad()
    def set_initial_rates(
        self,
        alpha: torch.Tensor,
        beta: torch.Tensor,
        gamma: torch.Tensor,
        weight_scale: float = 0.1,
    ) -> None:
        """Make the untrained decoder predict the given per-gene rates for every cell.

        The output biases are set to the inverse softplus of the rates and the
        output weights are multiplied by ``weight_scale``; a small value keeps
        the initial prediction close to these rates whatever the latent state.
        A degradation rate shared by all cells is set to ``gamma`` directly.
        """
        per_cell = [alpha, beta] if self.log_gamma is not None else [alpha, beta, gamma]
        rates = torch.cat(per_cell).to(self.head.bias).clamp_min(1e-3)
        self.head.bias.copy_(rates + torch.log(-torch.expm1(-rates)))
        if self.log_gamma is not None:
            self.log_gamma.copy_(gamma.to(self.log_gamma).clamp_min(1e-6).log())
        self.head.weight.mul_(weight_scale)


class Velocity(NamedTuple):
    """Velocities and the kinetic rates they were computed from."""

    unspliced: torch.Tensor
    spliced: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    gamma: torch.Tensor


class LineageVIModule(nn.Module):
    """Gene-program VAE with a kinetic velocity head.

    Parameters
    ----------
    mask
        Binary gene x program membership matrix, shape ``(n_genes, n_programs)``.
        The number of latent dimensions equals the number of programs.
    n_hidden, n_layers, dropout
        Size of the encoder and rate-decoder MLPs.
    n_clusters
        If positive, a learned embedding per cluster is concatenated to the
        latent state before predicting rates.
    cluster_embedding_dim
        Dimension of that embedding.
    positive_decoder
        Constrain the decoder weights to be non-negative (default).
    gene_scale
        Per-gene factor by which total expression is divided before it enters
        the encoder and before it is compared with the reconstruction. The
        velocity part of the model works on unscaled abundances.
    degradation
        ``'gene'``: one learned degradation rate per gene, shared by all
        cells. ``'cell'``: predicted per cell like transcription and splicing.
    """

    def __init__(
        self,
        mask: torch.Tensor,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
        n_clusters: int = 0,
        cluster_embedding_dim: int = 32,
        positive_decoder: bool = True,
        gene_scale: torch.Tensor | None = None,
        degradation: str = "gene",
    ):
        super().__init__()
        n_genes, n_latent = mask.shape
        self.n_genes = n_genes
        self.n_latent = n_latent
        scale = torch.ones(n_genes) if gene_scale is None else gene_scale.to(torch.float32)
        self.register_buffer("gene_scale", scale)

        self.encoder = Encoder(n_genes, n_latent, n_hidden, n_layers, dropout)
        self.decoder = MaskedLinearDecoder(mask, positive=positive_decoder)

        self.cluster_embedding: nn.Embedding | None = None
        n_rate_input = n_latent
        if n_clusters > 0:
            self.cluster_embedding = nn.Embedding(n_clusters, cluster_embedding_dim)
            nn.init.normal_(self.cluster_embedding.weight, std=0.01)
            n_rate_input += cluster_embedding_dim
        self.rate_decoder = RateDecoder(
            n_rate_input, n_genes, n_hidden, n_layers, dropout, degradation
        )

    # ------------------------------------------------------------------ VAE

    def encode(self, u: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and log-variance given unspliced and spliced abundance."""
        return self.encoder((u + s) / self.gene_scale)

    @staticmethod
    def sample(
        mean: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Reparameterised sample from ``N(mean, exp(logvar))``."""
        noise = torch.empty_like(mean).normal_(generator=generator)
        return mean + noise * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct scaled total expression, ``(u + s) / gene_scale``, from activities."""
        return self.decoder(z)

    @torch.no_grad()
    def orient_programs(self) -> torch.Tensor:
        """Fix the sign of every latent dimension so that positive means "more expressed".

        The model is unchanged if a latent dimension and its decoder weights
        are both negated, so the sign a program ends up with after training is
        arbitrary. This picks the orientation in which each program's decoder
        weights sum to a non-negative value: higher activity then means that
        the member genes are, on balance, more highly expressed. Encoder,
        decoder and the input layer of the rate decoder are flipped together,
        which leaves reconstruction and gene velocity exactly as they were.

        Returns
        -------
        The sign (+1 or -1) each latent dimension was multiplied by.
        """
        if self.decoder.positive:  # already oriented by construction
            return torch.ones(self.n_latent, device=self.decoder.mask.device)
        sign = torch.where(self.decoder.weight.sum(dim=0) < 0, -1.0, 1.0)
        self.decoder.linear.weight.mul_(sign)
        self.encoder.mean.weight.mul_(sign[:, None])
        self.encoder.mean.bias.mul_(sign)
        self.rate_decoder.body[0].weight[:, : self.n_latent].mul_(sign)
        return sign

    # ------------------------------------------------------------- velocity

    def velocity(
        self,
        u: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        cluster: torch.Tensor | None = None,
    ) -> Velocity:
        """Velocity from the standard splicing kinetics with rates from the rate decoder.

        .. math::
            \\dot u = \\alpha - \\beta u, \\qquad \\dot s = \\beta u - \\gamma s
        """
        h = z
        if self.cluster_embedding is not None:
            if cluster is None:
                raise ValueError("This model was built with cluster embeddings; pass `cluster`.")
            h = torch.cat([z, self.cluster_embedding(cluster)], dim=-1)
        alpha, beta, gamma = self.rate_decoder(h)
        return Velocity(alpha - beta * u, beta * u - gamma * s, alpha, beta, gamma)

    def project_to_programs(self, velocity: torch.Tensor) -> torch.Tensor:
        """Gene-program velocity: gene velocity projected onto decoder weights.

        The decoder models total expression as ``u + s ~ W z``, so a
        displacement ``dx`` in gene space is read out in program space as
        ``W^T dx``. To be consistent with that, ``velocity`` should be the
        velocity of total expression, i.e. unspliced plus spliced velocity. It
        is given in the units of the data and scaled here like the expression
        the decoder was fitted to.
        """
        return (velocity / self.gene_scale) @ self.decoder.weight


# ---------------------------------------------------------------------- losses


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence from ``N(mean, exp(logvar))`` to a standard normal, batch mean."""
    return (-0.5 * (1 + logvar - mean.pow(2) - logvar.exp()).sum(dim=1)).mean()


def neighbor_cosine_loss(
    velocity: torch.Tensor, x: torch.Tensor, x_neighbors: torch.Tensor
) -> torch.Tensor:
    """One minus the best cosine similarity between velocity and a neighbour displacement.

    A cell's velocity is rewarded for pointing at *some* cell in its
    neighbourhood, the continuity assumption introduced by cellDancer.

    Parameters
    ----------
    velocity
        Predicted velocity, shape ``(batch, d)``.
    x
        Current state, shape ``(batch, d)``.
    x_neighbors
        States of each cell's neighbours, shape ``(batch, k, d)``.
    """
    displacement = x_neighbors - x.unsqueeze(1)
    cosine = F.cosine_similarity(displacement, velocity.unsqueeze(1), dim=-1)
    return (1.0 - cosine.max(dim=1).values).mean()
