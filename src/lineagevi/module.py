"""Neural network components and losses of LineageVI.

The network has three parts:

* an :class:`Encoder` that maps scaled total expression (unspliced + spliced)
  to a Gaussian posterior over gene-program activities,
* a :class:`MaskedLinearDecoder` whose weights are constrained by a binary
  gene x program membership mask and, by default, fixed per-membership signs
  computed deterministically from gene expression,
* a :class:`RateDecoder` that predicts positive capture-calibrated kinetic
  rates from the latent state, from which RNA velocity follows.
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
        If ``True`` (default), each active membership's magnitude is
        parameterised through a softplus and multiplied by ``signs[g, p]``
        (``+1`` or ``-1``). This breaks the per-program sign symmetry while
        allowing both positively and negatively associated member genes when
        ``signs`` carries ``-1`` entries. With ``False``, weights are
        unconstrained within ``mask`` and the sign of each latent dimension is
        arbitrary until :meth:`LineageVIModule.orient_programs` is applied.
    signs
        Optional ``(n_genes, n_programs)`` tensor of ``+1`` / ``-1`` signs
        applied when ``positive=True``. Defaults to all ``+1`` (non-negative
        weights). Kept separate from the binary ``mask`` so membership queries
        (gene counts, contribution breakdowns) never lose negative members.
    """

    def __init__(
        self,
        mask: torch.Tensor,
        positive: bool = True,
        signs: torch.Tensor | None = None,
    ):
        super().__init__()
        n_genes, n_programs = mask.shape
        self.positive = positive
        self.register_buffer("mask", mask.to(torch.float32))
        sign_buf = torch.ones_like(self.mask) if signs is None else signs.to(torch.float32)
        self.register_buffer("signs", sign_buf)
        self.linear = nn.Linear(n_programs, n_genes)
        if positive:
            # Start every magnitude at softplus(0). Starting lower leaves the softplus in its
            # flat region, where gradients are small and the autoencoder trains much slower.
            nn.init.zeros_(self.linear.weight)

    @property
    def weight(self) -> torch.Tensor:
        """Effective ``(n_genes, n_programs)`` weights, zero outside the mask."""
        if self.positive:
            return F.softplus(self.linear.weight) * self.signs * self.mask
        return self.linear.weight * self.mask

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return F.linear(z, self.weight, self.linear.bias)


class RateDecoder(nn.Module):
    """Predict positive dimensionless kinetic rates ``(a, beta, gamma)`` per gene.

    With ``degradation="cell"`` (default) all three rates are predicted per
    cell. With ``degradation="gene"`` degradation is one learned value per
    gene, shared across cells.
    """

    def __init__(
        self,
        n_input: int,
        n_genes: int,
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
        degradation: str = "cell",
    ):
        super().__init__()
        if degradation not in ("gene", "cell"):
            raise ValueError("degradation must be 'gene' or 'cell'.")
        self.degradation = degradation
        self.body = mlp(n_input, n_hidden, n_layers, dropout)
        self.head = nn.Linear(n_hidden, (3 if degradation == "cell" else 2) * n_genes)
        self.log_gamma = nn.Parameter(torch.zeros(n_genes)) if degradation == "gene" else None

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rates = F.softplus(self.head(self.body(h)))
        if self.log_gamma is None:
            alpha, beta, gamma = rates.chunk(3, dim=-1)
            return alpha, beta, gamma
        alpha, beta = rates.chunk(2, dim=-1)
        return alpha, beta, self.log_gamma.exp().expand_as(beta)


class Velocity(NamedTuple):
    """Velocities and the kinetic rates they were computed from."""

    unspliced: torch.Tensor
    spliced: torch.Tensor
    alpha: torch.Tensor
    beta: torch.Tensor
    gamma: torch.Tensor


class LineageVIModule(nn.Module):
    """Gene-program VAE with a capture-calibrated kinetic velocity head.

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
        Constrain decoder weight magnitudes with softplus and fix their signs
        using ``decoder_signs`` (default). Set ``False`` for free weights.
    decoder_signs
        Optional ``(n_genes, n_programs)`` tensor of ``+1`` / ``-1`` signs for
        the masked decoder when ``positive_decoder=True``. Defaults to all
        ``+1``.
    gene_scale
        Per-gene factor by which total expression is divided before it enters
        the encoder and before it is compared with the reconstruction.
    u_scale, s_scale
        Per-gene standard deviations of unspliced and spliced abundances. Used
        to parameterise the capture-calibrated kinetic ODE so network outputs
        remain :math:`O(1)` across genes regardless of intron capture
        efficiency. Defaults to ones (uncalibrated ODE).
    degradation
        ``'cell'`` (default): all three kinetic rates predicted per cell.
        ``'gene'``: one learned degradation rate per gene, shared across cells.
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
        decoder_signs: torch.Tensor | None = None,
        gene_scale: torch.Tensor | None = None,
        u_scale: torch.Tensor | None = None,
        s_scale: torch.Tensor | None = None,
        degradation: str = "cell",
    ):
        super().__init__()
        n_genes, n_latent = mask.shape
        self.n_genes = n_genes
        self.n_latent = n_latent
        scale = torch.ones(n_genes) if gene_scale is None else gene_scale.to(torch.float32)
        u_sc = torch.ones(n_genes) if u_scale is None else u_scale.to(torch.float32)
        s_sc = torch.ones(n_genes) if s_scale is None else s_scale.to(torch.float32)
        self.register_buffer("gene_scale", scale)
        self.register_buffer("u_scale", u_sc.clamp_min(1e-6))
        self.register_buffer("s_scale", s_sc.clamp_min(1e-6))

        self.encoder = Encoder(n_genes, n_latent, n_hidden, n_layers, dropout)
        self.decoder = MaskedLinearDecoder(mask, positive=positive_decoder, signs=decoder_signs)

        self.cluster_embedding: nn.Embedding | None = None
        n_rate_input = n_latent
        if n_clusters > 0:
            self.cluster_embedding = nn.Embedding(n_clusters, cluster_embedding_dim)
            nn.init.normal_(self.cluster_embedding.weight, std=0.01)
            n_rate_input += cluster_embedding_dim
        self.rate_decoder = RateDecoder(
            n_rate_input, n_genes, n_hidden, n_layers, dropout, degradation
        )

    @property
    def capture_ratio(self) -> torch.Tensor:
        """Per-gene unspliced-to-spliced scale ratio ``c_g = u_scale / s_scale``."""
        return self.u_scale / self.s_scale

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

        Only acts when ``decoder.positive`` is ``False`` (free weights).
        Signed and all-positive decoders are already oriented by construction.
        """
        if self.decoder.positive:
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
        """Velocity from capture-calibrated splicing kinetics.

        With observed unspliced counts ``u = c_g * u_phys`` and capture scale
        ratio ``c_g = u_scale / s_scale``, the kinetic equations are:

        .. math::
            \\dot u = c_g \\alpha - \\beta u, \\qquad
            \\dot s = (\\beta / c_g) u - \\gamma s

        where ``alpha = a_raw * s_scale`` is the transcription rate in spliced
        units, and ``beta``, ``gamma`` are dimensionless :math:`O(1)` splicing
        and degradation rates in inverse time. When ``u_scale == s_scale == 1``
        (``c_g == 1``), this reduces identically to
        ``du/dt = alpha - beta * u, ds/dt = beta * u - gamma * s``.
        """
        h = z
        if self.cluster_embedding is not None:
            if cluster is None:
                raise ValueError("This model was built with cluster embeddings; pass `cluster`.")
            h = torch.cat([z, self.cluster_embedding(cluster)], dim=-1)
        a_r, beta, gamma = self.rate_decoder(h)
        alpha = a_r * self.s_scale
        vu = a_r * self.u_scale - beta * u
        vs = (beta * (self.s_scale / self.u_scale)) * u - gamma * s
        return Velocity(vu, vs, alpha, beta, gamma)

    def project_to_programs(self, velocity: torch.Tensor) -> torch.Tensor:
        """Gene-program velocity: total gene velocity projected onto decoder weights.

        The decoder models total expression as ``(u + s) / gene_scale ~ W z``,
        so a velocity ``v = du/dt + ds/dt`` in gene space projects to
        ``(v / gene_scale) @ W`` in program space.
        """
        return (velocity / self.gene_scale) @ self.decoder.weight


# ---------------------------------------------------------------------- losses


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence from ``N(mean, exp(logvar))`` to a standard normal, batch mean."""
    return (-0.5 * (1 + logvar - mean.pow(2) - logvar.exp()).sum(dim=1)).mean()


@torch.no_grad()
def splicing_directed_targets(
    u: torch.Tensor,
    s: torch.Tensor,
    neighbors: torch.Tensor,
    gene_quality: torch.Tensor | None = None,
    batch_size: int = 512,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local directed velocity targets from the antisymmetric midpoint splicing integral.

    For each directed neighbour edge ``(i, j)`` in the kNN graph, computes

    .. math::
        \\psi_{ij} = \\sum_{g=1}^G w_g
            \\left(\\frac{u_{ig} + u_{jg}}{2 k_g} - \\frac{s_{ig} + s_{jg}}{2}\\right)
            (s_{jg} - s_{ig})

    where :math:`k_g = \\langle u_g s_g \\rangle / \\langle s_g^2 \\rangle` is
    the global ordinary least-squares unspliced-to-spliced calibration (no
    steady-state quantile assumption) and :math:`w_g \\propto q_g / \\sigma_{s,g}`
    weights genes linearly by amplitude and data-only signal quality ``q_g``.

    Because :math:`\\psi_{ji} = -\\psi_{ij}` is strictly antisymmetric, summing
    ``psi_ij * (x_j - x_i)`` over neighbours breaks time-reversal symmetry,
    cancels one-way neighbour noise bias, works across induction, repression
    and closed cell cycles, and prevents terminal tips from reversing.

    Returns
    -------
    ``(du_target, ds_target)`` tensors of shape ``(n_cells, n_genes)``.
    """
    s_std = s.std(dim=0).clamp_min(1e-6)
    k_g = ((u * s).sum(dim=0) / (s * s).sum(dim=0).clamp_min(1e-8)).clamp_min(1e-4)
    if gene_quality is None:
        raw_w = 1.0 / s_std
    else:
        raw_w = gene_quality.to(u) / s_std
        if float(raw_w.sum()) <= 1e-12:
            raw_w = 1.0 / s_std
    wg = raw_w / raw_w.sum().clamp_min(1e-12)

    n_cells = u.shape[0]
    du_chunks: list[torch.Tensor] = []
    ds_chunks: list[torch.Tensor] = []
    for start in range(0, n_cells, batch_size):
        stop = min(n_cells, start + batch_size)
        j = neighbors[start:stop]
        ui = u[start:stop].unsqueeze(1)
        si = s[start:stop].unsqueeze(1)
        um = 0.5 * (ui + u[j])
        sm = 0.5 * (si + s[j])
        du_nb = u[j] - ui
        ds_nb = s[j] - si
        psi = (((um / k_g - sm) * ds_nb) * wg).sum(dim=-1, keepdim=True)
        du_chunks.append((psi * du_nb).sum(dim=1))
        ds_chunks.append((psi * ds_nb).sum(dim=1))
    return torch.cat(du_chunks), torch.cat(ds_chunks)


def splicing_directed_loss(
    vu: torch.Tensor,
    vs: torch.Tensor,
    du_target: torch.Tensor,
    ds_target: torch.Tensor,
    u_scale: torch.Tensor,
    s_scale: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
    rate_reg: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Directed cosine loss aligning kinetic velocities with splicing-directed targets.

    Combines gene-equal (scale-normalised) spliced and unspliced cosine
    alignment with raw-scale spliced cosine alignment, plus mild log-rate
    regularisation keeping dimensionless ``beta`` and ``gamma`` :math:`O(1)`.

    Returns
    -------
    ``(total_loss, direction_loss, reg_loss)`` scalar tensors.
    """
    ds_own = (1.0 - F.cosine_similarity(vs / s_scale, ds_target / s_scale, dim=-1)).mean()
    du_own = (1.0 - F.cosine_similarity(vu / u_scale, du_target / u_scale, dim=-1)).mean()
    ds_raw = (1.0 - F.cosine_similarity(vs, ds_target, dim=-1)).mean()
    direction = ds_own + 0.5 * du_own + ds_raw
    if rate_reg > 0:
        reg = beta.clamp_min(1e-4).log().pow(2).mean() + gamma.clamp_min(1e-4).log().pow(2).mean()
        total = direction + rate_reg * reg
    else:
        reg = torch.zeros_like(direction)
        total = direction
    return total, direction, reg
