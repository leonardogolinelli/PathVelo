"""Neural network components and losses of PathVelo.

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

import warnings
from typing import NamedTuple

import numpy as np
import scipy.sparse as sp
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

    Each active membership's magnitude is parameterised through a softplus and
    multiplied by a fixed ``+1`` / ``-1`` sign buffer ``signs[g, p]`` (computed
    deterministically via :func:`pathvelo.convex_program_signs`). This breaks
    per-program sign symmetry across seeds while allowing both positively and
    negatively associated member genes.

    Parameters
    ----------
    mask
        Binary tensor of shape ``(n_genes, n_programs)``; ``mask[g, p] = 1`` if
        gene ``g`` belongs to program ``p``.
    signs
        Optional ``(n_genes, n_programs)`` tensor of ``+1`` / ``-1`` signs.
        Defaults to all ``+1`` when omitted. Kept separate from the binary
        ``mask`` so membership queries (gene counts, contribution breakdowns)
        never lose negative members.
    """

    def __init__(
        self,
        mask: torch.Tensor,
        signs: torch.Tensor | None = None,
    ):
        super().__init__()
        n_genes, n_programs = mask.shape
        self.register_buffer("mask", mask.to(torch.float32))
        sign_buf = torch.ones_like(self.mask) if signs is None else signs.to(torch.float32)
        self.register_buffer("signs", sign_buf)
        self.linear = nn.Linear(n_programs, n_genes)
        # Start every magnitude at softplus(0). Starting lower leaves the softplus in its
        # flat region, where gradients are small and the autoencoder trains much slower.
        nn.init.zeros_(self.linear.weight)

    @property
    def weight(self) -> torch.Tensor:
        """Effective ``(n_genes, n_programs)`` weights, zero outside the mask."""
        return F.softplus(self.linear.weight) * self.signs * self.mask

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


def _cell_positive_q25_torch(s: torch.Tensor) -> torch.Tensor:
    """Per-cell 25th percentile of strictly positive entries in ``s`` (linear interpolation)."""
    pos = s > 0
    counts = pos.sum(dim=-1)
    masked = torch.where(pos, s, torch.full_like(s, float("inf")))
    sorted_vals, _ = torch.sort(masked, dim=-1)
    idx_f = 0.25 * (counts.to(dtype=s.dtype) - 1.0).clamp_min(0.0)
    lo = idx_f.floor().to(dtype=torch.long)
    hi = torch.minimum((lo + 1).clamp_max(s.shape[-1] - 1), (counts - 1).clamp_min(0))
    frac = idx_f - lo.to(dtype=s.dtype)
    has_pos = counts > 0
    v_lo = torch.where(has_pos, sorted_vals.gather(-1, lo.unsqueeze(-1)).squeeze(-1), 0.0)
    v_hi = torch.where(has_pos, sorted_vals.gather(-1, hi.unsqueeze(-1)).squeeze(-1), 0.0)
    return v_lo + frac * (v_hi - v_lo)


class PathVeloModule(nn.Module):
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
    decoder_signs
        Optional ``(n_genes, n_programs)`` tensor of ``+1`` / ``-1`` signs for
        the masked decoder (typically computed by
        :func:`pathvelo.convex_program_signs`). Defaults to all ``+1``.
    gene_scale
        Per-gene factor by which total expression is divided before it enters
        the encoder and before it is compared with the reconstruction.
    u_scale, s_scale
        Per-gene standard deviations of unspliced and spliced abundances. Used
        to parameterise the capture-calibrated kinetic ODE so network outputs
        remain :math:`O(1)` across genes regardless of intron capture
        efficiency. Defaults to ones (uncalibrated ODE).
    program_projection
        How scaled total gene velocity ``(du/dt + ds/dt) / gene_scale`` is
        projected into gene-program space:

        * ``'pinv'`` (default): primal ridge pseudoinverse of the linear
          masked decoder, ``W (W^T W + ridge * I)^{-1}``. Lives in the same
          primal tangent space as the latent activities ``z`` (fixing Gram
          distortion across overlapping programs) while remaining strictly
          linear in ``W``.
        * ``'jvp'``: exact encoder Jacobian pushforward
          ``(d Enc(x) / d x) @ v``.
        * ``'dual'``: covariant transpose ``v @ W`` (legacy v0.10 default).
    projection_ridge
        Ridge regularisation ``lambda`` used when ``program_projection='pinv'``
        (default ``0.1``).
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
        n_batches: int = 0,
        n_prior_components: int = 32,
        depth_conditioning: bool = False,
        depth_stats: tuple[float, float, float, float, float] = (0.35, 1.0, 1.0, 0.0, 1.0),
        n_query_batches: int = 0,
        query_obs_mask: torch.Tensor | None = None,
        query_orth_basis: torch.Tensor | None = None,
        decoder_signs: torch.Tensor | None = None,
        gene_scale: torch.Tensor | None = None,
        u_scale: torch.Tensor | None = None,
        s_scale: torch.Tensor | None = None,
        program_projection: str = "pinv",
        projection_ridge: float = 0.1,
        degradation: str = "cell",
        mode: str = "splicing",
        time_scale: float = 1.0,
    ):
        super().__init__()
        if program_projection not in ("pinv", "jvp", "dual"):
            raise ValueError("program_projection must be 'pinv', 'jvp' or 'dual'.")
        if projection_ridge <= 0:
            raise ValueError("projection_ridge must be strictly positive.")
        if mode not in ("splicing", "labeling", "expression"):
            raise ValueError("mode must be 'splicing', 'labeling', or 'expression'.")
        if time_scale <= 0:
            raise ValueError("time_scale must be strictly positive.")
        if n_batches < 0 or n_batches == 1:
            raise ValueError("n_batches must be 0 or at least 2.")
        if n_batches > 0 and mode != "expression":
            raise ValueError("n_batches > 0 is only supported in mode='expression'.")
        if depth_conditioning and mode != "expression":
            raise ValueError("depth_conditioning is only supported in mode='expression'.")
        if n_query_batches < 0:
            raise ValueError("n_query_batches must be non-negative.")
        if n_query_batches > 0 and mode != "expression":
            raise ValueError("n_query_batches > 0 is only supported in mode='expression'.")
        if n_prior_components < 0:
            raise ValueError("n_prior_components must be non-negative.")
        n_genes, n_latent = mask.shape
        self.n_genes = n_genes
        self.n_latent = n_latent
        self.n_batches = int(n_batches)
        self.n_prior_components = int(n_prior_components) if self.n_batches > 0 else 0
        self.depth_conditioning = bool(depth_conditioning)
        self.n_query_batches = int(n_query_batches)
        self.program_projection = program_projection
        self.projection_ridge = projection_ridge
        self.mode = mode
        scale = torch.ones(n_genes) if gene_scale is None else gene_scale.to(torch.float32)
        u_sc = torch.ones(n_genes) if u_scale is None else u_scale.to(torch.float32)
        s_sc = torch.ones(n_genes) if s_scale is None else s_scale.to(torch.float32)
        self.register_buffer("gene_scale", scale)
        self.register_buffer("u_scale", u_sc.clamp_min(1e-6))
        self.register_buffer("s_scale", s_sc.clamp_min(1e-6))
        self.register_buffer("time_scale", torch.tensor(float(time_scale), dtype=torch.float32))
        if self.depth_conditioning:
            self.register_buffer(
                "depth_stats", torch.tensor([float(v) for v in depth_stats], dtype=torch.float32)
            )
        else:
            self.depth_stats: torch.Tensor | None = None

        n_enc_in = n_genes + self.n_batches + (1 if self.depth_conditioning else 0)
        self.encoder = Encoder(n_enc_in, n_latent, n_hidden, n_layers, dropout)
        self.decoder = MaskedLinearDecoder(mask, signs=decoder_signs)

        self.batch_bias: nn.Parameter | None = (
            nn.Parameter(torch.zeros(self.n_batches, n_genes)) if self.n_batches > 0 else None
        )
        if self.n_query_batches > 0:
            self.query_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.n_query_batches, n_genes)
            )
            self.query_enc_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.n_query_batches, n_hidden)
            )
            obs_m = (
                torch.ones(n_genes, dtype=torch.float32)
                if query_obs_mask is None
                else query_obs_mask.to(torch.float32)
            )
            self.register_buffer("query_obs_mask", obs_m)
            if query_orth_basis is not None:
                self.register_buffer("query_orth_basis", query_orth_basis.to(torch.float32))
            else:
                self.query_orth_basis: torch.Tensor | None = None
        else:
            self.query_bias = None
            self.query_enc_bias = None
            if query_obs_mask is not None:
                self.register_buffer("query_obs_mask", query_obs_mask.to(torch.float32))
            else:
                self.query_obs_mask: torch.Tensor | None = None
            self.query_orth_basis = None
        self.prior_logits: nn.Parameter | None = None
        self.prior_means: nn.Parameter | None = None
        if self.n_batches > 0 and self.n_prior_components > 0:
            k_comp = self.n_prior_components
            self.prior_logits = nn.Parameter(torch.zeros(k_comp))
            self.prior_means = nn.Parameter(torch.randn(k_comp, n_latent) * 0.05)

        self.cluster_embedding: nn.Embedding | None = None
        self.rate_decoder: RateDecoder | None = None
        if mode != "expression":
            n_rate_input = n_latent
            if n_clusters > 0:
                self.cluster_embedding = nn.Embedding(n_clusters, cluster_embedding_dim)
                nn.init.normal_(self.cluster_embedding.weight, std=0.01)
                n_rate_input += cluster_embedding_dim
            self.rate_decoder = RateDecoder(
                n_rate_input, n_genes, n_hidden, n_layers, dropout, degradation
            )
        # Per-gene labeling capture efficiency c_g = sigmoid(logit_capture) in (0, 1)
        # used in metabolic-labelling pulse-ODE supervision when labeling_time is provided.
        self.logit_capture: nn.Parameter | None = (
            nn.Parameter(torch.zeros(n_genes)) if mode == "labeling" else None
        )

    @property
    def capture_ratio(self) -> torch.Tensor:
        """Per-gene unspliced/spliced (or new/total) scale ratio ``c_g = u_scale / s_scale``."""
        return self.u_scale / self.s_scale

    # ------------------------------------------------------------------ VAE

    def centered_batch_bias(self) -> torch.Tensor | None:
        """Zero-mean per-batch gene bias ``(n_batches, n_genes)`` in scaled units."""
        if self.batch_bias is None:
            return None
        return self.batch_bias - self.batch_bias.mean(dim=0, keepdim=True)

    def total_expression(self, u: torch.Tensor | None, s: torch.Tensor) -> torch.Tensor:
        """Total abundance entering the VAE: ``u + s`` in splicing mode, ``s`` otherwise."""
        if self.mode == "splicing":
            if u is None:
                raise ValueError("unspliced tensor `u` is required in mode='splicing'.")
            return u + s
        return s

    def effective_query_bias(self) -> torch.Tensor | None:
        """Observed-gene masked per-query-batch bias ``(n_query_batches, n_genes)``, or None."""
        if self.query_bias is None:
            return None
        delta = self.query_bias
        if self.query_obs_mask is not None:
            delta = delta * self.query_obs_mask.unsqueeze(0)
        if self.query_orth_basis is not None and self.query_orth_basis.shape[1] > 0:
            delta = delta - (delta @ self.query_orth_basis) @ self.query_orth_basis.T
        return delta

    def cell_depth_features(
        self, s: torch.Tensor, obs_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-cell heteroscedastic MSE precision ``w_i`` and standardized ``log(w_i)``."""
        if self.depth_stats is None:
            ones = torch.ones(s.shape[0], device=s.device, dtype=s.dtype)
            return ones, torch.zeros_like(ones)
        c_het, scale, w_mean, logw_mean, logw_std = self.depth_stats.unbind(0)
        mask_use = obs_mask
        if mask_use is None and self.query_obs_mask is not None:
            mask_use = self.query_obs_mask > 0.5
        s_for_q = s[:, mask_use] if mask_use is not None else s
        q25 = _cell_positive_q25_torch(s_for_q)
        w_raw = 1.0 / (1.0 + c_het * (q25 / scale.clamp_min(1e-6)).pow(2))
        w = w_raw / w_mean.clamp_min(1e-6)
        logw = (torch.log(w.clamp_min(1e-4)) - logw_mean) / logw_std.clamp_min(1e-6)
        return w, logw

    def encode(
        self,
        u: torch.Tensor | None,
        s: torch.Tensor,
        batch: torch.Tensor | None = None,
        cell_logw: torch.Tensor | None = None,
        query_batch: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Posterior mean and log-variance given the input expression tensor(s)."""
        x_sc = self.total_expression(u, s) / self.gene_scale
        if query_batch is not None:
            if self.query_bias is None or self.query_enc_bias is None:
                raise ValueError("This model has no query adapters; call map_query() first.")
            q_delta = self.effective_query_bias()
            assert q_delta is not None
            is_q = query_batch >= 0
            if bool(is_q.all()):
                x_in = x_sc - q_delta[query_batch]
                oh_ref = (
                    torch.zeros((len(s), self.n_batches), device=s.device, dtype=x_sc.dtype)
                    if self.n_batches > 0
                    else None
                )
                enc_delta = self.query_enc_bias[query_batch]
            else:
                qb_safe = query_batch.clamp_min(0)
                q_off = q_delta[qb_safe]
                if self.n_batches > 0:
                    if batch is None:
                        raise ValueError("Mixed seen/unseen query requires reference `batch`.")
                    ref_delta = self.centered_batch_bias()
                    assert ref_delta is not None
                    rb_safe = batch.clamp_min(0)
                    r_off = ref_delta[rb_safe]
                    off = torch.where(is_q.unsqueeze(-1), q_off, r_off)
                    oh_all = F.one_hot(rb_safe, num_classes=self.n_batches).to(dtype=x_sc.dtype)
                    oh_ref = torch.where(is_q.unsqueeze(-1), torch.zeros_like(oh_all), oh_all)
                else:
                    off = torch.where(is_q.unsqueeze(-1), q_off, torch.zeros_like(q_off))
                    oh_ref = None
                x_in = x_sc - off
                q_eb = self.query_enc_bias[qb_safe]
                enc_delta = torch.where(is_q.unsqueeze(-1), q_eb, torch.zeros_like(q_eb))
            parts: list[torch.Tensor] = [x_in]
            if oh_ref is not None:
                parts.append(oh_ref)
            if self.depth_conditioning:
                if cell_logw is None:
                    _, cell_logw = self.cell_depth_features(s)
                parts.append(cell_logw.to(dtype=x_sc.dtype).unsqueeze(-1))
            enc_in = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
            # Add query encoder adapter strictly pre-LayerNorm (exact scArches body[0] surgery).
            h = self.encoder.body[0](enc_in) + enc_delta
            for layer in self.encoder.body[1:]:
                h = layer(h)
            return self.encoder.mean(h), self.encoder.logvar(h)

        if self.n_batches == 0 and not self.depth_conditioning:
            return self.encoder(x_sc)
        parts = []
        if self.n_batches > 0:
            if batch is None:
                raise ValueError("This model was built with batch conditioning; pass `batch`.")
            delta = self.centered_batch_bias()
            assert delta is not None
            x_in = x_sc - delta[batch]
            oh = F.one_hot(batch, num_classes=self.n_batches).to(dtype=x_sc.dtype)
            parts.extend((x_in, oh))
        else:
            parts.append(x_sc)
        if self.depth_conditioning:
            if cell_logw is None:
                _, cell_logw = self.cell_depth_features(s)
            parts.append(cell_logw.to(dtype=x_sc.dtype).unsqueeze(-1))
        return self.encoder(torch.cat(parts, dim=-1))

    @staticmethod
    def sample(
        mean: torch.Tensor, logvar: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Reparameterised sample from ``N(mean, exp(logvar))``."""
        noise = torch.empty_like(mean).normal_(generator=generator)
        return mean + noise * torch.exp(0.5 * logvar)

    def decode(
        self,
        z: torch.Tensor,
        batch: torch.Tensor | None = None,
        query_batch: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reconstruct scaled total expression from activities (with batch/query offsets)."""
        recon = self.decoder(z)
        if query_batch is not None:
            q_delta = self.effective_query_bias()
            assert q_delta is not None
            is_q = query_batch >= 0
            if bool(is_q.all()):
                return recon + q_delta[query_batch]
            qb_safe = query_batch.clamp_min(0)
            q_off = q_delta[qb_safe]
            if self.n_batches > 0:
                if batch is None:
                    raise ValueError("Mixed seen/unseen query requires reference `batch`.")
                ref_delta = self.centered_batch_bias()
                assert ref_delta is not None
                r_off = ref_delta[batch.clamp_min(0)]
                off = torch.where(is_q.unsqueeze(-1), q_off, r_off)
            else:
                off = torch.where(is_q.unsqueeze(-1), q_off, torch.zeros_like(q_off))
            return recon + off
        if self.n_batches > 0:
            if batch is None:
                raise ValueError("This model was built with batch conditioning; pass `batch`.")
            delta = self.centered_batch_bias()
            assert delta is not None
            recon = recon + delta[batch]
        return recon

    def kl_loss(self, mean: torch.Tensor, logvar: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """KL divergence ``KL(q(z|x, b) || p(z))`` (analytic N(0,I) or unit-variance MoG prior)."""
        if self.prior_means is None or self.prior_logits is None:
            return kl_divergence(mean, logvar)
        # Exact analytic negative entropy E_q[log q(z)] (omitting -0.5 * D * log(2*pi), which
        # cancels identically against log_comp below) for lower variance and clean logvar gradients.
        # Fixed unit-variance components N(m_k, I) reward merging identical cell types across
        # batches (saving log(B) nats) while letting unbalanced/missing-type batches occupy subsets.
        neg_entropy = -0.5 * (1.0 + logvar).sum(dim=-1)
        log_pi = F.log_softmax(self.prior_logits, dim=0)
        diff = z.unsqueeze(1) - self.prior_means.unsqueeze(0)
        log_comp = -0.5 * diff.pow(2).sum(dim=-1)
        log_p = torch.logsumexp(log_pi.unsqueeze(0) + log_comp, dim=-1)
        return (neg_entropy - log_p).mean()

    # ------------------------------------------------------------- velocity

    def velocity(
        self,
        u: torch.Tensor,
        s: torch.Tensor,
        z: torch.Tensor,
        cluster: torch.Tensor | None = None,
    ) -> Velocity:
        """Velocity from capture-calibrated splicing or metabolic-labelling kinetics.

        In ``mode='splicing'`` (default), with capture scale ratio
        ``c_g = u_scale / s_scale``:

        .. math::
            \\dot u = c_g \\alpha - \\beta u, \\qquad
            \\dot s = (\\beta / c_g) u - \\gamma s.

        In ``mode='labeling'`` (``u = new``, ``s = total``), total RNA follows
        one-step synthesis-degradation kinetics:

        .. math::
            \\dot r = \\alpha - \\gamma r

        returned in ``Velocity.spliced`` (with ``Velocity.unspliced = 0`` so
        ``unspliced + spliced == dr/dt`` with zero double-counting).
        """
        if self.rate_decoder is None:
            raise RuntimeError(
                "Velocity is not available in mode='expression'; initialize PathVelo with "
                "mode='splicing' or mode='labeling'."
            )
        h = z
        if self.cluster_embedding is not None:
            if cluster is None:
                raise ValueError("This model was built with cluster embeddings; pass `cluster`.")
            h = torch.cat([z, self.cluster_embedding(cluster)], dim=-1)
        a_r, beta, gamma = self.rate_decoder(h)
        alpha = a_r * self.s_scale
        if self.mode == "labeling":
            vs = alpha - gamma * s
            vu = torch.zeros_like(vs)
            return Velocity(vu, vs, alpha, torch.ones_like(gamma), gamma)
        vu = a_r * self.u_scale - beta * u
        vs = (beta * (self.s_scale / self.u_scale)) * u - gamma * s
        return Velocity(vu, vs, alpha, beta, gamma)

    def predicted_new(
        self, alpha: torch.Tensor, gamma: torch.Tensor, labeling_time: torch.Tensor
    ) -> torch.Tensor:
        """Exact analytical labeled RNA after a pulse of duration ``labeling_time``:

        .. math::
            \\hat n_{ig} = c_g\\,\\alpha_{ig}\\,\\frac{1 - e^{-\\gamma_{ig} t_{L,i}}}{\\gamma_{ig}}.
        """
        if self.logit_capture is None:
            raise RuntimeError("predicted_new is only available when mode='labeling'.")
        c_g = torch.sigmoid(self.logit_capture)
        tl = labeling_time.unsqueeze(-1) if labeling_time.ndim == 1 else labeling_time
        g = gamma.clamp_min(1e-4)
        gt = g * tl
        factor = torch.where(gt > 1e-4, -torch.expm1(-gt) / g, tl * (1.0 - 0.5 * gt))
        return c_g * alpha * factor

    def program_projection_matrix(
        self, *, method: str | None = None, ridge: float | None = None
    ) -> torch.Tensor:
        """Linear ``(n_genes, n_programs)`` matrix mapping scaled gene velocity to programs.

        For ``method='pinv'`` returns the primal ridge pseudoinverse
        ``W (W^T W + ridge * I)^{-1}`` of the linear masked decoder
        ``x = W z + b``. For ``method='dual'`` returns ``W``.
        """
        mode = self.program_projection if method is None else method
        w = self.decoder.weight
        if mode == "dual":
            return w
        if mode == "pinv":
            lam = self.projection_ridge if ridge is None else ridge
            gram = w.T @ w + lam * torch.eye(self.n_latent, device=w.device, dtype=w.dtype)
            return torch.linalg.solve(gram, w.T).T
        raise ValueError(f"No fixed linear matrix for program_projection={mode!r}.")

    def project_to_programs(
        self,
        velocity: torch.Tensor,
        *,
        x: torch.Tensor | None = None,
        method: str | None = None,
    ) -> torch.Tensor:
        """Gene-program velocity from total gene velocity ``du/dt + ds/dt``.

        By default uses ``self.program_projection``:

        * ``'pinv'``: primal least-squares inverse ``(v / gene_scale) @ W^+``
          of the linear masked decoder ``(u + s) / gene_scale ~ W z``.
        * ``'jvp'``: exact encoder Jacobian pushforward
          ``J_enc(x / gene_scale) @ (v / gene_scale)`` (requires ``x = u + s``).
        * ``'dual'``: covariant transpose ``(v / gene_scale) @ W``.
        """
        mode = self.program_projection if method is None else method
        v_scaled = velocity / self.gene_scale
        if mode == "jvp":
            if x is None:
                raise ValueError("`x = u + s` is required when program_projection='jvp'.")
            x_scaled = x / self.gene_scale
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=".*torch.jit.script.*", category=FutureWarning
                )
                _, v_gp = torch.func.jvp(lambda inp: self.encoder(inp)[0], (x_scaled,), (v_scaled,))
            return v_gp
        return v_scaled @ self.program_projection_matrix(method=mode)


# ---------------------------------------------------------------------- losses


def kl_divergence(mean: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL divergence from ``N(mean, exp(logvar))`` to a standard normal, batch mean."""
    return (-0.5 * (1 + logvar - mean.pow(2) - logvar.exp()).sum(dim=1)).mean()


def _build_random_walk_csr(
    graph: sp.spmatrix,
    device: torch.device,
    batch: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-stochastic random-walk matrix ``P = D^{-1}(A + I)`` as a torch CSR tensor.

    Cross-batch edges are stripped before row-normalisation whenever ``batch``
    is provided so diffusion of sufficient statistics never crosses technical
    replicate boundaries.
    """
    g = sp.csr_matrix(graph > 0, dtype=np.float32)
    if batch is not None:
        coo = g.tocoo()
        b_np = batch.detach().cpu().numpy()
        same = b_np[coo.row] == b_np[coo.col]
        g = sp.csr_matrix(
            (coo.data[same], (coo.row[same], coo.col[same])),
            shape=g.shape,
            dtype=np.float32,
        )
    g = ((g + g.T + sp.identity(g.shape[0], dtype=np.float32, format="csr")) > 0).astype(np.float32)
    deg = np.asarray(g.sum(axis=1)).ravel()
    p_mat = (sp.diags(1.0 / np.maximum(deg, 1.0)) @ g).tocsr()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        warnings.filterwarnings("ignore", message="Sparse invariant checks are implicitly disabled")
        return torch.sparse_csr_tensor(
            torch.from_numpy(p_mat.indptr.astype(np.int64)),
            torch.from_numpy(p_mat.indices.astype(np.int64)),
            torch.from_numpy(p_mat.data.astype(np.float32)),
            size=p_mat.shape,
            device=device,
        )


@torch.no_grad()
def splicing_directed_targets(
    u: torch.Tensor,
    s: torch.Tensor,
    neighbors: torch.Tensor,
    gene_quality: torch.Tensor | None = None,
    batch: torch.Tensor | None = None,
    graph: sp.spmatrix | None = None,
    k_diffusion_steps: int = 50,
    k_diffusion_prior: float = 0.05,
    consensus_gate: float = 0.1,
    batch_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Local directed velocity targets from the antisymmetric midpoint splicing integral.

    For each directed neighbour edge ``(i, j)`` in the kNN graph, computes

    .. math::
        \\psi_{ij} = \\sum_{g=1}^G w_g
            \\left(\\frac{u_{ig} + u_{jg}}{2 k_{ij,g}} - \\frac{s_{ig} + s_{jg}}{2}\\right)
            (s_{jg} - s_{ig})

    where :math:`w_g \\propto q_g / \\sigma_{s,g}` weights genes linearly by
    amplitude and data-only signal quality ``q_g``.

    When ``graph`` (an ``(n_cells, n_cells)`` connectivity matrix) is given and
    ``k_diffusion_steps > 0``, sufficient statistics ``(u * s, s * s)`` are
    diffused for ``k_diffusion_steps`` random-walk steps on the symmetrised
    (within-batch) graph and averaged symmetrically across each edge ``(i, j)``
    with shrinkage ``k_diffusion_prior`` toward the global (or per-batch)
    sufficient statistics:

    .. math::
        k_{ij,g} = \\frac{\\tfrac{1}{2}(\\tilde{a}_{ig} + \\tilde{a}_{jg}) + \\alpha \\bar{a}_g}
                         {\\tfrac{1}{2}(\\tilde{b}_{ig} + \\tilde{b}_{jg}) + \\alpha \\bar{b}_g}.

    Because :math:`k_{ij,g} = k_{ji,g}` identically, exact edge antisymmetry
    :math:`\\psi_{ji} = -\\psi_{ij}` is preserved while allowing calibration to
    adapt smoothly across lineages in multi-organ atlases and automatically
    collapsing toward global :math:`k_g` on single-organ graphs. When ``graph``
    is omitted or ``k_diffusion_steps == 0``, falls back to global (or
    conjugate-shrunk per-batch, prior strength 20 cells) :math:`k_g`.

    When ``consensus_gate > 0`` and ``n_genes >= 3``, applies one rare-lineage-
    safe leave-one-gene-out consensus gate: each gene's conditional directional
    agreement :math:`a_g` is evaluated only over edges where gene ``g`` is
    active (normalised by :math:`\\sum |\\tau_{ij,g}|`) and multiplied into
    :math:`w_g` via ``clip(a_g / consensus_gate, 0, 1)``, suppressing the small
    minority of genes with systematically opposing kinetics without inflating
    null datasets or silencing rare-lineage markers.

    Returns
    -------
    ``(du_target, ds_target)`` tensors of shape ``(n_cells, n_genes)``.
    """
    if k_diffusion_steps < 0:
        raise ValueError("k_diffusion_steps must be non-negative.")
    if k_diffusion_prior < 0:
        raise ValueError("k_diffusion_prior must be non-negative.")
    if consensus_gate < 0:
        raise ValueError("consensus_gate must be non-negative.")

    device = u.device
    n_cells, n_genes = u.shape
    s_std = s.std(dim=0).clamp_min(1e-6)
    us_glob = (u * s).mean(dim=0)
    ss_glob = (s * s).mean(dim=0).clamp_min(1e-8)
    k_global = (us_glob / ss_glob).clamp_min(1e-4)

    if gene_quality is None:
        raw_w = 1.0 / s_std
    else:
        raw_w = gene_quality.to(u) / s_std
        if float(raw_w.sum()) <= 1e-12:
            raw_w = 1.0 / s_std
    wg = raw_w / raw_w.sum().clamp_min(1e-12)

    # Chunked per-batch sufficient statistics avoid allocating full-batch u[idx]/s[idx] copies.
    us_prior_b: torch.Tensor | None = None
    ss_prior_b: torch.Tensor | None = None
    k_batch: torch.Tensor | None = None
    if batch is not None:
        n_b = int(batch.max().item()) + 1
        us_prior_b = torch.empty((n_b, n_genes), device=device, dtype=u.dtype)
        ss_prior_b = torch.empty((n_b, n_genes), device=device, dtype=u.dtype)
        k_batch = torch.empty((n_b, n_genes), device=device, dtype=u.dtype)
        prior_cells = 20.0
        for b_id in range(n_b):
            idx = torch.nonzero(batch == b_id, as_tuple=False).squeeze(1)
            if len(idx) < 2:
                us_prior_b[b_id] = us_glob
                ss_prior_b[b_id] = ss_glob
                k_batch[b_id] = k_global
                continue
            us_sum = torch.zeros(n_genes, device=device, dtype=u.dtype)
            ss_sum = torch.zeros(n_genes, device=device, dtype=u.dtype)
            for start in range(0, len(idx), 4096):
                sub = idx[start : start + 4096]
                us_sum += (u[sub] * s[sub]).sum(dim=0)
                ss_sum += (s[sub] * s[sub]).sum(dim=0)
            us_prior_b[b_id] = us_sum / len(idx)
            ss_prior_b[b_id] = (ss_sum / len(idx)).clamp_min(1e-8)
            k_batch[b_id] = (
                (us_sum + prior_cells * us_glob) / (ss_sum + prior_cells * ss_glob).clamp_min(1e-8)
            ).clamp_min(1e-4)

    # Optional graph-diffused sufficient statistics (sequential + CPU offload on very large panels).
    use_diffusion = graph is not None and k_diffusion_steps > 0
    offload_diff = False
    us_diff: torch.Tensor | None = None
    ss_diff: torch.Tensor | None = None
    if use_diffusion:
        p_csr = _build_random_walk_csr(graph, device, batch=batch)
        offload_diff = device.type == "cuda" and u.numel() > 200_000_000
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
            us_d = (u * s).contiguous()
            for _ in range(k_diffusion_steps):
                us_d = torch.sparse.mm(p_csr, us_d)
            if offload_diff:
                us_diff = us_d.cpu()
                del us_d
                torch.cuda.empty_cache()
            else:
                us_diff = us_d
            ss_d = (s * s).contiguous()
            for _ in range(k_diffusion_steps):
                ss_d = torch.sparse.mm(p_csr, ss_d)
        if offload_diff:
            ss_diff = ss_d.cpu()
            del ss_d
        else:
            ss_diff = ss_d
        del p_csr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    bs = batch_size if batch_size is not None else (256 if n_genes > 2500 else 512)

    def _edge_k(start: int, stop: int, j: torch.Tensor) -> torch.Tensor:
        if not use_diffusion:
            return k_batch[batch[start:stop]].unsqueeze(1) if k_batch is not None else k_global
        assert us_diff is not None and ss_diff is not None
        if offload_diff:
            j_cpu = j.cpu()
            us_m = 0.5 * (us_diff[start:stop].unsqueeze(1) + us_diff[j_cpu]).to(
                device, non_blocking=True
            )
            ss_m = 0.5 * (ss_diff[start:stop].unsqueeze(1) + ss_diff[j_cpu]).to(
                device, non_blocking=True
            )
        else:
            us_m = 0.5 * (us_diff[start:stop].unsqueeze(1) + us_diff[j])
            ss_m = 0.5 * (ss_diff[start:stop].unsqueeze(1) + ss_diff[j])
        if us_prior_b is not None and ss_prior_b is not None:
            us_p = us_prior_b[batch[start:stop]].unsqueeze(1)
            ss_p = ss_prior_b[batch[start:stop]].unsqueeze(1)
        else:
            us_p = us_glob
            ss_p = ss_glob
        return (
            (us_m + k_diffusion_prior * us_p) / (ss_m + k_diffusion_prior * ss_p).clamp_min(1e-8)
        ).clamp_min(1e-4)

    def _pass(
        weights: torch.Tensor, *, collect_agreement: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        du_out = torch.zeros_like(u)
        ds_out = torch.zeros_like(s)
        num_ag = (
            torch.zeros(n_genes, device=device, dtype=torch.float64) if collect_agreement else None
        )
        den_ag = (
            torch.zeros(n_genes, device=device, dtype=torch.float64) if collect_agreement else None
        )
        for start in range(0, n_cells, bs):
            stop = min(n_cells, start + bs)
            j = neighbors[start:stop]
            ui = u[start:stop].unsqueeze(1)
            si = s[start:stop].unsqueeze(1)
            uj = u[j]
            sj = s[j]
            du_nb = uj - ui
            ds_nb = sj - si
            um = 0.5 * (ui + uj)
            sm = 0.5 * (si + sj)
            k_ij = _edge_k(start, stop, j)
            tau = ((um / k_ij - sm) * ds_nb) * weights
            psi = tau.sum(dim=-1, keepdim=True)
            if batch is not None:
                same = (batch[j] == batch[start:stop].unsqueeze(1)).to(u.dtype).unsqueeze(-1)
                psi = psi * same
                if collect_agreement:
                    tau = tau * same
            if collect_agreement and num_ag is not None and den_ag is not None:
                # Leave-one-gene-out consensus sign prevents self-inclusion bias on null data.
                sgn_loo = torch.sign(psi - tau)
                num_ag += (sgn_loo * tau).sum(dim=(0, 1)).to(torch.float64)
                den_ag += tau.abs().sum(dim=(0, 1)).to(torch.float64)
            du_out[start:stop] = (psi * du_nb).sum(dim=1)
            ds_out[start:stop] = (psi * ds_nb).sum(dim=1)
        ag = (
            (num_ag / den_ag.clamp_min(1e-12)).to(u.dtype)
            if collect_agreement and num_ag is not None and den_ag is not None
            else None
        )
        return du_out, ds_out, ag

    if consensus_gate > 0 and n_genes >= 3:
        du_0, ds_0, ag = _pass(wg, collect_agreement=True)
        assert ag is not None
        gate = (ag / consensus_gate).clamp(0.0, 1.0)
        wg_gated = wg * gate
        if float(wg_gated.sum()) > 1e-12:
            del du_0, ds_0
            wg_gated = wg_gated / wg_gated.sum()
            du_out, ds_out, _ = _pass(wg_gated, collect_agreement=False)
            return du_out, ds_out
        return du_0, ds_0

    du_out, ds_out, _ = _pass(wg, collect_agreement=False)
    return du_out, ds_out


def _scale_invariant_cosine(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-cell cosine similarity invariant to global rescaling of ``pred`` and ``target``."""
    p_norm = pred.norm(dim=-1, keepdim=True)
    t_norm = target.norm(dim=-1, keepdim=True)
    # Relative epsilon avoids distorting small-magnitude inputs (e.g., 1e-3 scale).
    p_eps = (p_norm.detach().mean() * 1e-8).clamp_min(1e-30)
    t_eps = (t_norm.detach().mean() * 1e-8).clamp_min(1e-30)
    dot = (pred * target).sum(dim=-1)
    return dot / (p_norm.squeeze(-1).clamp_min(p_eps) * t_norm.squeeze(-1).clamp_min(t_eps))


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
    ds_own = (1.0 - _scale_invariant_cosine(vs / s_scale, ds_target / s_scale)).mean()
    du_own = (1.0 - _scale_invariant_cosine(vu / u_scale, du_target / u_scale)).mean()
    ds_raw = (1.0 - _scale_invariant_cosine(vs, ds_target)).mean()
    direction = ds_own + 0.5 * du_own + ds_raw
    if rate_reg > 0:
        reg = beta.clamp_min(1e-4).log().pow(2).mean() + gamma.clamp_min(1e-4).log().pow(2).mean()
        total = direction + rate_reg * reg
    else:
        reg = torch.zeros_like(direction)
        total = direction
    return total, direction, reg


def labeling_directed_loss(
    vr: torch.Tensor,
    dr_target: torch.Tensor,
    r_scale: torch.Tensor,
    gamma: torch.Tensor,
    *,
    n_obs: torch.Tensor | None = None,
    n_hat: torch.Tensor | None = None,
    n_scale: torch.Tensor | None = None,
    valid_pulse: torch.Tensor | None = None,
    pulse_ode_weight: float = 0.5,
    rate_reg: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Directed cosine loss for metabolic-labeling kinetics (with optional pulse-ODE fit).

    Returns ``(total_loss, direction_loss, reg_loss, pulse_loss)`` scalar tensors.
    ``rate_reg`` stays active alongside the pulse-ODE term so ``gamma`` remains
    regularised even when pulse supervision is enabled.
    """
    dr_own = (1.0 - _scale_invariant_cosine(vr / r_scale, dr_target / r_scale)).mean()
    dr_raw = (1.0 - _scale_invariant_cosine(vr, dr_target)).mean()
    direction = dr_own + dr_raw

    if rate_reg > 0:
        reg = gamma.clamp_min(1e-4).log().pow(2).mean()
    else:
        reg = torch.zeros_like(direction)

    if (
        n_obs is not None
        and n_hat is not None
        and n_scale is not None
        and valid_pulse is not None
        and bool(valid_pulse.any())
        and pulse_ode_weight > 0
    ):
        pulse = ((n_hat[valid_pulse] - n_obs[valid_pulse]) / n_scale).pow(2).mean()
    else:
        pulse = torch.zeros_like(direction)

    total = direction + rate_reg * reg + pulse_ode_weight * pulse
    return total, direction, reg, pulse
