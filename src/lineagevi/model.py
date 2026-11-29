"""High-level, AnnData-facing interface to LineageVI."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from . import pp, training
from ._utils import bh_adjust, positions, signed_rank_pvalues, to_dense
from .module import LineageVIModule

_PROGRAM_PROJECTIONS = ("pinv", "jvp", "dual")
_KINETIC_MODES = ("splicing", "labeling")

#: Model outputs that are averaged over posterior samples when ``n_samples > 0``.
_SAMPLED_OUTPUTS = (
    "reconstruction",
    "velocity",
    "velocity_u",
    "velocity_gp",
    "alpha",
    "beta",
    "gamma",
)


def steady_state_rates(
    u: np.ndarray, s: np.ndarray, quantile: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-gene ``(alpha, beta, gamma)`` of the steady-state velocity model.

    With the splicing rate fixed to one, the degradation rate of a gene is the
    slope of unspliced on spliced abundance among the cells in the extreme
    quantiles of spliced abundance, which are assumed to be close to steady
    state (La Manno et al., 2018). Used as a label-free diagnostic reference
    in :func:`lineagevi.metrics.steady_state_agreement`.
    """
    low, high = np.quantile(s, [quantile, 1 - quantile], axis=0)
    extreme = (s <= low) | (s >= high)
    gamma = (u * s * extreme).sum(0) / np.maximum((s * s * extreme).sum(0), 1e-8)
    return np.median(u, axis=0), np.ones(u.shape[1]), gamma


def convex_program_signs(
    expression: np.ndarray,
    mask: np.ndarray,
    ridge: float = 0.10,
    *,
    n_annotated: int | None = None,
) -> np.ndarray:
    """Deterministic, globally unique ``+1 / -1`` decoder weight signs from expression.

    Implements the Strictly Convex 1-Step Joint (``Convex1S``) sign rule on
    annotated programs, plus orthogonal top-``r`` SVD signs on any trailing
    block-diagonal unannotated residual factors (``n_annotated < n_programs``):

    1. Standardise every gene in ``expression`` to zero mean and unit variance.
    2. For each annotated program ``k``, compute the first principal component
       of its member genes via exact eigendecomposition of the member covariance
       matrix, oriented canonically so the loading sum is non-negative, and
       standardise the resulting program score ``A0[:, k]``.
    3. Holding ``A0`` fixed, solve one strictly convex ridge regression per
       gene ``g`` over only the annotated programs ``p(g)`` that contain ``g``:

       .. math::
           w_{g,p(g)} = \\left(A_{0,p(g)}^\\top A_{0,p(g)} + \\lambda N I\\right)^{-1}
                        A_{0,p(g)}^\\top Z_{:,g}

       and take ``sign(w_{g,k})`` (mapping exact zero to ``+1``).
    4. If ``n_annotated`` is smaller than ``n_programs``, assign the signs of
       the trailing ``r = n_programs - n_annotated`` unannotated factors from
       the canonically oriented top-``r`` right singular vectors of the
       standardised orphan-gene block.

    Returns
    -------
    Float32 array of shape ``(n_genes, n_programs)`` with ``+1`` / ``-1`` on
    masked memberships and ``+1`` outside the mask.
    """
    if ridge <= 0:
        raise ValueError("ridge must be strictly positive.")
    x = np.asarray(expression, dtype=np.float64)
    binary = np.asarray(mask, dtype=bool)
    n_cells, n_genes = x.shape
    n_programs = binary.shape[1]
    n_ann = n_programs if n_annotated is None else int(n_annotated)
    if not (0 <= n_ann <= n_programs):
        raise ValueError("n_annotated must lie in [0, n_programs].")

    std = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(std > 1e-9, std, 1.0)
    signs = np.ones((n_genes, n_programs), dtype=np.float32)

    if n_ann > 0:
        bin_ann = binary[:, :n_ann]
        activities = np.zeros((n_cells, n_ann), dtype=np.float64)
        for k in range(n_ann):
            members = np.flatnonzero(bin_ann[:, k])
            if len(members) == 0:
                continue
            if len(members) == 1:
                score = z[:, members[0]].copy()
            else:
                sub = z[:, members]
                _, vecs = np.linalg.eigh((sub.T @ sub) / n_cells)
                v1 = vecs[:, -1]
                if v1.sum() < 0:
                    v1 = -v1
                score = sub @ v1
            s_std = score.std()
            activities[:, k] = (score - score.mean()) / (s_std if s_std > 1e-9 else 1.0)

        ata = activities.T @ activities
        atz = activities.T @ z
        penalty = ridge * n_cells
        for g in range(n_genes):
            progs = np.flatnonzero(bin_ann[g])
            if len(progs) == 0:
                continue
            gram = ata[np.ix_(progs, progs)] + penalty * np.eye(len(progs))
            weights = np.linalg.solve(gram, atz[progs, g])
            signs[g, progs] = np.where(weights >= 0, 1.0, -1.0).astype(np.float32)

    r_unann = n_programs - n_ann
    if r_unann > 0:
        orphans = binary[:, n_ann:].any(axis=1)
        if np.any(orphans):
            zo = z[:, orphans]
            _, _, vt = np.linalg.svd(zo, full_matrices=False)
            n_svd = min(r_unann, vt.shape[0])
            v = vt[:n_svd].T.copy()
            for k in range(n_svd):
                if v[:, k].sum() < 0:
                    v[:, k] = -v[:, k]
            signs[orphans, n_ann : n_ann + n_svd] = np.where(v >= 0, 1.0, -1.0).astype(np.float32)
    return signs


@dataclass
class PerturbationResult:
    """Effect of an in-silico perturbation on the cells it was applied to.

    ``genes`` and ``programs`` hold, per feature, the mean velocity before and
    after, their difference and a paired signed-rank test across cells.
    ``before`` and ``after`` are the full model outputs for the perturbed cells,
    whose positions in the AnnData are given by ``cells``.
    """

    genes: pd.DataFrame
    programs: pd.DataFrame
    cells: np.ndarray
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray]


def _effect_table(before: np.ndarray, after: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    """Mean velocity before and after a perturbation with a paired test, strongest first."""
    delta = (after - before).astype(np.float64)
    pval = signed_rank_pvalues(delta)
    table = pd.DataFrame(
        {
            "velocity_before": before.mean(0),
            "velocity_after": after.mean(0),
            "difference": delta.mean(0),
            "pval": pval,
            "padj": bh_adjust(pval),
        },
        index=pd.Index(names, name="feature"),
    )
    return table.iloc[np.lexsort((-np.abs(table["difference"]), table["padj"]))]


class LineageVI:
    """RNA velocity resolved at the level of gene programs.

    Parameters
    ----------
    adata
        Annotated data with smoothed unspliced and spliced abundances in
        ``adata.layers``, a binary gene x program mask in ``adata.varm`` and
        nearest-neighbour indices in ``adata.obsm``. See
        :func:`lineagevi.pp.preprocess` for a pipeline that produces all three.
    n_hidden, n_layers, dropout
        Size of the encoder and rate-decoder MLPs.
    cluster_key
        Optional column of ``adata.obs``. If given, a learned embedding of each
        cell's cluster is passed to the rate decoder alongside the latent state.
    cluster_embedding_dim
        Dimension of that embedding.
    batch_key
        Optional column of ``adata.obs`` identifying technical replicate
        batches. When given, splicing-directed velocity targets are computed
        strictly within each batch using per-batch empirical unspliced-to-
        spliced calibration ``k_{g,b}`` shrunk toward the global ratio. Do not
        pass confounded developmental timepoints here.
    unspliced_layer, spliced_layer
        Keys in ``adata.layers``.
    mask_key
        Key in ``adata.varm`` holding the binary gene x program mask.
    program_names_key
        Key in ``adata.uns`` holding one name per program (optional).
    neighbors_key
        Key in ``adata.obsm`` holding an ``(n_cells, k)`` integer array of
        neighbour indices, self excluded, nearest first.
    sign_ridge
        Ridge regularisation ``lambda`` passed to :func:`convex_program_signs`
        (``Convex1S``, default ``0.10``) to determine fixed per-membership
        ``+1 / -1`` decoder weight signs deterministically before training.
    program_projection
        How total gene velocity is mapped into gene-program space:

        * ``'pinv'`` (default): primal ridge pseudoinverse
          ``(v / gene_scale) @ W (W^T W + ridge * I)^{-1}`` of the linear
          masked decoder, keeping velocities in the same primal tangent space
          as the latent activities ``z`` and deconvolving overlapping programs.
        * ``'jvp'``: exact encoder Jacobian pushforward
          ``J_enc(x / gene_scale) @ (v / gene_scale)``.
        * ``'dual'``: covariant transpose ``(v / gene_scale) @ W`` (v0.10
          behaviour).
    projection_ridge
        Ridge regularisation ``lambda`` for ``program_projection='pinv'``
        (default ``0.1``).
    degradation
        ``'cell'`` (default): all three kinetic rates (transcription, splicing
        and degradation) are predicted per cell from the latent state.
        ``'gene'``: one learned degradation rate per gene, shared across cells.
    scale_genes
        In the autoencoder, divide the total expression of every gene by its
        standard deviation (default). All genes then weigh equally in the
        reconstruction loss; without it a few highly expressed genes dominate
        and most programs go unused.
    seed
        Seed for weight initialisation.
    device
        Torch device. Defaults to CUDA when available.

    Examples
    --------
    >>> import lineagevi as lvi
    >>> adata = lvi.datasets.simulate()
    >>> model = lvi.LineageVI(adata)
    >>> history = model.fit(epochs_vae=50, epochs_velocity=50)
    >>> model.annotate()  # adds velocity layers and gene-program velocity to adata
    """

    def __init__(
        self,
        adata: AnnData,
        *,
        mode: str = "splicing",
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
        cluster_key: str | None = None,
        cluster_embedding_dim: int = 32,
        batch_key: str | None = None,
        labeling_time_key: str | None = None,
        unspliced_layer: str | None = None,
        spliced_layer: str | None = None,
        mask_key: str = "mask",
        program_names_key: str = "terms",
        neighbors_key: str = "knn_indices",
        sign_ridge: float = 0.10,
        program_projection: str = "pinv",
        projection_ridge: float = 0.1,
        degradation: str = "cell",
        scale_genes: bool = True,
        seed: int = 0,
        device: str | torch.device | None = None,
    ):
        if mode not in _KINETIC_MODES:
            raise ValueError(f"mode must be one of {_KINETIC_MODES}.")
        if program_projection not in _PROGRAM_PROJECTIONS:
            raise ValueError(f"program_projection must be one of {_PROGRAM_PROJECTIONS}.")
        if degradation not in ("gene", "cell"):
            raise ValueError("degradation must be 'gene' or 'cell'.")
        if batch_key is not None and batch_key not in adata.obs:
            raise KeyError(f"adata.obs[{batch_key!r}] not found.")
        if labeling_time_key is not None:
            if mode != "labeling":
                raise ValueError("labeling_time_key can only be used with mode='labeling'.")
            if labeling_time_key not in adata.obs:
                raise KeyError(f"adata.obs[{labeling_time_key!r}] not found.")

        if unspliced_layer is None:
            unspliced_layer = "Mu" if mode == "splicing" else "Mn"
        if spliced_layer is None:
            spliced_layer = "Ms" if mode == "splicing" else "Mt"
        for layer in (unspliced_layer, spliced_layer):
            if layer not in adata.layers:
                raise KeyError(f"adata.layers[{layer!r}] not found.")
        if mask_key not in adata.varm:
            raise KeyError(
                f"adata.varm[{mask_key!r}] not found; see lineagevi.pp.add_gene_programs."
            )
        if neighbors_key not in adata.obsm:
            raise KeyError(
                f"adata.obsm[{neighbors_key!r}] not found; see lineagevi.pp.knn_indices."
            )

        mask = np.asarray(adata.varm[mask_key])
        if not np.isin(mask, (0, 1)).all():
            raise ValueError("The gene-program mask must be binary.")
        if (n_orphans := int((mask.sum(axis=1) == 0).sum())) > 0:
            warnings.warn(
                f"{n_orphans} genes belong to no program and can only be reconstructed by a "
                "constant; consider removing them or passing n_unannotated > 0.",
                stacklevel=2,
            )

        self.adata = adata
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.var_names = [str(g) for g in adata.var_names]
        names = adata.uns.get(program_names_key)
        self.program_names = (
            [str(n) for n in names]
            if names is not None and len(names) == mask.shape[1]
            else [f"GP_{i}" for i in range(mask.shape[1])]
        )
        u = to_dense(adata.layers[unspliced_layer])
        s = to_dense(adata.layers[spliced_layer])
        total = u + s if mode == "splicing" else s
        scale = total.std(axis=0) if scale_genes else np.ones(adata.n_vars)
        scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
        u_scale = np.where((u_std := u.std(axis=0)) > 0, u_std, 1.0).astype(np.float32)
        s_scale = np.where((s_std := s.std(axis=0)) > 0, s_std, 1.0).astype(np.float32)

        time_scale = 1.0
        if labeling_time_key is not None:
            t_raw = pd.to_numeric(adata.obs[labeling_time_key], errors="coerce").to_numpy(float)
            pos = t_raw[np.isfinite(t_raw) & (t_raw > 0)]
            if len(pos) > 0:
                time_scale = float(np.median(pos))

        n_annotated = adata.uns.get("n_annotated_programs")
        if n_annotated is not None:
            n_annotated = int(n_annotated)
            if not (0 <= n_annotated <= mask.shape[1]):
                n_annotated = None

        sign_tensor = torch.from_numpy(
            convex_program_signs(total, mask, ridge=sign_ridge, n_annotated=n_annotated)
        )

        self.cluster_categories: list[str] | None = None
        if cluster_key is not None:
            self.cluster_categories = sorted(adata.obs[cluster_key].astype(str).unique())

        self._hparams = dict(
            mode=mode,
            n_hidden=n_hidden,
            n_layers=n_layers,
            dropout=dropout,
            cluster_key=cluster_key,
            cluster_embedding_dim=cluster_embedding_dim,
            batch_key=batch_key,
            labeling_time_key=labeling_time_key,
            unspliced_layer=unspliced_layer,
            spliced_layer=spliced_layer,
            mask_key=mask_key,
            program_names_key=program_names_key,
            neighbors_key=neighbors_key,
            sign_ridge=sign_ridge,
            program_projection=program_projection,
            projection_ridge=projection_ridge,
            degradation=degradation,
            scale_genes=scale_genes,
            seed=seed,
        )
        torch.manual_seed(seed)
        self.module = LineageVIModule(
            torch.from_numpy(mask.astype(np.float32)),
            n_hidden=n_hidden,
            n_layers=n_layers,
            dropout=dropout,
            n_clusters=len(self.cluster_categories or ()),
            cluster_embedding_dim=cluster_embedding_dim,
            decoder_signs=sign_tensor,
            gene_scale=torch.from_numpy(scale),
            u_scale=torch.from_numpy(u_scale),
            s_scale=torch.from_numpy(s_scale),
            program_projection=program_projection,
            projection_ridge=projection_ridge,
            degradation=degradation,
            mode=mode,
            time_scale=time_scale,
        ).to(self.device)
        self.module.eval()
        self.history = pd.DataFrame()
        self.residual_: dict[str, object] | None = None

    @property
    def gene_scale(self) -> np.ndarray:
        """Per-gene factor by which total expression is divided inside the autoencoder."""
        return self.module.gene_scale.cpu().numpy()

    @property
    def capture_ratio(self) -> np.ndarray:
        """Per-gene unspliced-to-spliced scale ratio ``c_g = u_scale / s_scale``."""
        return self.module.capture_ratio.cpu().numpy()

    @property
    def decoder_signs(self) -> np.ndarray:
        """Per-membership ``+1 / -1`` sign matrix stored in the masked decoder."""
        return self.module.decoder.signs.cpu().numpy()

    def __repr__(self) -> str:
        clusters = len(self.cluster_categories or ())
        return (
            f"LineageVI(n_genes={self.module.n_genes}, n_programs={self.module.n_latent}, "
            f"n_clusters={clusters}, trained_epochs={len(self.history)})"
        )

    # ------------------------------------------------------------- training

    def fit(
        self,
        *,
        epochs_vae: int = 400,
        epochs_velocity: int = 150,
        batch_size: int = 256,
        lr_vae: float = 1e-2,
        lr_velocity: float = 5e-3,
        kl_weight: float = 1.0,
        kl_warmup_frac: float = 0.2,
        n_neighbors: int | None = None,
        rate_reg: float = 1e-2,
        k_diffusion_steps: int = 50,
        k_diffusion_prior: float = 0.05,
        consensus_gate: float = 0.1,
        train_size: float = 0.9,
        seed: int = 0,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Train the model on the AnnData it was created with.

        Training has two regimes: the gene-program autoencoder is fitted first,
        then frozen while the rate decoder learns capture-calibrated velocities
        from random initialisation against local splicing-directed targets.
        Calling ``fit`` again continues from the current weights.

        Parameters
        ----------
        epochs_vae
            Epochs of the autoencoder regime. ``0`` skips it, for example to
            retrain only the velocity part.
        epochs_velocity
            Epochs of the velocity regime. ``0`` skips it.
        batch_size
            Cells per mini-batch.
        lr_vae, lr_velocity
            Adam learning rates of the two regimes.
        kl_weight
            Weight of the KL term relative to a standard variational
            autoencoder with a unit-variance Gaussian likelihood on the
            (scaled) genes: 1 is the standard objective, smaller values
            regularise the latent space less.
        kl_warmup_frac
            Fraction of ``epochs_vae`` over which the KL weight rises linearly
            from zero to ``kl_weight``.
        n_neighbors
            Number of nearest neighbours used to form the splicing-directed
            targets. Defaults to ``min(20, k)`` where ``k`` is the number of
            stored neighbours.
        rate_reg
            Weight of the mild log-rate regularisation
            ``mean(log(beta)^2) + mean(log(gamma)^2)`` keeping dimensionless
            rates well-conditioned (default ``1e-2``).
        k_diffusion_steps
            Random-walk diffusion steps applied to ``(u * s, s * s)`` on
            ``adata.obsp['connectivities']`` to form edge-symmetric
            lineage-adaptive calibration ``k_{ij,g}`` (default ``50``).
            Set to ``0`` for global (or per-batch) ``k_g``.
        k_diffusion_prior
            Shrinkage weight toward global (or per-batch) sufficient statistics
            when ``k_diffusion_steps > 0`` (default ``0.05``).
        consensus_gate
            Leave-one-gene-out conditional consensus agreement threshold
            (default ``0.1``). Suppresses the small minority of genes whose
            individual splicing arrows systematically oppose the multi-gene
            consensus on their active edges while preserving rare-lineage
            genes; set to ``0.0`` to disable.
        train_size
            Fraction of cells used for training; the rest give validation losses.
        seed
            Seed for the train/validation split, shuffling and latent sampling.
        verbose
            Print the losses every 25 epochs.

        Returns
        -------
        One row per epoch with the training (and validation) losses. The
        history of all calls is kept in :attr:`history`.
        """
        u, s, cluster = self._arrays(self.adata)
        neighbors = np.asarray(self.adata.obsm[self._hparams["neighbors_key"]])
        if neighbors.min() < 0 or neighbors.max() >= self.adata.n_obs:
            raise ValueError("Neighbour indices must lie in [0, n_cells).")
        batch_key = self._hparams["batch_key"]
        batch_t: torch.Tensor | None = None
        if batch_key is not None:
            codes = pd.Categorical(self.adata.obs[batch_key].astype(str)).codes.astype(np.int64)
            batch_t = torch.from_numpy(codes).to(self.device)
        raw_first = "unspliced" if self.module.mode == "splicing" else "new"
        raw_second = "spliced" if self.module.mode == "splicing" else "total"
        quality = pp.splicing_signal_quality(
            self.adata,
            raw_unspliced_layer=raw_first,
            raw_spliced_layer=raw_second,
            unspliced_layer=self._hparams["unspliced_layer"],
            spliced_layer=self._hparams["spliced_layer"],
            batch_key=batch_key,
        )
        labeling_time_t: torch.Tensor | None = None
        if (lt_key := self._hparams["labeling_time_key"]) is not None:
            t_raw = pd.to_numeric(self.adata.obs[lt_key], errors="coerce").to_numpy(float)
            t_norm = np.where(np.isfinite(t_raw) & (t_raw > 0), t_raw, 0.0) / float(
                self.module.time_scale.item()
            )
            labeling_time_t = torch.from_numpy(t_norm.astype(np.float32)).to(self.device)
        data = training.TrainingData(
            unspliced=torch.from_numpy(u).to(self.device),
            spliced=torch.from_numpy(s).to(self.device),
            neighbors=torch.from_numpy(neighbors.astype(np.int64)).to(self.device),
            cluster=None if cluster is None else torch.from_numpy(cluster).to(self.device),
            gene_quality=torch.from_numpy(quality).to(self.device),
            batch=batch_t,
            connectivities=self.adata.obsp.get("connectivities"),
            labeling_time=labeling_time_t,
        )
        history = training.fit(
            self.module,
            data,
            epochs_vae=epochs_vae,
            epochs_velocity=epochs_velocity,
            batch_size=batch_size,
            lr_vae=lr_vae,
            lr_velocity=lr_velocity,
            kl_weight=kl_weight,
            kl_warmup_frac=kl_warmup_frac,
            n_neighbors=n_neighbors,
            rate_reg=rate_reg,
            k_diffusion_steps=k_diffusion_steps,
            k_diffusion_prior=k_diffusion_prior,
            consensus_gate=consensus_gate,
            train_size=train_size,
            seed=seed,
            verbose=verbose,
        )
        self.history = pd.concat([self.history, history], ignore_index=True)
        return history

    # ------------------------------------------------------------ inference

    @torch.no_grad()
    def get_outputs(
        self,
        adata: AnnData | None = None,
        *,
        n_samples: int = 0,
        seed: int = 0,
        batch_size: int = 2048,
    ) -> dict[str, np.ndarray]:
        """Run the trained model on every cell.

        Parameters
        ----------
        adata
            Data to run on; defaults to the training data. Must have the same
            genes in the same order.
        n_samples
            ``0`` evaluates the model at the posterior mean (deterministic).
            A positive value averages the outputs over that many posterior
            samples of the latent state.

        Returns
        -------
        Dictionary of ``(n_cells, ...)`` arrays:

        ``latent``, ``latent_logvar``
            Posterior over gene-program activities.
        ``reconstruction``
            Decoded total expression in the units of the data.
        ``velocity``, ``velocity_u``
            Spliced and unspliced velocity per gene in the units of the data.
        ``velocity_gp``
            Velocity per gene program, mapped from scaled total gene velocity
            using ``program_projection`` (default ``'pinv'``, the primal ridge
            pseudoinverse of the masked decoder).
        ``alpha``, ``beta``, ``gamma``
            Capture-calibrated transcription (in spliced units), splicing and
            degradation rates per gene.
        """
        generator = torch.Generator(device=self.device).manual_seed(seed)
        chunks: dict[str, list[torch.Tensor]] = {}
        for u, s, cluster in self._batches(adata, batch_size=batch_size):
            mean, logvar = self.module.encode(u, s)
            if n_samples == 0:
                out = self._decode(u, s, mean, cluster)
            else:
                draws = [
                    self._decode(u, s, self.module.sample(mean, logvar, generator), cluster)
                    for _ in range(n_samples)
                ]
                out = {k: torch.stack([d[k] for d in draws]).mean(0) for k in _SAMPLED_OUTPUTS}
            out |= {"latent": mean, "latent_logvar": logvar}
            for key, value in out.items():
                chunks.setdefault(key, []).append(value.cpu())
        return {key: torch.cat(values).numpy() for key, values in chunks.items()}

    def annotate(
        self, adata: AnnData | None = None, *, n_samples: int = 0, seed: int = 0
    ) -> AnnData:
        """Write model outputs into ``adata`` and return it.

        Adds ``layers['velocity']``, ``layers['velocity_u']``, the rate layers
        ``alpha``/``beta``/``gamma``, ``obsm['X_lineagevi']`` (program
        activities) and ``obsm['velocity_gp']`` (program velocities).
        ``n_samples`` and ``seed`` have the same meaning as in :meth:`get_outputs`.
        """
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, n_samples=n_samples, seed=seed)
        for key in ("velocity", "velocity_u", "alpha", "beta", "gamma"):
            adata.layers[key] = out[key]
        adata.obsm["X_lineagevi"] = out["latent"]
        adata.obsm["velocity_gp"] = out["velocity_gp"]
        return adata

    def to_program_adata(
        self, adata: AnnData | None = None, *, n_samples: int = 0, seed: int = 0
    ) -> AnnData:
        """AnnData whose variables are gene programs instead of genes.

        ``X`` and ``layers['Ms']`` hold program activities and
        ``layers['velocity']`` the program velocities, so the object can be
        passed directly to scVelo's graph and plotting functions. ``n_samples``
        and ``seed`` have the same meaning as in :meth:`get_outputs`.

        ``var['sign_coherence']`` is the share of a program's decoder weight
        magnitude that is positive; values below 1 indicate programs with
        both positively and negatively associated member genes under
        ``Convex1S`` (:meth:`program_weights` shows the sign and magnitude of
        each gene).
        """
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, n_samples=n_samples, seed=seed)
        programs = AnnData(
            X=out["latent"],
            obs=adata.obs.copy(),
            var=pd.DataFrame(index=pd.Index(self.program_names, name="program")),
            layers={"Ms": out["latent"].copy(), "velocity": out["velocity_gp"]},
        )
        programs.var_names_make_unique()
        weights = self.module.decoder.weight.detach().abs().cpu().numpy()
        positive = self.module.decoder.weight.detach().clamp(min=0).cpu().numpy()
        programs.var["n_genes"] = self.module.decoder.mask.sum(0).cpu().numpy().astype(int)
        programs.var["sign_coherence"] = positive.sum(0) / np.maximum(weights.sum(0), 1e-12)
        return programs

    def program_weights(self) -> pd.DataFrame:
        """Decoder weights as a gene x program table (zero outside each program).

        A weight is the change in a gene's expression, in units of its standard
        deviation, per unit of program activity, so weights are comparable
        across genes.
        """
        weights = self.module.decoder.weight.detach().cpu().numpy()
        return pd.DataFrame(weights, index=self.var_names, columns=self.program_names)

    def fit_residual_programs(
        self,
        n_residual: int | str = "auto",
        *,
        max_residual: int = 12,
        min_var_fraction: float = 0.01,
        l1: float = 0.03,
        decorr: float = 0.02,
        steps: int = 400,
        lr: float = 0.05,
        ridge: float | None = None,
        seed: int | None = None,
        annotate: bool = True,
        key_prefix: str = "residual",
    ) -> dict[str, object]:
        """Discover sparse unconstrained residual gene programs orthogonal to annotated programs.

        Freezes the trained annotated decoder ``W_ann`` and factorises the
        orthogonal residual ``R_perp = (X_scaled - b_ann - Z_ann W_ann^T)(I - Q Q^T)``
        into ``r`` L1-sparse residual programs whose gene weights satisfy
        ``W_ann^T W_res = 0`` identically. Because of exact subspace orthogonality:

        * Annotated program activities and velocities are completely untouched
          (zero variance theft or velocity leakage).
        * Primal pseudoinverse velocities ``V_res`` project directly from total
          scaled gene velocity onto ``W_res`` in the matching latent units of
          ``Z_res`` (which is variance-matched to ``Z_ann`` during optimisation).
        * Residual programs can still share genes among themselves (soft
          decorrelation on cell activities ``Z_res`` rather than hard PCA
          orthogonality between residual gene weights).

        Parameters
        ----------
        n_residual
            Number of residual programs, or ``'auto'`` (default) to select ``r``
            automatically via Horn's parallel analysis on ``R_perp`` (keeping
            singular values exceeding ``1.05 * sigma_null`` and explaining at
            least ``min_var_fraction`` of orthogonal residual variance, capped
            at ``max_residual``).
        max_residual
            Upper bound on ``r`` when ``n_residual='auto'`` (default ``12``).
        min_var_fraction
            Minimum fraction of orthogonal residual variance required per
            component when ``n_residual='auto'`` (default ``0.01``).
        l1
            L1 sparsity penalty on residual decoder weights ``W_res``.
        decorr
            Soft off-diagonal covariance penalty encouraging distinct residual
            cell activities ``Z_res``.
        steps, lr
            Adam optimisation steps and learning rate for Stage-2 factorisation.
        ridge
            Ridge regularisation for primal pseudoinverse velocity projection
            (defaults to the model's ``projection_ridge``).
        seed
            Random seed for parallel analysis and Stage-2 optimisation (defaults
            to the model's seed).
        annotate
            If ``True`` (default), store residual activities, velocities,
            loadings and metadata non-destructively in ``self.adata`` under
            ``obsm['X_lineagevi_residual']``, ``obsm['velocity_gp_residual']``,
            ``obsm['X_lineagevi_full']``, ``obsm['velocity_gp_full']``,
            ``varm['residual_loadings']`` and ``uns['residual_programs']``.
        key_prefix
            Prefix used for discovered program names (default ``'residual'`` ->
            ``residual_0``, ``residual_1``, ...).

        Returns
        -------
        Dictionary with ``names``, ``latent``, ``velocity_gp``, ``loadings``,
        ``r2_before``, ``r2_after``, ``max_orth_err``, ``variance_explained``,
        ``velocity_coherence``, ``n_residual`` and ``sigma_null``.
        """
        if isinstance(n_residual, str):
            if n_residual != "auto":
                raise ValueError("n_residual must be a non-negative integer or 'auto'.")
            auto_mode = True
            if max_residual < 1:
                raise ValueError("max_residual must be at least 1.")
        else:
            auto_mode = False
            if int(n_residual) < 0:
                raise ValueError("n_residual must be non-negative.")

        run_seed = int(self._hparams["seed"] if seed is None else seed)
        ridge_val = float(self.module.projection_ridge if ridge is None else ridge)
        if ridge_val <= 0:
            raise ValueError("ridge must be strictly positive.")

        # Extract only the arrays needed (avoid duplicating atlas-sized tensors in RAM).
        have_annotated = (
            "X_lineagevi" in self.adata.obsm
            and "velocity_gp" in self.adata.obsm
            and "velocity" in self.adata.layers
            and (self.module.mode == "labeling" or "velocity_u" in self.adata.layers)
        )
        if have_annotated:
            z_ann = np.asarray(self.adata.obsm["X_lineagevi"], dtype=np.float32)
            v_ann = np.asarray(self.adata.obsm["velocity_gp"], dtype=np.float32)
            v_s = to_dense(self.adata.layers["velocity"])
            v_u = (
                None
                if self.module.mode == "labeling"
                else to_dense(self.adata.layers["velocity_u"])
            )
        else:
            out = self.get_outputs()
            z_ann = np.asarray(out.pop("latent"), dtype=np.float32)
            v_ann = np.asarray(out.pop("velocity_gp"), dtype=np.float32)
            v_s = np.asarray(out.pop("velocity"), dtype=np.float32)
            v_u = (
                None
                if self.module.mode == "labeling"
                else np.asarray(out.pop("velocity_u"), dtype=np.float32)
            )
            del out

        u, s, _ = self._arrays(self.adata)
        gscale = self.gene_scale.astype(np.float32)
        n_cells, n_genes = s.shape
        chunk = 16384

        # Build scaled expression in a single working buffer and record per-gene variance.
        buf = np.empty((n_cells, n_genes), dtype=np.float32)
        x_sum = np.zeros(n_genes, dtype=np.float64)
        x_sq = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = (
                s[start:stop] if self.module.mode == "labeling" else (u[start:stop] + s[start:stop])
            )
            blk = blk / gscale[None, :]
            buf[start:stop] = blk
            b64 = blk.astype(np.float64)
            x_sum += b64.sum(axis=0)
            x_sq += (b64**2).sum(axis=0)
        x_mean = x_sum / float(n_cells)
        x_var_raw = np.maximum(x_sq / float(n_cells) - x_mean**2, 0.0)
        x_var = np.maximum(x_var_raw, 1e-12)
        tot_x_ss = max(float(x_var_raw.mean()), 1e-12)

        w_ann = self.module.decoder.weight.detach().cpu().numpy().astype(np.float32)
        b_ann = self.module.decoder.linear.bias.detach().cpu().numpy().astype(np.float32)

        # Orthonormal basis Q for col(W_ann) via SVD
        u_q, s_q, _ = np.linalg.svd(w_ann, full_matrices=False)
        tol_q = 1e-6 * max(float(s_q[0]), 1.0) if len(s_q) else 0.0
        q_basis = u_q[:, s_q > tol_q].astype(np.float32)
        max_orth_rank = max(min(n_cells - 1, n_genes - q_basis.shape[1]), 0)

        # Mutate buf in-place: X_scaled -> residual R -> orthogonal residual R_perp,
        # computing r2_before and the G x G Gram matrix C = R_perp^T R_perp on the fly.
        mse_before = np.zeros(n_genes, dtype=np.float64)
        gram_r = np.zeros((n_genes, n_genes), dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = buf[start:stop]
            blk -= b_ann[None, :]
            blk -= z_ann[start:stop] @ w_ann.T
            mse_before += (blk.astype(np.float64) ** 2).sum(axis=0)
            if q_basis.shape[1] > 0:
                blk -= (blk @ q_basis) @ q_basis.T
            b64 = blk.astype(np.float64)
            gram_r += b64.T @ b64
        r2_before = float(np.median(1.0 - (mse_before / float(n_cells)) / x_var))
        r_perp = buf

        eigvals, eigvecs = np.linalg.eigh(gram_r)
        eigvals = np.maximum(eigvals[::-1], 0.0)
        s_vals = np.sqrt(eigvals)
        v_right = eigvecs[:, ::-1].astype(np.float32)

        sigma_null = float("nan")
        if auto_mode:
            rng = np.random.default_rng(run_seed)
            if n_cells > 8192:
                sub_idx = rng.choice(n_cells, size=8192, replace=False)
                r_sub = r_perp[sub_idx]
                c_sub = r_sub.astype(np.float64).T @ r_sub.astype(np.float64)
                ev_sub = np.maximum(np.linalg.eigvalsh(c_sub)[::-1], 0.0)
                s_check = np.sqrt(ev_sub)
            else:
                r_sub = r_perp
                s_check = s_vals
            # Horn's parallel analysis: independent column permutation + 20-step power iteration
            r_perm = rng.permuted(r_sub, axis=0).astype(np.float32, copy=False)
            vec = rng.standard_normal(n_genes).astype(np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            for _ in range(20):
                u_tmp = r_perm @ vec
                vec = r_perm.T @ u_tmp
                norm_v = float(np.linalg.norm(vec))
                if norm_v < 1e-12:
                    break
                vec /= norm_v
            sigma_null = float(np.linalg.norm(r_perm @ vec))
            tot_var_sub = max(float((s_check**2).sum()), 1e-12)
            var_shares = (s_check**2) / tot_var_sub
            keep = (s_check > 1.05 * sigma_null) & (var_shares >= float(min_var_fraction))
            r = min(int(keep.sum()), int(max_residual), max_orth_rank)
        else:
            r = min(int(n_residual), max_orth_rank)

        if r == 0:
            empty_z = np.zeros((n_cells, 0), dtype=np.float32)
            empty_w = np.zeros((n_genes, 0), dtype=np.float32)
            result: dict[str, object] = {
                "names": [],
                "latent": empty_z,
                "velocity_gp": empty_z.copy(),
                "loadings": empty_w,
                "r2_before": r2_before,
                "r2_after": r2_before,
                "max_orth_err": 0.0,
                "variance_explained": np.zeros(0, dtype=np.float32),
                "velocity_coherence": np.zeros(0, dtype=np.float32),
                "n_residual": 0,
                "n_residual_mode": "auto" if auto_mode else "fixed",
                "sigma_null": None if np.isnan(sigma_null) else sigma_null,
            }
            self.residual_ = result
            if annotate:
                self._store_residual(result, z_ann, v_ann)
            return result

        # Deterministic SVD initialisation scaled to match Z_ann
        v_r = v_right[:, :r]
        s_r = np.maximum(s_vals[:r].astype(np.float32), 1e-6)
        u_r = ((r_perp @ v_r) / s_r[None, :]).astype(np.float32)
        target_std = max(float(np.median(np.std(z_ann, axis=0))), 0.25)
        u_mean = u_r.mean(axis=0, keepdims=True)
        u_std = np.maximum(u_r.std(axis=0, keepdims=True), 1e-6)
        z0 = ((u_r - u_mean) / u_std * target_std).astype(np.float32)
        w0 = (v_r * (s_r * u_std.ravel() / target_std)[None, :]).astype(np.float32)

        dev = self.device
        q_t = torch.from_numpy(q_basis).to(dev)
        eye_r = torch.eye(r, device=dev)
        torch.manual_seed(run_seed)
        z_p = torch.nn.Parameter(torch.from_numpy(z0).to(dev))
        w_p = torch.nn.Parameter(torch.from_numpy(w0).to(dev))
        opt = torch.optim.Adam([z_p, w_p], lr=lr)

        use_minibatch = n_cells > 25000
        if not use_minibatch:
            r_t = torch.from_numpy(r_perp).to(dev)
        else:
            r_cpu = torch.from_numpy(r_perp)
            mb_rng = np.random.default_rng(run_seed + 17)
            mb_size = 8192

        for _ in range(int(steps)):
            opt.zero_grad()
            z_c = z_p - z_p.mean(dim=0, keepdim=True)
            z_unit = z_c / z_c.std(dim=0, keepdim=True).clamp_min(1e-5)
            z_eff = z_unit * target_std
            w_orth = w_p - q_t @ (q_t.T @ w_p) if q_t.shape[1] > 0 else w_p

            if not use_minibatch:
                mse = torch.nn.functional.mse_loss(z_eff @ w_orth.T, r_t)
                cov = (z_unit.T @ z_unit) / float(n_cells)
            else:
                idx_np = mb_rng.integers(0, n_cells, size=mb_size)
                idx_t = torch.from_numpy(idx_np).to(dev)
                r_mb = r_cpu[idx_np].to(dev)
                mse = torch.nn.functional.mse_loss(z_eff[idx_t] @ w_orth.T, r_mb)
                z_mb = z_unit[idx_t]
                cov = (z_mb.T @ z_mb) / float(mb_size)

            l1_pen = w_orth.abs().mean()
            dec_pen = ((cov - eye_r) ** 2).mean()
            loss = mse + float(l1) * l1_pen + float(decorr) * dec_pen
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_c = z_p - z_p.mean(dim=0, keepdim=True)
            z_unit = z_c / z_c.std(dim=0, keepdim=True).clamp_min(1e-5)
            z_res = (z_unit * target_std).cpu().numpy().astype(np.float32)
            w_res = (
                (w_p - q_t @ (q_t.T @ w_p) if q_t.shape[1] > 0 else w_p)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        # Sort by explained variance (largest first) & enforce deterministic positive sign
        var_exp = np.array(
            [
                float(np.mean(z_res[:, k] ** 2) * np.mean(w_res[:, k] ** 2) / tot_x_ss)
                for k in range(r)
            ],
            dtype=np.float32,
        )
        order = np.argsort(-var_exp)
        z_res = z_res[:, order]
        w_res = w_res[:, order]
        var_exp = var_exp[order]

        top_k_sign = min(20, n_genes)
        for k in range(r):
            top_idx = np.argsort(-np.abs(w_res[:, k]))[:top_k_sign]
            if float(w_res[top_idx, k].sum()) < 0:
                w_res[:, k] *= -1.0
                z_res[:, k] *= -1.0

        # Primal pseudoinverse velocity on W_res (chunked, zero full-matrix copy)
        gram_w = w_res.T @ w_res + ridge_val * np.eye(r, dtype=np.float32)
        w_pinv = (w_res @ np.linalg.inv(gram_w)).astype(np.float32)
        v_res = np.empty((n_cells, r), dtype=np.float32)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            vt = v_s[start:stop] if v_u is None else (v_u[start:stop] + v_s[start:stop])
            v_res[start:stop] = (vt / gscale[None, :]) @ w_pinv

        # Median gene R^2 after Stage 2 (chunked directly from u, s — zero extra (N, G) copy)
        mse_after = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = (
                s[start:stop] if self.module.mode == "labeling" else (u[start:stop] + s[start:stop])
            )
            err = (
                blk / gscale[None, :]
                - b_ann[None, :]
                - z_ann[start:stop] @ w_ann.T
                - z_res[start:stop] @ w_res.T
            )
            mse_after += (err.astype(np.float64) ** 2).sum(axis=0)
        mse_after /= float(n_cells)
        r2_after = float(np.median(1.0 - mse_after / x_var))
        max_orth_err = float(np.max(np.abs(w_ann.T @ w_res))) if w_ann.size > 0 else 0.0

        # Per-factor spatial velocity coherence on kNN graph
        knn = np.asarray(self.adata.obsm[self._hparams["neighbors_key"]], dtype=np.int64)
        vel_coh = np.zeros(r, dtype=np.float32)
        for k in range(r):
            vk = v_res[:, k].astype(np.float64)
            v_nb = vk[knn].mean(axis=1)
            if vk.std() > 1e-12 and v_nb.std() > 1e-12:
                vel_coh[k] = float(np.corrcoef(vk, v_nb)[0, 1])

        names = [f"{key_prefix}_{k}" for k in range(r)]
        result = {
            "names": names,
            "latent": z_res,
            "velocity_gp": v_res,
            "loadings": w_res,
            "r2_before": r2_before,
            "r2_after": r2_after,
            "max_orth_err": max_orth_err,
            "variance_explained": var_exp,
            "velocity_coherence": vel_coh,
            "n_residual": r,
            "n_residual_mode": "auto" if auto_mode else "fixed",
            "sigma_null": None if np.isnan(sigma_null) else sigma_null,
        }
        self.residual_ = result
        if annotate:
            self._store_residual(result, z_ann, v_ann)
        return result

    def _store_residual(
        self, result: dict[str, object], z_ann: np.ndarray, v_ann: np.ndarray
    ) -> None:
        z_res = np.asarray(result["latent"], dtype=np.float32)
        v_res = np.asarray(result["velocity_gp"], dtype=np.float32)
        w_res = np.asarray(result["loadings"], dtype=np.float32)
        self.adata.obsm["X_lineagevi_residual"] = z_res
        self.adata.obsm["velocity_gp_residual"] = v_res
        self.adata.obsm["X_lineagevi_full"] = np.concatenate([z_ann, z_res], axis=1)
        self.adata.obsm["velocity_gp_full"] = np.concatenate([v_ann, v_res], axis=1)
        self.adata.varm["residual_loadings"] = w_res
        self.adata.uns["residual_programs"] = {
            "names": list(result["names"]),
            "n_residual": int(result["n_residual"]),
            "n_residual_mode": str(result["n_residual_mode"]),
            "r2_before": float(result["r2_before"]),
            "r2_after": float(result["r2_after"]),
            "max_orth_err": float(result["max_orth_err"]),
            "variance_explained": np.asarray(
                result["variance_explained"], dtype=np.float32
            ).tolist(),
            "velocity_coherence": np.asarray(
                result["velocity_coherence"], dtype=np.float32
            ).tolist(),
            "sigma_null": result["sigma_null"],
        }

    def residual_weights(self) -> pd.DataFrame:
        """Residual decoder weights as a gene x residual-program table."""
        if self.residual_ is None:
            raise RuntimeError("Call fit_residual_programs() before accessing residual weights.")
        return pd.DataFrame(
            self.residual_["loadings"],
            index=self.var_names,
            columns=self.residual_["names"],
        )

    def residual_summary(self, n_top_genes: int = 8) -> pd.DataFrame:
        """Summary table of discovered orthogonal residual gene programs."""
        if self.residual_ is None:
            raise RuntimeError("Call fit_residual_programs() before calling residual_summary().")
        names: list[str] = list(self.residual_["names"])
        w_res = np.asarray(self.residual_["loadings"], dtype=np.float32)
        var_exp = np.asarray(self.residual_["variance_explained"], dtype=np.float32)
        vel_coh = np.asarray(self.residual_["velocity_coherence"], dtype=np.float32)
        rows = []
        top_n = min(int(n_top_genes), len(self.var_names))
        for k, name in enumerate(names):
            wk = w_res[:, k]
            pos_idx = [i for i in np.argsort(-wk)[:top_n] if wk[i] > 0]
            neg_idx = [i for i in np.argsort(wk)[:top_n] if wk[i] < 0]
            rows.append(
                {
                    "program": name,
                    "variance_explained": float(var_exp[k]),
                    "velocity_coherence": float(vel_coh[k]),
                    "top_pos_genes": ", ".join(self.var_names[i] for i in pos_idx),
                    "top_neg_genes": ", ".join(self.var_names[i] for i in neg_idx),
                }
            )
        return (
            pd.DataFrame(rows).set_index("program")
            if rows
            else pd.DataFrame(
                columns=[
                    "variance_explained",
                    "velocity_coherence",
                    "top_pos_genes",
                    "top_neg_genes",
                ]
            )
        )

    # ------------------------------------------------------------- analyses

    def program_contributions(
        self, program: str, *, groupby: str | None = None, group: str | None = None
    ) -> pd.DataFrame:
        """Which genes account for the velocity of a gene program.

        Program velocity is decomposed exactly into one term per gene using the
        active ``program_projection``:

        * ``'pinv'`` (default): primal ridge pseudoinverse weight
          ``(W (W^T W + ridge * I)^{-1})_{g, p}`` times scaled total velocity.
          When programs overlap, genes in overlapping programs can carry
          non-zero deconvolution weights (marked with ``member=False``).
        * ``'jvp'``: local encoder Jacobian ``d z_p / d x_g`` times scaled
          total velocity, averaged across cells.
        * ``'dual'``: decoder weight ``W_{g, p}`` times scaled total velocity
          (member genes only).

        In every mode the ``contribution`` column sums exactly to the mean
        program velocity of the selected cells. These are contributions, not
        causes.

        Parameters
        ----------
        program
            Name of the program.
        groupby, group
            Average over cells with ``adata.obs[groupby] == group`` only; by
            default over all cells.

        Returns
        -------
        DataFrame indexed by gene with ``weight``, mean scaled ``velocity``,
        mean ``contribution``, boolean ``member`` (whether the gene belongs to
        ``program`` in the mask) and ``share`` of the summed absolute
        contributions, largest first.
        """
        cells = self._select_cells(groupby, group)
        column = positions(self.program_names, program, "programs")[0]
        out = self._run(cells)
        velocity = (out["velocity_u"] + out["velocity"]) / self.gene_scale
        is_member = self.module.decoder.mask[:, column].cpu().numpy() > 0

        if self.module.program_projection == "jvp":
            u_np, s_np, _ = self._arrays(self.adata)
            tot_np = u_np[cells] + s_np[cells] if self.module.mode == "splicing" else s_np[cells]
            with torch.enable_grad():
                x_sc = torch.from_numpy((tot_np / self.gene_scale).astype(np.float32)).to(
                    self.device
                )
                x_sc.requires_grad_(True)
                z_col = self.module.encoder(x_sc)[0][:, column].sum()
                grad = torch.autograd.grad(z_col, x_sc)[0].detach().cpu().numpy()
            weight = grad.mean(0)
            contribution = (velocity * grad).mean(0)
            included = is_member | (np.abs(contribution) > 1e-8)
        else:
            weight = self.module.program_projection_matrix()[:, column].detach().cpu().numpy()
            contribution = (velocity * weight).mean(0)
            included = is_member | (np.abs(weight) > 1e-8)

        table = pd.DataFrame(
            {
                "weight": weight[included],
                "velocity": velocity.mean(0)[included],
                "contribution": contribution[included],
                "member": is_member[included],
            },
            index=pd.Index(np.asarray(self.var_names)[included], name="gene"),
        )
        table["share"] = table["contribution"].abs() / max(table["contribution"].abs().sum(), 1e-12)
        return table.sort_values("share", ascending=False)

    def perturb_genes(
        self,
        genes: Sequence[str] | str,
        value: float = 0.0,
        *,
        groupby: str | None = None,
        group: str | None = None,
        unspliced: bool = True,
        spliced: bool = True,
    ) -> PerturbationResult:
        """Set the abundance of some genes to ``value`` and recompute velocities.

        With the default ``value=0`` this is an in-silico knock-out. The
        perturbed abundances pass through the whole model, so the effect
        reaches other genes via the latent gene-program state.
        """
        cells = self._select_cells(groupby, group)
        columns = positions(self.var_names, genes, "genes")

        def edit(u: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if unspliced:
                u[:, columns] = value
            if spliced:
                s[:, columns] = value
            return u, s

        return self._compare(cells, self._run(cells), self._run(cells, edit_inputs=edit))

    def perturb_programs(
        self,
        programs: Sequence[str] | str,
        value: float | None = None,
        *,
        mode: str | None = None,
        quantile: float = 0.01,
        groupby: str | None = None,
        group: str | None = None,
    ) -> PerturbationResult:
        """Perturb latent activities of one or more gene programs and recompute velocities.

        Because ``Convex1S`` VAE latents are roughly zero-centered, setting a
        program to ``0.0`` pulls active cells to the population mean while
        inadvertently activating negative-activity cells. By default
        (``value=None``), ``mode='clamp_low'`` clamps each program downward to
        its dataset ``quantile`` floor (default 1st percentile), leaving
        already-inactive cells untouched.

        Parameters
        ----------
        programs
            Program name or sequence of program names to perturb.
        value
            Explicit target or shift value. When ``value`` is given and
            ``mode`` is ``None``, ``mode`` defaults to ``'set'`` for backward
            compatibility; when ``value`` is ``None``, ``mode`` defaults to
            ``'clamp_low'`` using ``quantile``.
        mode
            One of ``'clamp_low'`` (in-silico knock-out floor),
            ``'clamp_high'`` (overexpression ceiling), ``'set'`` (exact
            override), or ``'shift'`` (additive delta ``latent + value``).
        quantile
            Dataset quantile in ``(0, 0.5)`` used to compute the floor/ceiling
            for ``'clamp_low'`` / ``'clamp_high'`` when ``value`` is ``None``.
        groupby, group
            Optional cell subset to evaluate.

        Notes
        -----
        The edit is made directly in latent space while observed abundances
        entering the kinetic equations remain untouched. Because transcription
        rate ``alpha(z)`` enters unspliced velocity ``du/dt`` rather than
        instantaneous ``ds/dt``, inspect ``result.after['velocity_gp']`` or
        ``result.after['velocity_total']`` (``du/dt + ds/dt``) when evaluating
        transcription-factor or pathway knock-outs.
        """
        resolved_mode = mode if mode is not None else ("clamp_low" if value is None else "set")
        if resolved_mode not in ("clamp_low", "clamp_high", "set", "shift"):
            raise ValueError("mode must be 'clamp_low', 'clamp_high', 'set', or 'shift'.")
        if not (0.0 < quantile < 0.5):
            raise ValueError("quantile must lie in (0, 0.5).")
        if resolved_mode in ("set", "shift") and value is None:
            raise ValueError(f"mode={resolved_mode!r} requires an explicit `value`.")

        cells = self._select_cells(groupby, group)
        columns = positions(self.program_names, programs, "programs")
        before = self._run(cells)

        if value is None:
            # Compute quantile reference across the full dataset so subset KOs use the true floor.
            ref_latent = (
                before["latent"]
                if groupby is None
                else self._run(np.arange(self.adata.n_obs))["latent"]
            )
            q = quantile if resolved_mode == "clamp_low" else 1.0 - quantile
            target_np = np.quantile(ref_latent[:, columns], q, axis=0).astype(np.float32)
            target = torch.from_numpy(target_np).to(self.device)
        else:
            target = torch.full(
                (len(columns),), float(value), dtype=torch.float32, device=self.device
            )

        def edit(latent: torch.Tensor) -> torch.Tensor:
            if resolved_mode == "clamp_low":
                latent[:, columns] = torch.minimum(latent[:, columns], target)
            elif resolved_mode == "clamp_high":
                latent[:, columns] = torch.maximum(latent[:, columns], target)
            elif resolved_mode == "shift":
                latent[:, columns] = latent[:, columns] + target
            else:
                latent[:, columns] = target
            return latent

        return self._compare(cells, before, self._run(cells, edit_latent=edit))

    @torch.no_grad()
    def velocity_uncertainty(
        self,
        *,
        n_samples: int = 50,
        space: str = "gene",
        seed: int = 0,
        batch_size: int = 256,
        key_added: str | None = "velocity_uncertainty",
    ) -> pd.DataFrame:
        """Intrinsic uncertainty of the velocity direction of every cell.

        Draws ``n_samples`` latent states from each cell's posterior, computes
        the velocity for each and measures how well the samples agree in
        direction with their mean, following the intrinsic uncertainty of
        veloVI (Gayoso et al., 2024).
        """
        if space not in ("gene", "program"):
            raise ValueError("space must be 'gene' or 'program'.")
        output = "velocity" if space == "gene" else "velocity_gp"
        generator = torch.Generator(device=self.device).manual_seed(seed)

        cosines = []
        for u, s, cluster in self._batches(batch_size=batch_size):
            mean, logvar = self.module.encode(u, s)
            samples = torch.stack(
                [
                    self._decode(u, s, self.module.sample(mean, logvar, generator), cluster)[output]
                    for _ in range(n_samples)
                ]
            )  # (n_samples, batch, features)
            samples = samples - samples.mean(-1, keepdim=True)
            reference = samples.mean(0, keepdim=True)
            cosines.append(torch.cosine_similarity(samples, reference, dim=-1).T.cpu())
        cosine = torch.cat(cosines).clamp(-1, 1).numpy()  # (n_cells, n_samples)

        table = pd.DataFrame(
            {
                "cosine_mean": cosine.mean(1),
                "cosine_variance": cosine.var(1),
                "angle_variance": np.arccos(cosine).var(1),
            },
            index=self.adata.obs_names,
        )
        if key_added is not None:
            self.adata.obs[key_added] = table["cosine_variance"].to_numpy()
        return table

    def diagnostics(
        self,
        cluster_key: str | None = None,
        transitions: Sequence[tuple[str, str]] | None = None,
    ) -> pd.Series:
        """One-call health check of a trained model, with the same numbers on every dataset.

        Reports the net cross-boundary direction (``(score - reverse) / 2``)
        rather than the one-way score alone, which can be positive in both
        directions.
        """
        from . import metrics

        out = self.get_outputs()
        u, s, _ = self._arrays(self.adata)
        total = u + s if self.module.mode == "splicing" else s
        r2 = 1 - ((out["reconstruction"] - total) ** 2).mean(0) / np.maximum(total.var(0), 1e-12)
        report: dict[str, float] = {
            "n_cells": self.adata.n_obs,
            "n_genes": self.module.n_genes,
            "n_programs": self.module.n_latent,
            "programs_in_use": int((np.exp(out["latent_logvar"]).mean(0) < 0.5).sum()),
            "median_gene_r2": float(np.median(r2)),
            "genes_r2_above_0.5": float((r2 > 0.5).mean()),
        }
        annotated = self.adata.copy()
        annotated.layers["velocity"] = out["velocity"]
        agreement = metrics.steady_state_agreement(
            annotated,
            unspliced_layer=self._hparams["unspliced_layer"],
            spliced_layer=self._hparams["spliced_layer"],
        )
        report["steady_state_agreement"] = float(agreement.median())
        report["cells_agreeing_with_steady_state"] = float((agreement > 0).mean())
        if cluster_key is not None and transitions is not None:
            scores = metrics.cross_boundary_correctness(
                annotated,
                cluster_key,
                transitions,
                state=self._hparams["spliced_layer"],
                neighbors_key=self._hparams["neighbors_key"],
            )["net"]
            report["direction_mean"] = float(scores.mean())
            report["direction_min"] = float(scores.min())
        if len(self.history):
            last = self.history.groupby("regime").last()
            if "vae" in last.index and "val_reconstruction" in last:
                report["val_reconstruction"] = float(last.loc["vae", "val_reconstruction"])
            if "velocity" in last.index and "val_loss" in last:
                report["val_velocity_loss"] = float(last.loc["velocity", "val_loss"])
        return pd.Series(report, name="diagnostics")

    # ---------------------------------------------------------- persistence

    def save(self, path: str | Path) -> None:
        """Save weights and everything needed to rebuild the model to one file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "hparams": self._hparams,
                "var_names": self.var_names,
                "state_dict": self.module.state_dict(),
                "history": self.history.to_dict(orient="list"),
            },
            path,
        )

    @classmethod
    def load(
        cls, path: str | Path, adata: AnnData, device: str | torch.device | None = None
    ) -> LineageVI:
        """Rebuild a saved model around ``adata`` (which must match the saved genes)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if list(adata.var_names) != checkpoint["var_names"]:
            raise ValueError("adata.var_names do not match the genes the model was trained on.")
        raw_hparams = dict(checkpoint["hparams"])
        state = dict(checkpoint["state_dict"])

        # Compatibility with checkpoints saved before v0.15.0.
        raw_hparams.pop("rate_init", None)
        raw_hparams.pop("positive_decoder", None)
        raw_hparams.pop("decoder_signs", None)
        raw_hparams.setdefault("degradation", "cell")
        raw_hparams.setdefault("program_projection", "dual")
        raw_hparams.setdefault("mode", "splicing")
        raw_hparams.setdefault("labeling_time_key", None)
        if "decoder.signs" not in state:
            state["decoder.signs"] = torch.ones_like(state["decoder.mask"])
        if "u_scale" not in state:
            state["u_scale"] = torch.ones_like(state["gene_scale"])
        if "s_scale" not in state:
            state["s_scale"] = torch.ones_like(state["gene_scale"])
        if "time_scale" not in state:
            state["time_scale"] = torch.tensor(1.0, dtype=torch.float32)

        model = cls(adata, device=device, **raw_hparams)
        model.module.load_state_dict(state)
        model.history = pd.DataFrame(checkpoint["history"])
        return model

    # ------------------------------------------------------------ internals

    def _select_cells(self, groupby: str | None, group: str | None) -> np.ndarray:
        if (groupby is None) != (group is None):
            raise ValueError("Pass both `groupby` and `group`, or neither to use all cells.")
        if groupby is None:
            return np.arange(self.adata.n_obs)
        cells = np.flatnonzero(self.adata.obs[groupby].astype(str).to_numpy() == str(group))
        if len(cells) == 0:
            raise ValueError(f"No cells with {groupby} == {group!r}.")
        return cells

    @torch.no_grad()
    def _run(
        self,
        cells: np.ndarray,
        edit_inputs: Callable | None = None,
        edit_latent: Callable | None = None,
    ) -> dict[str, np.ndarray]:
        """Outputs at the posterior mean, with optional edits to the inputs or the latent state."""
        chunks: dict[str, list[torch.Tensor]] = {}
        for u, s, cluster in self._batches(cells=cells):
            if edit_inputs is not None:
                u, s = edit_inputs(u.clone(), s.clone())
            latent, _ = self.module.encode(u, s)
            if edit_latent is not None:
                latent = edit_latent(latent.clone())
            out = self._decode(u, s, latent, cluster) | {"latent": latent}
            for key, value in out.items():
                chunks.setdefault(key, []).append(value.cpu())
        return {key: torch.cat(values).numpy() for key, values in chunks.items()}

    def _compare(self, cells: np.ndarray, before: dict, after: dict) -> PerturbationResult:
        return PerturbationResult(
            genes=_effect_table(before["velocity"], after["velocity"], self.var_names),
            programs=_effect_table(before["velocity_gp"], after["velocity_gp"], self.program_names),
            cells=cells,
            before=before,
            after=after,
        )

    def _decode(
        self, u: torch.Tensor, s: torch.Tensor, z: torch.Tensor, cluster: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        """Everything downstream of a latent state ``z`` for cells with abundances ``u, s``."""
        v = self.module.velocity(u, s, z, cluster)
        inv_t = 1.0 / self.module.time_scale
        x_tot = self.module.total_expression(u, s)
        vs = v.spliced * inv_t
        vu = v.unspliced * inv_t
        return {
            "reconstruction": self.module.decode(z) * self.module.gene_scale,
            "velocity": vs,
            "velocity_u": vu,
            "velocity_total": vu + vs,
            "velocity_gp": self.module.project_to_programs(vu + vs, x=x_tot),
            "alpha": v.alpha * inv_t,
            "beta": v.beta * inv_t if self.module.mode == "splicing" else v.beta,
            "gamma": v.gamma * inv_t,
        }

    def _arrays(self, adata: AnnData) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Unspliced, spliced and cluster-index arrays for ``adata``."""
        if adata is not self.adata and list(adata.var_names) != self.var_names:
            raise ValueError("adata.var_names do not match the genes the model was built with.")
        u = to_dense(adata.layers[self._hparams["unspliced_layer"]])
        s = to_dense(adata.layers[self._hparams["spliced_layer"]])
        cluster = None
        if self.cluster_categories is not None:
            labels = adata.obs[self._hparams["cluster_key"]].astype(str)
            index = pd.Index(self.cluster_categories).get_indexer(labels)
            if (index < 0).any():
                unknown = sorted(set(labels[index < 0]))
                raise ValueError(f"Clusters not seen when the model was built: {unknown}")
            cluster = index.astype(np.int64)
        return u, s, cluster

    def _batches(
        self,
        adata: AnnData | None = None,
        cells: np.ndarray | None = None,
        batch_size: int = 2048,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]]:
        """Yield ``(unspliced, spliced, cluster)`` tensors on the model device."""
        u, s, cluster = self._arrays(self.adata if adata is None else adata)
        if cells is not None:
            u, s = u[cells], s[cells]
            cluster = None if cluster is None else cluster[cells]
        for start in range(0, len(u), batch_size):
            stop = start + batch_size
            yield (
                torch.from_numpy(u[start:stop]).to(self.device),
                torch.from_numpy(s[start:stop]).to(self.device),
                None if cluster is None else torch.from_numpy(cluster[start:stop]).to(self.device),
            )
