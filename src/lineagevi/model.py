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

from . import training
from ._utils import bh_adjust, positions, signed_rank_pvalues, to_dense
from .module import LineageVIModule

#: Model outputs that are averaged over posterior samples when ``n_samples > 0``.
_RATE_INITS = ("steady_state", "common_time_scale", "constant")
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
    state (La Manno et al., 2018). The transcription rate is set to the median
    unspliced abundance, which gives the unspliced velocity no preferred sign.
    """
    low, high = np.quantile(s, [quantile, 1 - quantile], axis=0)
    extreme = (s <= low) | (s >= high)
    gamma = (u * s * extreme).sum(0) / np.maximum((s * s * extreme).sum(0), 1e-8)
    return np.median(u, axis=0), np.ones(u.shape[1]), gamma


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
    unspliced_layer, spliced_layer
        Keys in ``adata.layers``.
    mask_key
        Key in ``adata.varm`` holding the gene x program mask.
    program_names_key
        Key in ``adata.uns`` holding one name per program (optional).
    neighbors_key
        Key in ``adata.obsm`` holding an ``(n_cells, k)`` integer array of
        neighbour indices, self excluded, nearest first.
    rate_init
        How the rate decoder starts out. The training loss cannot tell a
        velocity field from its reversal, so the start decides the direction
        of time. ``'common_time_scale'`` (default) and ``'steady_state'`` both
        start at the classic steady-state solution, in which the ratio of
        degradation to splicing of a gene is the slope of unspliced on spliced
        abundance among its most extreme cells (see
        :func:`steady_state_rates`). They differ in the unit of time given to
        each gene, which the data leave open: ``'common_time_scale'`` sets
        every degradation rate to one, so that velocities start in units of
        spliced abundance, the units of the displacements they are compared
        with; ``'steady_state'`` sets every splicing rate to one (the classic
        convention, default up to version 0.8). ``'constant'`` keeps PyTorch's
        default initialisation, as in the original implementation.
    degradation
        ``'gene'`` (default): one learned degradation rate per gene, shared by
        all cells; transcription and splicing rates stay specific to each
        cell. ``'cell'``: all three rates are specific to each cell. With all
        three free, a velocity field and its reversal fit the training loss
        equally well and independent runs disagree about the direction of
        whole lineages; sharing the degradation rate removes most of that
        freedom and makes the direction reproducible. The price is that fewer
        genes rise in some cells and fall in others. Use it with
        ``rate_init='common_time_scale'``. See *Why the degradation rate is
        shared between cells* in the README for the evidence.
    positive_decoder
        Constrain the decoder weights to be non-negative (default). A higher
        program activity then raises every member gene by construction, and
        program velocity is a non-negative weighted sum of member-gene
        velocities, so neither needs a sign convention. With ``False`` the
        weights are free, which reconstructs expression better but makes the
        sign of each program arbitrary; programs are then oriented after
        training so that their weights sum to a positive value.
    scale_genes
        In the autoencoder, divide the total expression of every gene by its
        standard deviation (default). All genes then weigh equally in the
        reconstruction loss; without it a few highly expressed genes dominate
        and most programs go unused. The velocity part of the model keeps
        working on the abundances as given, and gene-level outputs are in the
        units of the data.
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
        n_hidden: int = 128,
        n_layers: int = 1,
        dropout: float = 0.0,
        cluster_key: str | None = None,
        cluster_embedding_dim: int = 32,
        unspliced_layer: str = "Mu",
        spliced_layer: str = "Ms",
        mask_key: str = "mask",
        program_names_key: str = "terms",
        neighbors_key: str = "knn_indices",
        rate_init: str = "common_time_scale",
        degradation: str = "gene",
        positive_decoder: bool = True,
        scale_genes: bool = True,
        seed: int = 0,
        device: str | torch.device | None = None,
    ):
        if rate_init not in _RATE_INITS:
            raise ValueError(f"rate_init must be one of {_RATE_INITS}.")
        if degradation not in ("gene", "cell"):
            raise ValueError("degradation must be 'gene' or 'cell'.")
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
                "constant; consider removing them.",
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
        total = to_dense(adata.layers[unspliced_layer]) + to_dense(adata.layers[spliced_layer])
        scale = total.std(axis=0) if scale_genes else np.ones(adata.n_vars)
        scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
        self.cluster_categories: list[str] | None = None
        if cluster_key is not None:
            self.cluster_categories = sorted(adata.obs[cluster_key].astype(str).unique())

        self._hparams = dict(
            n_hidden=n_hidden,
            n_layers=n_layers,
            dropout=dropout,
            cluster_key=cluster_key,
            cluster_embedding_dim=cluster_embedding_dim,
            unspliced_layer=unspliced_layer,
            spliced_layer=spliced_layer,
            mask_key=mask_key,
            program_names_key=program_names_key,
            neighbors_key=neighbors_key,
            rate_init=rate_init,
            degradation=degradation,
            positive_decoder=positive_decoder,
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
            positive_decoder=positive_decoder,
            gene_scale=torch.from_numpy(scale),
            degradation=degradation,
        ).to(self.device)
        self.module.eval()
        if rate_init != "constant":
            u, s, _ = self._arrays(adata)
            alpha, beta, gamma = steady_state_rates(u, s)
            weight_scale = 0.1
            if rate_init == "common_time_scale":
                # Same ratio of degradation to splicing per gene, in units in which every gene
                # is degraded at rate one instead of spliced at rate one.
                beta = 1.0 / np.maximum(gamma, 1e-4)
                alpha, gamma = alpha * beta, gamma * beta
                weight_scale = 1.0
            rates = [torch.from_numpy(r.astype(np.float32)) for r in (alpha, beta, gamma)]
            self.module.rate_decoder.set_initial_rates(*rates, weight_scale=weight_scale)
        self.history = pd.DataFrame()

    @property
    def gene_scale(self) -> np.ndarray:
        """Per-gene factor by which total expression is divided inside the autoencoder."""
        return self.module.gene_scale.cpu().numpy()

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
        n_neighbors: int = 10,
        program_loss_weight: float = 0.0,
        train_size: float = 0.9,
        seed: int = 0,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Train the model on the AnnData it was created with.

        Training has two regimes: the gene-program autoencoder is fitted first,
        then frozen while the rate decoder learns velocities. Calling ``fit``
        again continues from the current weights.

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
            Number of nearest neighbours a cell's velocity may point at.
        program_loss_weight
            Weight of the same neighbour loss computed in gene-program space.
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
        data = training.TrainingData(
            unspliced=torch.from_numpy(u).to(self.device),
            spliced=torch.from_numpy(s).to(self.device),
            neighbors=torch.from_numpy(neighbors.astype(np.int64)).to(self.device),
            cluster=None if cluster is None else torch.from_numpy(cluster).to(self.device),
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
            program_loss_weight=program_loss_weight,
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
            Posterior over gene-program activities. Activities are relative,
            not absolute: a higher value means higher expression of the member
            genes, but zero has no special meaning and values can be negative.
        ``reconstruction``
            Decoded total expression.

        Gene-level outputs are in the units of the data. Program-level
        outputs, like the decoder weights, refer to genes scaled to unit
        standard deviation (see ``scale_genes``).
        ``velocity``, ``velocity_u``
            Spliced and unspliced velocity per gene.
        ``velocity_gp``
            Velocity per gene program (total gene velocity projected onto the
            decoder weights).
        ``alpha``, ``beta``, ``gamma``
            Transcription, splicing and degradation rates per gene.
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
        that is positive. It is 1 with the default non-negative decoder. With
        ``positive_decoder=False``, values below 1 mean that some member genes
        move against the rest, so the activity is a contrast between two
        groups of genes; :meth:`program_weights` shows which.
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

    # ------------------------------------------------------------- analyses

    def program_contributions(
        self, program: str, *, groupby: str | None = None, group: str | None = None
    ) -> pd.DataFrame:
        """Which member genes account for the velocity of a gene program.

        Program velocity is a weighted sum of the velocities of its member
        genes, so it splits exactly into one term per gene: decoder weight
        times (scaled) total velocity. The terms add up to the program's
        velocity; nothing is approximated.

        These are contributions, not causes: a gene with a large share is
        where the program's change shows, not necessarily what brings it about.

        Parameters
        ----------
        program
            Name of the program.
        groupby, group
            Average over cells with ``adata.obs[groupby] == group`` only; by
            default over all cells.

        Returns
        -------
        One row per member gene with its decoder ``weight``, its mean
        ``velocity`` (total velocity in units of the gene's standard
        deviation), its ``contribution`` (their product, averaged over cells)
        and its ``share`` of the summed absolute contributions, largest first.
        The contributions sum to the mean program velocity of those cells.
        """
        cells = self._select_cells(groupby, group)
        column = positions(self.program_names, program, "programs")[0]
        out = self._run(cells)
        weight = self.module.decoder.weight[:, column].detach().cpu().numpy()
        velocity = (out["velocity_u"] + out["velocity"]) / self.gene_scale
        contribution = (velocity * weight).mean(0)
        members = self.module.decoder.mask[:, column].cpu().numpy() > 0
        table = pd.DataFrame(
            {
                "weight": weight[members],
                "velocity": velocity.mean(0)[members],
                "contribution": contribution[members],
            },
            index=pd.Index(np.asarray(self.var_names)[members], name="gene"),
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

        Parameters
        ----------
        genes
            Gene(s) to perturb.
        value
            Abundance the genes are set to.
        groupby, group
            Restrict the perturbation to cells with ``adata.obs[groupby] == group``.
            By default all cells are perturbed.
        unspliced, spliced
            Which abundances to overwrite.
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
        value: float = 0.0,
        *,
        groupby: str | None = None,
        group: str | None = None,
    ) -> PerturbationResult:
        """Clamp the activity of some gene programs to ``value`` and recompute velocities.

        The edit is made directly in latent space; the observed abundances
        entering the kinetic equations are left untouched.

        Parameters
        ----------
        programs
            Name(s) of the programs to clamp.
        value
            Latent activity the programs are set to.
        groupby, group
            Restrict the perturbation to cells with ``adata.obs[groupby] == group``.
        """
        cells = self._select_cells(groupby, group)
        columns = positions(self.program_names, programs, "programs")

        def edit(latent: torch.Tensor) -> torch.Tensor:
            latent[:, columns] = value
            return latent

        return self._compare(cells, self._run(cells), self._run(cells, edit_latent=edit))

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

        Parameters
        ----------
        n_samples
            Posterior samples per cell.
        space
            ``'gene'`` for spliced gene velocity or ``'program'`` for
            gene-program velocity.
        key_added
            If not ``None``, the directional variance is also written to
            ``adata.obs[key_added]``.

        Returns
        -------
        Per-cell table with ``cosine_mean`` and ``cosine_variance`` (cosine
        similarity between each sample and the mean velocity, after centring)
        and ``angle_variance`` (variance of the corresponding angles, in radians).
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

        Meant to replace judging a run by its stream plot or its training loss,
        neither of which can tell a good model from a bad one.

        Parameters
        ----------
        cluster_key, transitions
            Optional column of ``adata.obs`` and known ``(source, target)``
            cluster pairs. If given, the direction of velocity across those
            transitions is added.

        Returns
        -------
        ``programs_in_use``
            Programs whose posterior is not at the prior. Few of many means
            the latent space is over-regularised or the collection does not
            fit the data.
        ``median_gene_r2``, ``genes_r2_above_0.5``
            How well the autoencoder explains individual genes.
        ``steady_state_agreement``, ``cells_agreeing_with_steady_state``
            Label-free direction check (see
            :func:`lineagevi.metrics.steady_state_agreement`); values near -1
            point to a time-reversed solution.
        ``direction_mean``, ``direction_min``
            Cross-boundary direction over the given transitions, and its
            worst transition.
        ``val_reconstruction``, ``val_velocity_loss``
            Final validation losses, for comparison between runs on the same
            data only.
        """
        from . import metrics

        out = self.get_outputs()
        u, s, _ = self._arrays(self.adata)
        total = u + s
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
            )["score"]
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
        # Checkpoints written before the option existed have cell-specific degradation.
        hparams = {"degradation": "cell", **checkpoint["hparams"]}
        model = cls(adata, device=device, **hparams)
        model.module.load_state_dict(checkpoint["state_dict"])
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
        return {
            "reconstruction": self.module.decode(z) * self.module.gene_scale,
            "velocity": v.spliced,
            "velocity_u": v.unspliced,
            "velocity_gp": self.module.project_to_programs(v.unspliced + v.spliced),
            "alpha": v.alpha,
            "beta": v.beta,
            "gamma": v.gamma,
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
