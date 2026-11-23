"""High-level, AnnData-facing interface to LineageVI."""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from anndata import AnnData

from . import training
from ._utils import to_dense
from .module import LineageVIModule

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
    state (La Manno et al., 2018). The transcription rate is set to the median
    unspliced abundance, which gives the unspliced velocity no preferred sign.
    """
    low, high = np.quantile(s, [quantile, 1 - quantile], axis=0)
    extreme = (s <= low) | (s >= high)
    gamma = (u * s * extreme).sum(0) / np.maximum((s * s * extreme).sum(0), 1e-8)
    return np.median(u, axis=0), np.ones(u.shape[1]), gamma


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
        How the rate decoder starts out. ``'steady_state'`` initialises it at
        the classic steady-state solution (see :func:`steady_state_rates`),
        which anchors the direction of time before training; ``'constant'``
        keeps PyTorch's default initialisation, as in the original
        implementation. See *Limitations* in the README.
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
        rate_init: str = "steady_state",
        seed: int = 0,
        device: str | torch.device | None = None,
    ):
        if rate_init not in ("steady_state", "constant"):
            raise ValueError("rate_init must be 'steady_state' or 'constant'.")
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
        ).to(self.device)
        self.module.eval()
        if rate_init == "steady_state":
            u, s, _ = self._arrays(adata)
            rates = [torch.from_numpy(r.astype(np.float32)) for r in steady_state_rates(u, s)]
            self.module.rate_decoder.set_initial_rates(*rates)
        self.history = pd.DataFrame()

    def __repr__(self) -> str:
        clusters = len(self.cluster_categories or ())
        return (
            f"LineageVI(n_genes={self.module.n_genes}, n_programs={self.module.n_latent}, "
            f"n_clusters={clusters}, trained_epochs={len(self.history)})"
        )

    # ------------------------------------------------------------- training

    def fit(self, **kwargs) -> pd.DataFrame:
        """Train the model on the AnnData it was created with.

        Keyword arguments are forwarded to :func:`lineagevi.training.fit`; the
        most useful ones are ``epochs_vae``, ``epochs_velocity``, ``lr_vae``,
        ``lr_velocity``, ``kl_weight``, ``n_neighbors``, ``train_size`` and
        ``seed``. Set ``epochs_vae=0`` to retrain only the velocity head.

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
        history = training.fit(self.module, data, **kwargs)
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
            Decoded total expression.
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

    def annotate(self, adata: AnnData | None = None, **kwargs) -> AnnData:
        """Write model outputs into ``adata`` and return it.

        Adds ``layers['velocity']``, ``layers['velocity_u']``, the rate layers
        ``alpha``/``beta``/``gamma``, ``obsm['X_lineagevi']`` (program
        activities) and ``obsm['velocity_gp']`` (program velocities). Keyword
        arguments are forwarded to :meth:`get_outputs`.
        """
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, **kwargs)
        for key in ("velocity", "velocity_u", "alpha", "beta", "gamma"):
            adata.layers[key] = out[key]
        adata.obsm["X_lineagevi"] = out["latent"]
        adata.obsm["velocity_gp"] = out["velocity_gp"]
        return adata

    def to_program_adata(self, adata: AnnData | None = None, **kwargs) -> AnnData:
        """AnnData whose variables are gene programs instead of genes.

        ``X`` and ``layers['Ms']`` hold program activities and
        ``layers['velocity']`` the program velocities, so the object can be
        passed directly to scVelo's graph and plotting functions.
        """
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, **kwargs)
        programs = AnnData(
            X=out["latent"],
            obs=adata.obs.copy(),
            var=pd.DataFrame(index=pd.Index(self.program_names, name="program")),
            layers={"Ms": out["latent"].copy(), "velocity": out["velocity_gp"]},
        )
        programs.var_names_make_unique()
        programs.var["n_genes"] = self.module.decoder.mask.sum(0).cpu().numpy().astype(int)
        return programs

    def program_weights(self) -> pd.DataFrame:
        """Decoder weights as a gene x program table (zero outside each program)."""
        weights = self.module.decoder.weight.detach().cpu().numpy()
        return pd.DataFrame(weights, index=self.var_names, columns=self.program_names)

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
        model = cls(adata, device=device, **checkpoint["hparams"])
        model.module.load_state_dict(checkpoint["state_dict"])
        model.history = pd.DataFrame(checkpoint["history"])
        return model

    # ------------------------------------------------------------ internals

    def _decode(
        self, u: torch.Tensor, s: torch.Tensor, z: torch.Tensor, cluster: torch.Tensor | None
    ) -> dict[str, torch.Tensor]:
        """Everything downstream of a latent state ``z`` for cells with abundances ``u, s``."""
        v = self.module.velocity(u, s, z, cluster)
        return {
            "reconstruction": self.module.decode(z),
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
