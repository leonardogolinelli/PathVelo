"""Plotting helpers. Stream plots are best made with scVelo on the annotated data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from ._utils import get_matrix


def loss_curves(history: pd.DataFrame) -> np.ndarray:
    """Training and validation loss per epoch, one panel per training regime."""
    regimes = list(pd.unique(history["regime"]))
    fig, axes = plt.subplots(1, len(regimes), figsize=(4.5 * len(regimes), 3.2), squeeze=False)
    for ax, regime in zip(axes[0], regimes, strict=True):
        part = history[history["regime"] == regime]
        ax.plot(part["epoch"], part["loss"], label="train")
        if "val_loss" in part and part["val_loss"].notna().any():
            ax.plot(part["epoch"], part["val_loss"], label="validation", linestyle="--")
        ax.set(title=f"{regime} regime", xlabel="epoch", ylabel="loss")
        ax.legend(frameon=False)
    fig.tight_layout()
    return axes[0]


def phase_plane(
    adata: AnnData,
    gene: str,
    *,
    color: str | None = None,
    arrow_scale: float = 0.1,
    max_arrows: int = 400,
    unspliced_layer: str = "Mu",
    spliced_layer: str = "Ms",
    seed: int = 0,
    ax: Axes | None = None,
) -> Axes:
    """Spliced-versus-unspliced portrait of one gene with its predicted velocity.

    Arrows show ``(velocity, velocity_u)`` for a random subset of cells, with the
    two components scaled by their own maximum so that direction is readable.
    Requires :meth:`lineagevi.LineageVI.annotate` to have been run.

    Parameters
    ----------
    color
        Categorical column of ``adata.obs`` to colour cells by.
    arrow_scale
        Length of the longest arrow as a fraction of the axis range.
    """
    j = adata.var_names.get_loc(gene)
    s = get_matrix(adata, spliced_layer)[0][:, j]
    u = get_matrix(adata, unspliced_layer)[0][:, j]
    vs = adata.layers["velocity"][:, j]
    vu = adata.layers["velocity_u"][:, j]

    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    if color is None:
        ax.scatter(s, u, s=6, color="0.6", linewidths=0)
    else:
        groups = adata.obs[color].astype("category")
        for code, name in enumerate(groups.cat.categories):
            members = groups.cat.codes.to_numpy() == code
            ax.scatter(s[members], u[members], s=6, linewidths=0, label=name)
        ax.legend(frameon=False, fontsize=7, markerscale=2)

    shown = np.random.default_rng(seed).permutation(adata.n_obs)[:max_arrows]
    scale_s = arrow_scale * np.ptp(s) / max(np.abs(vs).max(), 1e-12)
    scale_u = arrow_scale * np.ptp(u) / max(np.abs(vu).max(), 1e-12)
    ax.quiver(
        s[shown],
        u[shown],
        vs[shown] * scale_s,
        vu[shown] * scale_u,
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.003,
        color="k",
        alpha=0.6,
    )
    ax.set(title=gene, xlabel="spliced", ylabel="unspliced")
    return ax
