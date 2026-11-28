"""Plotting helpers. Stream plots are best made with scVelo on the annotated data."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData
from matplotlib import pyplot as plt
from matplotlib.axes import Axes

from ._utils import binned_means, feature_names, get_matrix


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


def program_trends(
    adata: AnnData,
    programs: Sequence[str] | str,
    time_key: str = "lineagevi_pseudotime",
    *,
    n_bins: int = 20,
    activity: str = "X_lineagevi",
    velocity: str = "velocity_gp",
) -> np.ndarray:
    """Activity and velocity of gene programs along (pseudo)time.

    One column per program: the top panel shows program activity, the bottom
    panel program velocity, both as single cells (grey) and as the mean within
    ``n_bins`` equal-sized time bins (line). Where activity rises the velocity
    should be positive, and negative where it falls.

    Parameters
    ----------
    programs
        Names of the programs to show.
    time_key
        Column of ``adata.obs`` with a (pseudo)time, defaulting to
        ``'lineagevi_pseudotime'`` produced by :func:`lineagevi.tl.pseudotime`.
    activity, velocity
        Keys of the two matrices to plot. The defaults are the program-level
        outputs of :meth:`lineagevi.LineageVI.annotate`; pass ``'Ms'`` and
        ``'velocity'`` (with gene names as ``programs``) for gene-level trends.

    Returns
    -------
    Array of axes with shape ``(2, n_programs)``.
    """
    programs = [programs] if isinstance(programs, str) else list(programs)
    names = feature_names(adata, activity)
    if missing := [p for p in programs if p not in names]:
        raise KeyError(f"Unknown programs: {missing}")
    columns = [names.index(p) for p in programs]

    time = adata.obs[time_key].to_numpy(dtype=float)
    cells = [get_matrix(adata, key)[0] for key in (activity, velocity)]
    centres, means = binned_means(adata, time_key, (activity, velocity), n_bins)

    fig, axes = plt.subplots(
        2, len(programs), figsize=(3.2 * len(programs), 4.6), sharex=True, squeeze=False
    )
    for col, (name, j) in enumerate(zip(programs, columns, strict=True)):
        for row, label in enumerate(("activity", "velocity")):
            ax = axes[row, col]
            ax.scatter(time, cells[row][:, j], s=3, color="0.8", linewidths=0, rasterized=True)
            ax.plot(centres, means[row][:, j], color="#1f4e9c", linewidth=2)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
        axes[1, col].axhline(0, color="0.4", linewidth=0.8, linestyle=":")
        axes[0, col].set_title(name if len(name) <= 36 else name[:33] + "...", fontsize=9)
        axes[1, col].set_xlabel(time_key)
    fig.tight_layout()
    return axes
