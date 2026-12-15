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


def _draw_single_phase_plane(
    ax: Axes,
    adata: AnnData,
    gene: str,
    *,
    color: str | None,
    arrow_scale: float,
    max_arrows: int,
    unspliced_layer: str,
    spliced_layer: str,
    seed: int,
    show_legend: bool = True,
) -> Axes:
    j = adata.var_names.get_loc(gene)
    s = get_matrix(adata, spliced_layer)[0][:, j]
    u = get_matrix(adata, unspliced_layer)[0][:, j]
    vs = get_matrix(adata, "velocity")[0][:, j]
    vu = get_matrix(adata, "velocity_u")[0][:, j]

    if color is None:
        ax.scatter(s, u, s=6, color="0.6", linewidths=0)
    else:
        groups = adata.obs[color].astype("category")
        for code, name in enumerate(groups.cat.categories):
            members = groups.cat.codes.to_numpy() == code
            ax.scatter(s[members], u[members], s=6, linewidths=0, label=name)
        if show_legend:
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
    x_label = "total" if spliced_layer == "Mt" else "spliced"
    y_label = "new" if unspliced_layer == "Mn" else "unspliced"
    ax.set(title=gene, xlabel=x_label, ylabel=y_label)
    return ax


def phase_plane(
    adata: AnnData,
    gene: str | Sequence[str],
    *,
    color: str | None = None,
    arrow_scale: float = 0.1,
    max_arrows: int = 400,
    unspliced_layer: str = "Mu",
    spliced_layer: str = "Ms",
    seed: int = 0,
    ax: Axes | None = None,
) -> Axes | np.ndarray:
    """Spliced-versus-unspliced portrait of one or more genes with predicted velocity.

    Arrows show ``(velocity, velocity_u)`` for a random subset of cells, with the
    two components scaled by their own maximum so that direction is readable.
    Requires :meth:`pathvelo.PathVelo.annotate` to have been run.

    Parameters
    ----------
    gene
        Single gene name (returns a single :class:`matplotlib.axes.Axes`) or a
        sequence of gene names (returns a 1-D array of ``Axes``).
    color
        Categorical column of ``adata.obs`` to colour cells by.
    arrow_scale
        Length of the longest arrow as a fraction of the axis range.
    """
    if color is not None and color not in adata.obs:
        raise KeyError(f"adata.obs[{color!r}] not found.")
    if (
        unspliced_layer == "Mu"
        and spliced_layer == "Ms"
        and "Ms" not in adata.layers
        and {"Mn", "Mt"} <= set(adata.layers)
    ):
        unspliced_layer, spliced_layer = "Mn", "Mt"
    for req_layer in ("velocity", "velocity_u"):
        if req_layer not in adata.layers:
            raise KeyError(f"adata.layers[{req_layer!r}] not found. Run model.annotate() first.")

    if isinstance(gene, str):
        if gene not in adata.var_names:
            raise KeyError(f"Unknown gene: {gene!r}")
        if ax is None:
            _, ax = plt.subplots(figsize=(4.5, 4))
        return _draw_single_phase_plane(
            ax,
            adata,
            gene,
            color=color,
            arrow_scale=arrow_scale,
            max_arrows=max_arrows,
            unspliced_layer=unspliced_layer,
            spliced_layer=spliced_layer,
            seed=seed,
            show_legend=True,
        )

    genes = list(gene)
    if not genes:
        raise ValueError("gene sequence must not be empty.")
    if missing := [g for g in genes if g not in adata.var_names]:
        raise KeyError(f"Unknown genes: {missing}")
    if ax is not None:
        raise ValueError("ax cannot be passed when plotting multiple genes.")

    fig, axes = plt.subplots(1, len(genes), figsize=(4.2 * len(genes), 3.8), squeeze=False)
    for idx, g_name in enumerate(genes):
        _draw_single_phase_plane(
            axes[0, idx],
            adata,
            g_name,
            color=color,
            arrow_scale=arrow_scale,
            max_arrows=max_arrows,
            unspliced_layer=unspliced_layer,
            spliced_layer=spliced_layer,
            seed=seed,
            show_legend=(idx == len(genes) - 1),
        )
    fig.tight_layout()
    return axes[0]


def program_trends(
    adata: AnnData,
    programs: Sequence[str] | str,
    time_key: str = "pathvelo_pseudotime",
    *,
    color: str | None = None,
    n_bins: int = 20,
    activity: str = "X_pathvelo",
    velocity: str = "velocity_gp",
) -> np.ndarray:
    """Activity and velocity of gene programs along (pseudo)time.

    One column per program: the top panel shows program activity, the bottom
    panel program velocity, both as single cells and as the mean within
    ``n_bins`` equal-sized time bins (line). Where activity rises the velocity
    should be positive, and negative where it falls.

    Parameters
    ----------
    programs
        Names of the programs to show.
    time_key
        Column of ``adata.obs`` with a (pseudo)time, defaulting to
        ``'pathvelo_pseudotime'`` produced by :func:`pathvelo.tl.pseudotime`.
    color
        Optional column of ``adata.obs`` to colour cells by (categorical labels
        or continuous values). Especially helpful on branching trajectories to
        separate diverging fates along shared pseudotime.
    activity, velocity
        Keys of the two matrices to plot. The defaults are the program-level
        outputs of :meth:`pathvelo.PathVelo.annotate`; pass ``'Ms'`` and
        ``'velocity'`` (with gene names as ``programs``) for gene-level trends.

    Returns
    -------
    Array of axes with shape ``(2, n_programs)``.
    """
    if time_key not in adata.obs:
        hint = (
            "; run pathvelo.tl.pseudotime(adata) first or pass time_key=..."
            if time_key == "pathvelo_pseudotime"
            else ""
        )
        raise KeyError(f"adata.obs[{time_key!r}] not found{hint}.")
    programs = [programs] if isinstance(programs, str) else list(programs)
    names = feature_names(adata, activity)
    if missing := [p for p in programs if p not in names]:
        raise KeyError(f"Unknown programs: {missing}")
    if color is not None and color not in adata.obs:
        raise KeyError(f"adata.obs[{color!r}] not found.")
    columns = [names.index(p) for p in programs]

    time = adata.obs[time_key].to_numpy(dtype=float)
    cells = [get_matrix(adata, key)[0] for key in (activity, velocity)]
    centres, means = binned_means(adata, time_key, (activity, velocity), n_bins)

    is_categorical = False
    cat_codes: np.ndarray | None = None
    cat_names: list[str] = []
    cat_colors: list = []
    cont_values: np.ndarray | None = None
    if color is not None:
        col_series = adata.obs[color]
        if pd.api.types.is_numeric_dtype(col_series) and not isinstance(
            col_series.dtype, pd.CategoricalDtype
        ):
            cont_values = col_series.to_numpy(dtype=float)
        else:
            is_categorical = True
            groups = col_series.astype("category")
            cat_names = [str(c) for c in groups.cat.categories]
            cat_codes = groups.cat.codes.to_numpy()
            uns_colors = adata.uns.get(f"{color}_colors")
            if uns_colors is not None and len(uns_colors) >= len(cat_names):
                cat_colors = list(uns_colors[: len(cat_names)])
            else:
                cmap = plt.get_cmap("tab10" if len(cat_names) <= 10 else "tab20")
                cat_colors = [cmap(i % cmap.N) for i in range(len(cat_names))]

    fig, axes = plt.subplots(
        2, len(programs), figsize=(3.2 * len(programs), 4.8), sharex=True, squeeze=False
    )
    for col, (name, j) in enumerate(zip(programs, columns, strict=True)):
        for row, label in enumerate(("activity", "velocity")):
            ax = axes[row, col]
            if color is None:
                ax.scatter(time, cells[row][:, j], s=3, color="0.8", linewidths=0, rasterized=True)
            elif is_categorical and cat_codes is not None:
                for code, (cname, cval) in enumerate(zip(cat_names, cat_colors, strict=True)):
                    members = cat_codes == code
                    ax.scatter(
                        time[members],
                        cells[row][members, j],
                        s=4,
                        color=cval,
                        alpha=0.5,
                        linewidths=0,
                        rasterized=True,
                        label=cname if (row == 0 and col == 0) else None,
                    )
            else:
                ax.scatter(
                    time,
                    cells[row][:, j],
                    s=4,
                    c=cont_values,
                    cmap="viridis",
                    alpha=0.6,
                    linewidths=0,
                    rasterized=True,
                )
            ax.plot(centres, means[row][:, j], color="white", linewidth=3.0, alpha=0.8)
            ax.plot(centres, means[row][:, j], color="#1f4e9c", linewidth=2)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
        axes[1, col].axhline(0, color="0.4", linewidth=0.8, linestyle=":")
        axes[0, col].set_title(name if len(name) <= 36 else name[:33] + "...", fontsize=9)
        axes[1, col].set_xlabel(time_key)
    if is_categorical and cat_names:
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=min(len(cat_names), 8),
            frameon=False,
            fontsize=8,
            markerscale=2.5,
        )
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 1.0))
    else:
        fig.tight_layout()
    return axes
