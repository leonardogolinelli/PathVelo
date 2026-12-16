"""Quantitative checks of a velocity field against known biology and internal consistency.

``cross_boundary_correctness`` and ``in_cluster_coherence`` follow Qiao & Huang
(2021) and are computed in whatever space the velocities live in (genes or gene
programs), not in a 2-D embedding. Also includes ``steady_state_agreement``
(La Manno et al., 2018), ``trend_consistency``, and ``velocity_agreement``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData

from ._utils import binned_means, feature_names, get_matrix
from .model import steady_state_rates


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Cosine similarity along the last axis; zero where either vector is exactly zero."""
    tiny = np.finfo(float).tiny
    dot = np.einsum("...d,...d->...", a, b)
    # Dividing by the two norms in turn keeps very small vectors from underflowing.
    return (
        dot
        / np.maximum(np.linalg.norm(a, axis=-1), tiny)
        / np.maximum(np.linalg.norm(b, axis=-1), tiny)
    )


def cross_boundary_correctness(
    adata: AnnData,
    cluster_key: str,
    transitions: Sequence[tuple[str, str]],
    *,
    state: str = "Ms",
    velocity: str = "velocity",
    neighbors_key: str = "knn_indices",
) -> pd.DataFrame:
    """Does velocity point from each source cluster to its known successor?

    For every cell of a source cluster that has neighbours in the target
    cluster, take the mean cosine similarity between its velocity and the
    displacements to those neighbours (``score``).

    ``score`` alone is not evidence of direction. A velocity estimated from a
    cell's own abundances tends to have a positive cosine with the
    displacement to *any* neighbour, so ``score`` can be positive in both
    directions across a boundary. The table therefore also holds the same
    quantity for the transition taken the wrong way round (``reverse``: do
    cells of the target point back at the source?) and ``net``, half the
    difference of the two. Read ``net``: near 1 the velocity crosses the
    boundary in the expected direction, near -1 it runs backwards, near 0 it
    carries no directional information.

    Parameters
    ----------
    transitions
        Known ``(source, target)`` pairs of clusters, e.g.
        ``[("Ductal", "Ngn3 low EP"), ("Pre-endocrine", "Beta")]``.
    state, velocity
        Keys (in ``adata.layers`` or ``adata.obsm``) of the cell states and of
        the velocities, which must live in the same space.

    Returns
    -------
    One row per transition with ``score``, ``reverse``, ``net`` and the number
    of boundary cells on the source side.
    """
    if cluster_key not in adata.obs:
        raise KeyError(f"adata.obs[{cluster_key!r}] not found.")
    if neighbors_key not in adata.obsm:
        raise KeyError(
            f"adata.obsm[{neighbors_key!r}] not found; run pathvelo.pp.preprocess(adata) "
            "or pathvelo.pp.knn_indices(adata) first."
        )
    if state == "Ms" and "Ms" not in adata.layers and "Mt" in adata.layers:
        state = "Mt"
    x, _ = get_matrix(adata, state)
    v, _ = get_matrix(adata, velocity)
    neighbors = np.asarray(adata.obsm[neighbors_key])
    labels = adata.obs[cluster_key].astype(str).to_numpy()
    known_labels = set(labels)
    unknown_labels = sorted(
        {str(lbl) for src, dst in transitions for lbl in (src, dst) if str(lbl) not in known_labels}
    )
    if unknown_labels:
        warnings.warn(
            f"Transitions reference cluster labels not present in adata.obs[{cluster_key!r}]: "
            f"{unknown_labels}",
            UserWarning,
            stacklevel=2,
        )

    def one_way(source: str, target: str) -> tuple[float, int]:
        scores = []
        for i in np.flatnonzero(labels == source):
            across = neighbors[i][labels[neighbors[i]] == target]
            if len(across):
                scores.append(_cosine(x[across] - x[i], v[i]).mean())
        return (float(np.mean(scores)) if scores else np.nan), len(scores)

    rows = []
    for source, target in transitions:
        score, n_cells = one_way(source, target)
        reverse, _ = one_way(target, source)
        rows.append(
            {
                "source": source,
                "target": target,
                "score": score,
                "reverse": reverse,
                "net": (score - reverse) / 2,
                "n_cells": n_cells,
            }
        )
    return pd.DataFrame(rows)


def in_cluster_coherence(
    adata: AnnData,
    cluster_key: str,
    *,
    velocity: str = "velocity",
    neighbors_key: str = "knn_indices",
) -> pd.Series:
    """Mean cosine similarity between a cell's velocity and that of same-cluster neighbours."""
    if cluster_key not in adata.obs:
        raise KeyError(f"adata.obs[{cluster_key!r}] not found.")
    if neighbors_key not in adata.obsm:
        raise KeyError(
            f"adata.obsm[{neighbors_key!r}] not found; run pathvelo.pp.preprocess(adata) "
            "or pathvelo.pp.knn_indices(adata) first."
        )
    v, _ = get_matrix(adata, velocity)
    neighbors = np.asarray(adata.obsm[neighbors_key])
    labels = adata.obs[cluster_key].astype(str).to_numpy()

    per_cell = np.empty(adata.n_obs)
    for start in range(0, adata.n_obs, 512):  # in chunks: v[neighbors] is cells x k x genes
        stop = min(start + 512, adata.n_obs)
        rows = slice(start, stop)
        self_idx = np.arange(start, stop)[:, None]
        nbrs = neighbors[rows]
        same = (labels[nbrs] == labels[rows, None]) & (nbrs != self_idx)
        cosine = _cosine(v[nbrs], v[rows, None, :])
        with np.errstate(invalid="ignore"):
            per_cell[rows] = np.where(same, cosine, 0).sum(1) / same.sum(1)
    return pd.Series(per_cell, index=labels).groupby(level=0).mean().rename("coherence")


def trend_consistency(
    adata: AnnData,
    time_key: str,
    *,
    activity: str = "X_pathvelo",
    velocity: str = "velocity_gp",
    n_bins: int = 20,
) -> pd.Series:
    """Does each program's velocity agree with how its activity changes over time?

    Cells are grouped into ``n_bins`` equal-sized bins along
    ``adata.obs[time_key]``. For every feature, the score is the Pearson
    correlation, across bins, between the mean velocity and the slope of the
    mean activity. A velocity that is the time derivative of the activity
    scores +1; one that points against the trend scores -1.

    If the (pseudo)time was itself derived from these velocities this is a test
    of self-consistency, not an independent validation.
    """
    time, (state, rate) = binned_means(adata, time_key, (activity, velocity), n_bins)
    if len(time) < 2:
        return pd.Series(
            np.full(state.shape[1], np.nan),
            index=feature_names(adata, activity),
            name="trend_consistency",
        )
    # Collapse duplicate bin-center times before finite differences so tied times never yield NaN.
    if np.any(np.diff(time) <= 1e-12):
        uniq_t, inv = np.unique(np.round(time, 12), return_inverse=True)
        if len(uniq_t) < 2:
            return pd.Series(
                np.full(state.shape[1], np.nan),
                index=feature_names(adata, activity),
                name="trend_consistency",
            )
        state = np.stack([state[inv == i].mean(0) for i in range(len(uniq_t))])
        rate = np.stack([rate[inv == i].mean(0) for i in range(len(uniq_t))])
        time = uniq_t
    slope = np.gradient(state, time, axis=0)
    slope, rate = slope - slope.mean(0), rate - rate.mean(0)
    norm = np.linalg.norm(slope, axis=0) * np.linalg.norm(rate, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (slope * rate).sum(0) / norm
    return pd.Series(score, index=feature_names(adata, activity), name="trend_consistency")


def velocity_agreement(
    adata: AnnData, other: AnnData, *, velocity: str = "velocity", other_velocity: str | None = None
) -> pd.Series:
    """Per-cell cosine similarity between two velocity fields.

    Use it to compare models trained with different gene programs, seeds or
    settings. The two objects are aligned on their shared cells and genes, so
    they may contain different gene sets.

    Returns
    -------
    One value per shared cell: +1 if the two velocities point the same way,
    -1 if they point in opposite directions, and NaN where either velocity is
    exactly zero and has no direction.
    """
    cells = adata.obs_names.intersection(other.obs_names)
    genes = adata.var_names.intersection(other.var_names)
    if len(cells) == 0 or len(genes) == 0:
        raise ValueError("The two objects share no cells or no genes.")
    a = get_matrix(adata, velocity)[0]
    b = get_matrix(other, other_velocity or velocity)[0]
    a = a[np.ix_(adata.obs_names.get_indexer(cells), adata.var_names.get_indexer(genes))]
    b = b[np.ix_(other.obs_names.get_indexer(cells), other.var_names.get_indexer(genes))]
    defined = (np.linalg.norm(a, axis=1) > 0) & (np.linalg.norm(b, axis=1) > 0)
    agreement = np.where(defined, _cosine(a, b), np.nan)
    return pd.Series(agreement, index=cells, name="velocity_agreement")


def steady_state_agreement(
    adata: AnnData,
    *,
    velocity: str = "velocity",
    unspliced_layer: str = "Mu",
    spliced_layer: str = "Ms",
) -> pd.Series:
    """Does a velocity field agree in direction with the classical steady-state estimate?

    A check that needs no labels. For every cell it returns the cosine
    similarity between the given spliced velocity and the steady-state velocity
    ``u - gamma * s`` (La Manno et al., 2018), with ``gamma`` fitted on the
    extreme cells of each gene. The training loss cannot tell a velocity field
    from its time reversal, but this can: on simulated data correctly oriented
    models score around +0.9 and reversed ones around -0.9.

    It is a diagnostic, not a ground truth. It inherits the assumptions of the
    steady-state model and will mislead where those fail, so use it together
    with :func:`cross_boundary_correctness` on transitions you trust. Values
    near -1 for most cells are a strong sign that a model has learned the
    reversed solution.
    """
    if unspliced_layer == "Mu" and "Mu" not in adata.layers and "Mn" in adata.layers:
        unspliced_layer = "Mn"
    if spliced_layer == "Ms" and "Ms" not in adata.layers and "Mt" in adata.layers:
        spliced_layer = "Mt"
    u = get_matrix(adata, unspliced_layer)[0]
    s = get_matrix(adata, spliced_layer)[0]
    _, _, gamma = steady_state_rates(u, s)
    agreement = _cosine(get_matrix(adata, velocity)[0], u - gamma * s)
    return pd.Series(agreement, index=adata.obs_names, name="steady_state_agreement")
