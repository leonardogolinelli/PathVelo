"""Quantitative checks of a velocity field against known biology.

Both metrics follow Qiao & Huang (2021). They are computed in whatever space
the velocities live in (genes or gene programs), not in a 2-D embedding.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData

from ._utils import binned_means, feature_names, get_matrix


def _cosine(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
    return np.einsum("...d,...d->...", a, b) / np.maximum(norm, 1e-12)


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
    displacements to those neighbours. Values near 1 mean the velocity crosses
    the boundary in the expected direction, values near -1 that it runs
    backwards, and values near 0 that it carries no directional information.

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
    One row per transition with the mean score and the number of boundary cells.
    """
    x, _ = get_matrix(adata, state)
    v, _ = get_matrix(adata, velocity)
    neighbors = np.asarray(adata.obsm[neighbors_key])
    labels = adata.obs[cluster_key].astype(str).to_numpy()

    rows = []
    for source, target in transitions:
        scores = []
        for i in np.flatnonzero(labels == source):
            across = neighbors[i][labels[neighbors[i]] == target]
            if len(across):
                scores.append(_cosine(x[across] - x[i], v[i]).mean())
        rows.append(
            {
                "source": source,
                "target": target,
                "score": float(np.mean(scores)) if scores else np.nan,
                "n_cells": len(scores),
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
    v, _ = get_matrix(adata, velocity)
    neighbors = np.asarray(adata.obsm[neighbors_key])
    labels = adata.obs[cluster_key].astype(str).to_numpy()

    same = labels[neighbors] == labels[:, None]
    cosine = _cosine(v[neighbors], v[:, None, :])
    with np.errstate(invalid="ignore"):
        per_cell = np.where(same, cosine, 0).sum(1) / same.sum(1)
    return pd.Series(per_cell, index=labels).groupby(level=0).mean().rename("coherence")


def trend_consistency(
    adata: AnnData,
    time_key: str,
    *,
    activity: str = "X_lineagevi",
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
    slope = np.gradient(state, time, axis=0)
    slope, rate = slope - slope.mean(0), rate - rate.mean(0)
    norm = np.linalg.norm(slope, axis=0) * np.linalg.norm(rate, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        score = (slope * rate).sum(0) / norm
    return pd.Series(score, index=feature_names(adata, activity), name="trend_consistency")
