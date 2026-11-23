"""Small helpers shared across modules."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from anndata import AnnData


def to_dense(x, dtype=np.float32) -> np.ndarray:
    """Dense array from a dense or sparse matrix."""
    return np.asarray(x.toarray() if sp.issparse(x) else x, dtype=dtype)


def get_matrix(adata: AnnData, key: str) -> tuple[np.ndarray, list[str]]:
    """Look up ``key`` in layers, then obsm; return the matrix and its feature names."""
    if key in adata.layers:
        return to_dense(adata.layers[key], np.float64), list(adata.var_names)
    if key in adata.obsm:
        x = np.asarray(adata.obsm[key], dtype=np.float64)
        return x, [str(i) for i in range(x.shape[1])]
    raise KeyError(f"{key!r} is neither in adata.layers nor in adata.obsm.")


def feature_names(adata: AnnData, key: str, names_key: str = "terms") -> list[str]:
    """Names of the columns of ``key``: genes for a layer, program names for an obsm matrix."""
    matrix, names = get_matrix(adata, key)
    programs = adata.uns.get(names_key)
    if key in adata.obsm and programs is not None and len(programs) == matrix.shape[1]:
        return [str(p) for p in programs]
    return names


def binned_means(
    adata: AnnData, time_key: str, keys: tuple[str, ...], n_bins: int = 20
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Mean of each matrix in ``keys`` within equal-sized bins of ``adata.obs[time_key]``.

    Returns the mean time of every bin and one ``(n_bins, n_features)`` array per key.
    """
    time = adata.obs[time_key].to_numpy(dtype=float)
    bins = np.array_split(np.argsort(time, kind="stable"), n_bins)
    centres = np.array([time[b].mean() for b in bins])
    matrices = [get_matrix(adata, key)[0] for key in keys]
    means = [np.stack([matrix[b].mean(0) for b in bins]) for matrix in matrices]
    return centres, means
