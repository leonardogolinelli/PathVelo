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
