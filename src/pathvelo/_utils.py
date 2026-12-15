"""Small helpers shared across modules."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sp
from anndata import AnnData
from scipy import stats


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
    hint = ""
    if key in ("velocity", "velocity_u", "X_pathvelo", "velocity_gp", "alpha", "beta", "gamma"):
        hint = " Run model.annotate() first."
    elif key in ("Mu", "Ms", "Mn", "Mt"):
        hint = " Run pathvelo.pp.preprocess(adata) first."
    elif key in (
        "X_pathvelo_residual",
        "velocity_gp_residual",
        "X_pathvelo_full",
        "velocity_gp_full",
    ):
        hint = " Run model.fit_residual_programs() first."
    raise KeyError(f"{key!r} is neither in adata.layers nor in adata.obsm.{hint}")


def feature_names(adata: AnnData, key: str, names_key: str = "terms") -> list[str]:
    """Names of the columns of ``key``: genes for a layer, program names for an obsm matrix."""
    matrix, names = get_matrix(adata, key)
    if key not in adata.obsm:
        return names
    res_meta = adata.uns.get("residual_programs")
    res_names = [str(p) for p in res_meta.get("names", ())] if isinstance(res_meta, dict) else None
    programs = adata.uns.get(names_key)
    prog_names = [str(p) for p in programs] if programs is not None else None

    if key in ("X_pathvelo_residual", "velocity_gp_residual"):
        if res_names is not None and len(res_names) == matrix.shape[1]:
            return res_names
        return names
    if key in ("X_pathvelo_full", "velocity_gp_full"):
        if (
            prog_names is not None
            and res_names is not None
            and len(prog_names) + len(res_names) == matrix.shape[1]
        ):
            return prog_names + res_names
        return names
    if prog_names is not None and len(prog_names) == matrix.shape[1]:
        return prog_names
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


def positions(names: Sequence[str], requested: Sequence[str] | str, kind: str) -> list[int]:
    """Column indices of ``requested`` within ``names``; raises on unknown entries."""
    requested = [requested] if isinstance(requested, str) else list(requested)
    names = np.asarray(names, dtype=object)
    hits = {r: np.flatnonzero(names == r).tolist() for r in requested}
    if missing := [r for r, found in hits.items() if not found]:
        raise KeyError(f"Unknown {kind}: {missing}")
    return [i for found in hits.values() for i in found]


def bh_adjust(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment that leaves NaNs in place."""
    adjusted = np.full_like(pvalues, np.nan, dtype=float)
    valid = ~np.isnan(pvalues)
    if valid.any():
        adjusted[valid] = stats.false_discovery_control(pvalues[valid])
    return adjusted


def signed_rank_pvalues(delta: np.ndarray) -> np.ndarray:
    """Two-sided Wilcoxon signed-rank p-value per column; 1 where a column is all zero."""
    pvalues = np.ones(delta.shape[1])
    informative = np.any(delta != 0, axis=0)
    if delta.shape[0] > 1 and informative.any():
        pvalues[informative] = stats.wilcoxon(delta[:, informative], axis=0).pvalue
    return np.nan_to_num(pvalues, nan=1.0)
