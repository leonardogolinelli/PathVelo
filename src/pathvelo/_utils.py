"""Small helpers shared across modules."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence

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


CANONICAL_MODES: tuple[str, ...] = ("splicing", "labeling", "static")
ALL_USER_MODES: tuple[str, ...] = ("auto", "splicing", "labeling", "static", "expression")


def normalize_mode(
    mode: str,
    *,
    allow_auto: bool = False,
    warn: bool = True,
    stacklevel: int = 3,
) -> str:
    """Validate and normalize a mode name, mapping deprecated ``'expression'`` to ``'static'``."""
    if mode == "expression":
        if warn:
            warnings.warn(
                "mode='expression' is deprecated and will be removed in v1.0; "
                "use mode='static' instead.",
                FutureWarning,
                stacklevel=stacklevel,
            )
        return "static"
    valid = ("auto", *CANONICAL_MODES) if allow_auto else CANONICAL_MODES
    if mode not in valid:
        allowed = ", ".join(repr(m) for m in valid)
        raise ValueError(f"mode must be one of ({allowed}); got {mode!r}.")
    return mode


def resolve_preprocess_mode(
    adata: AnnData,
    mode: str = "auto",
    *,
    layer: str | None = None,
    new_layer: str = "new",
    total_layer: str = "total",
    warn: bool = True,
    stacklevel: int = 3,
) -> str:
    """Resolve ``mode`` (including ``'auto'``) for ``pp.preprocess()``."""
    norm = normalize_mode(mode, allow_auto=True, warn=warn, stacklevel=stacklevel + 1)
    if norm != "auto":
        return norm

    custom_labeling = new_layer != "new" or total_layer != "total"
    if layer is not None and custom_labeling:
        raise ValueError(
            "Cannot pass both layer=... (static mode) and custom new_layer/total_layer "
            "(labeling mode) with mode='auto'; specify mode explicitly."
        )
    if layer is not None:
        return "static"
    if custom_labeling:
        return "labeling"

    pre_meta = adata.uns.get("pathvelo_preprocess")
    if isinstance(pre_meta, Mapping) and pre_meta.get("mode") in ("static", "expression"):
        return "static"

    layers = set(adata.layers.keys())
    has_splicing = {"unspliced", "spliced"} <= layers
    has_labeling = {new_layer, total_layer} <= layers
    if has_splicing and has_labeling:
        raise ValueError(
            f"Both splicing ('unspliced', 'spliced') and labeling ({new_layer!r}, {total_layer!r}) "
            "layers are present in adata.layers; specify mode='splicing', 'labeling', or 'static' "
            "explicitly."
        )
    if has_splicing:
        return "splicing"
    if has_labeling:
        return "labeling"
    return "static"


def resolve_model_mode(
    adata: AnnData,
    mode: str = "auto",
    *,
    layer: str | None = None,
    unspliced_layer: str | None = None,
    spliced_layer: str | None = None,
    labeling_time_key: str | None = None,
    cluster_key: str | None = None,
    depth_conditioning: bool | None = None,
    warn: bool = True,
    stacklevel: int = 3,
) -> str:
    """Resolve ``mode`` (including ``'auto'``) for ``PathVelo(...)``."""
    norm = normalize_mode(mode, allow_auto=True, warn=warn, stacklevel=stacklevel + 1)
    if norm != "auto":
        return norm

    has_static_kw = layer is not None or bool(depth_conditioning)
    has_labeling_kw = labeling_time_key is not None
    has_kinetic_kw = (
        unspliced_layer is not None or spliced_layer is not None or cluster_key is not None
    )
    if has_static_kw and (has_labeling_kw or has_kinetic_kw):
        raise ValueError(
            "Conflicting static and kinetic keyword arguments with mode='auto'; "
            "specify mode='splicing', 'labeling', or 'static' explicitly."
        )
    if has_static_kw:
        return "static"
    if has_labeling_kw:
        return "labeling"

    pre_meta = adata.uns.get("pathvelo_preprocess")
    if isinstance(pre_meta, Mapping) and pre_meta.get("mode") is not None:
        raw_pre = str(pre_meta["mode"])
        if raw_pre in (*CANONICAL_MODES, "expression"):
            return normalize_mode(raw_pre, allow_auto=False, warn=False)

    layers = set(adata.layers.keys())
    has_splicing_smooth = {"Mu", "Ms"} <= layers
    has_labeling_smooth = {"Mn", "Mt"} <= layers
    if has_splicing_smooth and has_labeling_smooth:
        raise ValueError(
            "Both splicing ('Mu', 'Ms') and labeling ('Mn', 'Mt') moment layers are present; "
            "specify mode='splicing', 'labeling', or 'static' explicitly."
        )
    if has_splicing_smooth:
        return "splicing"
    if has_labeling_smooth:
        return "labeling"

    has_splicing_raw = {"unspliced", "spliced"} <= layers
    has_labeling_raw = {"new", "total"} <= layers
    if has_splicing_raw and has_labeling_raw:
        raise ValueError(
            "Both splicing ('unspliced', 'spliced') and labeling ('new', 'total') layers are "
            "present; specify mode='splicing', 'labeling', or 'static' explicitly."
        )
    if has_splicing_raw:
        return "splicing"
    if has_labeling_raw:
        return "labeling"

    if has_kinetic_kw:
        return "splicing"

    return "static"
