"""Analyses that need only an annotated AnnData.

Analyses that need the trained network (perturbation, uncertainty) are methods
of :class:`pathvelo.PathVelo`.
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from anndata import AnnData
from scipy import stats
from scipy.sparse.csgraph import connected_components

from . import pp
from ._utils import bh_adjust, feature_names, get_matrix

_SPACES = ("program", "gene")


def differential(
    adata: AnnData,
    groupby: str,
    key: str = "velocity",
    names: Sequence[str] | None = None,
    *,
    direction: str = "both",
) -> pd.DataFrame:
    """One-versus-rest Mann-Whitney U test of a layer or ``obsm`` matrix, per group.

    Typical uses are differential velocity (``key='velocity'``) and differential
    gene-program velocity (``key='velocity_gp'``).

    Parameters
    ----------
    groupby
        Column of ``adata.obs`` that defines the groups.
    key
        Layer or ``obsm`` matrix to test.
    names
        Feature names. By default genes for a layer and the stored program
        names for an ``obsm`` matrix.
    direction
        ``'both'`` (default), ``'up'`` (keep only features with
        ``difference > 0`` in the group), or ``'down'`` (``difference < 0``).
        Benjamini-Hochberg ``padj`` is computed across all tested features in
        each group before filtering.

    Returns
    -------
    Long table with columns ``group``, ``feature``, ``difference`` (median in
    group minus median in the rest), ``pval`` and ``padj`` (Benjamini-Hochberg
    within each group), sorted by group and adjusted p-value.
    """
    if direction not in ("both", "up", "down"):
        raise ValueError("direction must be 'both', 'up', or 'down'.")
    if groupby not in adata.obs:
        raise KeyError(f"adata.obs[{groupby!r}] not found.")
    matrix, _ = get_matrix(adata, key)
    names = feature_names(adata, key) if names is None else list(names)
    if len(names) != matrix.shape[1]:
        raise ValueError("names does not match the number of features.")
    labels = adata.obs[groupby].astype(str).to_numpy()

    tables = []
    for group in pd.unique(labels):
        inside = labels == group
        if inside.all():
            continue
        a, b = matrix[inside], matrix[~inside]
        pval = np.nan_to_num(stats.mannwhitneyu(a, b, axis=0).pvalue, nan=1.0)
        tables.append(
            pd.DataFrame(
                {
                    "group": group,
                    "feature": names,
                    "difference": np.median(a, axis=0) - np.median(b, axis=0),
                    "pval": pval,
                    "padj": bh_adjust(pval),
                }
            )
        )
    if not tables:
        return pd.DataFrame(columns=["group", "feature", "difference", "pval", "padj"])
    out = pd.concat(tables).sort_values(["group", "padj", "pval"], kind="stable")
    if direction == "up":
        out = out[out["difference"] > 0]
    elif direction == "down":
        out = out[out["difference"] < 0]
    return out.reset_index(drop=True)


# ------------------------------------------------------------------ pseudotime


def _build_knn_graph(
    x_knn: np.ndarray, n_neighbors: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Symmetrised Euclidean kNN edge list with local-scaling Gaussian affinities."""
    from sklearn.neighbors import NearestNeighbors

    n = x_knn.shape[0]
    k = min(n_neighbors, n) - 1
    dists, idx = (
        NearestNeighbors(n_neighbors=k + 1, metric="euclidean", n_jobs=-1)
        .fit(x_knn)
        .kneighbors(x_knn)
    )
    rows = np.repeat(np.arange(n, dtype=np.int64), k + 1)
    cols = idx.ravel().astype(np.int64)
    d_flat = dists.ravel().astype(np.float64)
    keep = cols != rows
    rows, cols, d_flat = rows[keep], cols[keep], d_flat[keep]

    k_sig = min(max(k // 2, 1), k)
    sigma = np.maximum(
        np.partition(dists[:, 1:], k_sig - 1, axis=1)[:, k_sig - 1].astype(np.float64),
        1e-8,
    )

    # Preserve zero-distance edges between identical/duplicate cells when constructing CSR.
    d_flat = np.maximum(d_flat, 1e-12)
    mat_d = sp.csr_matrix((d_flat, (rows, cols)), shape=(n, n))
    mat_sym = mat_d.maximum(mat_d.T).tocoo()
    src = mat_sym.row.astype(np.int64)
    dst = mat_sym.col.astype(np.int64)
    d_ij = mat_sym.data.astype(np.float64)
    w_ij = np.exp(-0.5 * (d_ij * d_ij) / np.maximum(sigma[src] * sigma[dst], 1e-16))
    return src, dst, d_ij, w_ij


def _edge_cosines(
    x: np.ndarray,
    v: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    *,
    chunk_size: int = 200_000,
) -> np.ndarray:
    """Chunked outgoing velocity cosine ``cos(v_i, x_j - x_i)`` on directed edges ``(i, j)``."""
    v_norm = np.linalg.norm(v, axis=1, keepdims=True)
    v_hat = np.divide(v, np.maximum(v_norm, 1e-12))
    out = np.empty(len(src), dtype=np.float64)
    for start in range(0, len(src), chunk_size):
        stop = min(len(src), start + chunk_size)
        i = src[start:stop]
        j = dst[start:stop]
        dx = x[j] - x[i]
        dx_norm = np.maximum(np.linalg.norm(dx, axis=1), 1e-12)
        out[start:stop] = np.clip(np.einsum("ij,ij->i", v_hat[i], dx) / dx_norm, -1.0, 1.0)
    return out


def _velocity_transitions(
    n: int,
    src: np.ndarray,
    dst: np.ndarray,
    w_ij: np.ndarray,
    c_ij: np.ndarray,
    *,
    temperature: float,
    self_weight: float,
) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Forward velocity-tilted Markov kernel ``T_fwd`` and incoming-flow reverse ``T_bwd``.

    Each cell ``i`` transitions along outgoing edges weighted by
    ``w_ij * exp(c_ij / temperature)`` plus a scale-matched self-loop at
    ``c_ii = 0`` so terminal states absorb probability instead of bouncing
    backwards. ``T_bwd`` row-normalises ``T_fwd.T`` so backward walks flow
    upstream toward root states.
    """
    deg_w = np.bincount(src, weights=w_ij, minlength=n)
    deg_cnt = np.maximum(np.bincount(src, minlength=n), 1)
    w_self = self_weight * (deg_w / deg_cnt)
    idx_self = np.arange(n, dtype=np.int64)

    vals = w_ij * np.exp(np.clip(c_ij / temperature, -20.0, 20.0))
    t_raw = sp.csr_matrix(
        (
            np.concatenate([vals, w_self]),
            (np.concatenate([src, idx_self]), np.concatenate([dst, idx_self])),
        ),
        shape=(n, n),
    )
    row_sum = np.asarray(t_raw.sum(axis=1)).ravel()
    t_fwd = sp.diags(1.0 / np.maximum(row_sum, 1e-12)) @ t_raw

    t_tr = t_fwd.T.tocsr()
    col_sum = np.asarray(t_tr.sum(axis=1)).ravel()
    t_bwd = sp.diags(1.0 / np.maximum(col_sum, 1e-12)) @ t_tr
    return t_fwd.tocsr(), t_bwd.tocsr()


def _damped_stationary(t_mat: sp.csr_matrix, *, teleport: float, max_iter: int = 200) -> np.ndarray:
    """Damped stationary distribution (PageRank) of a row-stochastic Markov matrix."""
    n = t_mat.shape[0]
    p = np.full(n, 1.0 / n, dtype=np.float64)
    for _ in range(max_iter):
        p_next = (1.0 - teleport) * (p @ t_mat) + teleport / n
        if np.abs(p_next - p).sum() < 1e-7:
            return p_next
        p = p_next
    return p


def _normalize_component(v: np.ndarray, *, robust: bool) -> np.ndarray:
    """Map values onto ``[0, 1]`` using 0.5–99.5% clipping on large components."""
    if len(v) < 2:
        return np.full_like(v, 0.5)
    lo, hi = np.quantile(v, [0.005, 0.995]) if robust and len(v) >= 200 else (v.min(), v.max())
    span = float(hi - lo)
    if span <= 1e-12:
        return np.full_like(v, 0.5)
    return np.clip((v - lo) / span, 0.0, 1.0)


def _solve_hodge(
    n: int,
    src: np.ndarray,
    dst: np.ndarray,
    w_ij: np.ndarray,
    omega_ij: np.ndarray,
    *,
    pin_roots: np.ndarray | None = None,
) -> tuple[np.ndarray, float, int]:
    """Weighted Helmholtz-Hodge scalar potential ``L phi = div(omega)`` per component."""
    w_mat = sp.csr_matrix((w_ij, (src, dst)), shape=(n, n))
    deg = np.asarray(w_mat.sum(axis=1)).ravel()
    lap = sp.diags(deg) - w_mat
    rhs = -np.bincount(src, weights=w_ij * omega_ij, minlength=n)

    n_comp, comp_labels = connected_components(w_mat, directed=False)
    phi = np.zeros(n, dtype=np.float64)

    pin_mask = np.zeros(n, dtype=bool)
    if pin_roots is not None and len(pin_roots) > 0:
        pin_mask[pin_roots] = True

    for comp in range(n_comp):
        idx = np.flatnonzero(comp_labels == comp)
        if len(idx) < 2:
            continue
        l_c = lap[idx][:, idx].tocsr()
        pin_c = pin_mask[idx]
        if pin_c.any():
            free = ~pin_c
            if not free.any():
                phi[idx] = 0.0
                continue
            # Exact Dirichlet boundary condition: phi[pinned] = 0, solve L_FF phi_F = rhs_F.
            l_ff = l_c[free][:, free].tocsr()
            diag_reg = np.full(int(free.sum()), 1e-10 * max(float(deg[idx[free]].mean()), 1.0))
            l_reg = l_ff + sp.diags(diag_reg)
            precond = sp.diags(1.0 / np.maximum(l_reg.diagonal(), 1e-12))
            sol_free, info = spla.cg(l_reg, rhs[idx[free]], M=precond, rtol=1e-6, maxiter=2000)
            if info != 0:
                warnings.warn(
                    f"Helmholtz-Hodge CG did not converge on component {comp} (info={info}).",
                    RuntimeWarning,
                    stacklevel=3,
                )
            sol = np.zeros(len(idx), dtype=np.float64)
            sol[free] = sol_free
            frac_upstream = float((sol_free < 0.0).mean())
            if frac_upstream >= 0.95:
                warnings.warn(
                    f"Velocity flows predominantly into pinned root cells on component {comp} "
                    f"({100.0 * frac_upstream:.0f}% of free cells upstream); orienting potential "
                    "so pinned roots start near 0.",
                    UserWarning,
                    stacklevel=3,
                )
                sol = -sol
            elif frac_upstream > 0.50:
                warnings.warn(
                    f"Pinned root cells sit downstream of {100.0 * frac_upstream:.0f}% of free "
                    f"cells on component {comp}; preserving velocity-aligned orientation.",
                    UserWarning,
                    stacklevel=3,
                )
        else:
            b_c = rhs[idx] - rhs[idx].mean()
            diag_reg = np.full(len(idx), 1e-8 * max(float(deg[idx].mean()), 1.0))
            l_reg = l_c + sp.diags(diag_reg)
            precond = sp.diags(1.0 / np.maximum(l_reg.diagonal(), 1e-12))
            sol, info = spla.cg(l_reg, b_c, M=precond, rtol=1e-6, maxiter=2000)
            if info != 0:
                warnings.warn(
                    f"Helmholtz-Hodge CG did not converge on component {comp} (info={info}).",
                    RuntimeWarning,
                    stacklevel=3,
                )
            sol = sol - sol.mean()
        phi[idx] = sol

    grad_ij = phi[dst] - phi[src]
    e_grad = float(np.sum(w_ij * grad_ij * grad_ij))
    e_tot = float(np.sum(w_ij * omega_ij * omega_ij))
    grad_frac = 0.0 if e_tot <= 1e-16 else min(e_grad / e_tot, 1.0)

    comp_sizes = np.bincount(comp_labels)
    main_comp = int(np.argmax(comp_sizes))
    phi_norm = np.zeros(n, dtype=np.float64)
    for comp in range(n_comp):
        idx = np.flatnonzero(comp_labels == comp)
        phi_norm[idx] = _normalize_component(phi[idx], robust=(comp == main_comp))
    return phi_norm, grad_frac, int(n_comp)


def _resolve_root_indices(
    adata: AnnData,
    root_cells: Sequence[int | str] | np.ndarray | None,
    root_groupby: str | None,
    root_group: str | int | Sequence[str | int] | None,
) -> np.ndarray | None:
    """Resolve optional user-specified root cells (by index, obs_name or obs group)."""
    if root_cells is not None and (root_groupby is not None or root_group is not None):
        raise ValueError("Pass either `root_cells` or `root_groupby`/`root_group`, not both.")
    if (root_groupby is None) != (root_group is None):
        raise ValueError("`root_groupby` and `root_group` must be supplied together.")
    if root_groupby is not None:
        if root_groupby not in adata.obs:
            raise KeyError(f"adata.obs[{root_groupby!r}] not found.")
        if isinstance(root_group, (str, bytes)) or not isinstance(root_group, Sequence):
            groups = [root_group]
        else:
            groups = list(root_group)
        labels = adata.obs[root_groupby].astype(str)
        idx = np.flatnonzero(labels.isin([str(g) for g in groups]).to_numpy())
        if len(idx) == 0:
            raise ValueError(f"No cells matched {groups!r} in adata.obs[{root_groupby!r}].")
        return idx.astype(np.int64)
    if root_cells is None:
        return None

    arr = np.asarray(root_cells)
    if arr.dtype == bool:
        if len(arr) != adata.n_obs:
            raise ValueError("Boolean `root_cells` mask must match adata.n_obs.")
        idx = np.flatnonzero(arr)
    elif np.issubdtype(arr.dtype, np.integer):
        idx = arr.astype(np.int64).ravel()
        if len(idx) > 0 and ((idx < 0).any() or (idx >= adata.n_obs).any()):
            raise IndexError("Integer `root_cells` out of range.")
    else:
        obs_lookup = {str(name): i for i, name in enumerate(adata.obs_names)}
        missing = [str(c) for c in arr.ravel() if str(c) not in obs_lookup]
        if missing:
            raise KeyError(f"Unknown root cell names: {missing[:5]}")
        idx = np.array([obs_lookup[str(c)] for c in arr.ravel()], dtype=np.int64)
    if len(idx) == 0:
        raise ValueError("`root_cells` selected zero cells.")
    return np.unique(idx)


def _scale_prob(p: np.ndarray) -> np.ndarray:
    """Scale non-negative stationary weights onto ``[0, 1]`` using 99th-percentile clipping."""
    hi = float(np.quantile(p, 0.99)) if len(p) >= 100 else float(p.max())
    if hi <= 1e-16:
        return np.zeros_like(p, dtype=np.float64)
    return np.clip(p / hi, 0.0, 1.0)


def pseudotime(
    adata: AnnData,
    *,
    space: str = "program",
    state_key: str | None = None,
    velocity_key: str | None = None,
    knn_rep: str | None = None,
    n_neighbors: int = 30,
    temperature: float = 0.2,
    teleport: float = 0.02,
    self_weight: float = 0.5,
    root_cells: Sequence[int | str] | np.ndarray | None = None,
    root_groupby: str | None = None,
    root_group: str | int | Sequence[str | int] | None = None,
    key_added: str = "pathvelo_pseudotime",
    root_key: str = "root_prob",
    terminal_key: str = "terminal_prob",
    copy_transitions: bool = False,
) -> pd.DataFrame:
    """Native root/terminal state detection and Helmholtz-Hodge velocity pseudotime.

    Combines expression/program manifold geometry with PathVelo's predicted
    velocities without requiring scVelo or CellRank:

    1. Builds a symmetrised local-scaling kNN graph across all cells (bridging
       technical replicate batches calibrated with ``batch_key`` during
       training).
    2. Constructs a one-sided velocity-tilted Markov transition matrix
       :math:`T_{\\mathrm{fwd}}(i \\to j) \\propto w_{ij}\\exp(c_{ij}/\\tau)`
       with a scale-matched self-loop at :math:`c_{ii}=0` (preventing boundary
       bounce-back at mature terminal states) and its incoming-flow reverse
       :math:`T_{\\mathrm{bwd}} = \\mathrm{row\\_norm}(T_{\\mathrm{fwd}}^\\top)`.
       Damped stationary distributions (PageRank) of :math:`T_{\\mathrm{bwd}}`
       and :math:`T_{\\mathrm{fwd}}` identify root and terminal states across
       all branches.
    3. Solves the weighted Helmholtz-Hodge scalar potential
       :math:`L\\phi = \\mathrm{div}(\\omega)` of the antisymmetric velocity edge
       flow :math:`\\omega_{ij} = \\frac{c_{ij} - c_{ji}}{2\\tau}\\,d_{ij}`.
       Uses velocity globally on every edge, handles multi-root and multi-branch
       atlases natively, optionally enforces exact Dirichlet root pinning
       (:math:`\\phi_i = 0` on user-supplied root cells, auto-orienting flow away
       from pinned roots), and reports an exact ``gradient_fraction`` diagnostic
       in ``[0, 1]`` (zero for zero velocity; compare against a cell-shuffled
       velocity null for steady-state populations). Per-component pseudotime is
       scaled to ``[0, 1]`` with 0.5--99.5% clipping on components of size
       :math:`\\ge 200`; ``root_prob`` and ``terminal_prob`` are
       99th-percentile-scaled scores (not normalised probabilities) modulated
       by :math:`\\exp(-3\\phi)` and :math:`\\exp(-3(1-\\phi))`.

    Writes ``adata.obs[key_added]``, ``adata.obs[root_key]``,
    ``adata.obs[terminal_key]`` and summary metadata in ``adata.uns[key_added]``.

    Parameters
    ----------
    adata
        Annotated data after :meth:`pathvelo.PathVelo.annotate`.
    space
        ``'program'`` (default: ``X_pathvelo`` and ``velocity_gp``) or
        ``'gene'`` (standardised ``Ms`` and ``velocity``). Ignored when both
        ``state_key`` and ``velocity_key`` are given explicitly.
    state_key, velocity_key
        Optional overrides for the state and velocity matrices (layer or
        ``obsm`` keys).
    knn_rep
        Optional ``adata.obsm`` representation used to build the kNN graph.
        Defaults to ``X_pathvelo`` in program space, and ``X_pca`` (first 50
        PCs, when present) in gene space.
    n_neighbors
        Number of nearest neighbours (including self) for the manifold graph.
    temperature
        Softmax temperature :math:`\\tau > 0` for velocity tilting.
    teleport
        PageRank damping factor :math:`\\eta \\in (0, 1)` for root/terminal
        stationary walks (preserves mass across all branches).
    self_weight
        Relative weight of the zero-alignment self-loop (``>= 0``).
    root_cells
        Optional explicit root cell indices, boolean mask, or ``obs_names`` to
        pin near zero in the Helmholtz-Hodge solve.
    root_groupby, root_group
        Optional ``adata.obs`` column and label(s) defining known root cells to
        pin near zero in the Helmholtz-Hodge solve.
    key_added, root_key, terminal_key
        Column names written to ``adata.obs`` (``key_added`` is also the key
        written to ``adata.uns``).
    copy_transitions
        If ``True``, store ``T_fwd`` and ``T_bwd`` in ``adata.obsp`` as
        ``'velocity_transitions'`` and ``'velocity_transitions_backward'``.

    Returns
    -------
    DataFrame with columns ``[key_added, root_key, terminal_key]`` indexed by
    ``adata.obs_names``.
    """
    if space not in _SPACES:
        raise ValueError(f"space must be one of {_SPACES}.")
    if adata.n_obs < 4:
        raise ValueError("pseudotime requires at least 4 cells.")
    if n_neighbors < 2:
        raise ValueError("n_neighbors must be at least 2.")
    if temperature <= 0:
        raise ValueError("temperature must be strictly positive.")
    if not (0.0 < teleport < 1.0):
        raise ValueError("teleport must lie in (0, 1).")
    if self_weight < 0:
        raise ValueError("self_weight must be non-negative.")

    explicit_keys = state_key is not None and velocity_key is not None
    if state_key is None:
        if space == "program":
            state_key = "X_pathvelo"
        else:
            state_key = "Ms" if "Ms" in adata.layers else "Mt"
    if velocity_key is None:
        velocity_key = "velocity_gp" if space == "program" else "velocity"

    x_raw, _ = get_matrix(adata, state_key)
    v_raw, _ = get_matrix(adata, velocity_key)
    if x_raw.shape != v_raw.shape:
        raise ValueError(
            f"State {state_key!r} {x_raw.shape} and velocity {velocity_key!r} {v_raw.shape} "
            "must have the same shape."
        )
    if not np.isfinite(x_raw).all():
        raise ValueError(f"State matrix {state_key!r} contains NaN or infinite values.")
    if not np.isfinite(v_raw).all():
        raise ValueError(f"Velocity matrix {velocity_key!r} contains NaN or infinite values.")

    use_gene_scaling = (not explicit_keys and space == "gene" and state_key in adata.layers) or (
        explicit_keys and state_key in adata.layers
    )
    if use_gene_scaling:
        raw_std = x_raw.std(axis=0)
        non_const = raw_std > 1e-8
        scale = np.where(non_const, raw_std, 1.0)
        x = x_raw / scale
        v = np.where(non_const[None, :], v_raw / scale, 0.0)
    else:
        x = x_raw
        v = v_raw

    if knn_rep is not None:
        if knn_rep not in adata.obsm:
            raise KeyError(f"adata.obsm[{knn_rep!r}] not found.")
        x_knn = np.asarray(adata.obsm[knn_rep], dtype=np.float64)
    elif use_gene_scaling and "X_pca" in adata.obsm:
        x_knn = np.asarray(adata.obsm["X_pca"][:, :50], dtype=np.float64)
    else:
        x_knn = x

    user_roots = _resolve_root_indices(adata, root_cells, root_groupby, root_group)

    n = adata.n_obs
    src, dst, d_ij, w_ij = _build_knn_graph(x_knn, n_neighbors=n_neighbors)
    c_ij = _edge_cosines(x, v, src, dst)
    t_fwd, t_bwd = _velocity_transitions(
        n, src, dst, w_ij, c_ij, temperature=temperature, self_weight=self_weight
    )
    p_root_raw = _damped_stationary(t_bwd, teleport=teleport)
    p_term_raw = _damped_stationary(t_fwd, teleport=teleport)

    # Pure antisymmetric velocity bias (dropping the density row-normalizer 0.5*log(Z_j/Z_i)
    # so zero velocity yields exact omega_ij = 0 and gradient_fraction = 0.0).
    c_mat = sp.csr_matrix((c_ij, (src, dst)), shape=(n, n))
    c_ji = np.asarray(c_mat[dst, src]).ravel()
    omega_ij = ((c_ij - c_ji) / (2.0 * temperature)) * d_ij

    # Unpinned Hodge solve gives exact velocity-field gradient fraction and root/terminal prior.
    phi_free, grad_frac, n_comp = _solve_hodge(n, src, dst, w_ij, omega_ij)

    p_root_refined = p_root_raw * np.exp(-3.0 * phi_free)
    p_term_refined = p_term_raw * np.exp(-3.0 * (1.0 - phi_free))
    root_prob = _scale_prob(p_root_refined)
    term_prob = _scale_prob(p_term_refined)

    if user_roots is not None:
        pt, _, _ = _solve_hodge(n, src, dst, w_ij, omega_ij, pin_roots=user_roots)
    else:
        pt = phi_free

    k_top = max(1, min(20, int(np.ceil(0.01 * n))))
    top_roots = np.argsort(-root_prob)[:k_top]
    top_terms = np.argsort(-term_prob)[:k_top]

    # Topological backflow & wrap-seam diagnostics (distinguish closed cycles & nulls from trees).
    t_ij = np.asarray(t_fwd[src, dst]).ravel()
    dphi = phi_free[dst] - phi_free[src]
    pos_flow = float(np.sum(t_ij[dphi > 0] * dphi[dphi > 0]))
    neg_flow = float(np.sum(t_ij[dphi < 0] * (-dphi[dphi < 0])))
    backflow_frac = neg_flow / max(pos_flow + neg_flow, 1e-12)
    span = max(float(np.percentile(phi_free, 99) - np.percentile(phi_free, 1)), 1e-12)
    fwd_edges = omega_ij > 0
    wrap_frac = float(np.mean((dphi[fwd_edges] / span) < -0.15)) if np.any(fwd_edges) else 0.0

    adata.obs[key_added] = pt
    adata.obs[root_key] = root_prob
    adata.obs[terminal_key] = term_prob
    adata.uns[key_added] = {
        "space": space,
        "state_key": state_key,
        "velocity_key": velocity_key,
        "n_neighbors": int(n_neighbors),
        "n_components": int(n_comp),
        "gradient_fraction": float(grad_frac),
        "backflow_fraction": float(backflow_frac),
        "wrap_fraction": float(wrap_frac),
        "mean_alignment": float(np.mean(np.abs(c_ij))),
        "root_cells": [str(adata.obs_names[i]) for i in top_roots],
        "terminal_cells": [str(adata.obs_names[i]) for i in top_terms],
    }
    if copy_transitions:
        adata.obsp["velocity_transitions"] = t_fwd
        adata.obsp["velocity_transitions_backward"] = t_bwd

    return adata.obs[[key_added, root_key, terminal_key]].copy()


# ------------------------------------------------ prior-guided cell annotation


def _row_knn_transition(z: np.ndarray, k: int) -> sp.csr_matrix:
    """Row-normalised Gaussian-weighted kNN transition matrix (excluding self)."""
    from sklearn.neighbors import NearestNeighbors

    n = int(z.shape[0])
    if n <= 1:
        return sp.identity(n, dtype=np.float32, format="csr")
    k_eff = min(int(k), n - 1)
    nn = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
    nn.fit(z)
    dists, idx = nn.kneighbors(z)
    dists = dists[:, 1:]
    idx = idx[:, 1:]
    sigma = np.maximum(np.median(dists, axis=1, keepdims=True), 1e-3)
    w = np.exp(-0.5 * (dists / sigma) ** 2)
    w /= np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
    rows = np.repeat(np.arange(n, dtype=np.int64), k_eff)
    return sp.csr_matrix(
        (w.ravel().astype(np.float32), (rows, idx.ravel().astype(np.int64))),
        shape=(n, n),
    )


def _subtract_bimodal_ambient(
    y: np.ndarray,
    fnames: list[str],
    batches: np.ndarray | None,
    *,
    q10_min: float = 0.25,
    peak_jump_min: float = 2.5,
) -> tuple[np.ndarray, dict[str, list[str]]]:
    """Per-batch bimodal ambient-soup floor subtraction (safe for unimodal cohorts)."""
    y_out = y.astype(np.float32, copy=True)
    soup_log: dict[str, list[str]] = {}
    if batches is None:
        groups: list[tuple[str, np.ndarray]] = [("_all", np.ones(len(y), dtype=bool))]
    else:
        b_str = np.asarray(batches, dtype=str)
        groups = [(str(b), b_str == b) for b in np.unique(b_str)]

    for bname, mask in groups:
        if int(mask.sum()) < 20:
            continue
        sub = y_out[mask]
        q10 = np.quantile(sub, 0.10, axis=0)
        q50 = np.quantile(sub, 0.50, axis=0)
        q99 = np.quantile(sub, 0.99, axis=0)
        is_soup = (q10 > q10_min) & ((q99 - q50) > peak_jump_min)
        if np.any(is_soup):
            y_out[np.ix_(mask, is_soup)] = np.maximum(sub[:, is_soup] - q10[None, is_soup], 0.0)
            soup_log[bname] = [f"{fnames[j]}(-{q10[j]:.2f})" for j in np.where(is_soup)[0]]
    return y_out, soup_log


_MOUSE_TITLE_RE = re.compile(r"^[A-Z][a-z][a-z0-9.-]*$")
_HUMAN_UPPER_RE = re.compile(r"^[A-Z][A-Z0-9.-]+$")
_MOUSE_ORTHOLOG_SIGNATURES = frozenset(
    {"Ins1", "Ins2", "H2-Aa", "H2-Ab1", "H2-Eb1", "H2-D1", "H2-K1", "Ly6c1", "Ly6c2", "Fcgr4"}
)
_HUMAN_ORTHOLOG_SIGNATURES = frozenset(
    {"INS", "HLA-DRA", "HLA-DRB1", "HLA-DPB1", "HLA-DQA1", "GNLY", "LILRA4", "FCGR3A", "TPSAB1"}
)
_HUMAN_TO_MOUSE_PRIOR: dict[str, str] = {
    "broad_lineages": "broad_lineages_mouse",
    "pbmc": "immune_mouse",
    "immune": "immune_mouse",
    "asctb_pancreas": "pancreas_mouse",
}
_MOUSE_TO_HUMAN_PRIOR: dict[str, str] = {
    "broad_lineages_mouse": "broad_lineages",
    "immune_mouse": "immune",
    "pancreas_mouse": "asctb_pancreas",
}


def _looks_like_mouse_symbols(var_names: Sequence[str]) -> bool:
    """Detect mouse-style gene symbols (Title-case dominance or non-1:1 mouse orthologs)."""
    if not var_names:
        return False
    if len(_MOUSE_ORTHOLOG_SIGNATURES.intersection(var_names)) >= 2:
        return True
    if len(_HUMAN_ORTHOLOG_SIGNATURES.intersection(var_names)) >= 2:
        return False
    n_title = 0
    n_upper = 0
    for g in var_names:
        if _MOUSE_TITLE_RE.match(g):
            n_title += 1
        elif _HUMAN_UPPER_RE.match(g):
            n_upper += 1
    if n_title >= 50 and n_title > 2 * n_upper:
        return True
    return n_title >= 5 and (n_title / max(n_title + n_upper, 1)) >= 0.65


def _looks_like_human_symbols(var_names: Sequence[str]) -> bool:
    """Detect human-style ALL-CAPS HGNC symbols (or human-specific orthologs)."""
    if not var_names:
        return False
    if len(_HUMAN_ORTHOLOG_SIGNATURES.intersection(var_names)) >= 2:
        return True
    if len(_MOUSE_ORTHOLOG_SIGNATURES.intersection(var_names)) >= 2:
        return False
    n_title = 0
    n_upper = 0
    for g in var_names:
        if _MOUSE_TITLE_RE.match(g):
            n_title += 1
        elif _HUMAN_UPPER_RE.match(g):
            n_upper += 1
    if n_upper >= 50 and n_upper > 2 * n_title:
        return True
    return n_upper >= 5 and (n_upper / max(n_title + n_upper, 1)) >= 0.65


def _extract_marker_matrix_cp10k(
    adata: AnnData,
    requested_genes: list[str],
    *,
    raw_adata: AnnData | None,
    use_raw: bool | None,
    layer: str | None,
    case_sensitive: bool,
) -> tuple[np.ndarray, list[str], dict[str, int], str, list[str]]:
    """Extract zero-anchored ``log1p(CP10K)`` expression strictly for present marker genes."""
    pre_meta = adata.uns.get("pathvelo_preprocess")
    is_pre_expr = isinstance(pre_meta, Mapping) and pre_meta.get("mode") in ("static", "expression")

    source_desc: str
    from_adata_x = False
    use_pre_cp10k = False

    if raw_adata is not None:
        if raw_adata.n_obs != adata.n_obs:
            raise ValueError(
                f"raw_adata has {raw_adata.n_obs} cells but adata has {adata.n_obs} cells."
            )
        if not raw_adata.obs_names.equals(adata.obs_names):
            raise ValueError("raw_adata.obs_names must match adata.obs_names in the same order.")
        if layer is not None:
            if layer not in raw_adata.layers:
                raise KeyError(f"raw_adata.layers[{layer!r}] not found.")
            src_mat = raw_adata.layers[layer]
            src_uns: Mapping[str, Any] = raw_adata.uns
            from_x = False
            source_desc = f"raw_adata.layers[{layer!r}]"
        else:
            src_mat = raw_adata.X
            src_uns = raw_adata.uns
            from_x = True
            source_desc = "raw_adata.X"
        src_var_names = [str(g) for g in raw_adata.var_names]
    elif layer is not None:
        if layer not in adata.layers:
            raise KeyError(f"adata.layers[{layer!r}] not found.")
        if is_pre_expr and adata.n_vars <= 4000:
            warnings.warn(
                f"Reading markers from adata.layers[{layer!r}] on an HVG-subsetted AnnData "
                f"({adata.n_vars} genes); library sums over subsetted HVGs can inflate CP10K. "
                "Prefer adata.raw (via pp.preprocess(..., save_raw=True)) or pass raw_adata=.",
                UserWarning,
                stacklevel=3,
            )
        src_mat = adata.layers[layer]
        src_uns = adata.uns
        from_x = False
        src_var_names = [str(g) for g in adata.var_names]
        source_desc = f"adata.layers[{layer!r}]"
    elif use_raw is not False and adata.raw is not None:
        src_mat = adata.raw.X
        src_uns = {}
        from_x = False
        src_var_names = [str(g) for g in adata.raw.var_names]
        source_desc = "adata.raw.X"
        use_pre_cp10k = bool(is_pre_expr and pre_meta.get("raw_saved_cp10k"))
    else:
        src_mat = adata.X
        src_uns = adata.uns
        from_x = True
        from_adata_x = True
        src_var_names = [str(g) for g in adata.var_names]
        source_desc = "adata.X"

    if src_mat is None:
        raise ValueError(f"Marker source {source_desc} is None.")

    # Map requested markers to source column indices (optional case-insensitive lookup).
    lookup: dict[str, int] = {}
    for idx, g in enumerate(src_var_names):
        key = g if case_sensitive else g.upper()
        if key not in lookup:
            lookup[key] = idx

    matched_names: list[str] = []
    matched_cols: list[int] = []
    gene_to_col: dict[str, int] = {}
    for g in requested_genes:
        key = g if case_sensitive else g.upper()
        if key in lookup:
            col = lookup[key]
            if key not in gene_to_col:
                gene_to_col[key] = len(matched_names)
                matched_names.append(src_var_names[col])
                matched_cols.append(col)

    if not matched_cols:
        return np.zeros((adata.n_obs, 0), dtype=np.float32), [], {}, source_desc, src_var_names

    scale_kind, _ = pp._classify_expression_scale(src_mat, src_uns, from_x=from_x)
    if scale_kind == "scaled_negative":
        raise ValueError(
            f"annotate_cell_types() requires raw counts or non-negative log1p expression, but "
            f"{source_desc} contains negative values (appears z-scored/centered). Pass "
            "raw_adata=..., layer='counts', or run pp.preprocess(..., save_raw=True)."
        )

    sub_raw = src_mat[:, matched_cols]
    sub = sub_raw.toarray() if sp.issparse(sub_raw) else np.asarray(sub_raw)

    if use_pre_cp10k and scale_kind == "log1p":
        y = np.clip(sub.astype(np.float32, copy=False), 0.0, None)
    elif scale_kind in ("raw_counts", "non_integer_counts"):
        # Compute full-matrix library sizes without densifying sparse matrices.
        if sp.issparse(src_mat):
            lib = np.asarray(src_mat.sum(axis=1)).ravel().astype(np.float64)
        else:
            lib = np.asarray(src_mat, dtype=np.float64).sum(axis=1)
        scale = 1e4 / np.maximum(lib, 1.0)
        y = np.log1p(np.maximum(sub.astype(np.float64) * scale[:, None], 0.0)).astype(np.float32)
    elif scale_kind == "normalized_linear":
        if len(src_var_names) >= 5000:
            if sp.issparse(src_mat):
                lib = np.asarray(src_mat.sum(axis=1)).ravel().astype(np.float64)
            else:
                lib = np.empty(adata.n_obs, dtype=np.float64)
                for s in range(0, adata.n_obs, 4096):
                    e = min(s + 4096, adata.n_obs)
                    lib[s:e] = np.maximum(np.asarray(src_mat[s:e], dtype=np.float64), 0.0).sum(
                        axis=1
                    )
            med_lin = float(np.median(lib)) if len(lib) else 0.0
            if med_lin >= 200.0 and abs(med_lin - 1e4) / 1e4 > 0.15:
                scale = 1e4 / np.maximum(lib, 1.0)
                y = np.log1p(np.maximum(sub.astype(np.float64) * scale[:, None], 0.0)).astype(
                    np.float32
                )
            else:
                y = np.log1p(np.maximum(sub.astype(np.float64), 0.0)).astype(np.float32)
        else:
            y = np.log1p(np.maximum(sub.astype(np.float64), 0.0)).astype(np.float32)
    else:
        # Already log1p; honor non-e log1p bases (e.g. sc.pp.log1p(adata, base=2)), bring
        # full-transcriptome log1p matrices (e.g. Scanpy median-normalized or unnormalized
        # log1p counts) onto exact natural-log CP10K in bounded-RAM 4,096-row chunks, and
        # analytically rescale HVG-subsetted adata.X via pre_meta['target_sum'] when available.
        base_uns = src_uns if src_uns else adata.uns
        log_scale = 1.0
        log1p_meta = base_uns.get("log1p") if isinstance(base_uns, Mapping) else None
        if isinstance(log1p_meta, Mapping):
            raw_base = log1p_meta.get("base")
            if raw_base is not None:
                b_val = float(raw_base)
                if b_val > 0.0 and b_val != 1.0 and abs(b_val - np.e) > 1e-6:
                    log_scale = float(np.log(b_val))

        y_f = np.maximum(sub.astype(np.float64), 0.0)
        if log_scale != 1.0:
            y_f *= log_scale

        rescaled = False
        if len(src_var_names) >= 5000:
            lib_lin = np.empty(adata.n_obs, dtype=np.float64)
            is_sp = sp.issparse(src_mat)
            for s in range(0, adata.n_obs, 4096):
                e = min(s + 4096, adata.n_obs)
                if is_sp:
                    blk = src_mat[s:e].tocsr().astype(np.float64, copy=True)
                    np.maximum(blk.data, 0.0, out=blk.data)
                    if log_scale != 1.0:
                        blk.data *= log_scale
                    np.minimum(blk.data, 20.0, out=blk.data)
                    np.expm1(blk.data, out=blk.data)
                    lib_lin[s:e] = np.asarray(blk.sum(axis=1)).ravel()
                else:
                    blk_d = np.maximum(np.asarray(src_mat[s:e], dtype=np.float64), 0.0)
                    if log_scale != 1.0:
                        blk_d *= log_scale
                    np.minimum(blk_d, 20.0, out=blk_d)
                    lib_lin[s:e] = np.expm1(blk_d).sum(axis=1)
            med_lin = float(np.median(lib_lin)) if len(lib_lin) else 0.0
            q10_lin = float(np.quantile(lib_lin, 0.10)) if len(lib_lin) else 0.0
            q90_lin = float(np.quantile(lib_lin, 0.90)) if len(lib_lin) else 0.0
            if med_lin >= 200.0 and (
                abs(med_lin - 1e4) / 1e4 > 0.15 or (q10_lin > 0 and q90_lin / q10_lin > 1.5)
            ):
                scale_lin = 1e4 / np.maximum(lib_lin, 1.0)
                y_f = np.log1p(np.expm1(np.minimum(y_f, 20.0)) * scale_lin[:, None])
                rescaled = True
        if (
            not rescaled
            and from_adata_x
            and is_pre_expr
            and pre_meta.get("logged")
            and pre_meta.get("target_sum") is not None
        ):
            ts = float(pre_meta["target_sum"])
            if ts > 0 and abs(ts - 1e4) > 1e-3:
                y_f = np.log1p((1e4 / ts) * np.expm1(y_f))
        y = y_f.astype(np.float32)

    return y, matched_names, gene_to_col, source_desc, src_var_names


def annotate_cell_types(
    adata: AnnData,
    prior: str | Path | Mapping[str, Sequence[str] | Mapping[str, Sequence[str]]],
    *,
    use_rep: str | None = "X_pathvelo",
    batch_key: str | None = None,
    raw_adata: AnnData | None = None,
    use_raw: bool | None = None,
    layer: str | None = None,
    key_added: str = "pathvelo_cell_type",
    case_sensitive: bool = False,
    n_neighbors: int = 15,
    n_diffusion_steps: int = 2,
    marker_block_weight: float = 0.35,
    ambient_correction: bool = True,
    neg_weight: float = 0.85,
    neg_threshold: float = 0.30,
    quorum: float = 0.35,
    unassigned_threshold: float = 0.25,
    ood_core_score: float = 0.45,
    ood_dist_ratio: float = 2.6,
    ood_k_core: int = 10,
    temperature: float = 12.0,
    min_markers_present: int = 2,
    confident_threshold: float = 0.85,
    confident_margin: float = 0.15,
    dual_lineage_threshold: float = 0.40,
) -> pd.DataFrame:
    """Unsupervised, prior-guided marker annotation in PathVelo gene-program space.

    Scores each cell against a positive/negative cell-type marker prior (built-in
    CC BY 4.0 pack, local ``.json`` / HuBMAP ASCT+B / ``.gmt`` file, or custom
    dict) using zero-anchored ``log1p(CP10K)`` expression denoised across
    ``adata.obsm[use_rep]`` (default ``'X_pathvelo'``). Requires zero labeled
    training cells and stays invariant under skewed or missing-cell-type cohorts.

    Modifies ``adata`` in place, writing:

    - ``adata.obs[key_added]``: predicted labels (including ``'Unassigned'`` for
      novel/uncovered populations), guaranteed equal to ``labels[probs.argmax(axis=1)]``.
    - ``adata.obs[f'{key_added}_status']``: calibrated three-state reliability tier
      (``'confident'``, ``'ambiguous'``, or ``'unassigned'``). A call is marked
      ``'confident'`` only when assigned with ``confidence >= confident_threshold``,
      ``margin >= confident_margin``, at least one class-specific positive marker
      active (when the winning class has unique markers), and no strong unvetoed
      dual-lineage conflict (``>= dual_lineage_threshold``).
    - ``adata.obs[f'{key_added}_runner_up']``: second-best candidate label (or the
      conflicting lineage when dual-lineage activation triggers ``'ambiguous'``,
      surfacing states such as NKT cells or doublets).
    - ``adata.obs[f'{key_added}_confidence']``: softmax posterior probability of the
      assigned label.
    - ``adata.obs[f'{key_added}_margin']``: top-1 minus top-2 score margin across all
      ``C + 1`` outcomes (``Unassigned`` + canonical types); low values surface
      dual-lineage (e.g. NKT), transitional, or doublet states.
    - ``adata.obsm[f'{key_added}_probs']``: ``(n_obs, C + 1)`` calibrated probabilities
      ordered as ``adata.uns[key_added]['labels']``.
    - ``adata.obsm[f'{key_added}_scores']``: ``(n_obs, C)`` OOD-adjusted marker scores.
    - ``adata.uns[key_added]``: labels, marker coverage, ambient soup log, and provenance.

    Parameters
    ----------
    adata
        Annotated data, typically after :func:`pathvelo.pp.preprocess` and
        ``model.annotate()``. Modified in place.
    prior
        Built-in prior pack name (human: ``"broad_lineages"``, ``"pbmc"``,
        ``"immune"``, ``"asctb_pancreas"``, ``"asctb_lung"``; mouse:
        ``"broad_lineages_mouse"``, ``"immune_mouse"``, ``"pancreas_mouse"``,
        ``"brain_mouse"``; see :func:`pathvelo.pp.list_builtin_cell_type_priors`),
        path to a ``.json`` / HuBMAP ASCT+B / ``.gmt`` file, or a Python mapping
        ``{cell_type: ['G1', 'G2']}`` or ``{cell_type: {'pos': [...], 'neg': [...]}}``.
    use_rep
        ``adata.obsm`` key used to denoise single-cell dropout and detect OOD clusters
        (default ``'X_pathvelo'``). Pass ``'X_pca'`` or ``None`` (marker-only).
    batch_key
        Optional ``adata.obs`` batch column for per-batch bimodal ambient-soup
        subtraction. Defaults to ``adata.uns['pathvelo_preprocess']['batch_key']``
        when present in ``adata.obs``.
    raw_adata
        Optional unsubsetted ``AnnData`` providing full-transcriptome marker genes.
    use_raw
        Whether to read marker genes from ``adata.raw`` when present (default ``None``
        uses ``adata.raw`` automatically unless ``raw_adata`` or ``layer`` is given).
    layer
        Optional layer name for marker expression.
    key_added
        Prefix for fields written to ``adata.obs``, ``adata.obsm``, and ``adata.uns``.
    case_sensitive
        Whether marker-gene matching is case-sensitive (default ``False``).
    n_neighbors
        Number of neighbours in the manifold denoising kNN graph (default ``15``).
    n_diffusion_steps
        Manifold denoising steps (default ``2``: Stage 1 pure ``use_rep`` dropout
        rescue, then Stage 2 specificity-weighted hybrid graph). Set ``0`` to disable.
    marker_block_weight
        Relative L2 norm weight of the Stage-2 specificity-weighted marker block
        appended to ``use_rep`` (default ``0.35``; ``0.0`` uses pure ``use_rep``).
    ambient_correction
        If ``True`` (default), subtract per-batch ambient floor ``q10`` strictly for
        bimodal soup genes satisfying ``q10 > 0.25`` and ``q99 - q50 > 2.5``.
    neg_weight, neg_threshold
        Strength and activation floor for explicit negative-marker exclusions.
    quorum
        Minimum active-marker fraction (raised to ``2 / n_pos`` whenever ``n_pos >= 3``).
    unassigned_threshold
        Score threshold below which cells abstain as ``'Unassigned'`` (default ``0.25``).
    ood_core_score, ood_dist_ratio, ood_k_core
        High-quorum core-NN OOD abstention parameters (set ``ood_dist_ratio=0`` to disable).
    temperature
        Softmax inverse temperature mapping scores to probabilities (default ``12.0``).
    min_markers_present
        Minimum present positive markers required for multi-gene prior classes
        (default ``2``; single-marker user classes require ``1``).
    confident_threshold
        Minimum posterior confidence required for ``status == 'confident'``
        (default ``0.85``).
    confident_margin
        Minimum top-1 minus top-2 score margin required for ``status == 'confident'``
        (default ``0.15``).
    dual_lineage_threshold
        Minimum unvetoed raw positive score (both overall and on non-shared markers)
        of a competing non-subset lineage that demotes a call to ``'ambiguous'`` and
        records that lineage in ``runner_up`` (default ``0.40``; ``0.0`` disables).

    Returns
    -------
    Per-cell-type summary ``pd.DataFrame`` with counts, fractions, confident counts,
    median scores, confidence, margin, and matched marker counts.
    """
    from sklearn.neighbors import NearestNeighbors

    if adata.n_obs == 0:
        raise ValueError("adata contains 0 cells.")
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be >= 1.")
    if n_diffusion_steps < 0:
        raise ValueError("n_diffusion_steps must be >= 0.")
    if marker_block_weight < 0:
        raise ValueError("marker_block_weight must be >= 0.")
    if neg_weight < 0:
        raise ValueError("neg_weight must be >= 0.")
    if not 0.0 <= neg_threshold <= 1.25:
        raise ValueError("neg_threshold must be in [0, 1.25].")
    if not 0.0 <= quorum <= 1.0:
        raise ValueError("quorum must be in [0, 1].")
    if ood_dist_ratio < 0:
        raise ValueError("ood_dist_ratio must be >= 0.")
    if ood_k_core < 1:
        raise ValueError("ood_k_core must be >= 1.")
    if temperature <= 0:
        raise ValueError("temperature must be > 0.")
    if min_markers_present < 1:
        raise ValueError("min_markers_present must be >= 1.")
    if not 0.0 <= confident_threshold <= 1.0:
        raise ValueError("confident_threshold must be in [0, 1].")
    if confident_margin < 0:
        raise ValueError("confident_margin must be >= 0.")
    if dual_lineage_threshold < 0:
        raise ValueError("dual_lineage_threshold must be >= 0.")

    z_base: np.ndarray | None = None
    if use_rep is not None:
        if use_rep not in adata.obsm:
            raise KeyError(
                f"adata.obsm[{use_rep!r}] not found; run model.annotate() first or pass "
                "use_rep='X_pca' / use_rep=None."
            )
        z_base = np.asarray(adata.obsm[use_rep], dtype=np.float32)
        if z_base.ndim != 2 or z_base.shape[0] != adata.n_obs:
            raise ValueError(f"adata.obsm[{use_rep!r}] has invalid shape {z_base.shape}.")

    # Resolve optional batch vector for ambient soup subtraction.
    eff_batch_key = batch_key
    if eff_batch_key is None:
        pre_meta = adata.uns.get("pathvelo_preprocess")
        if isinstance(pre_meta, Mapping):
            bk = pre_meta.get("batch_key")
            if isinstance(bk, str) and bk in adata.obs and not adata.obs[bk].isna().any():
                eff_batch_key = bk
    batches: np.ndarray | None = None
    if eff_batch_key is not None:
        if eff_batch_key not in adata.obs:
            raise KeyError(f"adata.obs[{eff_batch_key!r}] not found.")
        if adata.obs[eff_batch_key].isna().any():
            raise ValueError(f"adata.obs[{eff_batch_key!r}] contains missing (NaN) batch labels.")
        batches = adata.obs[eff_batch_key].astype(str).to_numpy()

    prior_spec, prior_meta = pp._resolve_cell_type_prior(prior)

    # Collect union of all requested marker symbols preserving deterministic order.
    all_req: list[str] = list(
        dict.fromkeys(
            g for info in prior_spec.values() for g in list(info["pos"]) + list(info["neg"])
        )
    )
    y_raw, matched_names, gene_to_col, source_desc, src_var_names = _extract_marker_matrix_cp10k(
        adata,
        all_req,
        raw_adata=raw_adata,
        use_raw=use_raw,
        layer=layer,
        case_sensitive=case_sensitive,
    )

    prior_species = str(prior_meta.get("species", "")).lower()
    prior_name = str(prior_meta.get("name", "")).lower()
    prior_label = prior_meta.get("name") or prior_meta.get("title") or "selected prior"
    if prior_species == "human" and _looks_like_mouse_symbols(src_var_names):
        rec = _HUMAN_TO_MOUSE_PRIOR.get(prior_name)
        hint = (
            f"Pass prior={rec!r} (built-in MGI-verified mouse pack) or a custom mouse prior "
            "for reliable mouse annotation."
            if rec
            else "Pass a built-in mouse pack ('broad_lineages_mouse', 'immune_mouse', "
            "'pancreas_mouse', 'brain_mouse') or a custom mouse-matched dict/.json/.gmt."
        )
        warnings.warn(
            f"Prior {prior_label!r} uses human HGNC gene symbols (species='human'), but "
            f"{source_desc} appears to use mouse-style gene symbols. Non-1:1 mouse orthologs "
            "(e.g. Ins1/Ins2 vs INS, H2-Aa/H2-Ab1 vs HLA-DR*, Fcgr4 vs FCGR3A, absent GNLY) "
            f"will be missed even with case_sensitive=False. {hint}",
            UserWarning,
            stacklevel=2,
        )
    elif prior_species == "mouse" and _looks_like_human_symbols(src_var_names):
        rec = _MOUSE_TO_HUMAN_PRIOR.get(prior_name)
        hint = (
            f"Pass prior={rec!r} (built-in human pack) or a custom human prior "
            "for reliable human annotation."
            if rec
            else "Pass a built-in human pack ('broad_lineages', 'pbmc', 'immune', "
            "'asctb_pancreas', 'asctb_lung') or a custom human-matched dict/.json/.gmt."
        )
        warnings.warn(
            f"Prior {prior_label!r} uses mouse MGI gene symbols (species='mouse'), but "
            f"{source_desc} appears to use human-style ALL-CAPS gene symbols. Non-1:1 orthologs "
            "(e.g. INS vs Ins1/Ins2, HLA-DR* vs H2-Aa/H2-Ab1, FCGR3A vs Fcgr4) "
            f"will be missed even with case_sensitive=False. {hint}",
            UserWarning,
            stacklevel=2,
        )

    def _lookup_key(g: str) -> str:
        return g if case_sensitive else g.upper()

    cts: list[str] = []
    dropped_cts: list[str] = []
    used_markers: dict[str, dict[str, list[str]]] = {}
    missing_markers: dict[str, list[str]] = {}
    total_pos_req = 0
    total_pos_hit = 0

    for ct, info in prior_spec.items():
        pos_req = info["pos"]
        neg_req = info["neg"]
        pos_hit = [g for g in pos_req if _lookup_key(g) in gene_to_col]
        neg_hit = [g for g in neg_req if _lookup_key(g) in gene_to_col]
        pos_miss = [g for g in pos_req if _lookup_key(g) not in gene_to_col]
        total_pos_req += len(pos_req)
        total_pos_hit += len(pos_hit)
        req = 1 if len(pos_req) == 1 else min_markers_present
        if len(pos_hit) >= req:
            cts.append(ct)
            used_markers[ct] = {
                "pos": [matched_names[gene_to_col[_lookup_key(g)]] for g in pos_hit],
                "neg": [matched_names[gene_to_col[_lookup_key(g)]] for g in neg_hit],
            }
            if pos_miss:
                missing_markers[ct] = pos_miss
        else:
            dropped_cts.append(ct)
            missing_markers[ct] = pos_miss

    if not cts:
        raise ValueError(
            f"No cell types in prior had enough matched markers in {source_desc} "
            f"(matched {len(matched_names)}/{len(all_req)} markers). Check gene symbols, "
            "pass raw_adata=..., or run pp.preprocess(..., mode='static', save_raw=True)."
        )

    miss_frac = 1.0 - (total_pos_hit / max(total_pos_req, 1))
    if dropped_cts or miss_frac > 0.20:
        warnings.warn(
            f"Matched {total_pos_hit}/{total_pos_req} ({1.0 - miss_frac:.1%}) prior positive "
            f"markers in {source_desc}"
            + (
                f"; dropped {len(dropped_cts)} cell type(s) ({dropped_cts[:5]})"
                if dropped_cts
                else ""
            )
            + ". For full marker coverage after HVG subsetting, keep save_raw=True in "
            "pp.preprocess(..., mode='static') or pass raw_adata=...",
            UserWarning,
            stacklevel=2,
        )

    n_cells, n_feat = y_raw.shape
    n_ct = len(cts)
    pm = np.zeros((n_ct, n_feat), dtype=np.float32)
    nm = np.zeros((n_ct, n_feat), dtype=np.float32)
    for ci, ct in enumerate(cts):
        for g in prior_spec[ct]["pos"]:
            k = _lookup_key(g)
            if k in gene_to_col:
                pm[ci, gene_to_col[k]] = 1.0
        for g in prior_spec[ct]["neg"]:
            k = _lookup_key(g)
            if k in gene_to_col and pm[ci, gene_to_col[k]] == 0.0:
                nm[ci, gene_to_col[k]] = 1.0

    # Step 1: Safe bimodal ambient soup subtraction.
    if ambient_correction:
        y_clean, soup_log = _subtract_bimodal_ambient(y_raw, matched_names, batches)
    else:
        y_clean, soup_log = y_raw.astype(np.float32, copy=True), {}

    # Step 2: Two-stage specificity-weighted hybrid diffusion on use_rep.
    tau_amb = 0.05
    kappa = 0.50
    norm_den = float(np.log1p(4.0 / kappa))
    y_bar = y_clean.astype(np.float32, copy=True)
    z_graph: np.ndarray | None = None
    if z_base is not None and n_diffusion_steps > 0 and n_cells > 1:
        p1 = _row_knn_transition(z_base, k=n_neighbors)
        y1 = 0.25 * y_clean + 0.75 * (p1 @ y_clean)
        if n_diffusion_steps >= 2 and marker_block_weight > 0.0:
            y_hyb_in = 0.35 * y_clean + 0.65 * y1
            act_hyb = np.clip(
                np.log1p(np.maximum(y_hyb_in - tau_amb, 0.0) / kappa) / norm_den,
                0.0,
                1.25,
            ).astype(np.float32)
            freq_m = np.maximum(pm.sum(axis=0), 1.0)
            is_neg_m = (nm.sum(axis=0) > 0).astype(np.float32)
            g_spec = (1.0 / freq_m) * (1.0 + 1.5 * is_neg_m)
            m_block = act_hyb * g_spec[None, :]
            z_norm = float(np.median(np.linalg.norm(z_base, axis=1)))
            m_norm = float(np.median(np.linalg.norm(m_block, axis=1)))
            if z_norm > 1e-6 and m_norm > 1e-6:
                scale = (float(marker_block_weight) * z_norm) / m_norm
                z_graph = np.hstack([z_base, m_block * scale]).astype(np.float32)
                p2 = _row_knn_transition(z_graph, k=n_neighbors)
            else:
                z_graph = z_base
                p2 = p1
            y_bar = y_clean.astype(np.float32, copy=True)
            for _ in range(n_diffusion_steps):
                y_bar = 0.25 * y_bar + 0.75 * (p2 @ y_bar)
        else:
            z_graph = z_base
            y_bar = y1
            for _ in range(n_diffusion_steps - 1):
                y_bar = 0.25 * y_bar + 0.75 * (p1 @ y_bar)
    elif z_base is not None:
        z_graph = z_base

    # Step 3: Zero-anchored soft-capped activation + IDF pos + thresholded veto + 2-marker quorum.
    act = np.clip(
        np.log1p(np.maximum(y_bar - tau_amb, 0.0) / kappa) / norm_den,
        0.0,
        1.25,
    ).astype(np.float32)

    n_pos = np.maximum(pm.sum(axis=1), 1.0)
    freq = np.maximum(pm.sum(axis=0), 1.0)
    pw = pm * (1.0 / np.sqrt(freq))[None, :]
    pw /= np.maximum(pw.sum(axis=1, keepdims=True), 1e-6)

    pos_s = act @ pw.T
    if nm.sum() > 0 and neg_weight > 0:
        neg_s = float(neg_weight) * (np.maximum(act - float(neg_threshold), 0.0) @ nm.T)
    else:
        neg_s = np.zeros_like(pos_s)

    afrac = ((act > 0.15).astype(np.float32) @ pm.T) / n_pos[None, :]
    eff_quorum = np.where(n_pos >= 3.0, np.maximum(float(quorum), 2.0 / n_pos), float(quorum))[
        None, :
    ]
    qpen = np.where(afrac < eff_quorum, (eff_quorum - afrac) * 1.5, 0.0)
    sc_mat = (pos_s - neg_s - qpen).astype(np.float32)

    # Step 4: High-quorum core-NN OOD penalty across ALL (i, c) pairs >= unassigned_threshold.
    sc_adj = sc_mat.copy()
    best_i = sc_mat.argmax(axis=1)
    best_v = sc_mat.max(axis=1)
    if z_graph is not None and ood_dist_ratio > 0 and n_cells > 1:
        for ci in range(n_ct):
            high_q = (afrac[:, ci] > 0.55) if n_pos[ci] >= 4.0 else (afrac[:, ci] >= 0.50)
            core = (best_i == ci) & (best_v >= float(ood_core_score)) & high_q
            n_core = int(core.sum())
            if n_core < max(10, int(ood_k_core) + 1):
                continue
            k_eff = min(int(ood_k_core), n_core - 1)
            z_core = z_graph[core]
            nn_core = NearestNeighbors(n_neighbors=k_eff + 1, metric="euclidean", n_jobs=-1)
            nn_core.fit(z_core)
            d_cc, _ = nn_core.kneighbors(z_core, n_neighbors=k_eff + 1)
            med_d = max(float(np.median(d_cc[:, 1:].mean(axis=1))), 1e-3)

            cand = (~core) & (sc_mat[:, ci] >= float(unassigned_threshold))
            if np.any(cand):
                idx_c = np.where(cand)[0]
                d_cand, _ = nn_core.kneighbors(z_graph[idx_c], n_neighbors=k_eff)
                cand_mean_d = d_cand.mean(axis=1)
                thresh_d = float(ood_dist_ratio) * med_d
                ood_mask = cand_mean_d > thresh_d
                if np.any(ood_mask):
                    excess = cand_mean_d[ood_mask] / thresh_d - 1.0
                    ood_idx = idx_c[ood_mask]
                    sc_adj[ood_idx, ci] = np.minimum(
                        sc_adj[ood_idx, ci],
                        float(unassigned_threshold) - 0.05 - 0.5 * excess,
                    )

    # Step 5: Softmax-consistent probabilities, labels, confidence, (C + 1) margin,
    # calibrated reliability status, and runner_up.
    full_scores = np.concatenate(
        [np.full((n_cells, 1), float(unassigned_threshold), dtype=np.float32), sc_adj],
        axis=1,
    )
    logits = float(temperature) * full_scores
    ex = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)).astype(np.float32)

    labels = ["Unassigned"] + cts
    arg = probs.argmax(axis=1)
    pred_arr = np.array([labels[i] for i in arg], dtype=object)
    conf = probs.max(axis=1).astype(np.float32)

    ar = np.arange(n_cells)
    masked_scores = full_scores.copy()
    masked_scores[ar, arg] = -np.inf
    top2_idx = masked_scores.argmax(axis=1)
    margin = np.maximum(full_scores[ar, arg] - full_scores[ar, top2_idx], 0.0).astype(np.float32)
    runner_up_arr = np.array([labels[i] for i in top2_idx], dtype=object)

    # Gate 'confident' on specific-marker firing (freq == 1) and no unvetoed dual-lineage conflict.
    is_act = (act > 0.15).astype(np.float32)
    spec_pm = pm * (pm.sum(axis=0, keepdims=True) == 1.0)
    has_spec = spec_pm.sum(axis=1) > 0
    spec_active = (is_act @ spec_pm.T) > 0

    dual_conflict = np.zeros(n_cells, dtype=bool)
    if dual_lineage_threshold > 0 and n_ct > 1:
        for ci in range(n_ct):
            rows = np.where(arg == (ci + 1))[0]
            if len(rows) == 0:
                continue
            win_genes = pm[ci] > 0
            best_c_sc = np.full(len(rows), -1.0, dtype=np.float32)
            best_c_id = np.full(len(rows), -1, dtype=np.int32)
            for c2 in range(n_ct):
                if c2 == ci:
                    continue
                excl = (pm[c2] > 0) & (~win_genes)
                n_excl = int(excl.sum())
                if n_excl == 0:
                    continue
                excl_f = excl.astype(np.float32)
                excl_w = pw[c2] * excl_f
                excl_w_sum = float(excl_w.sum())
                if excl_w_sum <= 1e-6:
                    continue
                pos_excl = (act[rows] @ excl_w) / excl_w_sum
                n_excl_act = is_act[rows] @ excl_f
                req_excl = 2.0 if n_excl >= 3 else 1.0
                hit = (
                    (pos_s[rows, c2] >= float(dual_lineage_threshold))
                    & (pos_excl >= float(dual_lineage_threshold))
                    & (n_excl_act >= req_excl)
                    & (afrac[rows, c2] >= eff_quorum[0, c2])
                )
                better = hit & (pos_s[rows, c2] > best_c_sc)
                if np.any(better):
                    best_c_sc[better] = pos_s[rows[better], c2]
                    best_c_id[better] = c2
            hit_any = best_c_id >= 0
            if np.any(hit_any):
                dual_conflict[rows[hit_any]] = True
                for r_local in np.where(hit_any)[0]:
                    runner_up_arr[rows[r_local]] = cts[int(best_c_id[r_local])]

    status_arr = np.full(n_cells, "ambiguous", dtype=object)
    status_arr[arg == 0] = "unassigned"
    assigned = arg > 0
    assigned_ci = np.maximum(arg - 1, 0)
    spec_ok = (~has_spec[assigned_ci]) | spec_active[ar, assigned_ci]
    is_confident = (
        assigned
        & (conf >= float(confident_threshold))
        & (margin >= float(confident_margin))
        & spec_ok
        & (~dual_conflict)
    )
    status_arr[is_confident] = "confident"

    present_cats = [lbl for lbl in labels if np.any(pred_arr == lbl)]
    ru_cats = [lbl for lbl in labels if np.any(runner_up_arr == lbl)]
    adata.obs[key_added] = pd.Categorical(pred_arr, categories=present_cats)
    adata.obs[f"{key_added}_status"] = pd.Categorical(
        status_arr, categories=["confident", "ambiguous", "unassigned"]
    )
    adata.obs[f"{key_added}_runner_up"] = pd.Categorical(runner_up_arr, categories=ru_cats)
    adata.obs[f"{key_added}_confidence"] = conf
    adata.obs[f"{key_added}_margin"] = margin
    adata.obsm[f"{key_added}_probs"] = probs
    adata.obsm[f"{key_added}_scores"] = sc_adj
    adata.uns[key_added] = {
        "labels": labels,
        "cell_types": cts,
        "dropped_cell_types": dropped_cts,
        "source": source_desc,
        "use_rep": use_rep,
        "batch_key": eff_batch_key,
        "used_markers": used_markers,
        "missing_markers": missing_markers,
        "soup_subtracted": soup_log,
        "prior_metadata": prior_meta,
        "params": {
            "n_neighbors": int(n_neighbors),
            "n_diffusion_steps": int(n_diffusion_steps),
            "marker_block_weight": float(marker_block_weight),
            "ambient_correction": bool(ambient_correction),
            "neg_weight": float(neg_weight),
            "neg_threshold": float(neg_threshold),
            "quorum": float(quorum),
            "unassigned_threshold": float(unassigned_threshold),
            "ood_core_score": float(ood_core_score),
            "ood_dist_ratio": float(ood_dist_ratio),
            "ood_k_core": int(ood_k_core),
            "temperature": float(temperature),
            "min_markers_present": int(min_markers_present),
            "confident_threshold": float(confident_threshold),
            "confident_margin": float(confident_margin),
            "dual_lineage_threshold": float(dual_lineage_threshold),
        },
    }

    summary_rows = []
    for li, lbl in enumerate(labels):
        m = arg == li
        n_m = int(m.sum())
        n_conf_m = int((m & is_confident).sum())
        if lbl == "Unassigned":
            pos_matched, pos_total, neg_matched = 0, 0, 0
            med_score = float(unassigned_threshold) if n_m else float("nan")
        else:
            ci = li - 1
            pos_matched = len(used_markers[lbl]["pos"])
            pos_total = len(prior_spec[lbl]["pos"])
            neg_matched = len(used_markers[lbl]["neg"])
            med_score = float(np.median(sc_adj[m, ci])) if n_m else float("nan")
        summary_rows.append(
            {
                "cell_type": lbl,
                "n_cells": n_m,
                "fraction": round(n_m / max(n_cells, 1), 4),
                "n_confident": n_conf_m,
                "confident_fraction": round(n_conf_m / n_m, 4) if n_m else np.nan,
                "median_score": round(med_score, 4) if np.isfinite(med_score) else np.nan,
                "median_confidence": round(float(np.median(conf[m])), 4) if n_m else np.nan,
                "median_margin": round(float(np.median(margin[m])), 4) if n_m else np.nan,
                "pos_markers_matched": pos_matched,
                "pos_markers_total": pos_total,
                "neg_markers_matched": neg_matched,
            }
        )
    return pd.DataFrame(summary_rows)
