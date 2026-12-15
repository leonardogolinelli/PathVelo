"""Analyses that need only an annotated AnnData.

Analyses that need the trained network (perturbation, uncertainty) are methods
of :class:`pathvelo.PathVelo`.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from anndata import AnnData
from scipy import stats
from scipy.sparse.csgraph import connected_components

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
