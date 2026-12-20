"""High-level, AnnData-facing interface to PathVelo."""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from anndata import AnnData

from . import pp, training
from ._utils import (
    CANONICAL_MODES,
    bh_adjust,
    normalize_mode,
    positions,
    resolve_model_mode,
    signed_rank_pvalues,
    to_dense,
)
from .module import PathVeloModule, _cell_positive_q25_torch

_PROGRAM_PROJECTIONS = ("pinv", "jvp", "dual")
_KINETIC_MODES = ("splicing", "labeling")
_MODES = CANONICAL_MODES
_QUERY_PRIORS = ("reference", "standard_normal")

#: Model outputs that are averaged over posterior samples when ``n_samples > 0``.
_SAMPLED_OUTPUTS = (
    "reconstruction",
    "velocity",
    "velocity_u",
    "velocity_total",
    "velocity_gp",
    "alpha",
    "beta",
    "gamma",
)


def _mask_sha256(mask: np.ndarray) -> str:
    arr = np.ascontiguousarray(mask, dtype=np.int8)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _parse_labeling_times(adata: AnnData, key: str) -> np.ndarray:
    """Parse ``adata.obs[key]`` to float pulse durations, rejecting non-numeric strings."""
    col = adata.obs[key]
    raw = pd.to_numeric(col, errors="coerce").to_numpy(dtype=np.float64)
    non_null = col.notna().to_numpy()
    bad = non_null & ~np.isfinite(raw)
    if np.any(bad):
        examples = [str(v) for v in np.asarray(col)[bad][:5]]
        raise ValueError(
            f"adata.obs[{key!r}] contains non-numeric labeling times (e.g. {examples!r}); "
            "convert durations to numeric values before passing labeling_time_key."
        )
    return raw


def _python_scalar(val):
    if isinstance(val, np.generic):
        return val.item()
    if isinstance(val, Path):
        return str(val)
    if isinstance(val, dict):
        return {str(k): _python_scalar(v) for k, v in val.items()}
    if isinstance(val, list):
        return [_python_scalar(v) for v in val]
    if isinstance(val, tuple):
        return tuple(_python_scalar(v) for v in val)
    return val


def _resolve_scale_genes(scale_genes: bool | str | None, mode: str) -> bool | str:
    """Resolve mode-aware ``scale_genes`` setting to ``True``, ``False``, or ``'rms'``."""
    if scale_genes is None:
        return "rms" if mode == "static" else True
    if isinstance(scale_genes, bool):
        return scale_genes
    if isinstance(scale_genes, str):
        val = scale_genes.strip().lower()
        if val == "gene":
            return True
        if val == "none":
            return False
        if val == "rms":
            return "rms"
    raise ValueError("scale_genes must be a bool, 'gene', 'rms', 'none', or None.")


def _sample_has_non_integers(src, max_rows: int = 256) -> bool:
    """Fast check whether a matrix slice contains non-integer floating values."""
    n = min(src.shape[0], max_rows)
    if n == 0:
        return False
    sl = src[:n]
    vals = sl.data if sp.issparse(sl) else np.asarray(sl).ravel()
    if vals.size == 0:
        return False
    return not bool(np.allclose(vals, np.rint(vals), atol=1e-4, rtol=0.0))


def _prepare_query_matrix(
    adata: AnnData,
    *,
    var_names: Sequence[str],
    obs_mask: np.ndarray,
    neutral_baseline: np.ndarray,
    layer: str | None = None,
    ref_target_sum: float | None = None,
    ref_gene_lin_mean: np.ndarray | None = None,
    normalize: bool | None = None,
    log_transform: bool | None = None,
    effective_target_sum: float | None = None,
    orig_has_log1p: bool | None = None,
    orig_is_int: bool | None = None,
) -> tuple[np.ndarray, bool, bool, float | None, bool, bool]:
    """Normalize (if raw counts) and align ``adata`` to reference ``var_names``."""
    if layer is None:
        if adata.X is None:
            raise ValueError("query_adata.X is None; pass layer=... or populate X.")
        src = adata.X
    else:
        if layer not in adata.layers:
            raise KeyError(f"query_adata.layers[{layer!r}] not found.")
        src = adata.layers[layer]

    has_log1p = layer is None and "log1p" in adata.uns

    # Classify input scale on ALL measured query genes BEFORE aligning to ref var_names.
    if normalize is None and log_transform is None:
        scale_kind, _ = pp._classify_expression_scale(src, adata.uns, from_x=(layer is None))
        do_norm = scale_kind in ("raw_counts", "non_integer_counts")
        do_log = scale_kind in ("raw_counts", "non_integer_counts", "normalized_linear")
        is_int = scale_kind == "raw_counts"
    else:
        do_norm = bool(normalize) if normalize is not None else False
        do_log = do_norm if log_transform is None else bool(log_transform)
        is_int = (
            orig_is_int
            if orig_is_int is not None
            else (not _sample_has_non_integers(src) if do_norm else False)
        )
        # Guard against post-map_query in-place normalization / log1p on query_adata.X.
        if do_log:
            if layer is None and orig_has_log1p is False and has_log1p:
                raise ValueError(
                    "query_adata appears to have been log1p-transformed in place after "
                    "map_query() (adata.uns['log1p'] is now present). Pass raw counts via "
                    "layer='counts' to map_query(), or call get_outputs()/diagnostics()/"
                    "fit_residual_programs() before modifying query_adata.X in place."
                )
            if orig_is_int is True and _sample_has_non_integers(src):
                raise ValueError(
                    "query_adata values are no longer integer counts as seen during map_query() "
                    "(was query_adata.X normalized or log1p-transformed in place?). Pass raw "
                    "counts via layer='counts' to map_query(), or keep query_adata.X unmodified."
                )

    if adata.var_names.has_duplicates:
        raise ValueError(
            "query_adata.var_names contains duplicate gene names; call "
            "query_adata.var_names_make_unique() before map_query()."
        )
    q_map = {str(g): i for i, g in enumerate(adata.var_names)}
    obs_pos = np.flatnonzero(obs_mask)
    missing_req = [var_names[j] for j in obs_pos if var_names[j] not in q_map]
    if missing_req:
        raise ValueError(
            f"Query AnnData is missing {len(missing_req)} genes expected by the mapped model "
            f"(e.g. {missing_req[:5]!r})."
        )
    src_cols = [q_map[var_names[j]] for j in obs_pos]

    eff_ts: float | None = None
    if do_norm:
        base_ts = 1e4 if ref_target_sum is None else float(ref_target_sum)
        tot = np.asarray(src.sum(axis=1)).ravel().astype(np.float64)
        if sp.issparse(src):
            sub = sp.csr_matrix(src, dtype=np.float32)[:, src_cols].toarray()
        else:
            sub = np.asarray(src, dtype=np.float32)[:, src_cols].copy()

        if effective_target_sum is not None:
            eff_ts = float(effective_target_sum)
        else:
            eff_ts = base_ts
            if ref_gene_lin_mean is not None:
                ref_obs_mass = float(
                    np.asarray(ref_gene_lin_mean, dtype=np.float64)[obs_mask].sum()
                )
                f_ref = ref_obs_mass / max(base_ts, 1e-6)
                if 0.0 < f_ref < 0.98:
                    tot_obs = sub.astype(np.float64).sum(axis=1)
                    pos_m = tot > 0
                    f_qry = (
                        float(np.median(tot_obs[pos_m] / tot[pos_m])) if bool(pos_m.any()) else 1.0
                    )
                    gene_panel_frac = len(obs_pos) / max(adata.n_vars, 1)
                    mass_ratio = f_qry / max(f_ref, 1e-6)
                    is_strict_subset = len(obs_pos) == adata.n_vars
                    is_targeted_panel = (
                        gene_panel_frac >= 0.35 and mass_ratio >= 1.40 and f_ref < 0.90
                    ) or (f_qry >= 0.70 and mass_ratio >= 2.0 and f_ref < 0.90)
                    if (is_strict_subset or is_targeted_panel) and f_qry > 1e-6:
                        eff_ts = ref_obs_mass / f_qry
                        warnings.warn(
                            f"query_adata appears to be a targeted or pre-subsetted gene panel "
                            f"({len(obs_pos)}/{adata.n_vars} genes match the reference, capturing "
                            f"{f_qry:.0%} of query counts vs {f_ref:.0%} in the reference); "
                            f"scaling normalization target_sum from {base_ts:.0f} to {eff_ts:.0f} "
                            "to match the reference expression scale.",
                            UserWarning,
                            stacklevel=3,
                        )

        factors = (eff_ts / np.where(tot > 0, tot, 1.0)).astype(np.float32)
        sub *= factors[:, None]
        if do_log:
            if (sub < 0).any():
                raise ValueError("Cannot apply log1p to negative query expression values.")
            np.log1p(sub, out=sub)
    else:
        if sp.issparse(src):
            sub = sp.csr_matrix(src, dtype=np.float32)[:, src_cols].toarray()
        else:
            sub = np.asarray(src, dtype=np.float32)[:, src_cols].copy()
        if do_log:
            if (sub < 0).any():
                raise ValueError("Cannot apply log1p to negative query expression values.")
            np.log1p(sub, out=sub)

    if not np.isfinite(sub).all():
        raise ValueError("Aligned query expression matrix contains NaN or infinite values.")

    aligned = np.empty((adata.n_obs, len(var_names)), dtype=np.float32)
    if len(obs_pos) < len(var_names):
        aligned[:, ~obs_mask] = neutral_baseline[~obs_mask][None, :]
    aligned[:, obs_pos] = sub
    return aligned, do_norm, do_log, eff_ts, has_log1p, is_int


def _subtract_batch_offset(
    blk: np.ndarray,
    idx: slice | np.ndarray,
    delta_ref: np.ndarray | None,
    rb_codes: np.ndarray | None,
    delta_q: np.ndarray | None,
    qb_codes: np.ndarray | None,
) -> np.ndarray:
    """Subtract reference and/or query per-batch gene offsets for a cell slice."""
    if delta_ref is not None and rb_codes is not None:
        rb = rb_codes[idx]
        if bool((rb >= 0).all()):
            blk = blk - delta_ref[rb]
        else:
            seen = rb >= 0
            if bool(np.any(seen)):
                blk = blk.copy()
                blk[seen] -= delta_ref[rb[seen]]
    if delta_q is not None and qb_codes is not None:
        qb = qb_codes[idx]
        if bool((qb >= 0).all()):
            blk = blk - delta_q[qb]
        else:
            unseen = qb >= 0
            if bool(np.any(unseen)):
                blk = blk.copy()
                blk[unseen] -= delta_q[qb[unseen]]
    return blk


def steady_state_rates(
    u: np.ndarray, s: np.ndarray, quantile: float = 0.05
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-gene ``(alpha, beta, gamma)`` of the steady-state velocity model.

    With the splicing rate fixed to one, the degradation rate of a gene is the
    slope of unspliced on spliced abundance among the cells in the extreme
    quantiles of spliced abundance, which are assumed to be close to steady
    state (La Manno et al., 2018). Used as a label-free diagnostic reference
    in :func:`pathvelo.metrics.steady_state_agreement`.
    """
    low, high = np.quantile(s, [quantile, 1 - quantile], axis=0)
    extreme = (s <= low) | (s >= high)
    gamma = (u * s * extreme).sum(0) / np.maximum((s * s * extreme).sum(0), 1e-8)
    return np.median(u, axis=0), np.ones(u.shape[1]), gamma


def convex_program_signs(
    expression: np.ndarray,
    mask: np.ndarray,
    ridge: float = 0.10,
    *,
    n_annotated: int | None = None,
    batch: np.ndarray | None = None,
    prior_signs: np.ndarray | None = None,
    prior_weight: float = 0.0,
) -> np.ndarray:
    """Deterministic, globally unique ``+1 / -1`` decoder weight signs from expression.

    Implements the Strictly Convex 1-Step Joint (``Convex1S``) sign rule on
    annotated programs (with optional soft MAP prior tilting ``Convex1S-MAP``
    when signed target priors such as TF regulons are supplied), plus
    orthogonal top-``r`` SVD signs on any trailing block-diagonal unannotated
    residual factors (``n_annotated < n_programs``):

    1. Standardise every gene in ``expression`` to zero mean and unit variance.
    2. For each annotated program ``k``, compute the first principal component
       of its member genes via exact eigendecomposition of the member covariance
       matrix, oriented canonically so the loading sum is non-negative (or, when
       ``prior_signs`` and ``prior_weight > 0`` are active on program ``k``, so
       ``v1 @ s_prior[:, k] >= 0``, preventing inversion of pure repressors),
       and standardise the resulting program score ``A0[:, k]``.
    3. Holding ``A0`` fixed, solve one strictly convex ridge regression per
       gene ``g`` over only the annotated programs ``p(g)`` that contain ``g``:

       .. math::
           \\left(A_{0,p(g)}^\\top A_{0,p(g)} + \\lambda N I
           + \\gamma N\\,\\mathrm{diag}(\\mathbf{1}_{s_{\\text{prior}}\\neq 0})\\right)
           w_{g,p(g)} = A_{0,p(g)}^\\top Z_{:,g} + \\gamma N s_{\\text{prior},g,p(g)}

       and take ``sign(w_{g,k})`` (mapping exact zero to ``+1``). Unsigned edges
       (``s_prior == 0``) reduce bit-for-bit to standard ``Convex1S``.
    4. If ``n_annotated`` is smaller than ``n_programs``, assign the signs of
       the trailing ``r = n_programs - n_annotated`` unannotated factors from
       the canonically oriented top-``r`` right singular vectors of the
       standardised orphan-gene block.

    Returns
    -------
    Float32 array of shape ``(n_genes, n_programs)`` with ``+1`` / ``-1`` on
    masked memberships and ``+1`` outside the mask.
    """
    if ridge <= 0:
        raise ValueError("ridge must be strictly positive.")
    pw = float(prior_weight)
    if math.isnan(pw) or pw < 0.0:
        raise ValueError("prior_weight must be a non-negative number (or inf).")
    x = np.asarray(expression, dtype=np.float64)
    binary = np.asarray(mask, dtype=bool)
    n_cells, n_genes = x.shape
    n_programs = binary.shape[1]
    n_ann = n_programs if n_annotated is None else int(n_annotated)
    if not (0 <= n_ann <= n_programs):
        raise ValueError("n_annotated must lie in [0, n_programs].")

    p_signs: np.ndarray | None = None
    if prior_signs is not None:
        p_arr = np.asarray(prior_signs, dtype=np.float64)
        if p_arr.shape != binary.shape:
            raise ValueError(
                f"prior_signs shape {p_arr.shape} must match mask shape {binary.shape}."
            )
        if not np.isfinite(p_arr).all():
            raise ValueError("prior_signs contains NaN or infinite values.")
        if pw > 0.0:
            p_signs = np.sign(p_arr)

    if batch is not None:
        b_arr = np.asarray(batch)
        if b_arr.shape[0] != n_cells:
            raise ValueError("batch length must match expression rows.")
        uniq_b = np.unique(b_arr)
        if len(uniq_b) >= 2:
            x = x.copy()
            for b in uniq_b:
                m = b_arr == b
                if int(m.sum()) >= 2:
                    x[m] -= x[m].mean(axis=0, keepdims=True)
                else:
                    x[m] = 0.0

    std = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(std > 1e-9, std, 1.0)
    signs = np.ones((n_genes, n_programs), dtype=np.float32)

    if n_ann > 0:
        bin_ann = binary[:, :n_ann]
        activities = np.zeros((n_cells, n_ann), dtype=np.float64)
        for k in range(n_ann):
            members = np.flatnonzero(bin_ann[:, k])
            if len(members) == 0:
                continue
            sk = p_signs[members, k] if p_signs is not None else None
            if len(members) == 1:
                score = z[:, members[0]].copy()
                if sk is not None and sk[0] < 0.0:
                    score = -score
            else:
                sub = z[:, members]
                _, vecs = np.linalg.eigh((sub.T @ sub) / n_cells)
                v1 = vecs[:, -1]
                if sk is not None and np.any(sk != 0.0):
                    dot = float(v1 @ sk)
                    if abs(dot) > 1e-8:
                        if dot < 0.0:
                            v1 = -v1
                    elif v1.sum() < 0.0:
                        v1 = -v1
                elif v1.sum() < 0.0:
                    v1 = -v1
                score = sub @ v1
            s_std = score.std()
            activities[:, k] = (score - score.mean()) / (s_std if s_std > 1e-9 else 1.0)

        ata = activities.T @ activities
        atz = activities.T @ z
        penalty = ridge * n_cells
        for g in range(n_genes):
            progs = np.flatnonzero(bin_ann[g])
            if len(progs) == 0:
                continue
            if p_signs is not None:
                sp = p_signs[g, progs]
                has_p = (sp != 0.0).astype(np.float64)
                if math.isinf(pw):
                    gram = ata[np.ix_(progs, progs)] + penalty * np.eye(len(progs))
                    w_emp = np.linalg.solve(gram, atz[progs, g])
                    emp_s = np.where(w_emp >= 0, 1.0, -1.0)
                    signs[g, progs] = np.where(has_p > 0.0, sp, emp_s).astype(np.float32)
                    continue
                if np.any(has_p > 0.0):
                    pw_n = pw * n_cells
                    gram = (
                        ata[np.ix_(progs, progs)]
                        + penalty * np.eye(len(progs))
                        + pw_n * np.diag(has_p)
                    )
                    rhs = atz[progs, g] + pw_n * sp
                    weights = np.linalg.solve(gram, rhs)
                    signs[g, progs] = np.where(weights >= 0, 1.0, -1.0).astype(np.float32)
                    continue
            gram = ata[np.ix_(progs, progs)] + penalty * np.eye(len(progs))
            weights = np.linalg.solve(gram, atz[progs, g])
            signs[g, progs] = np.where(weights >= 0, 1.0, -1.0).astype(np.float32)

    r_unann = n_programs - n_ann
    if r_unann > 0:
        orphans = binary[:, n_ann:].any(axis=1)
        if np.any(orphans):
            zo = z[:, orphans]
            _, _, vt = np.linalg.svd(zo, full_matrices=False)
            n_svd = min(r_unann, vt.shape[0])
            v = vt[:n_svd].T.copy()
            for k in range(n_svd):
                if v[:, k].sum() < 0:
                    v[:, k] = -v[:, k]
            signs[orphans, n_ann : n_ann + n_svd] = np.where(v >= 0, 1.0, -1.0).astype(np.float32)
    return signs


@dataclass
class PerturbationResult:
    """Effect of an in-silico perturbation on the cells it was applied to.

    ``genes`` and ``programs`` hold, per feature, the mean velocity before and
    after, their difference and a paired signed-rank test across cells.
    ``before`` and ``after`` are the full model outputs for the perturbed cells,
    whose positions in the AnnData are given by ``cells``.
    """

    genes: pd.DataFrame
    programs: pd.DataFrame
    cells: np.ndarray
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray]

    def __repr__(self) -> str:
        return (
            f"PerturbationResult(n_cells={len(self.cells)}, "
            f"n_programs={len(self.programs)}, n_genes={len(self.genes)})"
        )


def _effect_table(before: np.ndarray, after: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    """Mean velocity before and after a perturbation with a paired test, strongest first."""
    delta = (after - before).astype(np.float64)
    pval = signed_rank_pvalues(delta)
    table = pd.DataFrame(
        {
            "velocity_before": before.mean(0),
            "velocity_after": after.mean(0),
            "difference": delta.mean(0),
            "pval": pval,
            "padj": bh_adjust(pval),
        },
        index=pd.Index(names, name="feature"),
    )
    return table.iloc[np.lexsort((-np.abs(table["difference"]), table["padj"]))]


class PathVelo:
    """RNA velocity resolved at the level of gene programs.

    Parameters
    ----------
    adata
        Annotated data with smoothed unspliced and spliced abundances in
        ``adata.layers`` (or single-matrix expression in ``adata.X`` /
        ``adata.layers[layer]`` when ``mode='static'``), a binary
        gene x program mask in ``adata.varm`` and, in kinetic modes,
        nearest-neighbour indices in ``adata.obsm``. See
        :func:`pathvelo.pp.preprocess` for a pipeline that produces these.
    mode
        ``'auto'`` (default; inherits ``adata.uns['pathvelo_preprocess']['mode']``
        or auto-detects ``'splicing'``, ``'labeling'``, or ``'static'`` from
        ``adata.layers`` and mode-specific kwargs), ``'splicing'``
        (``unspliced``/``spliced``), ``'labeling'`` (``new``/``total``
        metabolic-labelling kinetics), or ``'static'`` (Regime-1 gene-program
        VAE on a single expression matrix without splicing layers or velocity).
        Legacy ``'expression'`` is accepted as a deprecated alias for
        ``'static'`` (emits ``FutureWarning``).
    layer
        Optional key in ``adata.layers`` read when ``mode='static'``
        (default ``None`` reads ``adata.X``). Note that
        ``pp.preprocess(..., mode='static', layer='counts')`` writes
        processed log1p-normalised expression to ``adata.X`` while preserving
        raw counts in ``adata.layers['counts']``; leave ``layer=None`` here
        after calling ``pp.preprocess``.
    n_hidden, n_layers, dropout
        Size of the encoder and rate-decoder MLPs. When ``n_hidden`` or
        ``n_layers`` is ``None`` (default), resolves to ``(256, 2)`` in
        ``mode='static'`` and ``(128, 1)`` in kinetic modes.
    cluster_key
        Optional column of ``adata.obs``. If given, a learned embedding of each
        cell's cluster is passed to the rate decoder alongside the latent state.
    cluster_embedding_dim
        Dimension of that embedding.
    batch_key
        Optional column of ``adata.obs`` identifying technical replicate
        batches or platforms. In kinetic modes, splicing-directed velocity
        targets are computed strictly within each batch using per-batch
        empirical unspliced-to-spliced calibration ``k_{g,b}`` shrunk toward
        the global ratio (do not pass confounded developmental timepoints).
        In ``mode='static'`` (with at least 2 batches), enables batch-
        conditioned VAE integration: a zero-centered additive per-gene decoder
        offset ``delta_{b,g}`` subtracted at the encoder input alongside a
        batch indicator, within-batch gene scaling and ``Convex1S`` signs,
        and a batch-shared Mixture-of-Gaussians latent prior.
    n_prior_components
        Number of components in the batch-shared Mixture-of-Gaussians prior
        used when ``mode='static'`` and ``batch_key`` has at least 2
        batches (default ``32``; ignored otherwise). Set to ``0`` to fall back
        to a unimodal standard normal prior.
    depth_conditioning
        Per-cell heteroscedastic MSE precision weighting and encoder depth
        conditioning in ``mode='static'`` (compensating for ``log1p``
        1-UMI shot-noise inflation in shallow cells). ``None`` (default)
        automatically enables it on non-negative zero-inflated expression
        matrices (at least 15% zeros with cell-to-cell depth variation) and
        disables it on dense/negative inputs and kinetic modes. Pass ``True``
        or ``False`` to override explicitly in ``mode='static'``.
    unspliced_layer, spliced_layer
        Keys in ``adata.layers``.
    mask_key
        Key in ``adata.varm`` holding the binary gene x program mask.
    program_names_key
        Key in ``adata.uns`` holding one name per program (optional).
    neighbors_key
        Key in ``adata.obsm`` holding an ``(n_cells, k)`` integer array of
        neighbour indices, self excluded, nearest first.
    sign_ridge
        Ridge regularisation ``lambda`` passed to :func:`convex_program_signs`
        (``Convex1S``, default ``0.10``) to determine fixed per-membership
        ``+1 / -1`` decoder weight signs deterministically before training.
    sign_prior_weight
        Soft MAP prior strength ``gamma`` passed to :func:`convex_program_signs`
        when signed target priors (e.g. TF regulons stored in
        ``adata.varm[f"{mask_key}_signs"]``) are present (default ``0.10``).
        Ignored when no prior signs are present; set to ``0.0`` to disable
        prior tilting and use purely empirical ``Convex1S`` signs.
    prior_signs_key
        Optional key in ``adata.varm`` holding ``{-1, 0, +1}`` prior signs.
        When ``None`` (default), automatically uses ``f"{mask_key}_signs"`` if
        present with shape matching the mask.
    program_projection
        How total gene velocity is mapped into gene-program space:

        * ``'pinv'`` (default): primal ridge pseudoinverse
          ``(v / gene_scale) @ W (W^T W + ridge * I)^{-1}`` of the linear
          masked decoder, keeping velocities in the same primal tangent space
          as the latent activities ``z`` and deconvolving overlapping programs.
        * ``'jvp'``: exact encoder Jacobian pushforward
          ``J_enc(x / gene_scale) @ (v / gene_scale)``.
        * ``'dual'``: covariant transpose ``(v / gene_scale) @ W`` (v0.10
          behaviour).
    projection_ridge
        Ridge regularisation ``lambda`` for ``program_projection='pinv'``
        (default ``0.1``).
    degradation
        ``'cell'`` (default): all three kinetic rates (transcription, splicing
        and degradation) are predicted per cell from the latent state.
        ``'gene'``: one learned degradation rate per gene, shared across cells.
    scale_genes
        How total expression is scaled inside the autoencoder:

        * ``None`` (default): resolves to ``'rms'`` in ``mode='static'``
          (dividing all genes by their global root-mean-square within-batch
          standard deviation, which preserves ``log1p`` signal-to-noise across
          marker and sparse genes while calibrating mean gene variance to 1)
          and ``True`` (per-gene standard deviation) in kinetic modes.
        * ``True`` / ``'gene'``: divide each gene by its own standard deviation
          so all genes weigh equally in the reconstruction loss.
        * ``'rms'``: divide all genes by a single global RMS standard deviation.
        * ``False`` / ``'none'``: no scaling (``gene_scale = 1``).
    seed
        Seed for weight initialisation.
    device
        Torch device. Defaults to CUDA when available.

    Examples
    --------
    >>> import pathvelo as pv
    >>> adata = pv.datasets.simulate()
    >>> model = pv.PathVelo(adata)
    >>> history = model.fit(epochs_vae=50, epochs_velocity=50)
    >>> model.annotate()  # adds velocity layers and gene-program velocity to adata
    """

    def __init__(
        self,
        adata: AnnData,
        *,
        mode: str = "auto",
        layer: str | None = None,
        n_hidden: int | None = None,
        n_layers: int | None = None,
        dropout: float = 0.0,
        cluster_key: str | None = None,
        cluster_embedding_dim: int = 32,
        batch_key: str | None = None,
        n_prior_components: int = 32,
        depth_conditioning: bool | None = None,
        labeling_time_key: str | None = None,
        unspliced_layer: str | None = None,
        spliced_layer: str | None = None,
        mask_key: str = "mask",
        program_names_key: str = "terms",
        neighbors_key: str = "knn_indices",
        sign_ridge: float = 0.10,
        sign_prior_weight: float = 0.10,
        prior_signs_key: str | None = None,
        program_projection: str = "pinv",
        projection_ridge: float = 0.1,
        degradation: str = "cell",
        scale_genes: bool | str | None = None,
        seed: int = 0,
        device: str | torch.device | None = None,
        _saved_program_names: list[str] | None = None,
        _saved_cluster_categories: list[str] | None = None,
        _saved_batch_categories: list[str] | None = None,
    ):
        mode = resolve_model_mode(
            adata,
            mode,
            layer=layer,
            unspliced_layer=unspliced_layer,
            spliced_layer=spliced_layer,
            labeling_time_key=labeling_time_key,
            cluster_key=cluster_key,
            depth_conditioning=depth_conditioning,
            warn=(_saved_program_names is None),
            stacklevel=3,
        )
        if program_projection not in _PROGRAM_PROJECTIONS:
            raise ValueError(f"program_projection must be one of {_PROGRAM_PROJECTIONS}.")
        if degradation not in ("gene", "cell"):
            raise ValueError("degradation must be 'gene' or 'cell'.")
        n_hidden_val = (256 if mode == "static" else 128) if n_hidden is None else int(n_hidden)
        n_layers_val = (2 if mode == "static" else 1) if n_layers is None else int(n_layers)
        scale_mode = _resolve_scale_genes(scale_genes, mode)

        if mode == "static":
            if cluster_key is not None:
                raise ValueError(
                    "cluster_key is only used by the kinetic rate decoder and cannot be set in "
                    "mode='static'."
                )
            if labeling_time_key is not None:
                raise ValueError("labeling_time_key can only be used with mode='labeling'.")
            if unspliced_layer is not None or spliced_layer is not None:
                raise ValueError(
                    "unspliced_layer and spliced_layer are not used in mode='static'; "
                    "pass layer=... (or leave layer=None to use adata.X)."
                )
            if batch_key is not None and batch_key not in adata.obs:
                raise KeyError(f"adata.obs[{batch_key!r}] not found.")
            if layer is not None and layer not in adata.layers:
                raise KeyError(f"adata.layers[{layer!r}] not found.")
            if layer is None and adata.X is None:
                raise ValueError("adata.X is None; pass layer=... or populate adata.X.")
            if mask_key not in adata.varm:
                raise KeyError(
                    f"adata.varm[{mask_key!r}] not found; run "
                    "pathvelo.pp.preprocess(adata, mode='static') or "
                    "pathvelo.pp.add_gene_programs(adata, ...) first."
                )
        else:
            if layer is not None:
                raise ValueError(
                    "layer is only used with mode='static'; use unspliced_layer and "
                    "spliced_layer for kinetic modes."
                )
            if depth_conditioning:
                raise ValueError("depth_conditioning is only supported in mode='static'.")
            if cluster_key is not None and cluster_key not in adata.obs:
                raise KeyError(f"adata.obs[{cluster_key!r}] not found.")
            if batch_key is not None and batch_key not in adata.obs:
                raise KeyError(f"adata.obs[{batch_key!r}] not found.")
            if labeling_time_key is not None:
                if mode != "labeling":
                    raise ValueError("labeling_time_key can only be used with mode='labeling'.")
                if labeling_time_key not in adata.obs:
                    raise KeyError(f"adata.obs[{labeling_time_key!r}] not found.")

            if unspliced_layer is None:
                unspliced_layer = "Mu" if mode == "splicing" else "Mn"
            if spliced_layer is None:
                spliced_layer = "Ms" if mode == "splicing" else "Mt"
            pre_hint = (
                "pathvelo.pp.preprocess(adata, mode='labeling')"
                if mode == "labeling"
                else "pathvelo.pp.preprocess(adata)"
            )
            for req_layer in (unspliced_layer, spliced_layer):
                if req_layer not in adata.layers:
                    raise KeyError(f"adata.layers[{req_layer!r}] not found; run {pre_hint} first.")
            if mask_key not in adata.varm:
                raise KeyError(
                    f"adata.varm[{mask_key!r}] not found; run pathvelo.pp.preprocess(adata) or "
                    "pathvelo.pp.add_gene_programs(adata, ...) first."
                )
            if neighbors_key not in adata.obsm:
                raise KeyError(
                    f"adata.obsm[{neighbors_key!r}] not found; run "
                    "pathvelo.pp.preprocess(adata) or pathvelo.pp.knn_indices(adata) first."
                )

        pre_meta = adata.uns.get("pathvelo_preprocess")
        if _saved_program_names is None and isinstance(pre_meta, dict):
            pre_mode = pre_meta.get("mode")
            if pre_mode is not None:
                pre_mode_str = str(pre_mode)
                pre_mode_norm = (
                    normalize_mode(pre_mode_str, warn=False)
                    if pre_mode_str in (*CANONICAL_MODES, "expression")
                    else pre_mode_str
                )
                if pre_mode_norm != str(mode):
                    warnings.warn(
                        f"adata was preprocessed with mode={pre_mode!r}, but PathVelo was "
                        f"initialized with mode={mode!r}.",
                        UserWarning,
                        stacklevel=2,
                    )
            if "batch_key" in pre_meta and pre_meta.get("batch_key") != batch_key:
                detail = (
                    "so batch-aware HVG selection and batch-conditioned expression modeling match."
                    if mode == "static"
                    else "so neighbor smoothing and splicing calibration match."
                )
                warnings.warn(
                    f"adata was preprocessed with batch_key={pre_meta.get('batch_key')!r}, but "
                    f"PathVelo was initialized with batch_key={batch_key!r}; pass the same "
                    f"batch_key to preprocess() and PathVelo() {detail}",
                    UserWarning,
                    stacklevel=2,
                )

        mask = to_dense(adata.varm[mask_key], dtype=np.float32)
        if not np.isin(mask, (0, 1)).all():
            raise ValueError("The gene-program mask must be binary.")
        if (n_orphans := int((mask.sum(axis=1) == 0).sum())) > 0:
            warnings.warn(
                f"{n_orphans} genes belong to no program and can only be reconstructed by a "
                "constant; consider removing them or passing n_unannotated > 0.",
                stacklevel=2,
            )

        self.adata = adata
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.var_names = [str(g) for g in adata.var_names]
        if _saved_program_names is not None:
            if len(_saved_program_names) != mask.shape[1]:
                raise ValueError("Saved program_names length does not match adata mask columns.")
            self.program_names = [str(n) for n in _saved_program_names]
        else:
            names = adata.uns.get(program_names_key)
            self.program_names = (
                [str(n) for n in names]
                if names is not None and len(names) == mask.shape[1]
                else [f"GP_{i}" for i in range(mask.shape[1])]
            )

        self.batch_categories: list[str] | None = None
        expr_batch_codes: np.ndarray | None = None
        if mode == "static":
            if _saved_batch_categories is not None:
                if len(_saved_batch_categories) > 0:
                    self.batch_categories = [str(c) for c in _saved_batch_categories]
                    if batch_key is None or batch_key not in adata.obs:
                        raise KeyError(
                            f"adata.obs[{batch_key!r}] not found; required by saved "
                            "batch-conditioned checkpoint."
                        )
                    if adata.obs[batch_key].isna().any():
                        raise ValueError(
                            f"adata.obs[{batch_key!r}] contains missing (NaN) batch labels."
                        )
                    b_labels = adata.obs[batch_key].astype(str)
                    b_idx = pd.Index(self.batch_categories).get_indexer(b_labels)
                    if (b_idx < 0).any():
                        unknown_b = sorted(set(b_labels[b_idx < 0]))
                        raise ValueError(
                            f"Batches not seen when the checkpoint was saved: {unknown_b}"
                        )
                    expr_batch_codes = b_idx.astype(np.int64)
            elif batch_key is not None:
                if adata.obs[batch_key].isna().any():
                    raise ValueError(
                        f"adata.obs[{batch_key!r}] contains missing (NaN) batch labels; "
                        "drop or impute missing values before initializing PathVelo."
                    )
                uniq_b = sorted(adata.obs[batch_key].astype(str).unique())
                if len(uniq_b) < 2:
                    warnings.warn(
                        f"adata.obs[{batch_key!r}] contains only {len(uniq_b)} unique batch; "
                        "disabling batch conditioning.",
                        UserWarning,
                        stacklevel=2,
                    )
                else:
                    self.batch_categories = uniq_b
                    b_labels = adata.obs[batch_key].astype(str)
                    expr_batch_codes = (
                        pd.Index(self.batch_categories).get_indexer(b_labels).astype(np.int64)
                    )

            expr_src = adata.X if layer is None else adata.layers[layer]
            if _saved_program_names is None and layer is not None:
                if (
                    isinstance(pre_meta, dict)
                    and pre_meta.get("mode") in ("static", "expression")
                    and pre_meta.get("source_layer") == layer
                ):
                    warnings.warn(
                        f"adata was preprocessed with mode='static' from layer={layer!r}, "
                        "which wrote log1p-normalized expression to adata.X while preserving raw "
                        f"counts in adata.layers[{layer!r}]; omit layer= (use default layer=None) "
                        "to train on the preprocessed adata.X.",
                        UserWarning,
                        stacklevel=2,
                    )
                elif pp._check_counts_raw(expr_src)["looks_raw"]:
                    warnings.warn(
                        f"adata.layers[{layer!r}] looks like raw integer counts; Gaussian MSE "
                        "training works best on log1p library-normalized expression (run "
                        f"pathvelo.pp.preprocess(adata, mode='static', layer={layer!r}) and "
                        "pass layer=None to PathVelo).",
                        UserWarning,
                        stacklevel=2,
                    )
            s = to_dense(expr_src)
            if not np.isfinite(s).all():
                src_label = "adata.X" if layer is None else f"adata.layers[{layer!r}]"
                raise ValueError(f"{src_label} contains NaN or infinite values.")
            total = s
            if expr_batch_codes is not None and len(np.unique(expr_batch_codes)) >= 2:
                s_wb = s.astype(np.float64, copy=True)
                for b_val in np.unique(expr_batch_codes):
                    m = expr_batch_codes == b_val
                    if int(m.sum()) >= 2:
                        s_wb[m] -= s_wb[m].mean(axis=0, keepdims=True)
                    else:
                        s_wb[m] = 0.0
                raw_std = s_wb.std(axis=0)
            else:
                raw_std = total.astype(np.float64).std(axis=0)
            pos_std = raw_std[raw_std > 1e-6]
            rms_std = float(np.sqrt(np.mean(pos_std**2))) if len(pos_std) > 0 else 1.0
            if scale_mode == "rms":
                scale = np.full(adata.n_vars, max(rms_std, 1e-6), dtype=np.float32)
            elif scale_mode is True:
                scale = np.where(raw_std > 1e-6, raw_std, 1.0).astype(np.float32)
            else:
                scale = np.ones(adata.n_vars, dtype=np.float32)
            u_scale = np.ones(adata.n_vars, dtype=np.float32)
            s_scale = np.where(raw_std > 1e-6, raw_std, 1.0).astype(np.float32)

            use_depth = False
            depth_stats: tuple[float, float, float, float, float] = (0.35, 1.0, 1.0, 0.0, 1.0)
            if depth_conditioning is not False:
                is_sparse_nonneg = (
                    s.size > 0 and float(s.min()) >= 0.0 and float((s == 0.0).mean()) >= 0.15
                )
                if depth_conditioning is True or is_sparse_nonneg:
                    q25_chunks = [
                        _cell_positive_q25_torch(
                            torch.from_numpy(s[i : i + 4096].astype(np.float32, copy=False))
                        ).numpy()
                        for i in range(0, len(s), 4096)
                    ]
                    q25 = (
                        np.concatenate(q25_chunks, axis=0)
                        if q25_chunks
                        else np.zeros(0, dtype=np.float32)
                    )
                    d_scale = max(rms_std, 1e-6)
                    c_het = 0.35
                    w_raw = 1.0 / (1.0 + c_het * (q25 / d_scale) ** 2)
                    w_mean = float(np.mean(w_raw)) if len(w_raw) > 0 else 1.0
                    w_norm = w_raw / max(w_mean, 1e-6)
                    raw_logw = np.log(np.maximum(w_norm, 1e-4))
                    logw_mean = float(np.mean(raw_logw)) if len(raw_logw) > 0 else 0.0
                    logw_std = float(np.std(raw_logw)) if len(raw_logw) > 0 else 0.0
                    if depth_conditioning is True or logw_std > 1e-3:
                        use_depth = True
                        depth_stats = (
                            c_het,
                            d_scale,
                            max(w_mean, 1e-6),
                            logw_mean,
                            max(logw_std, 1e-6),
                        )
        else:
            use_depth = False
            depth_stats = (0.35, 1.0, 1.0, 0.0, 1.0)
            assert unspliced_layer is not None and spliced_layer is not None
            u = to_dense(adata.layers[unspliced_layer])
            s = to_dense(adata.layers[spliced_layer])
            if not np.isfinite(u).all():
                raise ValueError(
                    f"adata.layers[{unspliced_layer!r}] contains NaN or infinite values."
                )
            if not np.isfinite(s).all():
                raise ValueError(
                    f"adata.layers[{spliced_layer!r}] contains NaN or infinite values."
                )
            total = u + s if mode == "splicing" else s
            if scale_mode == "rms":
                raw_std_k = total.std(axis=0)
                pos_std_k = raw_std_k[raw_std_k > 0]
                rms_k = (
                    float(np.sqrt(np.mean(pos_std_k.astype(np.float64) ** 2)))
                    if len(pos_std_k) > 0
                    else 1.0
                )
                scale = np.full(adata.n_vars, max(rms_k, 1e-6), dtype=np.float32)
            else:
                scale = total.std(axis=0) if scale_mode else np.ones(adata.n_vars)
                scale = np.where(scale > 0, scale, 1.0).astype(np.float32)
            u_scale = np.where((u_std := u.std(axis=0)) > 0, u_std, 1.0).astype(np.float32)
            s_scale = np.where((s_std := s.std(axis=0)) > 0, s_std, 1.0).astype(np.float32)

        time_scale = 1.0
        if labeling_time_key is not None:
            t_raw = _parse_labeling_times(adata, labeling_time_key)
            pos = t_raw[np.isfinite(t_raw) & (t_raw > 0)]
            if len(pos) > 0:
                time_scale = float(np.median(pos))
                if batch_key is None and len(np.unique(np.round(pos, 6))) > 1:
                    warnings.warn(
                        f"Multiple distinct pulse durations in adata.obs[{labeling_time_key!r}] "
                        "with batch_key=None; pass the pulse-condition column as batch_key to "
                        "preprocess() and PathVelo() so pulse durations are not smoothed together.",
                        UserWarning,
                        stacklevel=2,
                    )

        if math.isnan(float(sign_prior_weight)) or float(sign_prior_weight) < 0.0:
            raise ValueError("sign_prior_weight must be non-negative (or inf).")
        n_annotated = pp._get_n_annotated(adata, mask_key, mask.shape[1])

        prior_signs_arr: np.ndarray | None = None
        if prior_signs_key is not None:
            if prior_signs_key in adata.varm:
                prior_signs_arr = to_dense(adata.varm[prior_signs_key], dtype=np.float32)
                if prior_signs_arr.shape != mask.shape:
                    raise ValueError(
                        f"adata.varm[{prior_signs_key!r}] shape {prior_signs_arr.shape} "
                        f"does not match mask shape {mask.shape}."
                    )
            elif _saved_program_names is None:
                raise KeyError(f"adata.varm[{prior_signs_key!r}] not found.")
        else:
            auto_signs_key = f"{mask_key}_signs"
            if auto_signs_key in adata.varm:
                cand_signs = to_dense(adata.varm[auto_signs_key], dtype=np.float32)
                if cand_signs.shape == mask.shape:
                    prior_signs_arr = cand_signs

        sign_tensor = torch.from_numpy(
            convex_program_signs(
                total,
                mask,
                ridge=float(sign_ridge),
                n_annotated=n_annotated,
                batch=expr_batch_codes if mode == "static" else None,
                prior_signs=prior_signs_arr,
                prior_weight=float(sign_prior_weight),
            )
        )

        self.cluster_categories: list[str] | None = None
        if cluster_key is not None:
            if _saved_cluster_categories is not None:
                self.cluster_categories = [str(c) for c in _saved_cluster_categories]
            else:
                self.cluster_categories = sorted(adata.obs[cluster_key].astype(str).unique())

        self._hparams = {
            k: _python_scalar(v)
            for k, v in dict(
                mode=str(mode),
                layer=None if layer is None else str(layer),
                n_hidden=n_hidden_val,
                n_layers=n_layers_val,
                dropout=float(dropout),
                cluster_key=cluster_key,
                cluster_embedding_dim=int(cluster_embedding_dim),
                batch_key=batch_key,
                n_prior_components=int(n_prior_components),
                depth_conditioning=bool(use_depth),
                labeling_time_key=labeling_time_key,
                unspliced_layer=None if unspliced_layer is None else str(unspliced_layer),
                spliced_layer=None if spliced_layer is None else str(spliced_layer),
                mask_key=str(mask_key),
                program_names_key=str(program_names_key),
                neighbors_key=str(neighbors_key),
                sign_ridge=float(sign_ridge),
                sign_prior_weight=float(sign_prior_weight),
                prior_signs_key=None if prior_signs_key is None else str(prior_signs_key),
                program_projection=str(program_projection),
                projection_ridge=float(projection_ridge),
                degradation=str(degradation),
                scale_genes=scale_mode,
                seed=int(seed),
            ).items()
        }
        torch.manual_seed(int(seed))
        self.module = PathVeloModule(
            torch.from_numpy(mask.astype(np.float32)),
            n_hidden=n_hidden_val,
            n_layers=n_layers_val,
            dropout=float(dropout),
            n_clusters=len(self.cluster_categories or ()),
            cluster_embedding_dim=int(cluster_embedding_dim),
            n_batches=len(self.batch_categories or ()),
            n_prior_components=int(n_prior_components),
            depth_conditioning=bool(use_depth),
            depth_stats=depth_stats,
            decoder_signs=sign_tensor,
            gene_scale=torch.from_numpy(scale),
            u_scale=torch.from_numpy(u_scale),
            s_scale=torch.from_numpy(s_scale),
            program_projection=str(program_projection),
            projection_ridge=float(projection_ridge),
            degradation=str(degradation),
            mode=str(mode),
            time_scale=time_scale,
        ).to(self.device)
        self.module.eval()
        self.history = pd.DataFrame()
        self.residual_: dict[str, object] | None = None
        self._mask_hash: str = _mask_sha256(mask)
        self._is_fitted: bool = False
        self._velocity_fitted: bool = False
        self._is_mapped_query: bool = False
        self._is_reference_only: bool = False
        self.query_batch_categories: list[str] | None = None
        self._query_batch_key: str | None = None
        self._query_layer: str | None = None
        self._query_obs_mask: np.ndarray | None = None
        self._query_neutral_baseline: np.ndarray | None = None
        self._query_reuse_ref_batches: bool = False
        self._query_do_norm: bool = False
        self._query_do_log: bool = False
        self._query_effective_target_sum: float | None = None
        self._query_orig_has_log1p: bool = False
        self._query_orig_is_int: bool = False
        self._ref_target_sum: float | None = (
            float(pre_meta["target_sum"])
            if isinstance(pre_meta, dict) and pre_meta.get("target_sum") is not None
            else None
        )
        ref_gene_lin_mean: np.ndarray | None = None
        if mode == "static" and s.size > 0 and float(s.min()) >= -1e-6 and float(s.max()) <= 20.0:
            lin_sum = np.zeros(s.shape[1], dtype=np.float64)
            for start in range(0, len(s), 8192):
                blk = np.maximum(s[start : start + 8192].astype(np.float64), 0.0)
                lin_sum += np.expm1(blk).sum(axis=0)
            ref_gene_lin_mean = (lin_sum / float(len(s))).astype(np.float32)
        self._ref_gene_lin_mean: np.ndarray | None = ref_gene_lin_mean
        self._last_kl_weight: float = 1.0
        self.license_metadata: dict[str, object] | None = None
        self._init_fp: str = self._weights_fingerprint()
        self._init_rate_fp: str = self._rate_weights_fingerprint()

    @property
    def gene_scale(self) -> np.ndarray:
        """Per-gene factor by which total expression is divided inside the autoencoder."""
        return self.module.gene_scale.cpu().numpy()

    @property
    def capture_ratio(self) -> np.ndarray:
        """Per-gene unspliced-to-spliced scale ratio ``c_g = u_scale / s_scale``."""
        return self.module.capture_ratio.cpu().numpy()

    @property
    def decoder_signs(self) -> np.ndarray:
        """Per-membership ``+1 / -1`` sign matrix stored in the masked decoder."""
        return self.module.decoder.signs.cpu().numpy()

    @property
    def batch_bias(self) -> np.ndarray | None:
        """Zero-centered per-batch gene bias ``(n_batches, n_genes)`` in scaled units, or None."""
        delta = self.module.centered_batch_bias()
        return None if delta is None else delta.detach().cpu().numpy()

    @property
    def query_bias(self) -> np.ndarray | None:
        """Observed-gene masked per-query-batch bias ``(n_query_batches, n_genes)``, or None."""
        delta = self.module.effective_query_bias()
        return None if delta is None else delta.detach().cpu().numpy()

    def __repr__(self) -> str:
        clusters = len(self.cluster_categories or ())
        return (
            f"PathVelo(n_genes={self.module.n_genes}, n_programs={self.module.n_latent}, "
            f"n_clusters={clusters}, trained_epochs={len(self.history)})"
        )

    # ------------------------------------------------------------- training

    def fit(
        self,
        *,
        epochs_vae: int = 400,
        epochs_velocity: int | None = None,
        batch_size: int = 256,
        lr_vae: float = 1e-2,
        lr_velocity: float = 5e-3,
        kl_weight: float = 1.0,
        kl_warmup_frac: float = 0.2,
        n_neighbors: int | None = None,
        rate_reg: float = 1e-2,
        pulse_ode_weight: float = 0.5,
        k_diffusion_steps: int = 50,
        k_diffusion_prior: float = 0.05,
        consensus_gate: float = 0.1,
        train_size: float = 0.9,
        seed: int | None = None,
        verbose: bool = False,
    ) -> pd.DataFrame:
        """Train the model on the AnnData it was created with.

        Training has two regimes: the gene-program autoencoder is fitted first,
        then frozen while the rate decoder learns capture-calibrated velocities
        from random initialisation against local splicing-directed targets.
        Calling ``fit`` again continues from the current weights.

        Parameters
        ----------
        epochs_vae
            Epochs of the autoencoder regime. ``0`` skips it, for example to
            retrain only the velocity part.
        epochs_velocity
            Epochs of the velocity regime. ``0`` skips it.
        batch_size
            Cells per mini-batch.
        lr_vae, lr_velocity
            Adam learning rates of the two regimes.
        kl_weight
            Weight of the KL term relative to a standard variational
            autoencoder with a unit-variance Gaussian likelihood on the
            (scaled) genes: 1 is the standard objective, smaller values
            regularise the latent space less.
        kl_warmup_frac
            Fraction of ``epochs_vae`` over which the KL weight rises linearly
            from zero to ``kl_weight``.
        n_neighbors
            Number of nearest neighbours used to form the splicing-directed
            targets. Defaults to ``min(20, k)`` where ``k`` is the number of
            stored neighbours.
        rate_reg
            Weight of the mild log-rate regularisation
            ``mean(log(beta)^2) + mean(log(gamma)^2)`` keeping dimensionless
            rates well-conditioned (default ``1e-2``).
        k_diffusion_steps
            Random-walk diffusion steps applied to ``(u * s, s * s)`` on
            ``adata.obsp['connectivities']`` to form edge-symmetric
            lineage-adaptive calibration ``k_{ij,g}`` (default ``50``).
            Set to ``0`` for global (or per-batch) ``k_g``.
        k_diffusion_prior
            Shrinkage weight toward global (or per-batch) sufficient statistics
            when ``k_diffusion_steps > 0`` (default ``0.05``).
        consensus_gate
            Leave-one-gene-out conditional consensus agreement threshold
            (default ``0.1``). Suppresses the small minority of genes whose
            individual splicing arrows systematically oppose the multi-gene
            consensus on their active edges while preserving rare-lineage
            genes; set to ``0.0`` to disable.
        train_size
            Fraction of cells used for training; the rest give validation losses.
        seed
            Seed for the train/validation split, shuffling and latent sampling.
        verbose
            Print the losses every 25 epochs.

        Returns
        -------
        One row per epoch with the training (and validation) losses. The
        history of all calls is kept in :attr:`history`.
        """
        if self._is_mapped_query:
            raise RuntimeError(
                "Cannot call fit() on a mapped query model; refit the reference model or "
                "call ref.map_query(..., epochs=...) with more epochs."
            )
        if self._is_reference_only:
            raise RuntimeError(
                "Cannot call fit() on a reference-only checkpoint loaded without AnnData; "
                "call ref.map_query(query_adata) or PathVelo.load(path, adata)."
            )
        if epochs_velocity is None:
            epochs_velocity = 0 if self.module.mode == "static" else 150
        if self.module.mode == "static" and epochs_velocity > 0:
            raise ValueError(
                "Velocity training (epochs_velocity > 0) is not available in mode='static'; "
                "initialize PathVelo with mode='splicing' or mode='labeling'."
            )

        u, s, cluster = self._arrays(self.adata)
        fit_seed = int(self._hparams["seed"] if seed is None else seed)
        if self.module.mode == "static":
            b_codes = self._batch_codes(self.adata)
            s_t = torch.from_numpy(s).to(self.device)
            c_weight: torch.Tensor | None = None
            c_logw: torch.Tensor | None = None
            if self.module.depth_conditioning:
                with torch.no_grad():
                    ws, lws = [], []
                    for start in range(0, len(s_t), 4096):
                        w_c, lw_c = self.module.cell_depth_features(s_t[start : start + 4096])
                        ws.append(w_c)
                        lws.append(lw_c)
                    c_weight = torch.cat(ws, dim=0)
                    c_logw = torch.cat(lws, dim=0)
            data = training.TrainingData(
                unspliced=None,
                spliced=s_t,
                neighbors=None,
                batch=None if b_codes is None else torch.from_numpy(b_codes).to(self.device),
                cell_weight=c_weight,
                cell_logw=c_logw,
            )
        else:
            assert u is not None
            neighbors = np.asarray(self.adata.obsm[self._hparams["neighbors_key"]])
            if neighbors.min() < 0 or neighbors.max() >= self.adata.n_obs:
                raise ValueError("Neighbour indices must lie in [0, n_cells).")
            # Guard against reordered/subsetted AnnData where positional knn_indices went stale.
            if "distances" in self.adata.obsp and neighbors.shape[1] > 0:
                dist_csr = sp.csr_matrix(self.adata.obsp["distances"])
                if dist_csr.shape == (self.adata.n_obs, self.adata.n_obs):
                    check_rows = np.linspace(
                        0, self.adata.n_obs - 1, min(32, self.adata.n_obs), dtype=int
                    )
                    for row_i in check_rows:
                        nb_first = int(neighbors[row_i, 0])
                        if nb_first == row_i:
                            continue
                        row_cols = dist_csr.indices[
                            dist_csr.indptr[row_i] : dist_csr.indptr[row_i + 1]
                        ]
                        if row_cols.size > 0 and nb_first not in row_cols:
                            raise ValueError(
                                f"adata.obsm[{self._hparams['neighbors_key']!r}] is inconsistent "
                                "with adata.obsp['distances'] (was adata reordered or subsetted "
                                "after preprocessing? Rebuild indices via pathvelo.pp.knn_indices)."
                            )
            batch_key = self._hparams["batch_key"]
            batch_t: torch.Tensor | None = None
            if batch_key is not None:
                codes = pd.Categorical(self.adata.obs[batch_key].astype(str)).codes.astype(np.int64)
                batch_t = torch.from_numpy(codes).to(self.device)
            raw_first, raw_second = self._raw_layer_names()
            quality = pp.splicing_signal_quality(
                self.adata,
                raw_unspliced_layer=raw_first,
                raw_spliced_layer=raw_second,
                unspliced_layer=self._hparams["unspliced_layer"],
                spliced_layer=self._hparams["spliced_layer"],
                batch_key=batch_key,
            )
            labeling_time_t: torch.Tensor | None = None
            if (lt_key := self._hparams["labeling_time_key"]) is not None:
                t_raw = _parse_labeling_times(self.adata, lt_key)
                t_norm = np.where(np.isfinite(t_raw) & (t_raw > 0), t_raw, 0.0) / float(
                    self.module.time_scale.item()
                )
                labeling_time_t = torch.from_numpy(t_norm.astype(np.float32)).to(self.device)
            data = training.TrainingData(
                unspliced=torch.from_numpy(u).to(self.device),
                spliced=torch.from_numpy(s).to(self.device),
                neighbors=torch.from_numpy(neighbors.astype(np.int64)).to(self.device),
                cluster=None if cluster is None else torch.from_numpy(cluster).to(self.device),
                gene_quality=torch.from_numpy(quality).to(self.device),
                batch=batch_t,
                connectivities=self.adata.obsp.get("connectivities"),
                labeling_time=labeling_time_t,
            )
        history = training.fit(
            self.module,
            data,
            epochs_vae=epochs_vae,
            epochs_velocity=epochs_velocity,
            batch_size=batch_size,
            lr_vae=lr_vae,
            lr_velocity=lr_velocity,
            kl_weight=kl_weight,
            kl_warmup_frac=kl_warmup_frac,
            n_neighbors=n_neighbors,
            rate_reg=rate_reg,
            pulse_ode_weight=pulse_ode_weight,
            k_diffusion_steps=k_diffusion_steps,
            k_diffusion_prior=k_diffusion_prior,
            consensus_gate=consensus_gate,
            train_size=train_size,
            seed=fit_seed,
            verbose=verbose,
        )
        self.history = pd.concat([self.history, history], ignore_index=True)
        if epochs_vae > 0:
            self._last_kl_weight = float(kl_weight)
        if epochs_vae > 0 or epochs_velocity > 0:
            self._is_fitted = True
        if epochs_velocity > 0:
            self._velocity_fitted = True
        return history

    def map_query(
        self,
        query_adata: AnnData,
        *,
        batch_key: str | None = None,
        layer: str | None = None,
        epochs: int = 100,
        ridge_in_subspace: float = 0.5,
        lr: float = 1e-2,
        batch_size: int = 256,
        kl_weight: float | None = None,
        prior: Literal["reference", "standard_normal"] = "reference",
        reuse_reference_batches: bool = False,
        min_gene_overlap: float = 0.5,
        normalize: bool | None = None,
        prior_cells: float = 10.0,
        seed: int = 0,
        verbose: bool = False,
    ) -> PathVelo:
        """Map an unseen query AnnData onto this frozen ``mode='static'`` reference.

        Freezes 100% of reference weights (masked pathway decoder ``W``, intercept,
        centered reference batch offsets, MoG prior, gene scale, depth stats, and
        encoder trunk) and fits lightweight per-query-batch adapters: a gene-level
        offset ``delta_q`` warm-started closed-form in the orthogonal complement of
        ``diag(obs_mask) @ W`` and a layer-0 encoder offset ``u_q`` added pre-LayerNorm.
        Does not mutate the reference model.

        Parameters
        ----------
        query_adata
            Unsubsetted raw-count or matching ``log1p`` query ``AnnData``.
        batch_key
            Optional ``query_adata.obs`` column identifying query batches/donors.
            When ``None`` (default), all query cells share one unseen batch adapter.
        layer
            Optional ``query_adata.layers`` key (default ``None`` reads ``query_adata.X``).
        epochs
            Adapter fine-tuning epochs (default ``100``). Set ``epochs=0`` for instant
            closed-form orthogonal zero-shot mapping.
        ridge_in_subspace
            L2 ridge anchor on the pathway-subspace projection ``||Q^T delta_q||^2 / G_obs``
            (default ``0.5``). Prevents composition-skewed or perturbed queries from
            absorbing biological pathway shifts into ``delta_q`` while leaving orthogonal
            platform offsets unpenalized. Pass ``float('inf')`` to restrict ``delta_q``
            strictly to ``col(diag(obs_mask) W)^perp``.
        lr
            Adam learning rate for encoder adapters (decoder offsets use ``2 * lr``).
        batch_size
            Mini-batch size for adapter optimization.
        kl_weight
            KL weight in the masked ELBO (defaults to the reference's fitted ``kl_weight``).
        prior
            Latent prior used in the adapter KL term: ``'reference'`` (default) uses
            the reference model's learned prior (32-component MoG on multi-batch atlases,
            standard normal on unbatched references), ideal when query cell states match
            the reference manifold; ``'standard_normal'`` uses an isotropic ``N(0, I)``
            prior so strongly perturbed or diseased queries mapped onto a healthy
            multi-batch atlas are not pulled into the nearest healthy MoG mode.
        reuse_reference_batches
            If ``False`` (default), every query batch gets its own unseen adapter even if
            a batch string collides with a reference batch name (e.g., ``'10X'`` or ``'0'``).
            Set ``True`` only when intentionally passing cells from the original reference
            cohorts.
        min_gene_overlap
            Minimum fraction of reference genes required in ``query_adata.var_names``
            (default ``0.5``).
        normalize
            ``None`` (default) auto-detects raw counts on full ``query_adata`` before gene
            alignment and normalizes to the reference's ``target_sum`` + ``log1p``. Pass
            ``True`` or ``False`` to force or skip normalization + ``log1p``.
        prior_cells
            Empirical-Bayes shrinkage pseudo-count on the epoch-0 orthogonal warm-start
            (``n_b / (n_b + prior_cells)``, default ``10.0``).
        seed
            Random seed for adapter training.
        verbose
            Print adapter training progress every 25 epochs.
        """
        self._check_fitted()
        if self.module.mode != "static":
            raise RuntimeError("map_query() requires a model fitted in mode='static'.")
        if self._is_mapped_query:
            raise RuntimeError(
                "map_query() must be called on a reference model, not a mapped query model."
            )
        if query_adata.n_obs == 0:
            raise ValueError("query_adata contains 0 cells.")
        if epochs < 0:
            raise ValueError("epochs must be non-negative.")
        if ridge_in_subspace < 0:
            raise ValueError("ridge_in_subspace must be non-negative.")
        if prior not in _QUERY_PRIORS:
            raise ValueError(f"prior must be one of {_QUERY_PRIORS}, got {prior!r}.")
        if not 0 < min_gene_overlap <= 1:
            raise ValueError("min_gene_overlap must be in (0, 1].")
        if layer is not None and layer not in query_adata.layers:
            raise KeyError(f"query_adata.layers[{layer!r}] not found.")
        if batch_key is not None:
            if batch_key not in query_adata.obs:
                raise KeyError(f"query_adata.obs[{batch_key!r}] not found.")
            if query_adata.obs[batch_key].isna().any():
                raise ValueError(
                    f"query_adata.obs[{batch_key!r}] contains missing (NaN) batch labels."
                )
        if query_adata.var_names.has_duplicates:
            raise ValueError(
                "query_adata.var_names contains duplicate gene names; call "
                "query_adata.var_names_make_unique() before map_query()."
            )
        if isinstance(query_adata.uns.get("pathvelo_preprocess"), dict):
            warnings.warn(
                "query_adata appears already preprocessed by pathvelo.pp.preprocess(); pass "
                "unsubsetted raw counts (or matching full log1p expression) directly to "
                "map_query() so local HVG selection does not drop measured reference genes.",
                UserWarning,
                stacklevel=2,
            )

        q_var_set = {str(g) for g in query_adata.var_names}
        obs_mask = np.array([g in q_var_set for g in self.var_names], dtype=bool)
        g_obs = int(obs_mask.sum())
        g_ref = len(self.var_names)
        overlap = g_obs / max(g_ref, 1)
        if overlap < min_gene_overlap or g_obs == 0:
            raise ValueError(
                f"query_adata matches only {g_obs}/{g_ref} ({overlap:.1%}) reference genes, "
                f"below min_gene_overlap={min_gene_overlap:.1%}."
            )
        if g_obs < g_ref:
            warnings.warn(
                f"query_adata matches {g_obs}/{g_ref} ({overlap:.1%}) reference genes; "
                f"{g_ref - g_obs} missing genes are filled with the neutral reference baseline "
                "for encoding and masked out of adapter MSE, diagnostics, and residual discovery.",
                UserWarning,
                stacklevel=2,
            )

        # Resolve query batch categories (default: all query batches are unseen adapters).
        if batch_key is None:
            q_categories = ["_query_0"]
            qb_codes = np.zeros(query_adata.n_obs, dtype=np.int64)
            rb_codes: np.ndarray | None = None
        else:
            q_labels = query_adata.obs[batch_key].astype(str).to_numpy()
            if reuse_reference_batches and self.batch_categories is not None:
                seen_map = {b: i for i, b in enumerate(self.batch_categories)}
                q_categories = sorted(set(q_labels) - set(seen_map))
                unseen_map = {b: i for i, b in enumerate(q_categories)}
                qb_codes = np.array(
                    [-1 if b in seen_map else unseen_map[b] for b in q_labels], dtype=np.int64
                )
                rb_codes = np.array(
                    [seen_map[b] if b in seen_map else -1 for b in q_labels], dtype=np.int64
                )
            else:
                q_categories = sorted(set(q_labels))
                unseen_map = {b: i for i, b in enumerate(q_categories)}
                qb_codes = np.array([unseen_map[b] for b in q_labels], dtype=np.int64)
                rb_codes = None

        # Compute unconditional neutral reference baseline b_ref + W E_{p_ref}[z] & basis Q.
        with torch.no_grad():
            w_ref = self.module.decoder.weight.detach()
            b_ref = self.module.decoder.linear.bias.detach()
            if self.module.prior_means is not None and self.module.prior_logits is not None:
                pi_ref = torch.softmax(self.module.prior_logits.detach(), dim=0)
                z_bar = (pi_ref.unsqueeze(-1) * self.module.prior_means.detach()).sum(dim=0)
                base_sc = b_ref + F.linear(z_bar, w_ref)
            else:
                base_sc = b_ref
            neutral_baseline = (base_sc * self.module.gene_scale).cpu().numpy().astype(np.float32)

            obs_f_cpu = torch.from_numpy(obs_mask.astype(np.float32))
            w_obs_cpu = w_ref.detach().cpu() * obs_f_cpu.unsqueeze(-1)
            u_q, s_q, _ = torch.linalg.svd(w_obs_cpu, full_matrices=False)
            tol = 1e-5 * max(float(s_q[0].item()), 1.0) if len(s_q) else 0.0
            q_basis_cpu = u_q[:, s_q > tol].contiguous()

        aligned_s, do_norm, do_log, eff_ts, orig_has_log1p, orig_is_int = _prepare_query_matrix(
            query_adata,
            var_names=self.var_names,
            obs_mask=obs_mask,
            neutral_baseline=neutral_baseline,
            layer=layer,
            ref_target_sum=self._ref_target_sum,
            ref_gene_lin_mean=self._ref_gene_lin_mean,
            normalize=normalize,
        )

        # Build an isolated child PathVelo instance with frozen reference weights + query adapters.
        strict_orth = math.isinf(float(ridge_in_subspace))
        n_qb = len(q_categories)
        ref_state = {k: v.detach().cpu().clone() for k, v in self.module.state_dict().items()}
        mask_t = ref_state["decoder.mask"].clone()
        signs_t = ref_state["decoder.signs"].clone()
        depth_stats_tuple: tuple[float, float, float, float, float] = (0.35, 1.0, 1.0, 0.0, 1.0)
        if "depth_stats" in ref_state:
            ds_vals = [float(v) for v in ref_state["depth_stats"].tolist()]
            depth_stats_tuple = (ds_vals[0], ds_vals[1], ds_vals[2], ds_vals[3], ds_vals[4])

        q_module = PathVeloModule(
            mask_t,
            n_hidden=int(self._hparams["n_hidden"]),
            n_layers=int(self._hparams["n_layers"]),
            dropout=float(self._hparams["dropout"]),
            n_clusters=len(self.cluster_categories or ()),
            cluster_embedding_dim=int(self._hparams["cluster_embedding_dim"]),
            n_batches=self.module.n_batches,
            n_prior_components=int(self._hparams["n_prior_components"]),
            depth_conditioning=self.module.depth_conditioning,
            depth_stats=depth_stats_tuple,
            n_query_batches=n_qb,
            query_obs_mask=obs_f_cpu if (n_qb > 0 or g_obs < g_ref) else None,
            query_orth_basis=q_basis_cpu if (n_qb > 0 and strict_orth) else None,
            decoder_signs=signs_t,
            gene_scale=ref_state["gene_scale"].clone(),
            u_scale=ref_state["u_scale"].clone(),
            s_scale=ref_state["s_scale"].clone(),
            program_projection=str(self._hparams["program_projection"]),
            projection_ridge=float(self._hparams["projection_ridge"]),
            degradation=str(self._hparams["degradation"]),
            mode="static",
            time_scale=float(ref_state["time_scale"].item()),
        ).to(self.device)
        missing_keys, unexpected_keys = q_module.load_state_dict(ref_state, strict=False)
        allowed_missing = {
            "query_bias",
            "query_enc_bias",
            "query_obs_mask",
            "query_orth_basis",
        }
        if unexpected_keys or not set(missing_keys).issubset(allowed_missing):
            raise RuntimeError(
                f"Unexpected state_dict mismatch during map_query: "
                f"missing={missing_keys}, unexpected={unexpected_keys}"
            )

        eff_kl = self._last_kl_weight if kl_weight is None else float(kl_weight)
        history = pd.DataFrame()
        if n_qb > 0:
            s_t = torch.from_numpy(aligned_s).to(self.device)
            qb_t = torch.from_numpy(qb_codes).to(self.device)
            rb_t = None if rb_codes is None else torch.from_numpy(rb_codes).to(self.device)
            history = training.train_query_adapters(
                q_module,
                s_t,
                qb_t,
                ref_batch=rb_t,
                obs_mask=obs_f_cpu.to(self.device),
                q_basis=q_basis_cpu.to(self.device),
                epochs=int(epochs),
                batch_size=int(batch_size),
                lr=float(lr),
                kl_weight=eff_kl,
                prior=prior,
                ridge_in_subspace=float(ridge_in_subspace),
                prior_cells=float(prior_cells),
                seed=int(seed),
                verbose=verbose,
            )
        else:
            q_module.eval()
            for p in q_module.parameters():
                p.requires_grad_(False)

        q_model = object.__new__(type(self))
        q_model.adata = query_adata
        q_model.device = self.device
        q_model.var_names = list(self.var_names)
        q_model.program_names = list(self.program_names)
        q_model.cluster_categories = (
            None if self.cluster_categories is None else list(self.cluster_categories)
        )
        q_model.batch_categories = (
            None if self.batch_categories is None else list(self.batch_categories)
        )
        q_model._hparams = dict(self._hparams)
        q_model.module = q_module
        q_model.history = history
        q_model.residual_ = None
        q_model._mask_hash = self._mask_hash
        q_model._is_fitted = True
        q_model._velocity_fitted = False
        q_model._is_mapped_query = True
        q_model._is_reference_only = False
        q_model.query_batch_categories = list(q_categories)
        q_model._query_batch_key = batch_key
        q_model._query_layer = layer
        q_model._query_obs_mask = obs_mask.copy()
        q_model._query_neutral_baseline = neutral_baseline.copy()
        q_model._query_reuse_ref_batches = bool(reuse_reference_batches)
        q_model._query_do_norm = bool(do_norm)
        q_model._query_do_log = bool(do_log)
        q_model._query_effective_target_sum = eff_ts
        q_model._query_orig_has_log1p = bool(orig_has_log1p)
        q_model._query_orig_is_int = bool(orig_is_int)
        q_model._ref_target_sum = self._ref_target_sum
        q_model._ref_gene_lin_mean = (
            None if self._ref_gene_lin_mean is None else self._ref_gene_lin_mean.copy()
        )
        q_model._last_kl_weight = eff_kl
        q_model.license_metadata = (
            None if self.license_metadata is None else dict(self.license_metadata)
        )
        q_model._init_fp = q_model._weights_fingerprint()
        q_model._init_rate_fp = q_model._rate_weights_fingerprint()
        return q_model

    # ------------------------------------------------------------ inference

    @torch.no_grad()
    def get_outputs(
        self,
        adata: AnnData | None = None,
        *,
        n_samples: int = 0,
        seed: int = 0,
        batch_size: int = 2048,
    ) -> dict[str, np.ndarray]:
        """Run the trained model on every cell.

        Parameters
        ----------
        adata
            Data to run on; defaults to the training data. Must have the same
            genes in the same order.
        n_samples
            ``0`` evaluates the model at the posterior mean (deterministic).
            A positive value averages the outputs over that many posterior
            samples of the latent state.

        Returns
        -------
        Dictionary of ``(n_cells, ...)`` arrays:

        ``latent``, ``latent_logvar``
            Posterior over gene-program activities.
        ``reconstruction``
            Decoded total expression in the units of the data.
        ``velocity``, ``velocity_u``
            Spliced and unspliced velocity per gene in the units of the data.
        ``velocity_gp``
            Velocity per gene program, mapped from scaled total gene velocity
            using ``program_projection`` (default ``'pinv'``, the primal ridge
            pseudoinverse of the masked decoder).
        ``alpha``, ``beta``, ``gamma``
            Capture-calibrated transcription (in spliced units), splicing and
            degradation rates per gene.
        """
        self._check_fitted()
        if adata is None and self._is_reference_only:
            raise RuntimeError(
                "Reference-only checkpoint was loaded without AnnData; pass adata=... to "
                "get_outputs() or call map_query(query_adata)."
            )
        generator = torch.Generator(device=self.device).manual_seed(seed)
        chunks: dict[str, list[torch.Tensor]] = {}
        for u, s, cluster, batch, q_batch in self._batches(adata, batch_size=batch_size):
            mean, logvar = self.module.encode(u, s, batch=batch, query_batch=q_batch)
            if n_samples == 0:
                out = self._decode(u, s, mean, cluster, batch=batch, query_batch=q_batch)
            else:
                draws = [
                    self._decode(
                        u,
                        s,
                        self.module.sample(mean, logvar, generator),
                        cluster,
                        batch=batch,
                        query_batch=q_batch,
                    )
                    for _ in range(n_samples)
                ]
                sampled_keys = [k for k in _SAMPLED_OUTPUTS if k in draws[0]]
                out = {k: torch.stack([d[k] for d in draws]).mean(0) for k in sampled_keys}
            out |= {"latent": mean, "latent_logvar": logvar}
            for key, value in out.items():
                chunks.setdefault(key, []).append(value.cpu())
        return {key: torch.cat(values).numpy() for key, values in chunks.items()}

    def annotate(
        self, adata: AnnData | None = None, *, n_samples: int = 0, seed: int = 0
    ) -> AnnData:
        """Write model outputs into ``adata`` and return it.

        Adds ``layers['velocity']``, ``layers['velocity_u']``, the rate layers
        ``alpha``/``beta``/``gamma``, ``obsm['X_pathvelo']`` (program
        activities) and ``obsm['velocity_gp']`` (program velocities).
        ``n_samples`` and ``seed`` have the same meaning as in :meth:`get_outputs`.
        """
        self._check_fitted()
        if adata is None and self._is_reference_only:
            raise RuntimeError(
                "Reference-only checkpoint was loaded without AnnData; pass adata=... or "
                "call map_query(query_adata)."
            )
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, n_samples=n_samples, seed=seed)
        adata.obsm["X_pathvelo"] = out["latent"]
        p_key = str(self._hparams.get("program_names_key", "terms"))
        if p_key not in adata.uns:
            adata.uns[p_key] = list(self.program_names)
        if self._has_velocity:
            for key in ("velocity", "velocity_u", "alpha", "beta", "gamma"):
                adata.layers[key] = out[key]
            adata.obsm["velocity_gp"] = out["velocity_gp"]
        if n_samples == 0:
            adata.uns["_pathvelo_annot_fp"] = self._weights_fingerprint()
        else:
            adata.uns.pop("_pathvelo_annot_fp", None)
        return adata

    def to_program_adata(
        self, adata: AnnData | None = None, *, n_samples: int = 0, seed: int = 0
    ) -> AnnData:
        """AnnData whose variables are gene programs instead of genes.

        ``X`` holds program activities. When velocity has been fitted (kinetic
        modes), ``layers['Ms']`` also holds program activities and
        ``layers['velocity']`` holds program velocities, so the object can be
        passed directly to scVelo's graph and plotting functions. Existing
        cell embeddings (such as ``X_umap``) in ``adata.obsm`` and categorical
        colour palettes in ``adata.uns`` are carried over so Scanpy plotting
        functions work immediately. ``n_samples`` and ``seed`` have the same
        meaning as in :meth:`get_outputs`.

        ``var['sign_coherence']`` is the share of a program's decoder weight
        magnitude that is positive; values below 1 indicate programs with
        both positively and negatively associated member genes under
        ``Convex1S`` (:meth:`program_weights` shows the sign and magnitude of
        each gene).
        """
        self._check_fitted()
        if adata is None and self._is_reference_only:
            raise RuntimeError(
                "Reference-only checkpoint was loaded without AnnData; pass adata=... or "
                "call map_query(query_adata)."
            )
        adata = self.adata if adata is None else adata
        out = self.get_outputs(adata, n_samples=n_samples, seed=seed)
        prog_layers: dict[str, np.ndarray] = {}
        if self._has_velocity:
            prog_layers = {"Ms": out["latent"].copy(), "velocity": out["velocity_gp"]}
        skip_obsm = {
            "X_pathvelo",
            "X_pathvelo_residual",
            "X_pathvelo_full",
            "velocity_gp",
            "velocity_gp_residual",
            "velocity_gp_full",
            self._hparams["neighbors_key"],
        }
        prog_obsm = {
            k: (v.copy() if hasattr(v, "copy") else v)
            for k, v in adata.obsm.items()
            if k not in skip_obsm and getattr(v, "shape", (None,))[0] == adata.n_obs
        }
        prog_uns = {
            f"{col}_colors": list(adata.uns[f"{col}_colors"])
            for col in adata.obs.columns
            if f"{col}_colors" in adata.uns
        }
        programs = AnnData(
            X=out["latent"],
            obs=adata.obs.copy(),
            var=pd.DataFrame(index=pd.Index(self.program_names, name="program")),
            layers=prog_layers,
            obsm=prog_obsm,
            uns=prog_uns,
        )
        programs.var_names_make_unique()
        weights = self.module.decoder.weight.detach().abs().cpu().numpy()
        positive = self.module.decoder.weight.detach().clamp(min=0).cpu().numpy()
        programs.var["n_genes"] = self.module.decoder.mask.sum(0).cpu().numpy().astype(int)
        programs.var["sign_coherence"] = positive.sum(0) / np.maximum(weights.sum(0), 1e-12)
        return programs

    def program_weights(self) -> pd.DataFrame:
        """Decoder weights as a gene x program table (zero outside each program).

        A weight is the change in a gene's expression, in units of its standard
        deviation, per unit of program activity, so weights are comparable
        across genes.
        """
        self._check_fitted()
        weights = self.module.decoder.weight.detach().cpu().numpy()
        return pd.DataFrame(weights, index=self.var_names, columns=self.program_names)

    def fit_residual_programs(
        self,
        n_residual: int | str = "auto",
        *,
        max_residual: int = 12,
        min_var_fraction: float = 0.01,
        l1: float = 0.03,
        decorr: float = 0.02,
        steps: int = 400,
        lr: float = 0.05,
        ridge: float | None = None,
        seed: int | None = None,
        annotate: bool = True,
        key_prefix: str = "residual",
    ) -> dict[str, object]:
        """Discover sparse unconstrained residual gene programs orthogonal to annotated programs.

        Freezes the trained annotated decoder ``W_ann`` and factorises the
        orthogonal residual ``R_perp = (X_scaled - b_ann - Z_ann W_ann^T)(I - Q Q^T)``
        into ``r`` L1-sparse residual programs whose gene weights satisfy
        ``W_ann^T W_res = 0`` identically. Because of exact subspace orthogonality:

        * Annotated program activities and velocities are completely untouched
          (zero variance theft or velocity leakage).
        * Primal pseudoinverse velocities ``V_res`` project directly from total
          scaled gene velocity onto ``W_res`` in the matching latent units of
          ``Z_res`` (which is variance-matched to ``Z_ann`` during optimisation).
        * Residual programs can still share genes among themselves (soft
          decorrelation on cell activities ``Z_res`` rather than hard PCA
          orthogonality between residual gene weights).

        Parameters
        ----------
        n_residual
            Number of residual programs, or ``'auto'`` (default) to select ``r``
            automatically via two-step Horn's parallel analysis: candidate
            right singular vectors are first proposed on the centered smoothed
            residual ``R_perp`` (exceeding ``1.05 * sigma_null`` and explaining
            at least ``min_var_fraction`` of variance, capped at
            ``max_residual``) and then verified by projecting the unsmoothed
            raw orthogonal residual onto each candidate vector against
            ``1.05 * sigma_null_raw`` when unsmoothed count layers are present.
        max_residual
            Upper bound on ``r`` when ``n_residual='auto'`` (default ``12``).
        min_var_fraction
            Minimum fraction of orthogonal residual variance required per
            component when ``n_residual='auto'`` (default ``0.01``).
        l1
            L1 sparsity penalty on residual decoder weights ``W_res``.
        decorr
            Soft off-diagonal covariance penalty encouraging distinct residual
            cell activities ``Z_res``.
        steps, lr
            Adam optimisation steps and learning rate for Stage-2 factorisation.
        ridge
            Ridge regularisation for primal pseudoinverse velocity projection
            (defaults to the model's ``projection_ridge``).
        seed
            Random seed for parallel analysis and Stage-2 optimisation (defaults
            to the model's seed).
        annotate
            If ``True`` (default), store residual activities, velocities,
            loadings and metadata non-destructively in ``self.adata`` under
            ``obsm['X_pathvelo_residual']``, ``obsm['velocity_gp_residual']``,
            ``obsm['X_pathvelo_full']``, ``obsm['velocity_gp_full']``,
            ``varm['residual_loadings']`` and ``uns['residual_programs']``.
        key_prefix
            Prefix used for discovered program names (default ``'residual'`` ->
            ``residual_0``, ``residual_1``, ...).

        Returns
        -------
        Dictionary with ``names``, ``latent``, ``velocity_gp``, ``loadings``,
        ``r2_before``, ``r2_after``, ``max_orth_err``, ``variance_explained``,
        ``velocity_coherence``, ``n_residual`` and ``sigma_null``.
        """
        self._check_fitted()
        if self._is_reference_only:
            raise RuntimeError(
                "Cannot call fit_residual_programs() on a reference-only checkpoint loaded "
                "without AnnData; call map_query(query_adata) or PathVelo.load(path, adata)."
            )
        if isinstance(n_residual, str):
            if n_residual != "auto":
                raise ValueError("n_residual must be a non-negative integer or 'auto'.")
            auto_mode = True
            if max_residual < 1:
                raise ValueError("max_residual must be at least 1.")
        else:
            auto_mode = False
            if int(n_residual) < 0:
                raise ValueError("n_residual must be non-negative.")

        run_seed = int(self._hparams["seed"] if seed is None else seed)
        ridge_val = float(self.module.projection_ridge if ridge is None else ridge)
        if ridge_val <= 0:
            raise ValueError("ridge must be strictly positive.")

        # Reuse annotations only if they match this model's current weights (n_samples=0).
        has_vel = self._has_velocity
        fp_ok = (
            self.adata.uns.get("_pathvelo_annot_fp") == self._weights_fingerprint()
            and "X_pathvelo" in self.adata.obsm
        )
        have_annotated = fp_ok and (
            not has_vel
            or (
                "velocity_gp" in self.adata.obsm
                and "velocity" in self.adata.layers
                and (self.module.mode == "labeling" or "velocity_u" in self.adata.layers)
            )
        )
        v_ann: np.ndarray | None = None
        v_s: np.ndarray | None = None
        v_u: np.ndarray | None = None
        if have_annotated:
            z_ann = np.asarray(self.adata.obsm["X_pathvelo"], dtype=np.float32)
            if has_vel:
                v_ann = np.asarray(self.adata.obsm["velocity_gp"], dtype=np.float32)
                v_s = to_dense(self.adata.layers["velocity"])
                v_u = (
                    None
                    if self.module.mode == "labeling"
                    else to_dense(self.adata.layers["velocity_u"])
                )
        else:
            out = self.get_outputs()
            z_ann = np.asarray(out.pop("latent"), dtype=np.float32)
            if has_vel:
                v_ann = np.asarray(out.pop("velocity_gp"), dtype=np.float32)
                v_s = np.asarray(out.pop("velocity"), dtype=np.float32)
                v_u = (
                    None
                    if self.module.mode == "labeling"
                    else np.asarray(out.pop("velocity_u"), dtype=np.float32)
                )
            del out

        u, s, _ = self._arrays(self.adata)
        rb_codes = self._batch_codes(self.adata)
        qb_codes = self._query_batch_codes(self.adata)
        delta_ref_t = self.module.centered_batch_bias()
        delta_ref = (
            None if delta_ref_t is None else delta_ref_t.detach().cpu().numpy().astype(np.float32)
        )
        delta_q_t = self.module.effective_query_bias()
        delta_q = None if delta_q_t is None else delta_q_t.detach().cpu().numpy().astype(np.float32)
        gscale = self.gene_scale.astype(np.float32)
        w_ann = self.module.decoder.weight.detach().cpu().numpy().astype(np.float32)
        b_ann = self.module.decoder.linear.bias.detach().cpu().numpy().astype(np.float32)
        n_cells, n_genes_full = s.shape

        # On mapped queries with missing reference genes, run residual discovery strictly on
        # observed genes so imputed neutral fills never inject fake variance, then scatter
        # loadings back to (G_ref, r) with exact zeros on missing genes (W_ann^T W_res = 0).
        obs_idx: np.ndarray | None = None
        if (
            self._is_mapped_query
            and self._query_obs_mask is not None
            and not bool(self._query_obs_mask.all())
        ):
            obs_idx = np.flatnonzero(self._query_obs_mask)
            s = s[:, obs_idx]
            gscale = gscale[obs_idx]
            w_ann = w_ann[obs_idx]
            b_ann = b_ann[obs_idx]
            if delta_ref is not None:
                delta_ref = delta_ref[:, obs_idx]
            if delta_q is not None:
                delta_q = delta_q[:, obs_idx]
        n_genes = s.shape[1]
        chunk = 16384

        # Build (batch-adjusted) scaled expression in a single working buffer and record variance.
        buf = np.empty((n_cells, n_genes), dtype=np.float32)
        x_sum = np.zeros(n_genes, dtype=np.float64)
        x_sq = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = (
                s[start:stop]
                if self.module.mode in ("labeling", "static")
                else (u[start:stop] + s[start:stop])
            )
            blk = blk / gscale[None, :]
            blk = _subtract_batch_offset(
                blk, slice(start, stop), delta_ref, rb_codes, delta_q, qb_codes
            )
            buf[start:stop] = blk
            b64 = blk.astype(np.float64)
            x_sum += b64.sum(axis=0)
            x_sq += (b64**2).sum(axis=0)
        x_mean = x_sum / float(n_cells)
        x_var_raw = np.maximum(x_sq / float(n_cells) - x_mean**2, 0.0)
        x_var = np.maximum(x_var_raw, 1e-12)
        tot_x_ss = max(float(x_var_raw.mean()), 1e-12)

        # Orthonormal basis Q for col(W_ann) via SVD
        u_q, s_q, _ = np.linalg.svd(w_ann, full_matrices=False)
        tol_q = 1e-6 * max(float(s_q[0]), 1.0) if len(s_q) else 0.0
        q_basis = u_q[:, s_q > tol_q].astype(np.float32)
        max_orth_rank = max(min(n_cells - 1, n_genes - q_basis.shape[1]), 0)

        # Partition train/validation cells BEFORE computing column means, Gram SVD,
        # and Horn parallel analysis so held-out validation cells never influence
        # rank selection, centering, or SVD initialization.
        use_val_split = n_cells >= 50 and n_genes >= 4
        if use_val_split:
            perm_cells = np.random.default_rng(run_seed + 31).permutation(n_cells)
            n_val = max(10, int(0.2 * n_cells))
            val_idx = np.sort(perm_cells[:n_val])
            train_idx = np.sort(perm_cells[n_val:])
        else:
            val_idx = np.empty(0, dtype=np.int64)
            train_idx = np.arange(n_cells, dtype=np.int64)
        n_train = len(train_idx)

        # Mutate buf in-place: X_scaled -> residual R -> orthogonal residual R_perp,
        # recording full-dataset r2_before and training-only column means of R_perp.
        mse_before = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = buf[start:stop]
            blk -= b_ann[None, :]
            blk -= z_ann[start:stop] @ w_ann.T
            mse_before += (blk.astype(np.float64) ** 2).sum(axis=0)
            if q_basis.shape[1] > 0:
                blk -= (blk @ q_basis) @ q_basis.T
        r2_before = float(np.median(1.0 - (mse_before / float(n_cells)) / x_var))

        r_sum_tr = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_train, chunk):
            idx_c = train_idx[start : start + chunk]
            r_sum_tr += buf[idx_c].astype(np.float64).sum(axis=0)
        r_mean = (r_sum_tr / float(n_train)).astype(np.float32)

        # Center R_perp in-place using training mean and accumulate training-only Gram matrix.
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            buf[start:stop] -= r_mean[None, :]
        gram_r = np.zeros((n_genes, n_genes), dtype=np.float64)
        for start in range(0, n_train, chunk):
            idx_c = train_idx[start : start + chunk]
            b64 = buf[idx_c].astype(np.float64)
            gram_r += b64.T @ b64
        r_perp = buf

        eigvals, eigvecs = np.linalg.eigh(gram_r)
        eigvals = np.maximum(eigvals[::-1], 0.0)
        s_vals = np.sqrt(eigvals)
        v_right = eigvecs[:, ::-1].astype(np.float32)

        def _horn_sigma_null(mat: np.ndarray, rng_h: np.random.Generator) -> float:
            r_perm = rng_h.permuted(mat, axis=0).astype(np.float32, copy=False)
            vec = rng_h.standard_normal(mat.shape[1]).astype(np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-8)
            for _ in range(20):
                u_tmp = r_perm @ vec
                vec = r_perm.T @ u_tmp
                norm_v = float(np.linalg.norm(vec))
                if norm_v < 1e-12:
                    break
                vec /= norm_v
            return float(np.linalg.norm(r_perm @ vec))

        sigma_null = float("nan")
        if auto_mode:
            rng = np.random.default_rng(run_seed)
            if n_train > 8192:
                sub_idx = np.sort(rng.choice(train_idx, size=8192, replace=False))
                r_sub = r_perp[sub_idx]
                c_sub = r_sub.astype(np.float64).T @ r_sub.astype(np.float64)
                ev_sub = np.maximum(np.linalg.eigvalsh(c_sub)[::-1], 0.0)
                s_check = np.sqrt(ev_sub)
            else:
                sub_idx = train_idx
                r_sub = r_perp[train_idx] if use_val_split else r_perp
                s_check = s_vals
            sigma_null_sm = _horn_sigma_null(r_sub, rng)
            tot_var_sub = max(float((s_check**2).sum()), 1e-12)
            var_shares = (s_check**2) / tot_var_sub
            keep = (s_check > 1.05 * sigma_null_sm) & (var_shares >= float(min_var_fraction))
            cand = min(int(keep.sum()), int(max_residual), max_orth_rank)
            sigma_null = sigma_null_sm

            # When unsmoothed raw count layers are present (kinetic modes), verify each
            # candidate factor against Horn's parallel analysis on the unsmoothed orthogonal
            # residual so kNN-graph smoothing noise never passes as biological structure.
            have_raw = False
            if self.module.mode != "static":
                raw_first, raw_second = self._raw_layer_names()
                have_raw = (
                    cand > 0
                    and raw_second in self.adata.layers
                    and raw_second != self._hparams["spliced_layer"]
                    and (
                        self.module.mode == "labeling"
                        or (
                            raw_first in self.adata.layers
                            and raw_first != self._hparams["unspliced_layer"]
                        )
                    )
                )
            if have_raw:
                rows_raw = slice(None) if (not use_val_split and n_train <= 8192) else sub_idx
                s_raw_sub = to_dense(self.adata.layers[raw_second][rows_raw], dtype=np.float32)
                if self.module.mode == "labeling":
                    x_raw_sub = s_raw_sub / gscale[None, :]
                else:
                    u_raw_sub = to_dense(self.adata.layers[raw_first][rows_raw], dtype=np.float32)
                    x_raw_sub = (u_raw_sub + s_raw_sub) / gscale[None, :]
                if q_basis.shape[1] > 0:
                    x_raw_sub = x_raw_sub - (x_raw_sub @ q_basis) @ q_basis.T
                x_raw_sub = x_raw_sub - x_raw_sub.mean(axis=0, keepdims=True)
                sigma_null_raw = _horn_sigma_null(x_raw_sub, rng)
                cand_proj = np.linalg.norm(x_raw_sub @ v_right[:, :cand], axis=0)
                sigma_null = sigma_null_raw
                passed_idx = np.flatnonzero(cand_proj > 1.05 * sigma_null_raw)
                r = int(len(passed_idx))
            else:
                r = cand
                passed_idx = np.arange(r, dtype=np.int64)
        else:
            r = min(int(n_residual), max_orth_rank)
            passed_idx = np.arange(r, dtype=np.int64)

        if r == 0:
            empty_z = np.zeros((n_cells, 0), dtype=np.float32)
            empty_w = np.zeros((n_genes_full, 0), dtype=np.float32)
            result: dict[str, object] = {
                "names": [],
                "latent": empty_z,
                "velocity_gp": empty_z.copy() if has_vel else None,
                "loadings": empty_w,
                "r2_before": r2_before,
                "r2_after": r2_before,
                "r2_val_before": r2_before,
                "r2_val_after": r2_before,
                "max_orth_err": 0.0,
                "variance_explained": np.zeros(0, dtype=np.float32),
                "velocity_coherence": np.zeros(0, dtype=np.float32) if has_vel else None,
                "n_residual": 0,
                "n_residual_mode": "auto" if auto_mode else "fixed",
                "sigma_null": None if np.isnan(sigma_null) else sigma_null,
            }
            self.residual_ = result
            if annotate:
                self._store_residual(result, z_ann, v_ann)
            return result

        r_train = r_perp[train_idx] if use_val_split else r_perp

        # Deterministic SVD initialisation from the exact passing candidate vectors
        v_r = v_right[:, passed_idx]
        s_r = np.maximum(s_vals[passed_idx].astype(np.float32), 1e-6)
        u_r = ((r_train @ v_r) / s_r[None, :]).astype(np.float32)
        target_std = max(float(np.median(np.std(z_ann, axis=0))), 0.25)
        u_mean = u_r.mean(axis=0, keepdims=True)
        u_std = np.maximum(u_r.std(axis=0, keepdims=True), 1e-6)
        z0 = ((u_r - u_mean) / u_std * target_std).astype(np.float32)
        w0 = (v_r * (s_r * u_std.ravel() / target_std)[None, :]).astype(np.float32)

        dev = self.device
        q_t = torch.from_numpy(q_basis).to(dev)
        eye_r = torch.eye(r, device=dev)
        torch.manual_seed(run_seed)
        z_p = torch.nn.Parameter(torch.from_numpy(z0).to(dev))
        w_p = torch.nn.Parameter(torch.from_numpy(w0).to(dev))
        opt = torch.optim.Adam([z_p, w_p], lr=lr)

        use_minibatch = n_train > 25000
        if not use_minibatch:
            r_t = torch.from_numpy(r_train).to(dev)
        else:
            r_cpu = torch.from_numpy(r_train)
            mb_rng = np.random.default_rng(run_seed + 17)
            mb_size = 8192

        for _ in range(int(steps)):
            opt.zero_grad()
            z_c = z_p - z_p.mean(dim=0, keepdim=True)
            z_unit = z_c / z_c.std(dim=0, keepdim=True).clamp_min(1e-5)
            z_eff = z_unit * target_std
            w_orth = w_p - q_t @ (q_t.T @ w_p) if q_t.shape[1] > 0 else w_p

            if not use_minibatch:
                mse = torch.nn.functional.mse_loss(z_eff @ w_orth.T, r_t)
                cov = (z_unit.T @ z_unit) / float(n_train)
            else:
                idx_np = mb_rng.integers(0, n_train, size=mb_size)
                idx_t = torch.from_numpy(idx_np).to(dev)
                r_mb = r_cpu[idx_np].to(dev)
                mse = torch.nn.functional.mse_loss(z_eff[idx_t] @ w_orth.T, r_mb)
                z_mb = z_unit[idx_t]
                cov = (z_mb.T @ z_mb) / float(mb_size)

            l1_pen = w_orth.abs().mean()
            dec_pen = ((cov - eye_r) ** 2).mean()
            loss = mse + float(l1) * l1_pen + float(decorr) * dec_pen
            loss.backward()
            opt.step()

        with torch.no_grad():
            z_c = z_p - z_p.mean(dim=0, keepdim=True)
            z_unit = z_c / z_c.std(dim=0, keepdim=True).clamp_min(1e-5)
            z_train_np = (z_unit * target_std).cpu().numpy().astype(np.float32)
            w_res = (
                (w_p - q_t @ (q_t.T @ w_p) if q_t.shape[1] > 0 else w_p)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        if use_val_split:
            z_res = np.empty((n_cells, r), dtype=np.float32)
            z_res[train_idx] = z_train_np
            w_proj = (
                w_res @ np.linalg.inv(w_res.T @ w_res + 1e-3 * np.eye(r, dtype=np.float32))
            ).astype(np.float32)
            z_res[val_idx] = r_perp[val_idx] @ w_proj
            # Preserve exact target_std across all cells and inverse-scale w_res so
            # z_res @ w_res.T and W_ann^T W_res = 0 remain unchanged.
            z_res = z_res - z_res.mean(axis=0, keepdims=True)
            cur_std = np.maximum(z_res.std(axis=0, keepdims=True), 1e-6)
            scale_adj = target_std / cur_std
            z_res = (z_res * scale_adj).astype(np.float32)
            w_res = (w_res / scale_adj).astype(np.float32)
        else:
            z_res = z_train_np

        # Sort by explained variance (largest first) & enforce deterministic positive sign
        var_exp = np.array(
            [
                float(np.mean(z_res[:, k] ** 2) * np.mean(w_res[:, k] ** 2) / tot_x_ss)
                for k in range(r)
            ],
            dtype=np.float32,
        )
        order = np.argsort(-var_exp)
        z_res = z_res[:, order]
        w_res = w_res[:, order]
        var_exp = var_exp[order]

        top_k_sign = min(20, n_genes)
        for k in range(r):
            top_idx = np.argsort(-np.abs(w_res[:, k]))[:top_k_sign]
            if float(w_res[top_idx, k].sum()) < 0:
                w_res[:, k] *= -1.0
                z_res[:, k] *= -1.0

        # Primal pseudoinverse velocity on W_res (chunked, kinetic modes with fitted velocity)
        v_res: np.ndarray | None = None
        if has_vel:
            assert v_s is not None
            gram_w = w_res.T @ w_res + ridge_val * np.eye(r, dtype=np.float32)
            w_pinv = (w_res @ np.linalg.inv(gram_w)).astype(np.float32)
            v_res = np.empty((n_cells, r), dtype=np.float32)
            for start in range(0, n_cells, chunk):
                stop = min(start + chunk, n_cells)
                vt = v_s[start:stop] if v_u is None else (v_u[start:stop] + v_s[start:stop])
                v_res[start:stop] = (vt / gscale[None, :]) @ w_pinv

        # Median gene R^2 after Stage 2 (chunked directly from u, s — zero extra (N, G) copy)
        mse_after = np.zeros(n_genes, dtype=np.float64)
        for start in range(0, n_cells, chunk):
            stop = min(start + chunk, n_cells)
            blk = (
                s[start:stop]
                if self.module.mode in ("labeling", "static")
                else (u[start:stop] + s[start:stop])
            )
            x_sc = blk / gscale[None, :]
            x_sc = _subtract_batch_offset(
                x_sc, slice(start, stop), delta_ref, rb_codes, delta_q, qb_codes
            )
            err = x_sc - b_ann[None, :] - z_ann[start:stop] @ w_ann.T - z_res[start:stop] @ w_res.T
            mse_after += (err.astype(np.float64) ** 2).sum(axis=0)
        mse_after /= float(n_cells)
        r2_after = float(np.median(1.0 - mse_after / x_var))

        # Out-of-sample 2-fold gene-masked bi-CV R^2 on held-out validation cells
        # (uses raw un-orthogonalized r_val_full - r_mean per gene half so (I - Q Q^T)
        # cannot couple g_a and g_b across the gene split, and scores strictly the
        # returned loadings W_res without adding an unreturned bias offset).
        r2_val_before: float | None = None
        r2_val_after: float | None = None
        if use_val_split:
            blk_val = (
                s[val_idx]
                if self.module.mode in ("labeling", "static")
                else (u[val_idx] + s[val_idx])
            ) / gscale[None, :]
            blk_val = _subtract_batch_offset(
                blk_val, val_idx, delta_ref, rb_codes, delta_q, qb_codes
            )
            xv_val = np.maximum(blk_val.astype(np.float64).var(axis=0), 1e-12)
            r_val_full = blk_val - b_ann[None, :] - z_ann[val_idx] @ w_ann.T
            r2_val_before = float(
                np.median(1.0 - (r_val_full.astype(np.float64) ** 2).mean(axis=0) / xv_val)
            )
            r_val_centered = r_val_full - r_mean[None, :]
            g_a = np.arange(0, n_genes, 2)
            g_b = np.arange(1, n_genes, 2)
            w_a, w_b = w_res[g_a], w_res[g_b]
            reg_cv = 1e-2 * np.eye(r, dtype=np.float32)
            z_from_a = r_val_centered[:, g_a] @ (w_a @ np.linalg.inv(w_a.T @ w_a + reg_cv))
            z_from_b = r_val_centered[:, g_b] @ (w_b @ np.linalg.inv(w_b.T @ w_b + reg_cv))
            r_hat_val = np.empty_like(r_val_full)
            r_hat_val[:, g_b] = z_from_a @ w_b.T
            r_hat_val[:, g_a] = z_from_b @ w_a.T
            mse_val_after = ((r_val_full - r_hat_val).astype(np.float64) ** 2).mean(axis=0)
            r2_val_after = float(np.median(1.0 - mse_val_after / xv_val))

        max_orth_err = float(np.max(np.abs(w_ann.T @ w_res))) if w_ann.size > 0 else 0.0
        if obs_idx is not None:
            w_res_full = np.zeros((n_genes_full, r), dtype=np.float32)
            w_res_full[obs_idx] = w_res
            w_res = w_res_full

        # Per-factor spatial velocity coherence on kNN graph (kinetic modes only)
        vel_coh: np.ndarray | None = None
        if has_vel and v_res is not None and self._hparams["neighbors_key"] in self.adata.obsm:
            knn = np.asarray(self.adata.obsm[self._hparams["neighbors_key"]], dtype=np.int64)
            vel_coh = np.zeros(r, dtype=np.float32)
            for k in range(r):
                vk = v_res[:, k].astype(np.float64)
                v_nb = vk[knn].mean(axis=1)
                if vk.std() > 1e-12 and v_nb.std() > 1e-12:
                    vel_coh[k] = float(np.corrcoef(vk, v_nb)[0, 1])

        names = [f"{key_prefix}_{k}" for k in range(r)]
        result = {
            "names": names,
            "latent": z_res,
            "velocity_gp": v_res,
            "loadings": w_res,
            "r2_before": r2_before,
            "r2_after": r2_after,
            "r2_val_before": r2_val_before,
            "r2_val_after": r2_val_after,
            "max_orth_err": max_orth_err,
            "variance_explained": var_exp,
            "velocity_coherence": vel_coh,
            "n_residual": r,
            "n_residual_mode": "auto" if auto_mode else "fixed",
            "sigma_null": None if np.isnan(sigma_null) else sigma_null,
        }
        self.residual_ = result
        if annotate:
            self._store_residual(result, z_ann, v_ann)
        return result

    def _store_residual(
        self, result: dict[str, object], z_ann: np.ndarray, v_ann: np.ndarray | None
    ) -> None:
        z_res = np.asarray(result["latent"], dtype=np.float32)
        w_res = np.asarray(result["loadings"], dtype=np.float32)
        self.adata.obsm["X_pathvelo_residual"] = z_res
        self.adata.obsm["X_pathvelo_full"] = np.concatenate([z_ann, z_res], axis=1)
        if result.get("velocity_gp") is not None and v_ann is not None:
            v_res = np.asarray(result["velocity_gp"], dtype=np.float32)
            self.adata.obsm["velocity_gp_residual"] = v_res
            self.adata.obsm["velocity_gp_full"] = np.concatenate([v_ann, v_res], axis=1)
        if list(self.adata.var_names) == self.var_names:
            self.adata.varm["residual_loadings"] = w_res
        else:
            q_map = {str(g): i for i, g in enumerate(self.adata.var_names)}
            w_adata = np.zeros((self.adata.n_vars, w_res.shape[1]), dtype=np.float32)
            for j, g in enumerate(self.var_names):
                if (pos := q_map.get(g)) is not None:
                    w_adata[pos] = w_res[j]
            self.adata.varm["residual_loadings"] = w_adata
        vel_coh = result.get("velocity_coherence")
        self.adata.uns["residual_programs"] = {
            "names": list(result["names"]),
            "n_residual": int(result["n_residual"]),
            "n_residual_mode": str(result["n_residual_mode"]),
            "r2_before": float(result["r2_before"]),
            "r2_after": float(result["r2_after"]),
            "r2_val_before": result.get("r2_val_before"),
            "r2_val_after": result.get("r2_val_after"),
            "max_orth_err": float(result["max_orth_err"]),
            "variance_explained": np.asarray(
                result["variance_explained"], dtype=np.float32
            ).tolist(),
            "velocity_coherence": (
                None if vel_coh is None else np.asarray(vel_coh, dtype=np.float32).tolist()
            ),
            "sigma_null": result["sigma_null"],
        }

    def residual_weights(self) -> pd.DataFrame:
        """Residual decoder weights as a gene x residual-program table."""
        if self.residual_ is None:
            raise RuntimeError("Call fit_residual_programs() before accessing residual weights.")
        return pd.DataFrame(
            self.residual_["loadings"],
            index=self.var_names,
            columns=self.residual_["names"],
        )

    def residual_summary(self, n_top_genes: int = 8) -> pd.DataFrame:
        """Summary table of discovered orthogonal residual gene programs."""
        if self.residual_ is None:
            raise RuntimeError("Call fit_residual_programs() before calling residual_summary().")
        names: list[str] = list(self.residual_["names"])
        w_res = np.asarray(self.residual_["loadings"], dtype=np.float32)
        var_exp = np.asarray(self.residual_["variance_explained"], dtype=np.float32)
        raw_vel_coh = self.residual_.get("velocity_coherence")
        vel_coh = None if raw_vel_coh is None else np.asarray(raw_vel_coh, dtype=np.float32)
        rows = []
        top_n = min(int(n_top_genes), len(self.var_names))
        for k, name in enumerate(names):
            wk = w_res[:, k]
            pos_idx = [i for i in np.argsort(-wk)[:top_n] if wk[i] > 0]
            neg_idx = [i for i in np.argsort(wk)[:top_n] if wk[i] < 0]
            row: dict[str, object] = {
                "program": name,
                "variance_explained": float(var_exp[k]),
            }
            if vel_coh is not None:
                row["velocity_coherence"] = float(vel_coh[k])
            row["top_pos_genes"] = ", ".join(self.var_names[i] for i in pos_idx)
            row["top_neg_genes"] = ", ".join(self.var_names[i] for i in neg_idx)
            rows.append(row)
        cols = ["variance_explained"]
        if vel_coh is not None:
            cols.append("velocity_coherence")
        cols += ["top_pos_genes", "top_neg_genes"]
        return pd.DataFrame(rows).set_index("program") if rows else pd.DataFrame(columns=cols)

    # ------------------------------------------------------------- analyses

    def program_contributions(
        self, program: str, *, groupby: str | None = None, group: str | None = None
    ) -> pd.DataFrame:
        """Which genes account for the velocity of a gene program.

        Program velocity is decomposed exactly into one term per gene using the
        active ``program_projection``:

        * ``'pinv'`` (default): primal ridge pseudoinverse weight
          ``(W (W^T W + ridge * I)^{-1})_{g, p}`` times scaled total velocity.
          When programs overlap, genes in overlapping programs can carry
          non-zero deconvolution weights (marked with ``member=False``).
        * ``'jvp'``: local encoder Jacobian ``d z_p / d x_g`` times scaled
          total velocity, averaged across cells.
        * ``'dual'``: decoder weight ``W_{g, p}`` times scaled total velocity
          (member genes only).

        In every mode the ``contribution`` column sums exactly to the mean
        program velocity of the selected cells. These are contributions, not
        causes.

        Parameters
        ----------
        program
            Name of the program.
        groupby, group
            Average over cells with ``adata.obs[groupby] == group`` only; by
            default over all cells.

        Returns
        -------
        DataFrame indexed by gene with ``weight``, mean scaled ``velocity``,
        mean ``contribution``, boolean ``member`` (whether the gene belongs to
        ``program`` in the mask) and ``share`` of the summed absolute
        contributions, largest first.
        """
        self._check_velocity("program_contributions")
        cells = self._select_cells(groupby, group)
        column = positions(self.program_names, program, "programs")[0]
        out = self._run(cells)
        velocity = (out["velocity_u"] + out["velocity"]) / self.gene_scale
        is_member = self.module.decoder.mask[:, column].cpu().numpy() > 0

        if self.module.program_projection == "jvp":
            u_np, s_np, _ = self._arrays(self.adata)
            tot_np = u_np[cells] + s_np[cells] if self.module.mode == "splicing" else s_np[cells]
            n_sel = tot_np.shape[0]
            grad_sum = np.zeros(tot_np.shape[1], dtype=np.float64)
            contrib_sum = np.zeros(tot_np.shape[1], dtype=np.float64)
            jvp_chunk = 4096
            with torch.enable_grad():
                for start in range(0, n_sel, jvp_chunk):
                    stop = min(start + jvp_chunk, n_sel)
                    x_sc = torch.from_numpy(
                        (tot_np[start:stop] / self.gene_scale).astype(np.float32)
                    ).to(self.device)
                    x_sc.requires_grad_(True)
                    z_col = self.module.encoder(x_sc)[0][:, column].sum()
                    grad_b = torch.autograd.grad(z_col, x_sc)[0].detach().cpu().numpy()
                    grad_sum += grad_b.sum(axis=0)
                    contrib_sum += (velocity[start:stop] * grad_b).sum(axis=0)
            weight = (grad_sum / max(n_sel, 1)).astype(np.float32)
            contribution = (contrib_sum / max(n_sel, 1)).astype(np.float32)
            included = is_member | (np.abs(weight) > 1e-8) | (np.abs(contribution) > 1e-8)
        else:
            weight = self.module.program_projection_matrix()[:, column].detach().cpu().numpy()
            contribution = (velocity * weight).mean(0)
            included = is_member | (np.abs(weight) > 1e-8)

        table = pd.DataFrame(
            {
                "weight": weight[included],
                "velocity": velocity.mean(0)[included],
                "contribution": contribution[included],
                "member": is_member[included],
            },
            index=pd.Index(np.asarray(self.var_names)[included], name="gene"),
        )
        table["share"] = table["contribution"].abs() / max(table["contribution"].abs().sum(), 1e-12)
        return table.sort_values("share", ascending=False)

    def perturb_genes(
        self,
        genes: Sequence[str] | str,
        value: float = 0.0,
        *,
        groupby: str | None = None,
        group: str | None = None,
        unspliced: bool = True,
        spliced: bool = True,
    ) -> PerturbationResult:
        """Set the abundance of some genes to ``value`` and recompute velocities.

        .. deprecated:: 0.19.0
            ``perturb_genes()`` is deprecated and will be removed in a future
            release. Overriding single-gene abundances produces instantaneous
            spliced-velocity shifts without transcription-rate feedback or
            causal regulatory structure. For exploratory associative
            latent-clamp sensitivity analysis, use ``perturb_programs()``.
        """
        self._check_velocity("perturb_genes")
        warnings.warn(
            "PathVelo.perturb_genes() is deprecated and will be removed in a future release "
            "(instantaneous gene overrides lack transcription-rate feedback and causal "
            "regulatory structure). Use perturb_programs() for exploratory associative "
            "latent-clamp sensitivity analysis.",
            DeprecationWarning,
            stacklevel=2,
        )
        cells = self._select_cells(groupby, group)
        columns = positions(self.var_names, genes, "genes")
        if self.module.mode == "labeling" and unspliced and not spliced:
            warnings.warn(
                "In mode='labeling', total RNA (spliced=True) drives both latent state and "
                "kinetics; setting spliced=False leaves predicted velocities unchanged.",
                UserWarning,
                stacklevel=2,
            )

        def edit(u: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            if unspliced:
                u[:, columns] = value
            if spliced:
                s[:, columns] = value
            return u, s

        return self._compare(cells, self._run(cells), self._run(cells, edit_inputs=edit))

    def perturb_programs(
        self,
        programs: Sequence[str] | str,
        value: float | None = None,
        *,
        mode: str | None = None,
        quantile: float = 0.01,
        groupby: str | None = None,
        group: str | None = None,
    ) -> PerturbationResult:
        """Exploratory associative latent-clamp sensitivity analysis on gene programs.

        Clamps one or more latent program activities and recomputes velocities
        from the frozen observational rate decoder. Because PathVelo is trained
        on observational scRNA-seq without interventional Perturb-seq labels or
        directed regulatory networks, outputs measure manifold-learned
        covariation rather than causal knockout effects.

        Because ``Convex1S`` VAE latents are roughly zero-centered, setting a
        program to ``0.0`` pulls active cells to the population mean while
        inadvertently activating negative-activity cells. By default
        (``value=None``), ``mode='clamp_low'`` clamps each program downward to
        its dataset ``quantile`` floor (default 1st percentile), leaving
        already-inactive cells untouched.

        Parameters
        ----------
        programs
            Program name or sequence of program names to perturb.
        value
            Explicit target or shift value. When ``value`` is given and
            ``mode`` is ``None``, ``mode`` defaults to ``'set'`` for backward
            compatibility; when ``value`` is ``None``, ``mode`` defaults to
            ``'clamp_low'`` using ``quantile``.
        mode
            One of ``'clamp_low'`` (in-silico knock-out floor),
            ``'clamp_high'`` (overexpression ceiling), ``'set'`` (exact
            override), or ``'shift'`` (additive delta ``latent + value``).
        quantile
            Dataset quantile in ``(0, 0.5)`` used to compute the floor/ceiling
            for ``'clamp_low'`` / ``'clamp_high'`` when ``value`` is ``None``.
        groupby, group
            Optional cell subset to evaluate.

        Notes
        -----
        The edit is made directly in latent space while observed abundances
        entering the kinetic equations remain untouched. Because transcription
        rate ``alpha(z)`` enters unspliced velocity ``du/dt`` rather than
        instantaneous ``ds/dt``, inspect ``result.after['velocity_gp']`` or
        ``result.after['velocity_total']`` (``du/dt + ds/dt``) when evaluating
        transcription-factor or pathway knock-outs.
        """
        self._check_velocity("perturb_programs")
        resolved_mode = mode if mode is not None else ("clamp_low" if value is None else "set")
        if resolved_mode not in ("clamp_low", "clamp_high", "set", "shift"):
            raise ValueError("mode must be 'clamp_low', 'clamp_high', 'set', or 'shift'.")
        if not (0.0 < quantile < 0.5):
            raise ValueError("quantile must lie in (0, 0.5).")
        if resolved_mode in ("set", "shift") and value is None:
            raise ValueError(f"mode={resolved_mode!r} requires an explicit `value`.")

        cells = self._select_cells(groupby, group)
        columns = positions(self.program_names, programs, "programs")
        before = self._run(cells)

        if value is None:
            # Compute quantile reference across the full dataset so subset KOs use the true floor.
            ref_latent = (
                before["latent"]
                if groupby is None
                else self._encode_mean(np.arange(self.adata.n_obs))
            )
            q = quantile if resolved_mode == "clamp_low" else 1.0 - quantile
            target_np = np.quantile(ref_latent[:, columns], q, axis=0).astype(np.float32)
            target = torch.from_numpy(target_np).to(self.device)
        else:
            target = torch.full(
                (len(columns),), float(value), dtype=torch.float32, device=self.device
            )

        def edit(latent: torch.Tensor) -> torch.Tensor:
            if resolved_mode == "clamp_low":
                latent[:, columns] = torch.minimum(latent[:, columns], target)
            elif resolved_mode == "clamp_high":
                latent[:, columns] = torch.maximum(latent[:, columns], target)
            elif resolved_mode == "shift":
                latent[:, columns] = latent[:, columns] + target
            else:
                latent[:, columns] = target
            return latent

        return self._compare(cells, before, self._run(cells, edit_latent=edit))

    @torch.no_grad()
    def velocity_uncertainty(
        self,
        *,
        n_samples: int = 50,
        space: str = "gene",
        seed: int = 0,
        batch_size: int = 256,
        key_added: str | None = "velocity_uncertainty",
    ) -> pd.DataFrame:
        """Intrinsic uncertainty of the velocity direction of every cell.

        Draws ``n_samples`` latent states from each cell's posterior, computes
        the velocity for each and measures how well the samples agree in
        direction with their mean, following the intrinsic uncertainty of
        veloVI (Gayoso et al., 2024).
        """
        self._check_velocity("velocity_uncertainty")
        if space not in ("gene", "program"):
            raise ValueError("space must be 'gene' or 'program'.")
        output = "velocity" if space == "gene" else "velocity_gp"
        generator = torch.Generator(device=self.device).manual_seed(seed)

        cosines = []
        for u, s, cluster, batch, q_batch in self._batches(batch_size=batch_size):
            mean, logvar = self.module.encode(u, s, batch=batch, query_batch=q_batch)
            samples = torch.stack(
                [
                    self._decode(
                        u,
                        s,
                        self.module.sample(mean, logvar, generator),
                        cluster,
                        batch=batch,
                        query_batch=q_batch,
                    )[output]
                    for _ in range(n_samples)
                ]
            )  # (n_samples, batch, features)
            samples = samples - samples.mean(-1, keepdim=True)
            reference = samples.mean(0, keepdim=True)
            cosines.append(torch.cosine_similarity(samples, reference, dim=-1).T.cpu())
        cosine = torch.cat(cosines).clamp(-1, 1).numpy()  # (n_cells, n_samples)

        table = pd.DataFrame(
            {
                "cosine_mean": cosine.mean(1),
                "cosine_variance": cosine.var(1),
                "angle_variance": np.arccos(cosine).var(1),
            },
            index=self.adata.obs_names,
        )
        if key_added is not None:
            self.adata.obs[key_added] = table["cosine_variance"].to_numpy()
        return table

    def diagnostics(
        self,
        cluster_key: str | None = None,
        transitions: Sequence[tuple[str, str]] | None = None,
    ) -> pd.Series:
        """One-call health check of a trained model, with the same numbers on every dataset.

        Reports gene reconstruction, steady-state agreement, training losses,
        and — when available — within-cluster velocity coherence (gene and
        program space), net cross-boundary direction (``(score - reverse) / 2``
        in both spaces), orthogonal residual program statistics (after
        :meth:`fit_residual_programs`), and Helmholtz-Hodge pseudotime
        diagnostics (after :func:`pathvelo.tl.pseudotime`).
        """
        from . import metrics

        self._check_fitted()
        if self._is_reference_only:
            raise RuntimeError(
                "Cannot call diagnostics() on a reference-only checkpoint loaded without "
                "AnnData; call map_query(query_adata) or PathVelo.load(path, adata)."
            )
        if transitions is not None and not self._has_velocity:
            raise ValueError(
                "transitions requires a kinetic model ('splicing' or 'labeling') with fitted "
                "velocity."
            )
        if transitions is not None and cluster_key is None:
            raise ValueError("transitions requires cluster_key.")
        if cluster_key is not None and cluster_key not in self.adata.obs:
            raise KeyError(f"adata.obs[{cluster_key!r}] not found.")
        out = self.get_outputs()
        u, s, _ = self._arrays(self.adata)
        total = u + s if self.module.mode == "splicing" else s
        obs_idx: np.ndarray | None = None
        if self._is_mapped_query and self._query_obs_mask is not None:
            obs_idx = np.flatnonzero(self._query_obs_mask)
            rec_eval = out["reconstruction"][:, obs_idx]
            tot_eval = total[:, obs_idx]
            gscale_eval = self.gene_scale[obs_idx]
        else:
            rec_eval = out["reconstruction"]
            tot_eval = total
            gscale_eval = self.gene_scale
        mse = ((rec_eval - tot_eval) ** 2).mean(0)
        r2 = 1 - mse / np.maximum(tot_eval.var(0), 1e-12)
        report: dict[str, float] = {
            "n_cells": self.adata.n_obs,
            "n_genes": self.module.n_genes,
            "n_programs": self.module.n_latent,
            "programs_in_use": int((np.exp(out["latent_logvar"]).mean(0) < 0.5).sum()),
            "median_gene_r2": float(np.median(r2)),
            "genes_r2_above_0.5": float((r2 > 0.5).mean()),
        }
        if obs_idx is not None:
            report["n_observed_genes"] = int(len(obs_idx))
        if self.module.n_batches > 0 or self.module.n_query_batches > 0:
            rb_codes = self._batch_codes(self.adata)
            qb_codes = self._query_batch_codes(self.adata)
            delta_ref_t = self.module.centered_batch_bias()
            delta_q_t = self.module.effective_query_bias()
            d_ref = (
                None
                if delta_ref_t is None
                else (
                    delta_ref_t.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)[:, obs_idx if obs_idx is not None else slice(None)]
                    * gscale_eval[None, :]
                )
            )
            d_q = (
                None
                if delta_q_t is None
                else (
                    delta_q_t.detach()
                    .cpu()
                    .numpy()
                    .astype(np.float32)[:, obs_idx if obs_idx is not None else slice(None)]
                    * gscale_eval[None, :]
                )
            )
            if (d_ref is not None and rb_codes is not None) or (
                d_q is not None and qb_codes is not None
            ):
                tot_adj = _subtract_batch_offset(
                    tot_eval, slice(None), d_ref, rb_codes, d_q, qb_codes
                )
                # (rec - d) - (total - d) == rec - total, so reuse mse without copying rec.
                r2_wb = 1.0 - mse / np.maximum(tot_adj.var(0), 1e-12)
                report["median_within_batch_gene_r2"] = float(np.median(r2_wb))

        if self._has_velocity:
            assert u is not None
            # Lightweight container avoids copying unused layers/graphs on 100k+ atlases.
            u_layer = self._hparams["unspliced_layer"]
            s_layer = self._hparams["spliced_layer"]
            nbr_key = self._hparams["neighbors_key"]
            obs = (
                self.adata.obs[[cluster_key]].copy()
                if cluster_key is not None
                else pd.DataFrame(index=self.adata.obs_names)
            )
            obsm: dict[str, np.ndarray] = {
                "X_pathvelo": out["latent"],
                "velocity_gp": out["velocity_gp"],
            }
            if nbr_key in self.adata.obsm:
                obsm[nbr_key] = self.adata.obsm[nbr_key]
            light = AnnData(
                obs=obs,
                var=pd.DataFrame(index=self.adata.var_names),
                layers={u_layer: u, s_layer: s, "velocity": out["velocity"]},
                obsm=obsm,
            )

            agreement = metrics.steady_state_agreement(
                light,
                unspliced_layer=u_layer,
                spliced_layer=s_layer,
            )
            report["steady_state_agreement"] = float(agreement.median())
            report["cells_agreeing_with_steady_state"] = float((agreement > 0).mean())

            if cluster_key is not None and nbr_key in light.obsm:
                report["coherence_gene"] = float(
                    metrics.in_cluster_coherence(
                        light, cluster_key, velocity="velocity", neighbors_key=nbr_key
                    ).mean()
                )
                report["coherence_program"] = float(
                    metrics.in_cluster_coherence(
                        light, cluster_key, velocity="velocity_gp", neighbors_key=nbr_key
                    ).mean()
                )

            if cluster_key is not None and transitions is not None:
                scores = metrics.cross_boundary_correctness(
                    light,
                    cluster_key,
                    transitions,
                    state=s_layer,
                    neighbors_key=nbr_key,
                )["net"]
                report["direction_mean"] = float(scores.mean())
                report["direction_min"] = float(scores.min())
                prog_scores = metrics.cross_boundary_correctness(
                    light,
                    cluster_key,
                    transitions,
                    state="X_pathvelo",
                    velocity="velocity_gp",
                    neighbors_key=nbr_key,
                )["net"]
                report["direction_program_mean"] = float(prog_scores.mean())
                report["direction_program_min"] = float(prog_scores.min())

        if self.residual_ is not None:
            report["n_residual_programs"] = int(self.residual_["n_residual"])
            report["r2_after_residual"] = float(self.residual_["r2_after"])
            if self.residual_.get("r2_val_after") is not None:
                report["r2_val_after_residual"] = float(self.residual_["r2_val_after"])

        pt_meta = self.adata.uns.get("pathvelo_pseudotime")
        if isinstance(pt_meta, dict):
            for src_key, dst_key in (
                ("gradient_fraction", "pseudotime_gradient_fraction"),
                ("backflow_fraction", "pseudotime_backflow_fraction"),
                ("wrap_fraction", "pseudotime_wrap_fraction"),
                ("mean_alignment", "pseudotime_mean_alignment"),
            ):
                if src_key in pt_meta:
                    report[dst_key] = float(pt_meta[src_key])

        if len(self.history):
            last = self.history.groupby("regime").last()
            if "vae" in last.index and "val_reconstruction" in last:
                report["val_reconstruction"] = float(last.loc["vae", "val_reconstruction"])
            if "velocity" in last.index and "val_loss" in last:
                report["val_velocity_loss"] = float(last.loc["velocity", "val_loss"])
        return pd.Series(report, name="diagnostics")

    # ---------------------------------------------------------- persistence

    def save(
        self,
        path: str | Path,
        *,
        include_residual_latent: bool = True,
        license_metadata: dict[str, object] | None = None,
    ) -> None:
        """Save weights and everything needed to rebuild the model to one file.

        Parameters
        ----------
        path
            Output checkpoint path (``.pt``).
        include_residual_latent
            When ``False``, omits cell-level residual arrays (``latent``,
            ``velocity_gp``) from ``residual_`` to keep reference checkpoints compact
            (~10–15 MB) for distribution and :meth:`load_reference`.
        license_metadata
            Optional dictionary of dataset / provenance / license metadata stored in
            the checkpoint (pure Python primitives).
        """
        self._check_fitted()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        hparams = {k: _python_scalar(v) for k, v in self._hparams.items()}
        residual_payload: dict[str, object] | None = None
        if self.residual_ is not None:
            residual_payload = {}
            for k, v in self.residual_.items():
                if not include_residual_latent and k in ("latent", "velocity_gp"):
                    continue
                if isinstance(v, np.ndarray):
                    residual_payload[k] = torch.from_numpy(v.copy())
                else:
                    residual_payload[k] = _python_scalar(v)
        lic_raw = self.license_metadata if license_metadata is None else license_metadata
        lic_payload = (
            None
            if lic_raw is None
            else {str(k): _python_scalar(v) for k, v in dict(lic_raw).items()}
        )
        payload: dict[str, object] = {
            "hparams": hparams,
            "var_names": list(self.var_names),
            "program_names": list(self.program_names),
            "cluster_categories": (
                None if self.cluster_categories is None else list(self.cluster_categories)
            ),
            "batch_categories": (
                None if self.batch_categories is None else list(self.batch_categories)
            ),
            "mask_sha256": self._mask_hash,
            "state_dict": self.module.state_dict(),
            "history": self.history.to_dict(orient="list"),
            "residual": residual_payload,
            "is_fitted": True,
            "velocity_fitted": bool(self._velocity_fitted),
            "ref_target_sum": None if self._ref_target_sum is None else float(self._ref_target_sum),
            "ref_gene_lin_mean": (
                None
                if self._ref_gene_lin_mean is None
                else torch.from_numpy(self._ref_gene_lin_mean.copy())
            ),
            "kl_weight": float(self._last_kl_weight),
            "license_metadata": lic_payload,
        }
        if self._is_mapped_query:
            assert self._query_obs_mask is not None and self._query_neutral_baseline is not None
            payload["is_mapped_query"] = True
            payload["query_meta"] = {
                "query_batch_categories": list(self.query_batch_categories or ()),
                "query_batch_key": self._query_batch_key,
                "query_layer": self._query_layer,
                "query_obs_mask": torch.from_numpy(self._query_obs_mask.astype(np.bool_)),
                "query_neutral_baseline": torch.from_numpy(
                    self._query_neutral_baseline.astype(np.float32)
                ),
                "query_reuse_ref_batches": bool(self._query_reuse_ref_batches),
                "query_do_norm": bool(self._query_do_norm),
                "query_do_log": bool(self._query_do_log),
                "query_effective_target_sum": (
                    None
                    if self._query_effective_target_sum is None
                    else float(self._query_effective_target_sum)
                ),
                "query_orig_has_log1p": bool(self._query_orig_has_log1p),
                "query_orig_is_int": bool(self._query_orig_is_int),
                "query_strict_orth": bool(self.module.query_orth_basis is not None),
            }
        torch.save(payload, path)

    @classmethod
    def _normalize_checkpoint_hparams(
        cls, checkpoint: dict[str, object]
    ) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
        raw_hparams = {k: _python_scalar(v) for k, v in dict(checkpoint["hparams"]).items()}
        state = dict(checkpoint["state_dict"])

        # Reject legacy unconstrained ("free") checkpoints rather than silently distorting them.
        if (
            raw_hparams.get("decoder_signs") == "free"
            or raw_hparams.get("positive_decoder") is False
        ):
            raise ValueError(
                "Legacy checkpoints trained with unconstrained ('free') decoder weights cannot "
                "be loaded into PathVelo's softplus signed decoder."
            )

        # Compatibility with checkpoints saved before v0.15.0.
        raw_hparams.pop("rate_init", None)
        raw_hparams.pop("positive_decoder", None)
        raw_hparams.pop("decoder_signs", None)
        raw_hparams.setdefault("degradation", "cell")
        raw_hparams.setdefault("program_projection", "dual")
        raw_hparams.setdefault("mode", "splicing")
        if raw_hparams["mode"] == "expression":
            raw_hparams["mode"] = "static"
        raw_hparams.setdefault("layer", None)
        raw_hparams.setdefault("labeling_time_key", None)
        raw_hparams.setdefault("n_prior_components", 16)
        raw_hparams.setdefault("scale_genes", True)
        raw_hparams.setdefault("sign_prior_weight", 0.0)
        raw_hparams.setdefault("prior_signs_key", None)
        if "depth_conditioning" not in raw_hparams:
            raw_hparams["depth_conditioning"] = "depth_stats" in state
        if "decoder.signs" not in state:
            state["decoder.signs"] = torch.ones_like(state["decoder.mask"])
        if "u_scale" not in state:
            state["u_scale"] = torch.ones_like(state["gene_scale"])
        if "s_scale" not in state:
            state["s_scale"] = torch.ones_like(state["gene_scale"])
        if "time_scale" not in state:
            state["time_scale"] = torch.tensor(1.0, dtype=torch.float32)
        return raw_hparams, state

    @classmethod
    def load_reference(cls, path: str | Path, device: str | torch.device | None = None) -> PathVelo:
        """Load a fitted ``mode='static'`` reference checkpoint without ``ref_adata``.

        Use the returned reference model directly with :meth:`map_query`,
        :meth:`program_weights`, or :meth:`get_outputs` (passing ``adata=...``).
        """
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("is_mapped_query"):
            raise ValueError(
                "Checkpoint is a mapped query model; load it with PathVelo.load(path, query_adata)."
            )
        raw_hparams, state = cls._normalize_checkpoint_hparams(checkpoint)
        if raw_hparams.get("mode") != "static":
            raise ValueError(
                "load_reference() only supports mode='static' checkpoints; pass adata to "
                "PathVelo.load(path, adata) for kinetic checkpoints."
            )
        dev = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        saved_batches_raw = checkpoint.get("batch_categories")
        saved_batches = None if not saved_batches_raw else [str(b) for b in saved_batches_raw]
        saved_clusters_raw = checkpoint.get("cluster_categories")
        saved_clusters = None if not saved_clusters_raw else [str(c) for c in saved_clusters_raw]
        depth_stats_tuple: tuple[float, float, float, float, float] = (0.35, 1.0, 1.0, 0.0, 1.0)
        if "depth_stats" in state:
            ds_vals = [float(v) for v in state["depth_stats"].tolist()]
            depth_stats_tuple = (ds_vals[0], ds_vals[1], ds_vals[2], ds_vals[3], ds_vals[4])

        module = PathVeloModule(
            state["decoder.mask"].clone(),
            n_hidden=int(raw_hparams["n_hidden"]),
            n_layers=int(raw_hparams["n_layers"]),
            dropout=float(raw_hparams["dropout"]),
            n_clusters=len(saved_clusters or ()),
            cluster_embedding_dim=int(raw_hparams["cluster_embedding_dim"]),
            n_batches=len(saved_batches or ()),
            n_prior_components=int(raw_hparams["n_prior_components"]),
            depth_conditioning=bool(raw_hparams["depth_conditioning"]),
            depth_stats=depth_stats_tuple,
            decoder_signs=state["decoder.signs"].clone(),
            gene_scale=state["gene_scale"].clone(),
            u_scale=state["u_scale"].clone(),
            s_scale=state["s_scale"].clone(),
            program_projection=str(raw_hparams["program_projection"]),
            projection_ridge=float(raw_hparams["projection_ridge"]),
            degradation=str(raw_hparams["degradation"]),
            mode="static",
            time_scale=float(state["time_scale"].item()),
        ).to(dev)
        module.load_state_dict(state)
        module.eval()

        model = object.__new__(cls)
        model.adata = None  # type: ignore[assignment]
        model.device = dev
        model.var_names = [str(g) for g in checkpoint["var_names"]]
        model.program_names = [str(p) for p in checkpoint["program_names"]]
        model.cluster_categories = saved_clusters
        model.batch_categories = saved_batches
        model._hparams = raw_hparams
        model.module = module
        model.history = pd.DataFrame(checkpoint["history"])
        model._mask_hash = str(
            checkpoint.get("mask_sha256") or _mask_sha256(state["decoder.mask"].cpu().numpy())
        )
        model._is_fitted = bool(checkpoint.get("is_fitted", True))
        model._velocity_fitted = False
        model._is_mapped_query = False
        model._is_reference_only = True
        model.query_batch_categories = None
        model._query_batch_key = None
        model._query_layer = None
        model._query_obs_mask = None
        model._query_neutral_baseline = None
        model._query_reuse_ref_batches = False
        model._query_do_norm = False
        model._query_do_log = False
        model._query_effective_target_sum = None
        model._query_orig_has_log1p = False
        model._query_orig_is_int = False
        ref_ts = checkpoint.get("ref_target_sum")
        model._ref_target_sum = None if ref_ts is None else float(ref_ts)
        ref_lin = checkpoint.get("ref_gene_lin_mean")
        model._ref_gene_lin_mean = (
            None if ref_lin is None else ref_lin.cpu().numpy().astype(np.float32)
        )
        model._last_kl_weight = float(checkpoint.get("kl_weight", 1.0))
        lic = checkpoint.get("license_metadata")
        model.license_metadata = None if lic is None else dict(lic)
        model.residual_ = None
        if (res_payload := checkpoint.get("residual")) is not None:
            model.residual_ = {
                k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v)
                for k, v in res_payload.items()
            }
        model._init_fp = model._weights_fingerprint()
        model._init_rate_fp = model._rate_weights_fingerprint()
        return model

    @classmethod
    def _load_mapped_query(
        cls,
        checkpoint: dict[str, object],
        adata: AnnData,
        device: str | torch.device | None = None,
    ) -> PathVelo:
        raw_hparams, state = cls._normalize_checkpoint_hparams(checkpoint)
        qmeta = dict(checkpoint["query_meta"])
        dev = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        saved_batches_raw = checkpoint.get("batch_categories")
        saved_batches = None if not saved_batches_raw else [str(b) for b in saved_batches_raw]
        saved_clusters_raw = checkpoint.get("cluster_categories")
        saved_clusters = None if not saved_clusters_raw else [str(c) for c in saved_clusters_raw]
        q_cats = [str(b) for b in qmeta.get("query_batch_categories", ())]
        obs_mask = qmeta["query_obs_mask"].cpu().numpy().astype(bool)
        neutral_baseline = qmeta["query_neutral_baseline"].cpu().numpy().astype(np.float32)

        depth_stats_tuple: tuple[float, float, float, float, float] = (0.35, 1.0, 1.0, 0.0, 1.0)
        if "depth_stats" in state:
            ds_vals = [float(v) for v in state["depth_stats"].tolist()]
            depth_stats_tuple = (ds_vals[0], ds_vals[1], ds_vals[2], ds_vals[3], ds_vals[4])

        module = PathVeloModule(
            state["decoder.mask"].clone(),
            n_hidden=int(raw_hparams["n_hidden"]),
            n_layers=int(raw_hparams["n_layers"]),
            dropout=float(raw_hparams["dropout"]),
            n_clusters=len(saved_clusters or ()),
            cluster_embedding_dim=int(raw_hparams["cluster_embedding_dim"]),
            n_batches=len(saved_batches or ()),
            n_prior_components=int(raw_hparams["n_prior_components"]),
            depth_conditioning=bool(raw_hparams["depth_conditioning"]),
            depth_stats=depth_stats_tuple,
            n_query_batches=len(q_cats),
            query_obs_mask=state.get("query_obs_mask"),
            query_orth_basis=state.get("query_orth_basis"),
            decoder_signs=state["decoder.signs"].clone(),
            gene_scale=state["gene_scale"].clone(),
            u_scale=state["u_scale"].clone(),
            s_scale=state["s_scale"].clone(),
            program_projection=str(raw_hparams["program_projection"]),
            projection_ridge=float(raw_hparams["projection_ridge"]),
            degradation=str(raw_hparams["degradation"]),
            mode="static",
            time_scale=float(state["time_scale"].item()),
        ).to(dev)
        module.load_state_dict(state)
        module.eval()

        model = object.__new__(cls)
        model.adata = adata
        model.device = dev
        model.var_names = [str(g) for g in checkpoint["var_names"]]
        model.program_names = [str(p) for p in checkpoint["program_names"]]
        model.cluster_categories = saved_clusters
        model.batch_categories = saved_batches
        model._hparams = raw_hparams
        model.module = module
        model.history = pd.DataFrame(checkpoint["history"])
        model._mask_hash = str(
            checkpoint.get("mask_sha256") or _mask_sha256(state["decoder.mask"].cpu().numpy())
        )
        model._is_fitted = bool(checkpoint.get("is_fitted", True))
        model._velocity_fitted = False
        model._is_mapped_query = True
        model._is_reference_only = False
        model.query_batch_categories = q_cats
        model._query_batch_key = qmeta.get("query_batch_key")
        model._query_layer = qmeta.get("query_layer")
        model._query_obs_mask = obs_mask
        model._query_neutral_baseline = neutral_baseline
        model._query_reuse_ref_batches = bool(qmeta.get("query_reuse_ref_batches", False))
        model._query_do_norm = bool(qmeta.get("query_do_norm", False))
        model._query_do_log = bool(qmeta.get("query_do_log", False))
        q_eff_ts = qmeta.get("query_effective_target_sum")
        model._query_effective_target_sum = None if q_eff_ts is None else float(q_eff_ts)
        model._query_orig_has_log1p = bool(qmeta.get("query_orig_has_log1p", False))
        model._query_orig_is_int = bool(qmeta.get("query_orig_is_int", False))
        ref_ts = checkpoint.get("ref_target_sum")
        model._ref_target_sum = None if ref_ts is None else float(ref_ts)
        ref_lin = checkpoint.get("ref_gene_lin_mean")
        model._ref_gene_lin_mean = (
            None if ref_lin is None else ref_lin.cpu().numpy().astype(np.float32)
        )
        model._last_kl_weight = float(checkpoint.get("kl_weight", 1.0))
        lic = checkpoint.get("license_metadata")
        model.license_metadata = None if lic is None else dict(lic)
        model.residual_ = None
        if (res_payload := checkpoint.get("residual")) is not None:
            model.residual_ = {
                k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v)
                for k, v in res_payload.items()
            }
        # Validate genes and batch labels on adata immediately.
        q_var_set = {str(g) for g in adata.var_names}
        missing_req = [
            model.var_names[j]
            for j in np.flatnonzero(obs_mask)
            if model.var_names[j] not in q_var_set
        ]
        if missing_req:
            raise ValueError(
                f"adata is missing {len(missing_req)} observed genes expected by the mapped "
                f"query checkpoint (e.g. {missing_req[:5]!r})."
            )
        model._batch_codes(adata)
        model._query_batch_codes(adata)
        model._init_fp = model._weights_fingerprint()
        model._init_rate_fp = model._rate_weights_fingerprint()
        return model

    @classmethod
    def load(
        cls, path: str | Path, adata: AnnData, device: str | torch.device | None = None
    ) -> PathVelo:
        """Rebuild a saved model around ``adata`` (reference or mapped query checkpoint)."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("is_mapped_query"):
            return cls._load_mapped_query(checkpoint, adata, device=device)
        if list(adata.var_names) != checkpoint["var_names"]:
            raise ValueError("adata.var_names do not match the genes the model was trained on.")
        raw_hparams, state = cls._normalize_checkpoint_hparams(checkpoint)

        mask_key = str(raw_hparams.get("mask_key", "mask"))
        if mask_key in adata.varm:
            adata_mask = to_dense(adata.varm[mask_key], dtype=np.float32)
            saved_hash = checkpoint.get("mask_sha256")
            if saved_hash is not None and _mask_sha256(adata_mask) != saved_hash:
                raise ValueError(
                    f"adata.varm[{mask_key!r}] does not match the mask saved in the checkpoint."
                )
            elif saved_hash is None and "decoder.mask" in state:
                ckpt_mask = state["decoder.mask"].cpu().numpy()
                if adata_mask.shape != ckpt_mask.shape or not np.array_equal(
                    adata_mask.astype(np.int8), ckpt_mask.astype(np.int8)
                ):
                    raise ValueError(
                        f"adata.varm[{mask_key!r}] does not match the mask saved in the checkpoint."
                    )

        saved_programs = checkpoint.get("program_names")
        saved_clusters = checkpoint.get("cluster_categories")
        saved_batches_raw = checkpoint.get("batch_categories")
        saved_batches = [] if saved_batches_raw is None else list(saved_batches_raw)
        model = cls(
            adata,
            device=device,
            _saved_program_names=saved_programs,
            _saved_cluster_categories=saved_clusters,
            _saved_batch_categories=saved_batches,
            **raw_hparams,
        )
        # Validate cluster labels in adata against the saved cluster categories immediately.
        if model.cluster_categories is not None:
            labels = adata.obs[model._hparams["cluster_key"]].astype(str)
            unknown = sorted(set(labels) - set(model.cluster_categories))
            if unknown:
                raise ValueError(f"Clusters not seen when the checkpoint was saved: {unknown}")
        model.module.load_state_dict(state)
        model.history = pd.DataFrame(checkpoint["history"])
        model._is_fitted = bool(checkpoint.get("is_fitted", True))
        if "velocity_fitted" in checkpoint:
            model._velocity_fitted = bool(checkpoint["velocity_fitted"])
        else:
            has_vel_hist = (
                "regime" in model.history and "velocity" in set(model.history["regime"])
                if len(model.history)
                else True
            )
            model._velocity_fitted = model.module.mode != "static" and has_vel_hist
        if not model._velocity_fitted:
            model._init_rate_fp = model._rate_weights_fingerprint()
        if (ref_ts := checkpoint.get("ref_target_sum")) is not None:
            model._ref_target_sum = float(ref_ts)
        if (ref_lin := checkpoint.get("ref_gene_lin_mean")) is not None:
            model._ref_gene_lin_mean = ref_lin.cpu().numpy().astype(np.float32)
        if "kl_weight" in checkpoint:
            model._last_kl_weight = float(checkpoint["kl_weight"])
        if (lic := checkpoint.get("license_metadata")) is not None:
            model.license_metadata = dict(lic)
        if (res_payload := checkpoint.get("residual")) is not None:
            model.residual_ = {
                k: (v.cpu().numpy() if isinstance(v, torch.Tensor) else v)
                for k, v in res_payload.items()
            }
        return model

    # ------------------------------------------------------------ internals

    @property
    def _has_velocity(self) -> bool:
        if self.module.mode == "static" or self.module.rate_decoder is None:
            return False
        return self._velocity_fitted or self._rate_weights_fingerprint() != self._init_rate_fp

    def _check_velocity(self, method_name: str) -> None:
        self._check_fitted()
        if self.module.mode == "static":
            raise RuntimeError(
                f"{method_name}() requires a kinetic mode ('splicing' or 'labeling'); "
                "not available in mode='static'."
            )
        if not self._has_velocity:
            raise RuntimeError(
                f"{method_name}() requires fitted velocity weights; "
                "run model.fit(epochs_velocity=...) first."
            )

    def _raw_layer_names(self) -> tuple[str, str]:
        if self.module.mode == "static":
            raise RuntimeError("_raw_layer_names() is only valid for kinetic modes.")
        meta = self.adata.uns.get("pathvelo_raw_layers")
        if isinstance(meta, dict) and meta.get("mode") == self.module.mode:
            u_name = meta.get("unspliced")
            s_name = meta.get("spliced")
            if isinstance(u_name, str) and isinstance(s_name, str):
                return u_name, s_name
        if self.module.mode == "splicing":
            return "unspliced", "spliced"
        return "new", "total"

    def _check_fitted(self) -> None:
        if not self._is_fitted and self._weights_fingerprint() == self._init_fp:
            raise RuntimeError("Model has not been fitted yet; call model.fit() first.")

    def _weights_fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self._mask_hash.encode("ascii"))
        for name, tensor in self.module.state_dict().items():
            h.update(name.encode("ascii"))
            arr = tensor.detach().cpu().contiguous().numpy()
            h.update(arr.tobytes())
        return h.hexdigest()

    def _rate_weights_fingerprint(self) -> str:
        if self.module.rate_decoder is None:
            return ""
        h = hashlib.sha256()
        for name, tensor in self.module.rate_decoder.state_dict().items():
            h.update(name.encode("ascii"))
            arr = tensor.detach().cpu().contiguous().numpy()
            h.update(arr.tobytes())
        return h.hexdigest()

    @torch.no_grad()
    def _encode_mean(self, cells: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        chunks = []
        for u, s, _, batch, q_batch in self._batches(cells=cells, batch_size=batch_size):
            mean, _ = self.module.encode(u, s, batch=batch, query_batch=q_batch)
            chunks.append(mean.cpu())
        return torch.cat(chunks).numpy()

    def _select_cells(self, groupby: str | None, group: str | None) -> np.ndarray:
        if (groupby is None) != (group is None):
            raise ValueError("Pass both `groupby` and `group`, or neither to use all cells.")
        if groupby is None:
            return np.arange(self.adata.n_obs)
        cells = np.flatnonzero(self.adata.obs[groupby].astype(str).to_numpy() == str(group))
        if len(cells) == 0:
            raise ValueError(f"No cells with {groupby} == {group!r}.")
        return cells

    @torch.no_grad()
    def _run(
        self,
        cells: np.ndarray,
        edit_inputs: Callable | None = None,
        edit_latent: Callable | None = None,
    ) -> dict[str, np.ndarray]:
        """Outputs at the posterior mean, with optional edits to the inputs or the latent state."""
        chunks: dict[str, list[torch.Tensor]] = {}
        for u, s, cluster, batch, q_batch in self._batches(cells=cells):
            if edit_inputs is not None:
                u, s = edit_inputs(u.clone(), s.clone())
            latent, _ = self.module.encode(u, s, batch=batch, query_batch=q_batch)
            if edit_latent is not None:
                latent = edit_latent(latent.clone())
            out = self._decode(u, s, latent, cluster, batch=batch, query_batch=q_batch) | {
                "latent": latent
            }
            for key, value in out.items():
                chunks.setdefault(key, []).append(value.cpu())
        return {key: torch.cat(values).numpy() for key, values in chunks.items()}

    def _compare(self, cells: np.ndarray, before: dict, after: dict) -> PerturbationResult:
        return PerturbationResult(
            genes=_effect_table(before["velocity"], after["velocity"], self.var_names),
            programs=_effect_table(before["velocity_gp"], after["velocity_gp"], self.program_names),
            cells=cells,
            before=before,
            after=after,
        )

    def _decode(
        self,
        u: torch.Tensor | None,
        s: torch.Tensor,
        z: torch.Tensor,
        cluster: torch.Tensor | None,
        batch: torch.Tensor | None = None,
        query_batch: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Everything downstream of a latent state ``z`` for cells with abundances ``u, s``."""
        recon = self.module.decode(z, batch=batch, query_batch=query_batch) * self.module.gene_scale
        if not self._has_velocity:
            return {"reconstruction": recon}
        assert u is not None
        v = self.module.velocity(u, s, z, cluster)
        inv_t = 1.0 / self.module.time_scale
        x_tot = self.module.total_expression(u, s)
        vs = v.spliced * inv_t
        vu = v.unspliced * inv_t
        return {
            "reconstruction": recon,
            "velocity": vs,
            "velocity_u": vu,
            "velocity_total": vu + vs,
            "velocity_gp": self.module.project_to_programs(vu + vs, x=x_tot),
            "alpha": v.alpha * inv_t,
            "beta": v.beta * inv_t if self.module.mode == "splicing" else v.beta,
            "gamma": v.gamma * inv_t,
        }

    def _arrays(self, adata: AnnData) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
        """Input expression array(s) and cluster-index array for ``adata``."""
        if self._is_mapped_query:
            assert self._query_obs_mask is not None and self._query_neutral_baseline is not None
            s, _, _, _, _, _ = _prepare_query_matrix(
                adata,
                var_names=self.var_names,
                obs_mask=self._query_obs_mask,
                neutral_baseline=self._query_neutral_baseline,
                layer=self._query_layer,
                ref_target_sum=self._ref_target_sum,
                ref_gene_lin_mean=self._ref_gene_lin_mean,
                normalize=self._query_do_norm,
                log_transform=self._query_do_log,
                effective_target_sum=self._query_effective_target_sum,
                orig_has_log1p=self._query_orig_has_log1p,
                orig_is_int=self._query_orig_is_int,
            )
            return None, s, None
        if adata is not self.adata and list(adata.var_names) != self.var_names:
            raise ValueError("adata.var_names do not match the genes the model was built with.")
        if self.module.mode == "static":
            layer = self._hparams["layer"]
            if layer is None:
                if adata.X is None:
                    raise ValueError("adata.X is None.")
                s = to_dense(adata.X)
            else:
                if layer not in adata.layers:
                    raise KeyError(f"adata.layers[{layer!r}] not found.")
                s = to_dense(adata.layers[layer])
            return None, s, None
        u = to_dense(adata.layers[self._hparams["unspliced_layer"]])
        s = to_dense(adata.layers[self._hparams["spliced_layer"]])
        cluster = None
        if self.cluster_categories is not None:
            labels = adata.obs[self._hparams["cluster_key"]].astype(str)
            index = pd.Index(self.cluster_categories).get_indexer(labels)
            if (index < 0).any():
                unknown = sorted(set(labels[index < 0]))
                raise ValueError(f"Clusters not seen when the model was built: {unknown}")
            cluster = index.astype(np.int64)
        return u, s, cluster

    def _batch_codes(self, adata: AnnData) -> np.ndarray | None:
        """Encoded reference batch indices for ``adata`` when batch conditioning is active."""
        if self._is_mapped_query:
            if (
                not self._query_reuse_ref_batches
                or self.batch_categories is None
                or self._query_batch_key is None
            ):
                return None
            qkey = self._query_batch_key
            if qkey not in adata.obs:
                raise KeyError(f"adata.obs[{qkey!r}] not found; required by this mapped model.")
            if adata.obs[qkey].isna().any():
                raise ValueError(f"adata.obs[{qkey!r}] contains missing (NaN) batch labels.")
            labels = adata.obs[qkey].astype(str)
            index = pd.Index(self.batch_categories).get_indexer(labels)
            if (index < 0).any():
                q_set = set(self.query_batch_categories or ())
                unknown = sorted(
                    {b for b, i in zip(labels, index, strict=True) if i < 0 and b not in q_set}
                )
                if unknown:
                    raise ValueError(f"Batches not seen when map_query() was run: {unknown}")
            return index.astype(np.int64)
        if self.batch_categories is None:
            return None
        batch_key = self._hparams["batch_key"]
        if batch_key is None or batch_key not in adata.obs:
            raise KeyError(
                f"adata.obs[{batch_key!r}] not found; required by this batch-conditioned model."
            )
        if adata.obs[batch_key].isna().any():
            raise ValueError(f"adata.obs[{batch_key!r}] contains missing (NaN) batch labels.")
        labels = adata.obs[batch_key].astype(str)
        index = pd.Index(self.batch_categories).get_indexer(labels)
        if (index < 0).any():
            unknown = sorted(set(labels[index < 0]))
            raise ValueError(f"Batches not seen when the model was built: {unknown}")
        return index.astype(np.int64)

    def _query_batch_codes(self, adata: AnnData) -> np.ndarray | None:
        """Encoded unseen query-batch indices for ``adata`` on mapped query models."""
        if not self._is_mapped_query or not self.query_batch_categories:
            return None
        if self._query_batch_key is None:
            return np.zeros(adata.n_obs, dtype=np.int64)
        qkey = self._query_batch_key
        if qkey not in adata.obs:
            raise KeyError(f"adata.obs[{qkey!r}] not found; required by this mapped model.")
        if adata.obs[qkey].isna().any():
            raise ValueError(f"adata.obs[{qkey!r}] contains missing (NaN) batch labels.")
        labels = adata.obs[qkey].astype(str)
        index = pd.Index(self.query_batch_categories).get_indexer(labels)
        if (index < 0).any():
            if self._query_reuse_ref_batches and self.batch_categories is not None:
                ref_set = set(self.batch_categories)
                unknown = sorted(
                    {b for b, i in zip(labels, index, strict=True) if i < 0 and b not in ref_set}
                )
            else:
                unknown = sorted(set(labels[index < 0]))
            if unknown:
                raise ValueError(f"Query batches not seen when map_query() was run: {unknown}")
        return index.astype(np.int64)

    def _batches(
        self,
        adata: AnnData | None = None,
        cells: np.ndarray | None = None,
        batch_size: int = 2048,
    ) -> Iterator[
        tuple[
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
    ]:
        """Yield ``(unspliced, spliced, cluster, batch, query_batch)`` tensors on device."""
        target = self.adata if adata is None else adata
        if target is None:
            raise RuntimeError(
                "Reference-only checkpoint has no attached AnnData; pass adata=... explicitly."
            )
        u, s, cluster = self._arrays(target)
        batch = self._batch_codes(target)
        q_batch = self._query_batch_codes(target)
        if cells is not None:
            u = None if u is None else u[cells]
            s = s[cells]
            cluster = None if cluster is None else cluster[cells]
            batch = None if batch is None else batch[cells]
            q_batch = None if q_batch is None else q_batch[cells]
        for start in range(0, len(s), batch_size):
            stop = start + batch_size
            yield (
                None if u is None else torch.from_numpy(u[start:stop]).to(self.device),
                torch.from_numpy(s[start:stop]).to(self.device),
                None if cluster is None else torch.from_numpy(cluster[start:stop]).to(self.device),
                None if batch is None else torch.from_numpy(batch[start:stop]).to(self.device),
                None if q_batch is None else torch.from_numpy(q_batch[start:stop]).to(self.device),
            )
