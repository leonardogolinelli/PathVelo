"""Downstream analyses: differential testing, in-silico perturbation, uncertainty."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from anndata import AnnData
from scipy import stats

from ._utils import get_matrix
from .model import LineageVI

# ---------------------------------------------------------------- statistics


def _adjust(pvalues: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjustment that leaves NaNs in place."""
    adjusted = np.full_like(pvalues, np.nan, dtype=float)
    valid = ~np.isnan(pvalues)
    if valid.any():
        adjusted[valid] = stats.false_discovery_control(pvalues[valid])
    return adjusted


def _signed_rank_pvalues(delta: np.ndarray) -> np.ndarray:
    """Two-sided Wilcoxon signed-rank p-value per column; 1 where a column is all zero."""
    pvalues = np.ones(delta.shape[1])
    informative = np.any(delta != 0, axis=0)
    if delta.shape[0] > 1 and informative.any():
        pvalues[informative] = stats.wilcoxon(delta[:, informative], axis=0).pvalue
    return np.nan_to_num(pvalues, nan=1.0)


def differential(
    adata: AnnData, groupby: str, key: str = "velocity", feature_names: Sequence[str] | None = None
) -> pd.DataFrame:
    """One-versus-rest Mann-Whitney U test of a layer or ``obsm`` matrix, per group.

    Typical uses are differential velocity (``key='velocity'``) and differential
    gene-program velocity (``key='velocity_gp'``, passing the program names).

    Returns
    -------
    Long table with columns ``group``, ``feature``, ``difference`` (median in
    group minus median in the rest), ``pval`` and ``padj`` (Benjamini-Hochberg
    within each group), sorted by group and adjusted p-value.
    """
    matrix, names = get_matrix(adata, key)
    if feature_names is not None:
        if len(feature_names) != matrix.shape[1]:
            raise ValueError("feature_names does not match the number of features.")
        names = list(feature_names)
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
                    "padj": _adjust(pval),
                }
            )
        )
    return (
        pd.concat(tables)
        .sort_values(["group", "padj", "pval"], kind="stable")
        .reset_index(drop=True)
    )


# -------------------------------------------------------------- perturbation


@dataclass
class PerturbationResult:
    """Effect of an in-silico perturbation on the cells it was applied to.

    ``genes`` and ``programs`` hold, per feature, the mean velocity before and
    after, their difference and a paired signed-rank test across cells.
    ``before`` and ``after`` are the full model outputs for the perturbed cells.
    """

    genes: pd.DataFrame
    programs: pd.DataFrame
    cells: np.ndarray
    before: dict[str, np.ndarray]
    after: dict[str, np.ndarray]


def _effect_table(before: np.ndarray, after: np.ndarray, names: Sequence[str]) -> pd.DataFrame:
    delta = (after - before).astype(np.float64)
    pval = _signed_rank_pvalues(delta)
    table = pd.DataFrame(
        {
            "velocity_before": before.mean(0),
            "velocity_after": after.mean(0),
            "difference": delta.mean(0),
            "pval": pval,
            "padj": _adjust(pval),
        },
        index=pd.Index(names, name="feature"),
    )
    order = np.lexsort((-np.abs(table["difference"]), table["padj"]))
    return table.iloc[order]


def _select_cells(adata: AnnData, groupby: str | None, group: str | None) -> np.ndarray:
    if (groupby is None) != (group is None):
        raise ValueError("Pass both `groupby` and `group`, or neither to use all cells.")
    if groupby is None:
        return np.arange(adata.n_obs)
    cells = np.flatnonzero(adata.obs[groupby].astype(str).to_numpy() == str(group))
    if len(cells) == 0:
        raise ValueError(f"No cells with {groupby} == {group!r}.")
    return cells


def _positions(names: Sequence[str], requested: Sequence[str] | str, kind: str) -> list[int]:
    requested = [requested] if isinstance(requested, str) else list(requested)
    names = np.asarray(names, dtype=object)
    hits = {r: np.flatnonzero(names == r).tolist() for r in requested}
    if missing := [r for r, found in hits.items() if not found]:
        raise KeyError(f"Unknown {kind}: {missing}")
    return [i for found in hits.values() for i in found]


@torch.no_grad()
def _run(model, cells, edit_inputs=None, edit_latent=None) -> dict[str, np.ndarray]:
    """Model outputs at the posterior mean, with optional edits to inputs or latent state."""
    chunks: dict[str, list[torch.Tensor]] = {}
    for u, s, cluster in model._batches(cells=cells):
        if edit_inputs is not None:
            u, s = edit_inputs(u.clone(), s.clone())
        latent, _ = model.module.encode(u, s)
        if edit_latent is not None:
            latent = edit_latent(latent.clone())
        out = model._decode(u, s, latent, cluster) | {"latent": latent}
        for key, value in out.items():
            chunks.setdefault(key, []).append(value.cpu())
    return {key: torch.cat(values).numpy() for key, values in chunks.items()}


def _result(model, cells, before, after) -> PerturbationResult:
    return PerturbationResult(
        genes=_effect_table(before["velocity"], after["velocity"], model.var_names),
        programs=_effect_table(before["velocity_gp"], after["velocity_gp"], model.program_names),
        cells=cells,
        before=before,
        after=after,
    )


def perturb_genes(
    model: LineageVI,
    genes: Sequence[str] | str,
    value: float = 0.0,
    *,
    groupby: str | None = None,
    group: str | None = None,
    unspliced: bool = True,
    spliced: bool = True,
) -> PerturbationResult:
    """Set the abundance of some genes to ``value`` and recompute velocities.

    With the default ``value=0`` this is an in-silico knock-out. The perturbed
    abundances pass through the whole model, so the effect reaches other genes
    via the latent gene-program state.

    Parameters
    ----------
    genes
        Gene(s) to perturb.
    groupby, group
        Restrict the perturbation to cells where ``adata.obs[groupby] == group``.
    unspliced, spliced
        Which abundances to overwrite.
    """
    cells = _select_cells(model.adata, groupby, group)
    columns = _positions(model.var_names, genes, "genes")

    def edit(u: torch.Tensor, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if unspliced:
            u[:, columns] = value
        if spliced:
            s[:, columns] = value
        return u, s

    return _result(model, cells, _run(model, cells), _run(model, cells, edit_inputs=edit))


def perturb_programs(
    model: LineageVI,
    programs: Sequence[str] | str,
    value: float = 0.0,
    *,
    groupby: str | None = None,
    group: str | None = None,
) -> PerturbationResult:
    """Clamp the activity of some gene programs to ``value`` and recompute velocities.

    The edit is made directly in latent space; the observed abundances entering
    the kinetic equations are left untouched.
    """
    cells = _select_cells(model.adata, groupby, group)
    columns = _positions(model.program_names, programs, "programs")

    def edit(latent: torch.Tensor) -> torch.Tensor:
        latent[:, columns] = value
        return latent

    return _result(model, cells, _run(model, cells), _run(model, cells, edit_latent=edit))


# --------------------------------------------------------------- uncertainty


@torch.no_grad()
def velocity_uncertainty(
    model: LineageVI,
    *,
    n_samples: int = 50,
    space: str = "gene",
    seed: int = 0,
    batch_size: int = 256,
    key_added: str | None = "velocity_uncertainty",
) -> pd.DataFrame:
    """Intrinsic uncertainty of the velocity direction of every cell.

    Draws ``n_samples`` latent states from each cell's posterior, computes the
    velocity for each and measures how well the samples agree in direction with
    their mean, following the intrinsic uncertainty of veloVI (Gayoso et al.,
    2024).

    Parameters
    ----------
    space
        ``'gene'`` for spliced gene velocity or ``'program'`` for gene-program
        velocity.
    key_added
        If not ``None``, the directional variance is also written to
        ``model.adata.obs[key_added]``.

    Returns
    -------
    Per-cell table with ``cosine_mean`` and ``cosine_variance`` (cosine
    similarity between each sample and the mean velocity, after centring) and
    ``angle_variance`` (variance of the corresponding angles, in radians).
    """
    if space not in ("gene", "program"):
        raise ValueError("space must be 'gene' or 'program'.")
    output = "velocity" if space == "gene" else "velocity_gp"
    generator = torch.Generator(device=model.device).manual_seed(seed)

    cosines = []
    for u, s, cluster in model._batches(batch_size=batch_size):
        mean, logvar = model.module.encode(u, s)
        samples = torch.stack(
            [
                model._decode(u, s, model.module.sample(mean, logvar, generator), cluster)[output]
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
        index=model.adata.obs_names,
    )
    if key_added is not None:
        model.adata.obs[key_added] = table["cosine_variance"].to_numpy()
    return table
