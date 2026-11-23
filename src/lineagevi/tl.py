"""Analyses that need only an annotated AnnData.

Analyses that need the trained network (perturbation, uncertainty) are methods
of :class:`lineagevi.LineageVI`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy import stats

from ._utils import bh_adjust, feature_names, get_matrix


def differential(
    adata: AnnData, groupby: str, key: str = "velocity", names: Sequence[str] | None = None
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

    Returns
    -------
    Long table with columns ``group``, ``feature``, ``difference`` (median in
    group minus median in the rest), ``pval`` and ``padj`` (Benjamini-Hochberg
    within each group), sorted by group and adjusted p-value.
    """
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
    return (
        pd.concat(tables)
        .sort_values(["group", "padj", "pval"], kind="stable")
        .reset_index(drop=True)
    )
