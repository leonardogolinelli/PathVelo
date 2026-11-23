"""Preprocessing: gene-program masks, neighbour indices and a full pipeline."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from anndata import AnnData

from ._utils import to_dense

ENRICHR_URL = "https://maayanlab.cloud/Enrichr/geneSetLibrary"


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read a GMT file (``name <tab> description <tab> gene ...``) into a dict."""
    gene_sets: dict[str, list[str]] = {}
    with open(path) as handle:
        for line in handle:
            fields = [f.strip() for f in line.rstrip("\n").split("\t")]
            if len(fields) < 3 or not fields[0]:
                continue
            gene_sets[fields[0]] = [g for g in fields[2:] if g]
    return gene_sets


def download_enrichr_library(name: str, path: str | Path) -> Path:
    """Download an Enrichr gene-set library (e.g. ``GO_Biological_Process_2025``) as GMT."""
    from urllib.parse import urlencode
    from urllib.request import urlopen

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    query = urlencode({"mode": "text", "libraryName": name})
    with urlopen(f"{ENRICHR_URL}?{query}", timeout=60) as response:
        path.write_bytes(response.read())
    return path


def add_gene_programs(
    adata: AnnData,
    gene_sets: Mapping[str, Iterable[str]] | str | Path,
    *,
    min_genes: int = 12,
    max_genes: int | None = None,
    case_sensitive: bool = False,
    mask_key: str = "mask",
    names_key: str = "terms",
) -> None:
    """Build the binary gene x program mask the decoder is constrained by.

    Parameters
    ----------
    adata
        Annotated data; modified in place.
    gene_sets
        Mapping from program name to genes, or the path of a GMT file.
    min_genes, max_genes
        Keep programs with at least ``min_genes`` (and at most ``max_genes``)
        genes present in ``adata``.
    case_sensitive
        Match gene symbols exactly. The default ignores case, which lets human
        gene sets be used with mouse data.

    Notes
    -----
    Stores the mask in ``adata.varm[mask_key]`` (``n_vars x n_programs``) and the
    program names in ``adata.uns[names_key]``. Genes are not removed; use
    :func:`filter_genes_in_programs` for that.
    """
    if isinstance(gene_sets, (str, Path)):
        gene_sets = read_gmt(gene_sets)

    def norm(gene: str) -> str:
        return gene if case_sensitive else gene.upper()

    position = {norm(g): i for i, g in enumerate(adata.var_names)}
    names, columns = [], []
    for name, genes in gene_sets.items():
        rows = sorted({position[norm(g)] for g in genes if norm(g) in position})
        if len(rows) >= min_genes and (max_genes is None or len(rows) <= max_genes):
            names.append(name)
            columns.append(rows)
    if not names:
        raise ValueError("No gene set passed the size filters; check gene symbols and min_genes.")

    mask = np.zeros((adata.n_vars, len(names)), dtype=np.int8)
    for j, rows in enumerate(columns):
        mask[rows, j] = 1
    adata.varm[mask_key] = mask
    adata.uns[names_key] = names


def filter_genes_in_programs(
    adata: AnnData, *, min_genes: int = 12, mask_key: str = "mask", names_key: str = "terms"
) -> None:
    """Drop genes outside every program, then programs left with too few genes (in place)."""
    adata._inplace_subset_var(adata.varm[mask_key].sum(axis=1) > 0)
    keep = adata.varm[mask_key].sum(axis=0) >= min_genes
    adata.uns[names_key] = [n for n, k in zip(adata.uns[names_key], keep, strict=True) if k]
    adata.varm[mask_key] = adata.varm[mask_key][:, keep]
    adata._inplace_subset_var(adata.varm[mask_key].sum(axis=1) > 0)


def knn_indices(
    adata: AnnData, k: int = 20, *, distances_key: str = "distances", key_added: str = "knn_indices"
) -> None:
    """Extract each cell's ``k`` nearest neighbours from a precomputed distance graph.

    Reads the sparse matrix ``adata.obsp[distances_key]`` (as written by
    ``scanpy.pp.neighbors``) and stores an
    ``(n_cells, k)`` integer array, nearest first and excluding the cell itself,
    in ``adata.obsm[key_added]``.
    """
    distances = sp.csr_matrix(adata.obsp[distances_key])
    indices = np.empty((adata.n_obs, k), dtype=np.int64)
    for i in range(adata.n_obs):
        start, stop = distances.indptr[i], distances.indptr[i + 1]
        neighbors, dist = distances.indices[start:stop], distances.data[start:stop]
        neighbors, dist = neighbors[neighbors != i], dist[neighbors != i]
        if len(neighbors) < k:
            raise ValueError(
                f"Cell {i} has only {len(neighbors)} neighbours in the graph but k={k}; "
                "recompute neighbours with a larger n_neighbors."
            )
        indices[i] = neighbors[np.argsort(dist, kind="stable")[:k]]
    adata.obsm[key_added] = indices


def moments(
    adata: AnnData,
    *,
    unspliced_layer: str = "unspliced",
    spliced_layer: str = "spliced",
    connectivities_key: str = "connectivities",
) -> None:
    """Smooth unspliced and spliced abundances over the neighbour graph.

    Every cell's abundance is replaced by the mean over itself and the cells it
    is connected to in ``adata.obsp[connectivities_key]`` (first-order moments,
    as in scVelo). The results are stored in ``adata.layers['Mu']`` and
    ``adata.layers['Ms']``.
    """
    graph = sp.csr_matrix(adata.obsp[connectivities_key] > 0, dtype=np.float32)
    graph = ((graph + sp.identity(adata.n_obs, dtype=np.float32, format="csr")) > 0).astype(
        np.float32
    )
    graph = sp.diags(1.0 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    adata.layers["Mu"] = to_dense(graph @ adata.layers[unspliced_layer])
    adata.layers["Ms"] = to_dense(graph @ adata.layers[spliced_layer])


def _shared_counts(adata: AnnData) -> np.ndarray:
    """Per gene, total counts in cells where the gene has both unspliced and spliced reads."""
    u, s = sp.csr_matrix(adata.layers["unspliced"]), sp.csr_matrix(adata.layers["spliced"])
    both = (u > 0).multiply(s > 0)
    return np.asarray((both.multiply(u) + both.multiply(s)).sum(axis=0)).ravel()


def _scale_rows(matrix, factors: np.ndarray):
    if sp.issparse(matrix):
        return (sp.diags(factors) @ matrix).tocsr().astype(np.float32)
    return (np.asarray(matrix) * factors[:, None]).astype(np.float32)


def preprocess(
    adata: AnnData,
    gene_sets: Mapping[str, Iterable[str]] | str | Path,
    *,
    n_top_genes: int = 2000,
    min_shared_counts: int = 20,
    min_genes_per_program: int = 12,
    n_pcs: int = 100,
    n_neighbors: int = 200,
    k: int = 20,
) -> AnnData:
    """Standard pipeline from raw spliced/unspliced counts to model-ready data.

    Expects raw counts in ``adata.layers['unspliced']`` and
    ``adata.layers['spliced']`` and performs the following steps in place:

    1. annotate genes with programs and keep genes that belong to at least one;
    2. keep genes with at least ``min_shared_counts`` counts in cells where
       both unspliced and spliced reads were detected;
    3. normalise each cell to the median library size, separately for total,
       unspliced and spliced counts;
    4. log-transform total expression and keep the ``n_top_genes`` most
       variable genes;
    5. drop programs left with fewer than ``min_genes_per_program`` genes;
    6. build a neighbour graph on ``n_pcs`` principal components and smooth
       unspliced and spliced abundances over ``n_neighbors`` neighbours
       (:func:`moments`);
    7. store the ``k`` nearest neighbours of every cell (:func:`knn_indices`).

    The steps follow the usual scVelo recipe; only scanpy is required.

    Returns
    -------
    The same ``adata``, for convenience.
    """
    import scanpy as sc

    for layer in ("unspliced", "spliced"):
        if layer not in adata.layers:
            raise KeyError(f"adata.layers[{layer!r}] with raw counts is required.")

    # The encoder sees total expression, so gene selection is done on u + s as well.
    adata.X = adata.layers["unspliced"] + adata.layers["spliced"]
    library_size = {
        key: np.asarray((adata.X if key == "X" else adata.layers[key]).sum(axis=1)).ravel()
        for key in ("X", "unspliced", "spliced")
    }

    add_gene_programs(adata, gene_sets, min_genes=min_genes_per_program)
    adata._inplace_subset_var(adata.varm["mask"].sum(axis=1) > 0)
    adata._inplace_subset_var(_shared_counts(adata) >= min_shared_counts)

    for key, size in library_size.items():
        factors = np.median(size) / np.where(size > 0, size, 1.0)
        if key == "X":
            adata.X = _scale_rows(adata.X, factors)
        else:
            adata.layers[key] = _scale_rows(adata.layers[key], factors)

    sc.pp.log1p(adata)
    sc.pp.highly_variable_genes(adata, n_top_genes=min(n_top_genes, adata.n_vars))
    adata._inplace_subset_var(adata.var["highly_variable"].to_numpy())
    filter_genes_in_programs(adata, min_genes=min_genes_per_program)

    n_pcs = min(n_pcs, adata.n_vars - 1, adata.n_obs - 1)
    sc.pp.pca(adata, n_comps=n_pcs)
    sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs)
    moments(adata)
    knn_indices(adata, k=k)
    return adata
