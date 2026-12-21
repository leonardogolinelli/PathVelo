"""Preprocessing: gene programs, neighbour graph and a full pipeline.

Which gene programs to use is a modelling decision. PathVelo ships three
offline, permissive-license (CC0 1.0 / CC BY 4.0) built-in collections
(:func:`list_builtin_gene_sets`: ``"reactome"`` [default], ``"hallmark"``,
and ``"go_bp"``) so you can run :func:`preprocess` without hunting for GMT
files or relying on web APIs. The helpers here also support custom GMT files
and Enrichr downloads (:func:`list_enrichr_libraries`), plus diagnostics and
controls (:func:`program_summary`, :func:`program_overlap`,
:func:`remove_redundant_programs`, and :func:`shuffle_gene_programs`).
"""

from __future__ import annotations

import json
import warnings
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from anndata import AnnData

from ._utils import resolve_preprocess_mode, to_dense

ENRICHR_URL = "https://maayanlab.cloud/Enrichr"

BUILTIN_GENE_SETS: dict[str, str] = {
    "reactome": "Reactome_Pathways_2024.gmt",
    "hallmark": "MSigDB_Hallmark_2020.gmt",
    "go_bp": "GO_Biological_Process_2025.gmt",
}

BUILTIN_CELL_TYPE_PRIORS: dict[str, str] = {
    "broad_lineages": "broad_lineages.json",
    "pbmc": "pbmc.json",
    "immune": "immune.json",
    "asctb_pancreas": "asctb_pancreas.json",
    "asctb_lung": "asctb_lung.json",
    "broad_lineages_mouse": "broad_lineages_mouse.json",
    "immune_mouse": "immune_mouse.json",
    "pancreas_mouse": "pancreas_mouse.json",
    "brain_mouse": "brain_mouse.json",
}


def read_gmt(path: str | Path) -> dict[str, list[str]]:
    """Read a GMT file (``name <tab> description <tab> gene ...``) into a dict."""
    gene_sets: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            fields = [f.strip() for f in line.rstrip("\n").split("\t")]
            if len(fields) < 3 or not fields[0]:
                continue
            gene_sets[fields[0]] = [g for g in fields[2:] if g]
    return gene_sets


def list_builtin_gene_sets() -> list[str]:
    """Return the names of the bundled offline gene-set panels.

    Any returned name (``"reactome"``, ``"hallmark"``, ``"go_bp"``) can be
    passed directly to :func:`preprocess`, :func:`add_gene_programs`, or
    :func:`load_builtin_gene_sets` without internet access.
    """
    return list(BUILTIN_GENE_SETS)


def load_builtin_gene_sets(name: str = "reactome") -> dict[str, list[str]]:
    """Load one of PathVelo's bundled offline gene-set collections.

    Parameters
    ----------
    name
        One of :func:`list_builtin_gene_sets` (``"reactome"`` [default, CC0 1.0],
        ``"hallmark"`` [MSigDB Hallmarks, CC BY 4.0], or ``"go_bp"`` [Gene
        Ontology Biological Process, CC BY 4.0]).
    """
    key = name.strip().lower()
    if key not in BUILTIN_GENE_SETS:
        avail = ", ".join(repr(k) for k in BUILTIN_GENE_SETS)
        raise ValueError(f"Unknown built-in gene set {name!r}; choose from {avail}.")
    res = resources.files("pathvelo").joinpath("data", "gene_sets", BUILTIN_GENE_SETS[key])
    with resources.as_file(res) as path:
        return read_gmt(path)


def _resolve_gene_sets(
    gene_sets: Mapping[str, Iterable[str] | Mapping[str, float]] | str | Path,
) -> Mapping[str, Iterable[str] | Mapping[str, float]]:
    if isinstance(gene_sets, str):
        key = gene_sets.strip().lower()
        if key in BUILTIN_GENE_SETS and not Path(gene_sets).is_file():
            return load_builtin_gene_sets(key)
        path = Path(gene_sets)
        if not path.is_file():
            avail = ", ".join(repr(k) for k in BUILTIN_GENE_SETS)
            raise FileNotFoundError(
                f"Gene-set file {gene_sets!r} not found. Pass a path to an existing GMT "
                f"file or one of the built-in panels: {avail}."
            )
        return read_gmt(path)
    if isinstance(gene_sets, Path):
        return read_gmt(gene_sets)
    return gene_sets


def _drop_subset_cell_types(
    entries: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Deterministically drop cell types whose positive markers are a subset of another."""
    items = [(k, frozenset(v["pos"]), v) for k, v in entries.items()]
    items.sort(key=lambda t: (-len(t[1]), t[0]))
    kept: list[tuple[str, frozenset[str], dict[str, Any]]] = []
    for k, s, v in items:
        if any(s.issubset(prev_s) for _, prev_s, _ in kept):
            continue
        kept.append((k, s, v))
    kept.sort(key=lambda t: t[0])
    return {k: v for k, _, v in kept}


def _read_builtin_prior_payload(name: str) -> dict[str, Any]:
    key = name.strip().lower()
    if key not in BUILTIN_CELL_TYPE_PRIORS:
        avail = ", ".join(repr(k) for k in BUILTIN_CELL_TYPE_PRIORS)
        raise ValueError(f"Unknown built-in cell-type prior {name!r}; choose from {avail}.")
    res = resources.files("pathvelo").joinpath(
        "data", "cell_type_priors", BUILTIN_CELL_TYPE_PRIORS[key]
    )
    with resources.as_file(res) as path:
        return json.loads(path.read_text(encoding="utf-8"))


def list_builtin_cell_type_priors(*, species: str | None = None) -> pd.DataFrame:
    """Return metadata for PathVelo's bundled offline CC BY 4.0 cell-type priors.

    Any name in the returned ``name`` column (human: ``"broad_lineages"``,
    ``"pbmc"``, ``"immune"``, ``"asctb_pancreas"``, ``"asctb_lung"``; mouse:
    ``"broad_lineages_mouse"``, ``"immune_mouse"``, ``"pancreas_mouse"``,
    ``"brain_mouse"``) can be passed directly to
    :func:`load_builtin_cell_type_prior` or :func:`pathvelo.tl.annotate_cell_types`
    without internet access.

    Parameters
    ----------
    species
        Optional filter: ``None`` (default, all packs), ``"human"``, or ``"mouse"``.
    """
    sp_filter: str | None = None
    if species is not None:
        sp_filter = str(species).strip().lower()
        if sp_filter not in ("human", "mouse"):
            raise ValueError(f"Unknown species {species!r}; choose 'human', 'mouse', or None.")
    rows = []
    for name in BUILTIN_CELL_TYPE_PRIORS:
        payload = _read_builtin_prior_payload(name)
        pack_species = str(payload.get("species", "human"))
        if sp_filter is not None and pack_species.lower() != sp_filter:
            continue
        cts = payload.get("cell_types", {})
        all_genes = {
            g
            for info in cts.values()
            for g in list(info.get("pos", [])) + list(info.get("neg", []))
        }
        has_neg = any(bool(info.get("neg")) for info in cts.values())
        rows.append(
            {
                "name": name,
                "species": pack_species,
                "n_cell_types": len(cts),
                "n_genes": len(all_genes),
                "has_negatives": has_neg,
                "source": str(payload.get("source", "")),
                "version": str(payload.get("version", "")),
                "license": str(payload.get("license", "")),
            }
        )
    return pd.DataFrame(rows)


def load_builtin_cell_type_prior(
    name: str,
    *,
    include_metadata: bool = False,
) -> dict[str, dict[str, list[str]]] | tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Load one of PathVelo's bundled offline CC BY 4.0 cell-type prior packs.

    Parameters
    ----------
    name
        One of ``"broad_lineages"``, ``"pbmc"``, ``"immune"``,
        ``"asctb_pancreas"``, ``"asctb_lung"`` (human) or
        ``"broad_lineages_mouse"``, ``"immune_mouse"``, ``"pancreas_mouse"``,
        ``"brain_mouse"`` (mouse; see :func:`list_builtin_cell_type_priors`).
    include_metadata
        If ``True``, return ``(prior_dict, metadata)`` including species, source,
        version, license, and Cell Ontology ``cl_id`` mappings.
    """
    payload = _read_builtin_prior_payload(name)
    cts = payload.get("cell_types", {})
    prior = {
        str(ct): {
            "pos": [str(g) for g in info.get("pos", [])],
            "neg": [str(g) for g in info.get("neg", [])],
        }
        for ct, info in cts.items()
    }
    if not include_metadata:
        return prior
    meta = {
        "name": payload.get("name", name),
        "species": payload.get("species", "human"),
        "source": payload.get("source"),
        "source_url": payload.get("source_url"),
        "title": payload.get("title"),
        "version": payload.get("version"),
        "license": payload.get("license"),
        "license_url": payload.get("license_url"),
        "cl_ids": {
            str(ct): info.get("cl_id") for ct, info in cts.items() if info.get("cl_id") is not None
        },
    }
    return prior, meta


def parse_asctb_json(
    source: str | Path | Mapping[str, Any],
    *,
    hgnc_map: Mapping[str, str] | None = None,
    min_genes: int = 3,
    drop_subsets: bool = True,
    include_metadata: bool = False,
) -> dict[str, dict[str, list[str]]] | tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Parse a HuBMAP Human Reference Atlas ASCT+B JSON-LD table into a cell-type prior.

    Uses strictly ``gene_marker_list`` entries (ignoring flow-cytometry
    ``protein_marker_list`` isoform annotations), filters to cell types with at
    least ``min_genes`` unique symbols, and optionally drops degenerate
    strict-subset or exact-duplicate entries.

    Parameters
    ----------
    source
        Path to a local HuBMAP ASCT+B JSON-LD file or an already-parsed mapping.
    hgnc_map
        Optional mapping from ``"HGNC:xxxxx"`` identifiers to official HGNC gene
        symbols (recommended for ASCT+B tables whose ``ccf_pref_label`` entries
        use prose gene names, such as ``pancreas v1.5``). When omitted, gene
        symbols are read from ``ccf_pref_label``.
    min_genes
        Minimum number of unique gene markers required per cell type (default ``3``).
    drop_subsets
        If ``True`` (default), drop cell types whose positive marker set is a
        subset of (or identical to) another cell type in the same table.
    include_metadata
        If ``True``, return ``(prior_dict, metadata)``.
    """
    if min_genes < 1:
        raise ValueError("min_genes must be >= 1.")
    if isinstance(source, (str, Path)):
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
    else:
        raw = dict(source)
    if not isinstance(raw.get("data"), Mapping) or "asctb_record" not in raw["data"]:
        raise ValueError(
            "Input does not look like a HuBMAP ASCT+B JSON-LD document "
            "(missing data['asctb_record'])."
        )

    meta_in = raw.get("metadata", {}) if isinstance(raw.get("metadata"), Mapping) else {}
    data = raw["data"]
    ct_label: dict[str, str] = {
        str(c["id"]): str(c.get("ccf_pref_label", c["id"]))
        for c in data.get("cell_types", [])
        if isinstance(c, Mapping) and "id" in c
    }
    ct_pos: dict[str, set[str]] = defaultdict(set)

    for rec in data.get("asctb_record", []):
        if not isinstance(rec, Mapping):
            continue
        cts = rec.get("cell_type_list", [])
        if not cts:
            continue
        leaf = cts[-1]
        cid = str(leaf.get("source_concept") or leaf.get("ccf_pref_label") or "").strip()
        if not cid:
            continue
        if cid not in ct_label:
            ct_label[cid] = str(leaf.get("ccf_pref_label", cid)).strip() or cid
        for bm in rec.get("gene_marker_list", []):
            if not isinstance(bm, Mapping):
                continue
            bid = str(bm.get("source_concept", "")).strip()
            lbl = str(bm.get("ccf_pref_label", "")).strip()
            sym = hgnc_map.get(bid) if (hgnc_map is not None and bid) else None
            if not sym and lbl:
                sym = lbl
            if sym:
                ct_pos[cid].add(str(sym))

    by_label: dict[str, dict[str, Any]] = {}
    for cid, genes in sorted(ct_pos.items()):
        if len(genes) < min_genes:
            continue
        label = ct_label.get(cid, cid).strip() or cid
        if label in by_label:
            by_label[label]["pos"] = sorted(set(by_label[label]["pos"]) | genes)
        else:
            by_label[label] = {
                "cl_id": cid if cid.startswith("CL:") else None,
                "pos": sorted(genes),
                "neg": [],
            }

    if drop_subsets:
        by_label = _drop_subset_cell_types(by_label)

    prior = {
        lbl: {"pos": list(info["pos"]), "neg": list(info["neg"])} for lbl, info in by_label.items()
    }
    if not include_metadata:
        return prior
    meta_out = {
        "source": "HuBMAP ASCT+B",
        "species": "human",
        "title": meta_in.get("title"),
        "version": meta_in.get("version"),
        "license": meta_in.get("license"),
        "cl_ids": {
            lbl: info["cl_id"] for lbl, info in by_label.items() if info.get("cl_id") is not None
        },
    }
    return prior, meta_out


def _normalize_prior_mapping(
    raw: Mapping[str, Sequence[str] | Mapping[str, Sequence[str]]],
) -> dict[str, dict[str, list[str]]]:
    """Normalize a user prior mapping into ``{ct: {'pos': [...], 'neg': [...]}}``."""
    out: dict[str, dict[str, list[str]]] = {}
    for ct, spec in raw.items():
        ct_name = str(ct).strip()
        if not ct_name:
            raise ValueError("Cell-type names in prior must be non-empty strings.")
        if ct_name == "Unassigned":
            raise ValueError(
                "'Unassigned' is reserved for abstained cells and cannot be a prior key."
            )
        if isinstance(spec, Mapping):
            unknown = set(spec) - {"pos", "neg", "cl_id"}
            if unknown:
                raise ValueError(
                    f"Prior entry for {ct_name!r} has unsupported keys {sorted(unknown)!r}; "
                    "expected 'pos' and optional 'neg'."
                )
            pos_raw = spec.get("pos", [])
            neg_raw = spec.get("neg", [])
            if isinstance(pos_raw, (str, bytes)) or isinstance(neg_raw, (str, bytes)):
                raise TypeError(
                    f"Prior 'pos'/'neg' for {ct_name!r} must be sequences of gene names, not str."
                )
            pos = list(dict.fromkeys(str(g).strip() for g in pos_raw if str(g).strip()))
            pos_set = set(pos)
            neg = list(
                dict.fromkeys(
                    str(g).strip()
                    for g in neg_raw
                    if str(g).strip() and str(g).strip() not in pos_set
                )
            )
        elif isinstance(spec, (str, bytes)):
            raise TypeError(
                f"Prior entry for {ct_name!r} must be a sequence of gene names or a "
                "{'pos': ..., 'neg': ...} mapping, not str."
            )
        else:
            pos = list(dict.fromkeys(str(g).strip() for g in spec if str(g).strip()))
            neg = []
        if not pos:
            raise ValueError(f"Prior entry for {ct_name!r} has no positive markers.")
        out[ct_name] = {"pos": pos, "neg": neg}
    if not out:
        raise ValueError("Cell-type prior is empty.")
    return out


def _resolve_cell_type_prior(
    prior: str | Path | Mapping[str, Sequence[str] | Mapping[str, Sequence[str]]],
) -> tuple[dict[str, dict[str, list[str]]], dict[str, Any]]:
    """Resolve built-in prior pack, local JSON/ASCT+B/GMT path, or Python mapping."""
    if isinstance(prior, str):
        key = prior.strip().lower()
        if key in BUILTIN_CELL_TYPE_PRIORS and not Path(prior).is_file():
            return load_builtin_cell_type_prior(key, include_metadata=True)
        path = Path(prior)
        if not path.is_file():
            avail = ", ".join(repr(k) for k in BUILTIN_CELL_TYPE_PRIORS)
            raise FileNotFoundError(
                f"Cell-type prior file {prior!r} not found. Pass an existing .json/.gmt file, "
                f"a Python mapping, or one of the built-in priors: {avail}."
            )
        return _resolve_cell_type_prior(path)
    if isinstance(prior, Path):
        suffix = prior.suffix.lower()
        if suffix == ".gmt":
            raw_gmt = read_gmt(prior)
            return _normalize_prior_mapping(raw_gmt), {"source": "gmt", "path": str(prior.name)}
        payload = json.loads(prior.read_text(encoding="utf-8"))
        if (
            isinstance(payload, Mapping)
            and isinstance(payload.get("data"), Mapping)
            and ("asctb_record" in payload["data"])
        ):
            return parse_asctb_json(payload, include_metadata=True)
        if isinstance(payload, Mapping) and payload.get("format") == "pathvelo_cell_type_prior_v1":
            cts = payload.get("cell_types", {})
            norm = _normalize_prior_mapping(cts)
            meta = {
                k: payload.get(k)
                for k in ("name", "species", "source", "source_url", "title", "version", "license")
                if payload.get(k) is not None
            }
            return norm, meta
        if isinstance(payload, Mapping):
            return _normalize_prior_mapping(payload), {"source": "json", "path": str(prior.name)}
        raise ValueError(f"Unsupported JSON prior structure in {prior}.")
    if isinstance(prior, Mapping):
        return _normalize_prior_mapping(prior), {"source": "custom_mapping"}
    raise TypeError(
        "prior must be a built-in prior name, a path to a .json/.gmt file, or a mapping."
    )


def _log1p_sparse_safe(matrix: Any) -> Any:
    """Apply ``log1p`` in-place on a copied CSR matrix without densifying (or dense float32)."""
    if sp.issparse(matrix):
        out = matrix.tocsr().astype(np.float32, copy=True)
        np.maximum(out.data, 0.0, out=out.data)
        np.log1p(out.data, out=out.data)
        return out
    arr = np.asarray(matrix, dtype=np.float32)
    return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)


def list_enrichr_libraries() -> pd.DataFrame:
    """Gene-set libraries available from Enrichr, one row per library.

    The ``libraryName`` column holds the names accepted by
    :func:`download_enrichr_library`; ``numTerms``, ``geneCoverage`` and
    ``genesPerTerm`` give a first idea of how large and how fine-grained a
    library is. Most libraries use human gene symbols.
    """
    import json
    from urllib.request import urlopen

    with urlopen(f"{ENRICHR_URL}/datasetStatistics", timeout=60) as response:
        libraries = json.load(response)["statistics"]
    return pd.DataFrame(libraries).sort_values("libraryName", ignore_index=True)


def download_enrichr_library(name: str, path: str | Path) -> Path:
    """Download an Enrichr gene-set library (e.g. ``MSigDB_Hallmark_2020``) as GMT.

    See :func:`list_enrichr_libraries` for the available names. Online Enrichr
    libraries are subject to Enrichr's terms of service and each upstream
    database's license.
    """
    from urllib.parse import urlencode
    from urllib.request import urlopen

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    query = urlencode({"mode": "text", "libraryName": name})
    with urlopen(f"{ENRICHR_URL}/geneSetLibrary?{query}", timeout=60) as response:
        path.write_bytes(response.read())
    return path


def regulons_from_dataframe(
    df: pd.DataFrame,
    *,
    source_col: str = "source",
    target_col: str = "target",
    weight_col: str | None = "weight",
    exclude_self: bool = True,
    case_sensitive: bool = False,
) -> dict[str, dict[str, float]] | dict[str, list[str]]:
    """Build a regulator -> target gene-set dictionary from an edge table.

    Accepts any tidy DataFrame of TF-target or regulator-target edges (for
    example CollecTRI, SIGNOR, or ChIP-Atlas target tables) and converts it into
    the mapping format accepted by :func:`add_gene_programs` and
    :func:`preprocess`.

    Parameters
    ----------
    df
        Edge table containing regulator and target columns (and optionally a
        numeric activation/repression sign column).
    source_col, target_col
        Column names holding regulator (program) and target gene symbols.
    weight_col
        Optional column holding numeric edge signs/weights (default
        ``'weight'``). Duplicate ``(source, target)`` entries are summed and
        mapped through ``np.sign`` to unit ``+1.0`` / ``-1.0`` polarity
        (exact ``0.0`` ties where contradictory signs cancel are dropped).
        Pass ``None`` to build an unsigned ``dict[str, list[str]]``.
    exclude_self
        If ``True`` (default), drop autoregulatory self-edges where the
        regulator appears in its own target list. Excluding regulators avoids
        encoding noisy, high-dropout TF mRNA directly into its own regulon and
        keeps TF-activity vs. TF-mRNA correlations strictly non-circular.
    case_sensitive
        Whether self-edge and duplicate-target matching are case-sensitive
        (default ``False``).
    """
    required = [source_col, target_col] + ([weight_col] if weight_col is not None else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required column(s) in regulon DataFrame: {missing}")

    def _norm(sym: str) -> str:
        return sym if case_sensitive else sym.upper()

    if weight_col is None:
        unsigned_out: dict[str, list[str]] = {}
        seen_per_src: dict[str, set[str]] = defaultdict(set)
        for src, tgt in zip(df[source_col], df[target_col], strict=True):
            if pd.isna(src) or pd.isna(tgt):
                continue
            s_str, t_str = str(src).strip(), str(tgt).strip()
            if not s_str or not t_str:
                continue
            t_key = _norm(t_str)
            if exclude_self and _norm(s_str) == t_key:
                continue
            if t_key not in seen_per_src[s_str]:
                seen_per_src[s_str].add(t_key)
                unsigned_out.setdefault(s_str, []).append(t_str)
        return unsigned_out

    weights_raw = pd.to_numeric(df[weight_col], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(weights_raw).all():
        raise ValueError(f"Column {weight_col!r} contains NaN or infinite weights.")

    sums_per_src: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    canon_tgt: dict[str, dict[str, str]] = defaultdict(dict)
    for src, tgt, w in zip(df[source_col], df[target_col], weights_raw, strict=True):
        if pd.isna(src) or pd.isna(tgt):
            continue
        s_str, t_str = str(src).strip(), str(tgt).strip()
        if not s_str or not t_str:
            continue
        t_key = _norm(t_str)
        if exclude_self and _norm(s_str) == t_key:
            continue
        if t_key not in canon_tgt[s_str]:
            canon_tgt[s_str][t_key] = t_str
        sums_per_src[s_str][t_key] += float(w)

    signed_out: dict[str, dict[str, float]] = {}
    for s_str, t_map in sums_per_src.items():
        targets: dict[str, float] = {}
        for t_key, w_sum in t_map.items():
            sgn = float(np.sign(w_sum))
            if sgn != 0.0:
                targets[canon_tgt[s_str][t_key]] = sgn
        if targets:
            signed_out[s_str] = targets
    return signed_out


def add_gene_programs(
    adata: AnnData,
    gene_sets: Mapping[str, Iterable[str] | Mapping[str, float]] | str | Path = "reactome",
    *,
    min_genes: int = 12,
    max_genes: int | None = None,
    n_unannotated: int = 0,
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
        Built-in panel name (``"reactome"`` [default, CC0 1.0],
        ``"hallmark"`` [CC BY 4.0], or ``"go_bp"`` [CC BY 4.0]; see
        :func:`list_builtin_gene_sets`), path to a local GMT file, or a
        mapping from program name to either an unsigned iterable of gene
        symbols (``["G1", "G2"]``) or a signed target mapping
        (``{"G1": +1.0, "G2": -1.0}``), e.g. from :func:`regulons_from_dataframe`.
        Mixed dictionaries combining unsigned pathways and signed regulons are
        supported.
    min_genes, max_genes
        Keep programs with at least ``min_genes`` (and at most ``max_genes``)
        genes present in ``adata``.
    n_unannotated
        Optional number of block-diagonal unannotated residual factors covering
        genes absent from every annotated program (default ``0``). Useful when
        working with small or sparse gene-set collections (e.g. WikiPathways or
        a TF regulon panel in splicing mode) so high-variance unannotated genes
        still inform Regime 2 velocity without stealing variance from annotated
        programs.
    case_sensitive
        Match gene symbols exactly. The default ignores case, which lets human
        gene sets be used with mouse data.

    Notes
    -----
    Stores the mask in ``adata.varm[mask_key]`` (``n_vars x n_programs``) and the
    program names in ``adata.uns[names_key]``. When any kept program provides
    signed target weights, stores unit ``{-1, 0, +1}`` prior signs in
    ``adata.varm[f"{mask_key}_signs"]`` (``0`` on unsigned programs and any
    unannotated factors). Genes are not removed; use
    :func:`filter_genes_in_programs` for that.
    """
    if n_unannotated < 0:
        raise ValueError("n_unannotated must be non-negative.")
    gene_sets = _resolve_gene_sets(gene_sets)

    def norm(gene: str) -> str:
        return gene if case_sensitive else gene.upper()

    position = {norm(g): i for i, g in enumerate(adata.var_names)}
    names: list[str] = []
    columns: list[list[int]] = []
    col_signs: list[dict[int, int] | None] = []
    has_any_signs = False

    for name, genes in gene_sets.items():
        if isinstance(genes, Mapping):
            row_sums: dict[int, float] = defaultdict(float)
            for g, w in genes.items():
                w_f = float(w)
                if not np.isfinite(w_f):
                    raise ValueError(
                        f"Non-finite sign/weight ({w!r}) for gene {g!r} in program {name!r}."
                    )
                idx = position.get(norm(str(g)))
                if idx is not None:
                    row_sums[idx] += w_f
            signed_rows: dict[int, int] = {}
            for idx in sorted(row_sums):
                sgn = int(np.sign(row_sums[idx]))
                if sgn != 0:
                    signed_rows[idx] = sgn
            rows = list(signed_rows.keys())
            if len(rows) >= min_genes and (max_genes is None or len(rows) <= max_genes):
                names.append(name)
                columns.append(rows)
                col_signs.append(signed_rows)
                has_any_signs = True
        else:
            rows = sorted({position[norm(str(g))] for g in genes if norm(str(g)) in position})
            if len(rows) >= min_genes and (max_genes is None or len(rows) <= max_genes):
                names.append(name)
                columns.append(rows)
                col_signs.append(None)
    if not names:
        raise ValueError("No gene set passed the size filters; check gene symbols and min_genes.")

    mask = np.zeros((adata.n_vars, len(names)), dtype=np.int8)
    mask_signs = np.zeros((adata.n_vars, len(names)), dtype=np.int8) if has_any_signs else None
    for j, (rows, s_map) in enumerate(zip(columns, col_signs, strict=True)):
        mask[rows, j] = 1
        if mask_signs is not None and s_map is not None:
            for r_idx, sgn in s_map.items():
                mask_signs[r_idx, j] = sgn

    n_annotated = len(names)
    if n_unannotated > 0:
        orphans = mask.sum(axis=1) == 0
        n_orph = int(orphans.sum())
        if n_orph > 0:
            r = min(n_unannotated, n_orph)
            extra = np.zeros((adata.n_vars, r), dtype=np.int8)
            extra[orphans, :] = 1
            mask = np.concatenate([mask, extra], axis=1)
            if mask_signs is not None:
                mask_signs = np.concatenate(
                    [mask_signs, np.zeros((adata.n_vars, r), dtype=np.int8)], axis=1
                )
            names = names + [f"unannotated_{i}" for i in range(r)]
        _set_n_annotated(adata, mask_key, n_annotated)
    else:
        _set_n_annotated(adata, mask_key, None)

    adata.varm[mask_key] = mask
    signs_key = f"{mask_key}_signs"
    if mask_signs is not None:
        adata.varm[signs_key] = mask_signs
    elif signs_key in adata.varm:
        del adata.varm[signs_key]
    adata.uns[names_key] = names


def _get_n_annotated(adata: AnnData, mask_key: str, n_total: int) -> int | None:
    """Return stored annotated-program count for ``mask_key``, or ``None`` if unset."""
    by_mask = adata.uns.get("_n_annotated_programs_by_mask")
    if isinstance(by_mask, Mapping) and mask_key in by_mask:
        val = int(by_mask[mask_key])
        return val if 0 <= val <= n_total else None
    if mask_key == "mask" and "n_annotated_programs" in adata.uns:
        val = int(adata.uns["n_annotated_programs"])
        return val if 0 <= val <= n_total else None
    return None


def _set_n_annotated(adata: AnnData, mask_key: str, value: int | None) -> None:
    """Persist (or clear) the annotated-program count scoped to ``mask_key``."""
    by_mask = dict(adata.uns.get("_n_annotated_programs_by_mask", {}))
    if value is None:
        by_mask.pop(mask_key, None)
        if mask_key == "mask" and "n_annotated_programs" in adata.uns:
            del adata.uns["n_annotated_programs"]
    else:
        by_mask[mask_key] = int(value)
        if mask_key == "mask":
            adata.uns["n_annotated_programs"] = int(value)
    if by_mask:
        adata.uns["_n_annotated_programs_by_mask"] = by_mask
    elif "_n_annotated_programs_by_mask" in adata.uns:
        del adata.uns["_n_annotated_programs_by_mask"]


def filter_genes_in_programs(
    adata: AnnData, *, min_genes: int = 12, mask_key: str = "mask", names_key: str = "terms"
) -> None:
    """Drop genes outside every program, then programs left with too few genes (in place)."""
    adata._inplace_subset_var(adata.varm[mask_key].sum(axis=1) > 0)
    mask = np.asarray(adata.varm[mask_key])
    n_ann = _get_n_annotated(adata, mask_key, mask.shape[1])
    keep = mask.sum(axis=0) >= min_genes
    if not np.any(keep):
        pre_meta = adata.uns.get("pathvelo_preprocess")
        raw_hint = (
            " (input count layers also appeared pre-normalized rather than raw integer counts)"
            if isinstance(pre_meta, Mapping) and pre_meta.get("raw_looks_valid") is False
            else ""
        )
        raise ValueError(
            f"No gene program survived min_genes={min_genes} under mask_key={mask_key!r}; "
            f"relax min_genes or choose a broader gene-set collection{raw_hint}."
        )
    adata.uns[names_key] = [n for n, k in zip(adata.uns[names_key], keep, strict=True) if k]
    adata.varm[mask_key] = mask[:, keep]
    signs_key = f"{mask_key}_signs"
    if signs_key in adata.varm and np.asarray(adata.varm[signs_key]).shape == mask.shape:
        adata.varm[signs_key] = np.asarray(adata.varm[signs_key])[:, keep]
    if n_ann is not None:
        new_n_ann = int(keep[:n_ann].sum())
        has_unann = int(keep[n_ann:].sum()) > 0
        _set_n_annotated(adata, mask_key, new_n_ann if has_unann else None)
    adata._inplace_subset_var(adata.varm[mask_key].sum(axis=1) > 0)


def program_overlap(
    adata: AnnData, *, mask_key: str = "mask", names_key: str = "terms"
) -> pd.DataFrame:
    """Jaccard index between every pair of gene programs, on the genes present in ``adata``.

    Two programs that are distinct genome-wide can be nearly identical once
    restricted to the genes of a dataset, which is why this is computed on the
    mask rather than on the original gene sets.
    """
    mask = np.asarray(adata.varm[mask_key], dtype=np.float64)
    shared = mask.T @ mask
    size = np.diag(shared)
    union = size[:, None] + size[None, :] - shared
    raw_names = adata.uns.get(names_key)
    names = pd.Index(
        [str(n) for n in raw_names]
        if raw_names is not None and len(raw_names) == mask.shape[1]
        else [f"GP_{i}" for i in range(mask.shape[1])],
        name="program",
    )
    return pd.DataFrame(shared / np.maximum(union, 1), index=names, columns=names)


def program_summary(
    adata: AnnData, *, mask_key: str = "mask", names_key: str = "terms"
) -> pd.Series:
    """Size, coverage and redundancy of the gene programs attached to ``adata``.

    Worth a look before training: many large, overlapping programs constrain
    the decoder very little, while few small ones leave most genes uncovered.

    Returns
    -------
    ``n_programs`` and ``n_genes``; ``genes_without_program`` (these cannot be
    modelled and are removed by :func:`preprocess`); the median and maximum
    number of genes per program and of programs per gene; ``mask_density``
    (fraction of gene-program pairs that are allowed); and, per program, the
    median of its highest Jaccard overlap with any other program together with
    the number of programs whose highest overlap exceeds 0.5.
    """
    mask = np.asarray(adata.varm[mask_key])
    overlap = program_overlap(adata, mask_key=mask_key, names_key=names_key).to_numpy().copy()
    np.fill_diagonal(overlap, 0)
    nearest = overlap.max(axis=1) if mask.shape[1] > 1 else np.zeros(mask.shape[1])
    per_program, per_gene = mask.sum(axis=0), mask.sum(axis=1)
    return pd.Series(
        {
            "n_programs": mask.shape[1],
            "n_genes": mask.shape[0],
            "genes_without_program": int((per_gene == 0).sum()),
            "median_genes_per_program": float(np.median(per_program)),
            "max_genes_per_program": int(per_program.max()),
            "median_programs_per_gene": float(np.median(per_gene)),
            "max_programs_per_gene": int(per_gene.max()),
            "mask_density": float(mask.mean()),
            "median_highest_overlap": float(np.median(nearest)),
            "programs_with_overlap_above_0.5": int((nearest > 0.5).sum()),
        },
        name="gene_programs",
    )


def remove_redundant_programs(
    adata: AnnData, max_overlap: float = 0.5, *, mask_key: str = "mask", names_key: str = "terms"
) -> list[str]:
    """Drop gene programs that nearly duplicate a larger one (in place).

    Programs are visited from largest to smallest, and a program is kept only
    if its Jaccard overlap with every program kept so far is at most
    ``max_overlap``. Genes are not removed. Trailing unannotated orphan factors
    (when ``n_unannotated > 0``) are preserved untouched.

    Returns
    -------
    Names of the programs that were removed.
    """
    mask = np.asarray(adata.varm[mask_key])
    n_total = mask.shape[1]
    n_ann = _get_n_annotated(adata, mask_key, n_total)
    n_dedup = n_total if n_ann is None else n_ann

    overlap = program_overlap(adata, mask_key=mask_key, names_key=names_key).to_numpy()
    size = mask[:, :n_dedup].sum(axis=0)
    kept: list[int] = []
    for p in np.argsort(-size, kind="stable"):
        if all(overlap[p, q] <= max_overlap for q in kept):
            kept.append(int(p))
    keep = np.zeros(n_total, dtype=bool)
    keep[kept] = True
    if n_dedup < n_total:
        keep[n_dedup:] = True
    names = list(adata.uns[names_key])
    adata.uns[names_key] = [n for n, k in zip(names, keep, strict=True) if k]
    adata.varm[mask_key] = mask[:, keep]
    signs_key = f"{mask_key}_signs"
    if signs_key in adata.varm and np.asarray(adata.varm[signs_key]).shape == mask.shape:
        adata.varm[signs_key] = np.asarray(adata.varm[signs_key])[:, keep]
    if n_ann is not None:
        _set_n_annotated(adata, mask_key, int(keep[:n_ann].sum()))
    return [n for n, k in zip(names, keep, strict=True) if not k]


def shuffle_gene_programs(
    adata: AnnData, *, seed: int = 0, mask_key: str = "mask", key_added: str = "mask_shuffled"
) -> None:
    """Control mask in which the gene programs keep their structure but lose their meaning.

    The rows (genes) of the mask are permuted. Every program keeps its size,
    every pair of programs keeps its overlap and the number of programs per
    gene keeps its distribution; only *which* genes belong together is random.
    Train a second model with ``PathVelo(adata, mask_key=key_added)``: whatever
    the annotated programs achieve beyond this control is what the annotation
    itself contributes.
    """
    permutation = np.random.default_rng(seed).permutation(adata.n_vars)
    src_mask = np.asarray(adata.varm[mask_key])
    adata.varm[key_added] = src_mask[permutation]
    signs_key = f"{mask_key}_signs"
    if signs_key in adata.varm and np.asarray(adata.varm[signs_key]).shape == src_mask.shape:
        adata.varm[f"{key_added}_signs"] = np.asarray(adata.varm[signs_key])[permutation]


def knn_indices(
    adata: AnnData,
    k: int = 20,
    *,
    distances_key: str = "distances",
    key_added: str = "knn_indices",
    allow_pad: bool = False,
) -> None:
    """Extract each cell's ``k`` nearest neighbours from a precomputed distance graph.

    Reads the sparse matrix ``adata.obsp[distances_key]`` (as written by
    :func:`neighbor_graph` or ``scanpy.pp.neighbors``) and stores an
    ``(n_cells, k)`` integer array, nearest first and excluding the cell itself,
    in ``adata.obsm[key_added]``.

    When ``allow_pad=True`` (used for small replicate batches), cells with fewer
    than ``k`` neighbours in their batch are padded with their own index ``i``
    (so padded slots contribute zero neighbour displacement rather than
    over-weighting distant cells).
    """
    distances = sp.csr_matrix(adata.obsp[distances_key])
    indices = np.empty((adata.n_obs, k), dtype=np.int64)
    for i in range(adata.n_obs):
        start, stop = distances.indptr[i], distances.indptr[i + 1]
        neighbors, dist = distances.indices[start:stop], distances.data[start:stop]
        neighbors, dist = neighbors[neighbors != i], dist[neighbors != i]
        order = np.argsort(dist, kind="stable")
        if len(neighbors) < k:
            if not allow_pad:
                raise ValueError(
                    f"Cell {i} has only {len(neighbors)} neighbours in the graph but k={k}; "
                    "recompute neighbours with a larger n_neighbors."
                )
            ordered = neighbors[order]
            # Pad small batches with self (i) so padded slots contribute zero displacement
            # instead of over-weighting the furthest neighbour.
            pad = np.full(k - len(ordered), i, dtype=np.int64)
            indices[i] = np.concatenate([ordered, pad])
        else:
            indices[i] = neighbors[order[:k]]
    adata.obsm[key_added] = indices


def neighbor_graph(
    adata: AnnData,
    n_neighbors: int = 30,
    *,
    use_rep: str = "X_pca",
    n_pcs: int | None = None,
    batch_key: str | None = None,
) -> None:
    """Exact nearest-neighbour graph in a low-dimensional representation.

    Writes ``adata.obsp['distances']`` (each cell's ``n_neighbors - 1`` nearest
    cells, as scanpy does), ``adata.obsp['connectivities']`` (1 where either
    cell is among the other's neighbours) and ``adata.uns['neighbors']``.

    When ``batch_key`` is given (a column of ``adata.obs``), neighbours are
    searched strictly within each batch so moment smoothing and splicing
    targets never mix cells from different technical replicates.
    """
    from sklearn.neighbors import NearestNeighbors

    x = np.asarray(adata.obsm[use_rep])[:, :n_pcs]
    shape = (adata.n_obs, adata.n_obs)

    if batch_key is None:
        k = min(n_neighbors, adata.n_obs) - 1
        distance, index = NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x)
        rows = np.repeat(np.arange(adata.n_obs), k + 1)
        keep = index.ravel() != rows  # drop each cell itself, wherever it was returned
        all_rows = rows[keep]
        all_cols = index.ravel()[keep]
        all_dist = distance.ravel()[keep]
    else:
        batches = adata.obs[batch_key].astype(str).to_numpy()
        row_parts, col_parts, dist_parts = [], [], []
        for b in np.unique(batches):
            idx = np.flatnonzero(batches == b)
            if len(idx) < 2:
                continue
            k_b = min(n_neighbors, len(idx)) - 1
            distance, local = NearestNeighbors(n_neighbors=k_b + 1).fit(x[idx]).kneighbors(x[idx])
            rows = np.repeat(idx, k_b + 1)
            cols = idx[local.ravel()]
            keep = cols != rows
            row_parts.append(rows[keep])
            col_parts.append(cols[keep])
            dist_parts.append(distance.ravel()[keep])
        all_rows = np.concatenate(row_parts) if row_parts else np.empty(0, dtype=np.int64)
        all_cols = np.concatenate(col_parts) if col_parts else np.empty(0, dtype=np.int64)
        all_dist = np.concatenate(dist_parts) if dist_parts else np.empty(0, dtype=np.float32)

    distances = sp.csr_matrix((all_dist, (all_rows, all_cols)), shape)
    linked = sp.csr_matrix((np.ones(len(all_rows), np.float32), (all_rows, all_cols)), shape)
    adata.obsp["distances"] = distances
    adata.obsp["connectivities"] = ((linked + linked.T) > 0).astype(np.float32).tocsr()
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {
            "n_neighbors": n_neighbors,
            "method": "exact",
            "metric": "euclidean",
            "use_rep": use_rep,
            **({"batch_key": batch_key} if batch_key is not None else {}),
        },
    }


def moments(
    adata: AnnData,
    *,
    unspliced_layer: str = "unspliced",
    spliced_layer: str = "spliced",
    connectivities_key: str = "connectivities",
    unspliced_out: str = "Mu",
    spliced_out: str = "Ms",
) -> None:
    """Smooth two count layers over the neighbour graph.

    Every cell's abundance is replaced by the mean over itself and the cells it
    is connected to in ``adata.obsp[connectivities_key]`` (first-order moments,
    as in scVelo). By default smooths ``unspliced``/``spliced`` into
    ``adata.layers['Mu']`` and ``adata.layers['Ms']``; metabolic-labelling
    preprocessing uses ``unspliced_out='Mn'`` and ``spliced_out='Mt'``.
    """
    graph = sp.csr_matrix(adata.obsp[connectivities_key] > 0, dtype=np.float32)
    graph = ((graph + sp.identity(adata.n_obs, dtype=np.float32, format="csr")) > 0).astype(
        np.float32
    )
    graph = sp.diags(1.0 / np.asarray(graph.sum(axis=1)).ravel()) @ graph
    adata.layers[unspliced_out] = to_dense(graph @ adata.layers[unspliced_layer])
    adata.layers[spliced_out] = to_dense(graph @ adata.layers[spliced_layer])


def _shared_counts(
    adata: AnnData,
    first_layer: str = "unspliced",
    second_layer: str = "spliced",
    *,
    sum_layers: bool = True,
) -> np.ndarray:
    """Per gene, total counts in cells where both layers have positive reads."""
    a, b = sp.csr_matrix(adata.layers[first_layer]), sp.csr_matrix(adata.layers[second_layer])
    both = (a > 0).multiply(b > 0)
    if sum_layers:
        return np.asarray((both.multiply(a) + both.multiply(b)).sum(axis=0)).ravel()
    return np.asarray(both.multiply(b).sum(axis=0)).ravel()


def _scale_rows(matrix, factors: np.ndarray):
    if sp.issparse(matrix):
        return (sp.diags(factors) @ matrix).tocsr().astype(np.float32)
    return (np.asarray(matrix) * factors[:, None]).astype(np.float32)


def _check_counts_raw(matrix: Any, max_rows: int = 500) -> dict[str, Any]:
    """Inspect a count layer sample to determine if values look like raw integer counts."""
    n_rows = min(int(matrix.shape[0]), max_rows)
    sub = matrix[:n_rows]
    data = sub.data if sp.issparse(sub) else np.asarray(sub).ravel()
    if data.size == 0:
        return {"looks_raw": False, "is_integer": False, "reason": "empty"}
    sample = np.asarray(data, dtype=np.float64)
    if not np.all(np.isfinite(sample)):
        return {"looks_raw": False, "is_integer": False, "reason": "contains NaN or Inf"}
    min_val = float(np.min(sample))
    max_val = float(np.max(sample))
    row_sums = np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)
    pos_sums = row_sums[row_sums > 0]
    row_sum_cv = float(pos_sums.std() / max(pos_sums.mean(), 1e-12)) if pos_sums.size > 1 else None
    median_row_sum = float(np.median(pos_sums)) if pos_sums.size > 0 else 0.0
    if min_val < -1e-6:
        return {
            "looks_raw": False,
            "is_integer": False,
            "min_value": min_val,
            "max_value": max_val,
            "row_sum_cv": row_sum_cv,
            "median_row_sum": median_row_sum,
            "reason": "contains negative values (appears centered or scaled)",
        }
    if max_val <= 0.0:
        return {
            "looks_raw": False,
            "is_integer": True,
            "max_value": max_val,
            "row_sum_cv": row_sum_cv,
            "median_row_sum": median_row_sum,
            "reason": "all zeros",
        }
    is_int = bool(np.all(np.abs(sample - np.rint(sample)) <= 1e-3))
    if is_int:
        return {
            "looks_raw": True,
            "is_integer": True,
            "max_value": max_val,
            "row_sum_cv": row_sum_cv,
            "median_row_sum": median_row_sum,
        }
    if row_sum_cv is not None and row_sum_cv < 1e-2:
        reason = "non-integer with near-constant library sizes (already library-size normalized)"
    elif max_val <= 25.0:
        reason = "non-integer with small range (appears log-transformed or normalized)"
    else:
        reason = "non-integer counts"
    return {
        "looks_raw": False,
        "is_integer": False,
        "max_value": max_val,
        "row_sum_cv": row_sum_cv,
        "median_row_sum": median_row_sum,
        "reason": reason,
    }


def splicing_signal_quality(
    adata: AnnData,
    *,
    raw_unspliced_layer: str = "unspliced",
    raw_spliced_layer: str = "spliced",
    unspliced_layer: str = "Mu",
    spliced_layer: str = "Ms",
    batch_key: str | None = None,
) -> np.ndarray:
    """Data-only signal-to-noise weight per gene from kNN variance reduction.

    Under kNN averaging over ``k_eff`` neighbours (including self), independent
    measurement noise has its variance reduced by ``1 / k_eff`` while smooth
    biological variation is preserved. The fraction of smoothed variance
    attributable to biological signal is therefore

    .. math::
        q_g = \\operatorname{clip}\\!\\left(
            \\frac{\\operatorname{Var}(M_g) - \\operatorname{Var}(R_g)/k_{\\text{eff}}}
                 {(1 - 1/k_{\\text{eff}})\\,\\operatorname{Var}(M_g)},\\, 0,\\, 1
        \\right)

    where ``R`` is the normalised pre-smoothing layer and ``M`` is the smoothed
    moment layer. Returns ``min(q_u, q_s)`` per gene so genes whose unspliced or
    spliced counts are dominated by shot noise receive lower weight in the
    splicing-directed velocity objective. When ``batch_key`` is given, the
    estimate is computed within each batch and averaged weighted by batch size.
    If raw layers or the neighbour graph are not stored on ``adata`` (e.g.
    simulated data), returns ones.
    """
    if (
        raw_unspliced_layer not in adata.layers
        or raw_spliced_layer not in adata.layers
        or "connectivities" not in adata.obsp
    ):
        return np.ones(adata.n_vars, dtype=np.float32)

    deg = np.asarray((adata.obsp["connectivities"] > 0).sum(axis=1)).ravel() + 1.0
    raw_u = to_dense(adata.layers[raw_unspliced_layer]).astype(np.float64)
    raw_s = to_dense(adata.layers[raw_spliced_layer]).astype(np.float64)
    sm_u = to_dense(adata.layers[unspliced_layer]).astype(np.float64)
    sm_s = to_dense(adata.layers[spliced_layer]).astype(np.float64)

    def _subset_quality(idx: np.ndarray | None) -> np.ndarray:
        k_eff = float(deg.mean() if idx is None else deg[idx].mean())
        if k_eff <= 1.0 + 1e-6:
            return np.ones(adata.n_vars, dtype=np.float32)
        ru = raw_u if idx is None else raw_u[idx]
        rs = raw_s if idx is None else raw_s[idx]
        mu = sm_u if idx is None else sm_u[idx]
        ms = sm_s if idx is None else sm_s[idx]

        def _q(r: np.ndarray, m: np.ndarray) -> np.ndarray:
            vr, vm = r.var(axis=0), m.var(axis=0)
            num = vm - vr / k_eff
            den = (1.0 - 1.0 / k_eff) * np.maximum(vm, 1e-12)
            return np.clip(num / den, 0.0, 1.0).astype(np.float32)

        return np.minimum(_q(ru, mu), _q(rs, ms))

    if batch_key is None:
        q_min = _subset_quality(None)
    else:
        batches = adata.obs[batch_key].astype(str).to_numpy()
        acc = np.zeros(adata.n_vars, dtype=np.float64)
        total_w = 0.0
        for b in np.unique(batches):
            idx = np.flatnonzero(batches == b)
            if len(idx) < 2:
                continue
            acc += len(idx) * _subset_quality(idx)
            total_w += len(idx)
        q_min = (
            (acc / total_w).astype(np.float32)
            if total_w > 0
            else np.ones(adata.n_vars, dtype=np.float32)
        )

    if float(q_min.sum()) <= 1e-12:
        return np.ones(adata.n_vars, dtype=np.float32)
    return q_min


def _within_batch_variance(matrix: Any, batch_codes: np.ndarray) -> np.ndarray:
    """Pooled within-batch per-gene variance across cells (supports sparse matrices)."""
    n_genes = matrix.shape[1]
    is_sparse = sp.issparse(matrix)
    mat = matrix.tocsr() if is_sparse else np.asarray(matrix, dtype=np.float64)
    ss = np.zeros(n_genes, dtype=np.float64)
    total_n = 0
    for b in np.unique(batch_codes):
        idx = np.flatnonzero(batch_codes == b)
        nb = len(idx)
        if nb < 2:
            continue
        sub = mat[idx]
        if is_sparse:
            mean = np.asarray(sub.mean(axis=0), dtype=np.float64).ravel()
            mean_sq = np.asarray(sub.multiply(sub).mean(axis=0), dtype=np.float64).ravel()
            ss += nb * np.maximum(mean_sq - mean**2, 0.0)
        else:
            ss += nb * sub.var(axis=0, dtype=np.float64)
        total_n += nb
    if total_n == 0:
        return to_dense(matrix, dtype=np.float64).var(axis=0)
    return ss / float(total_n)


def _classify_expression_scale(
    matrix: Any, adata_uns: Mapping[str, Any], *, from_x: bool
) -> tuple[str, dict[str, Any]]:
    """Classify a single expression matrix for ``mode='static'`` preprocessing."""
    chk = _check_counts_raw(matrix)
    reason = chk.get("reason")
    if reason in ("empty", "all zeros", "contains NaN or Inf"):
        raise ValueError(f"Expression matrix is invalid ({reason}).")
    if chk.get("min_value", 0.0) < -1e-6:
        return "scaled_negative", chk
    if chk["looks_raw"]:
        return "raw_counts", chk
    if from_x and "log1p" in adata_uns:
        return "log1p", chk
    row_sum_cv = chk.get("row_sum_cv")
    median_sum = float(chk.get("median_row_sum") or 0.0)
    if row_sum_cv is not None and row_sum_cv < 1e-2 and median_sum > 50.0:
        return "normalized_linear", chk
    if float(chk.get("max_value") or 0.0) <= 25.0:
        return "log1p", chk
    return "non_integer_counts", chk


def _finalize_program_mask(
    adata: AnnData,
    *,
    min_genes_per_program: int,
    max_program_overlap: float | None,
    n_unannotated: int,
    raw_looks_valid: bool,
) -> None:
    """Prune under-populated programs and optionally append block-diagonal orphan factors."""
    if n_unannotated == 0:
        filter_genes_in_programs(adata, min_genes=min_genes_per_program)
        if max_program_overlap is not None:
            remove_redundant_programs(adata, max_program_overlap)
            filter_genes_in_programs(adata, min_genes=min_genes_per_program)
        return

    mask = np.asarray(adata.varm["mask"], dtype=np.int8)
    keep = mask.sum(axis=0) >= min_genes_per_program
    if not np.any(keep):
        hint = (
            " (input count layers also appeared pre-normalized rather than raw integer counts)"
            if not raw_looks_valid
            else ""
        )
        raise ValueError(
            f"No annotated program remained after HVG selection; relax min_genes_per_program{hint}."
        )
    adata.uns["terms"] = [n for n, k_ in zip(adata.uns["terms"], keep, strict=True) if k_]
    adata.varm["mask"] = mask[:, keep]
    if "mask_signs" in adata.varm and np.asarray(adata.varm["mask_signs"]).shape == mask.shape:
        adata.varm["mask_signs"] = np.asarray(adata.varm["mask_signs"])[:, keep]
    if max_program_overlap is not None:
        remove_redundant_programs(adata, max_program_overlap)
    mask = np.asarray(adata.varm["mask"], dtype=np.int8)
    n_annotated = int(mask.shape[1])
    orphans = mask.sum(axis=1) == 0
    n_orph = int(orphans.sum())
    if n_orph > 0:
        r = min(n_unannotated, n_orph)
        extra = np.zeros((adata.n_vars, r), dtype=np.int8)
        extra[orphans, :] = 1
        adata.varm["mask"] = np.concatenate([mask, extra], axis=1)
        if "mask_signs" in adata.varm and np.asarray(adata.varm["mask_signs"]).shape == mask.shape:
            adata.varm["mask_signs"] = np.concatenate(
                [
                    np.asarray(adata.varm["mask_signs"], dtype=np.int8),
                    np.zeros((adata.n_vars, r), dtype=np.int8),
                ],
                axis=1,
            )
        adata.uns["terms"] = list(adata.uns["terms"]) + [f"unannotated_{i}" for i in range(r)]
    _set_n_annotated(adata, "mask", n_annotated)


def preprocess(
    adata: AnnData,
    gene_sets: Mapping[str, Iterable[str] | Mapping[str, float]] | str | Path = "reactome",
    *,
    mode: str = "auto",
    layer: str | None = None,
    n_top_genes: int | None = 2000,
    min_shared_counts: int = 20,
    min_counts: int | None = None,
    min_cells: int = 3,
    min_genes_per_program: int = 12,
    max_genes_per_program: int | None = None,
    max_program_overlap: float | None = None,
    n_unannotated: int = 0,
    n_pcs: int = 100,
    n_neighbors: int = 30,
    k: int = 20,
    shared_normalization: bool = True,
    batch_key: str | None = None,
    new_layer: str = "new",
    total_layer: str = "total",
    save_raw: bool = True,
) -> AnnData:
    """Standard pipeline from raw counts (or log1p expression) to model-ready data.

    Supports classical splicing RNA velocity (``mode='splicing'``, using
    ``unspliced``/``spliced`` -> ``Mu``/``Ms``), metabolic-labelling RNA
    velocity (``mode='labeling'``, using ``new``/``total`` -> ``Mn``/``Mt``),
    and static Regime-1 gene-program modelling (``mode='static'``, using
    ``adata.X`` or ``adata.layers[layer]`` without requiring splicing or kNN
    moment smoothing). By default (``mode='auto'``), the mode is inferred
    deterministically from ``adata.layers`` (``unspliced``/``spliced`` ->
    ``'splicing'``, ``new``/``total`` -> ``'labeling'``, otherwise ``'static'``);
    pass ``mode=...`` explicitly to override.

    Steps performed in place:

    1. annotate genes with programs. When ``n_unannotated == 0`` (default), drop
       genes outside all programs before HVG selection; when ``n_unannotated > 0``
       (recommended for sparse or focused GMT collections such as WikiPathways),
       retain all top highly variable genes and represent unannotated HVGs with
       ``n_unannotated`` block-diagonal residual factors (zero overlap with
       annotated programs);
    2. filter lowly expressed genes: in kinetic modes keep genes with at least
       ``min_shared_counts`` counts in cells where both layers have positive
       reads; in ``mode='static'`` filter raw counts by ``min_counts``
       (defaulting to ``min_shared_counts``) or already-log1p matrices by
       ``min_cells`` detected cells;
    3. normalise each cell to the median total library size (applying the same
       per-cell factor to both layers when ``shared_normalization=True`` in
       kinetic modes; in ``mode='static'``, automatically detecting
       pre-normalized or pre-log1p matrices so they are never double-logged);
    4. log-transform total expression and keep the ``n_top_genes`` most
       variable genes;
    5. drop annotated programs left with fewer than ``min_genes_per_program``
       genes (and near-duplicates if ``max_program_overlap`` is set);
    6. in kinetic modes only: build an exact neighbour graph
       (:func:`neighbor_graph`) on ``n_pcs`` principal components (within-batch
       when ``batch_key`` is set), smooth into ``Mu``/``Ms`` or ``Mn``/``Mt``,
       and store the ``k`` nearest neighbours (:func:`knn_indices`).

    Only scanpy and scikit-learn are required.

    Parameters
    ----------
    gene_sets
        Built-in panel name (``"reactome"`` [default, CC0 1.0],
        ``"hallmark"`` [CC BY 4.0], or ``"go_bp"`` [CC BY 4.0]; see
        :func:`list_builtin_gene_sets`), path to a local GMT file, or a
        mapping from program name to genes.
    mode
        ``'auto'`` (default; auto-detects ``'splicing'``, ``'labeling'``, or
        ``'static'`` from ``adata.layers`` and layer kwargs), ``'splicing'``
        (``unspliced``/``spliced``), ``'labeling'`` (``new``/``total``), or
        ``'static'`` (single expression matrix for Regime-1 gene-program
        inference without RNA velocity). Legacy ``'expression'`` is accepted as
        a deprecated alias for ``'static'`` (emits ``FutureWarning``).
    layer
        Optional layer in ``adata.layers`` used as input when
        ``mode='static'`` (for example ``layer='counts'``). Processed
        log1p-normalised expression is written to ``adata.X`` while leaving
        ``adata.layers[layer]`` untouched.
    n_top_genes
        Number of highly variable genes to keep, or ``None`` to skip HVG
        subsetting.
    min_shared_counts
        Minimum counts of a gene in cells where both layers are detected
        (kinetic modes), and fallback for ``min_counts`` in ``mode='static'``.
    min_counts
        Minimum total counts per gene for raw-count inputs in
        ``mode='static'`` (defaults to ``min_shared_counts``).
    min_cells
        Minimum number of expressing cells per gene for pre-normalized or
        pre-log1p inputs in ``mode='static'`` (default ``3``).
    min_genes_per_program, max_genes_per_program
        Size limits of a program, counted on the genes present in the data.
    max_program_overlap
        Highest Jaccard overlap allowed between two programs; ``None`` keeps all.
    n_unannotated
        Optional number of block-diagonal unannotated residual factors covering
        highly variable genes absent from ``gene_sets`` (default ``0``).
    n_pcs, n_neighbors
        Principal components and neighbours used for the graph and the smoothing
        (kinetic modes only).
    k
        Nearest neighbours stored for training (kinetic modes only).
    shared_normalization
        If ``True`` (default), normalise both layers by the same total-count
        library-size factor per cell (kinetic modes only).
    batch_key
        Optional column of ``adata.obs`` identifying technical replicate
        batches (or pulse/chase conditions). Do **not** pass confounded
        biological timepoints here.
    new_layer, total_layer
        Raw count layer names used when ``mode='labeling'`` (default
        ``'new'`` and ``'total'``).
    save_raw
        When ``True`` (default) and ``mode='static'`` with ``adata.raw is None``,
        snapshot the unsubsetted full-transcriptome expression matrix into
        ``adata.raw`` (normalised to ``log1p(CP10K)`` for raw/non-integer counts,
        without densifying sparse matrices) before pathway and HVG subsetting so
        downstream marker-based annotation (:func:`pathvelo.tl.annotate_cell_types`)
        and gene plotting retain full marker coverage. Ignored in kinetic modes and
        never overwrites a pre-existing ``adata.raw``.

    Returns
    -------
    The same ``adata``, for convenience.
    """
    import scanpy as sc

    mode = resolve_preprocess_mode(
        adata,
        mode,
        layer=layer,
        new_layer=new_layer,
        total_layer=total_layer,
        warn=True,
        stacklevel=3,
    )
    if n_unannotated < 0:
        raise ValueError("n_unannotated must be non-negative.")
    if n_top_genes is not None and n_top_genes <= 0:
        raise ValueError("n_top_genes must be a positive integer or None.")
    if batch_key is not None and batch_key not in adata.obs:
        raise KeyError(f"adata.obs[{batch_key!r}] not found.")

    if mode == "static":
        if batch_key is not None and adata.obs[batch_key].isna().any():
            raise ValueError(
                f"adata.obs[{batch_key!r}] contains missing (NaN) batch labels; "
                "drop or impute missing values before calling preprocess()."
            )
        if layer is not None and layer not in adata.layers:
            raise KeyError(f"adata.layers[{layer!r}] not found.")
        src = adata.layers[layer] if layer is not None else adata.X
        if src is None:
            raise ValueError("adata.X is None; pass layer=... or populate adata.X.")

        prev_meta = adata.uns.get("pathvelo_preprocess")
        input_scale, chk = _classify_expression_scale(src, adata.uns, from_x=(layer is None))
        if (
            isinstance(prev_meta, dict)
            and prev_meta.get("mode") in ("static", "expression")
            and input_scale == "log1p"
            and layer is None
        ):
            warnings.warn(
                "adata appears to have already been preprocessed in mode='static'; "
                "skipping library-size normalization and log1p.",
                UserWarning,
                stacklevel=2,
            )
        if input_scale == "scaled_negative":
            warnings.warn(
                "Expression matrix contains negative values (appears scaled/centered); "
                "skipping library-size normalization and log1p.",
                UserWarning,
                stacklevel=2,
            )

        adata.X = (
            src.astype(np.float32).copy()
            if sp.issparse(src)
            else np.asarray(src, dtype=np.float32).copy()
        )
        total_size = (
            np.asarray(adata.X.sum(axis=1)).ravel()
            if input_scale in ("raw_counts", "non_integer_counts")
            else None
        )

        # Preserve full-transcriptome expression in adata.raw before pathway/HVG subsetting
        # so downstream marker annotation & plotting never lose markers outside Reactome/HVGs.
        raw_saved = False
        raw_saved_cp10k = False
        if save_raw and adata.raw is None:
            if input_scale in ("raw_counts", "non_integer_counts"):
                assert total_size is not None
                cp10k_factors = 1e4 / np.where(total_size > 0, total_size, 1.0)
                raw_x = _log1p_sparse_safe(_scale_rows(adata.X, cp10k_factors))
                raw_saved_cp10k = True
            elif input_scale == "normalized_linear":
                raw_x = _log1p_sparse_safe(adata.X)
            else:
                raw_x = adata.X.copy() if sp.issparse(adata.X) else np.array(adata.X, copy=True)
            adata.raw = AnnData(
                X=raw_x,
                obs=adata.obs[[]].copy(),
                var=adata.var[[]].copy(),
            )
            raw_saved = True

        add_gene_programs(
            adata, gene_sets, min_genes=min_genes_per_program, max_genes=max_genes_per_program
        )
        if n_unannotated == 0:
            adata._inplace_subset_var(adata.varm["mask"].sum(axis=1) > 0)

        if input_scale in ("raw_counts", "non_integer_counts"):
            count_thresh = min_shared_counts if min_counts is None else min_counts
            gene_totals = np.asarray(adata.X.sum(axis=0)).ravel()
            keep_genes = gene_totals >= count_thresh if count_thresh > 0 else gene_totals > 0
            adata._inplace_subset_var(keep_genes)
            if adata.n_vars == 0:
                raise ValueError(
                    f"No genes survived min_counts={count_thresh}; "
                    "lower min_counts or check gene symbols."
                )
        elif input_scale in ("log1p", "normalized_linear"):
            cell_thresh = min(max(int(min_cells), 1), adata.n_obs)
            detected = np.asarray((adata.X > 0).sum(axis=0)).ravel()
            adata._inplace_subset_var(detected >= cell_thresh)
            if adata.n_vars == 0:
                raise ValueError(
                    f"No genes survived min_cells={cell_thresh}; "
                    "lower min_cells or check gene symbols."
                )
        else:
            dense_x = to_dense(adata.X)
            adata._inplace_subset_var(dense_x.std(axis=0) > 1e-8)
            if adata.n_vars == 0:
                raise ValueError("No non-constant genes remained in expression matrix.")

        normalized = False
        logged = False
        target_sum: float | None = None
        if input_scale in ("raw_counts", "non_integer_counts"):
            assert total_size is not None
            target_sum = float(np.median(total_size))
            factors = target_sum / np.where(total_size > 0, total_size, 1.0)
            adata.X = _scale_rows(adata.X, factors)
            adata.uns.pop("log1p", None)
            sc.pp.log1p(adata)
            normalized = True
            logged = True
        elif input_scale == "normalized_linear":
            adata.uns.pop("log1p", None)
            sc.pp.log1p(adata)
            logged = True

        batch_aware_hvg = False
        if n_top_genes is not None and adata.n_vars > n_top_genes:
            b_cat: pd.Categorical | None = None
            n_unique_batches = 0
            min_batch_cells = 0
            if batch_key is not None:
                b_cat = pd.Categorical(adata.obs[batch_key].astype(str))
                n_unique_batches = len(b_cat.categories)
                counts = np.bincount(b_cat.codes)
                min_batch_cells = int(counts.min()) if len(counts) else 0

            def _select_top_by_var(scores: np.ndarray) -> None:
                top_idx = np.argsort(-scores)[:n_top_genes]
                keep_hvg = np.zeros(adata.n_vars, dtype=bool)
                keep_hvg[top_idx] = True
                adata.var["highly_variable"] = keep_hvg
                adata._inplace_subset_var(keep_hvg)

            if input_scale == "scaled_negative":
                if b_cat is not None and n_unique_batches >= 2:
                    gene_var = _within_batch_variance(adata.X, b_cat.codes)
                    batch_aware_hvg = True
                else:
                    gene_var = to_dense(adata.X, dtype=np.float64).var(axis=0)
                _select_top_by_var(gene_var)
            elif b_cat is not None and n_unique_batches >= 2:
                used_scanpy_batch_hvg = False
                if min_batch_cells >= 10:
                    tmp_col = "_pathvelo_hvg_batch"
                    while tmp_col in adata.obs:
                        tmp_col += "_"
                    adata.obs[tmp_col] = b_cat
                    try:
                        sc.pp.highly_variable_genes(
                            adata, n_top_genes=n_top_genes, batch_key=tmp_col
                        )
                        hv_mask = adata.var["highly_variable"].to_numpy(dtype=bool)
                        if int(hv_mask.sum()) > 0:
                            adata._inplace_subset_var(hv_mask)
                            used_scanpy_batch_hvg = True
                    except Exception as exc:
                        warnings.warn(
                            f"Batch-aware Scanpy HVG selection failed ({exc}); "
                            "falling back to pooled within-batch variance.",
                            UserWarning,
                            stacklevel=2,
                        )
                    finally:
                        if tmp_col in adata.obs:
                            del adata.obs[tmp_col]
                if not used_scanpy_batch_hvg:
                    gene_var = _within_batch_variance(adata.X, b_cat.codes)
                    _select_top_by_var(gene_var)
                batch_aware_hvg = True
            else:
                sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes)
                adata._inplace_subset_var(adata.var["highly_variable"].to_numpy())

        _finalize_program_mask(
            adata,
            min_genes_per_program=min_genes_per_program,
            max_program_overlap=max_program_overlap,
            n_unannotated=n_unannotated,
            raw_looks_valid=True,
        )
        adata.uns["pathvelo_preprocess"] = {
            "mode": "static",
            "batch_key": batch_key,
            "batch_aware_hvg": bool(batch_aware_hvg),
            "source_layer": layer,
            "input_scale": input_scale,
            "normalized": normalized,
            "logged": logged,
            "target_sum": target_sum,
            "raw_looks_valid": bool(chk["looks_raw"]),
            "raw_saved": raw_saved,
            "raw_saved_cp10k": raw_saved_cp10k,
        }
        return adata

    if layer is not None:
        raise ValueError(
            "layer is only used with mode='static'; kinetic modes use unspliced/spliced "
            "or new_layer/total_layer."
        )
    if batch_key is None and n_neighbors <= k:
        raise ValueError(
            f"n_neighbors ({n_neighbors}) must exceed k ({k}) when batch_key is None "
            "(the graph includes self, leaving n_neighbors - 1 distinct neighbours)."
        )

    first_layer = "unspliced" if mode == "splicing" else new_layer
    second_layer = "spliced" if mode == "splicing" else total_layer
    for req_layer in (first_layer, second_layer):
        if req_layer not in adata.layers:
            raise KeyError(f"adata.layers[{req_layer!r}] with raw counts is required.")

    # Warn if input count layers appear already preprocessed, library-size normalized, or scaled.
    already_preprocessed = (
        "pathvelo_preprocess" in adata.uns
        or (mode == "splicing" and {"Mu", "Ms"} <= set(adata.layers))
        or (mode == "labeling" and {"Mn", "Mt"} <= set(adata.layers))
    )
    raw_checks = {
        layer: _check_counts_raw(adata.layers[layer]) for layer in (first_layer, second_layer)
    }
    raw_looks_valid = all(chk["looks_raw"] for chk in raw_checks.values())
    if already_preprocessed and not raw_looks_valid:
        warnings.warn(
            "adata appears to have already been preprocessed by pathvelo.pp.preprocess; "
            "pass unnormalized raw counts rather than running preprocess() twice.",
            UserWarning,
            stacklevel=2,
        )
    for layer, chk in raw_checks.items():
        if not chk["looks_raw"] and chk.get("reason") not in ("empty", "all zeros"):
            warnings.warn(
                f"adata.layers[{layer!r}] does not look like raw integer counts "
                f"({chk.get('reason', 'non-integer')}); pass raw counts so shared "
                "normalization preserves cellular intron/new-RNA fractions.",
                UserWarning,
                stacklevel=2,
            )
    adata.uns["pathvelo_preprocess"] = {
        "mode": str(mode),
        "batch_key": batch_key,
        "raw_looks_valid": bool(raw_looks_valid),
    }

    if mode == "splicing":
        # The encoder sees total expression (u + s), so gene selection is done on u + s.
        total_expr = adata.layers[first_layer] + adata.layers[second_layer]
        adata.X = total_expr if sp.issparse(total_expr) else np.asarray(total_expr)
    else:
        # In metabolic labelling, total RNA already equals new + old (do not double-count new).
        adata.X = adata.layers[second_layer].copy()

    if shared_normalization:
        total_size = np.asarray(adata.X.sum(axis=1)).ravel()
        library_size = {"X": total_size, first_layer: total_size, second_layer: total_size}
    else:
        library_size = {
            key: np.asarray((adata.X if key == "X" else adata.layers[key]).sum(axis=1)).ravel()
            for key in ("X", first_layer, second_layer)
        }

    add_gene_programs(
        adata, gene_sets, min_genes=min_genes_per_program, max_genes=max_genes_per_program
    )
    if n_unannotated == 0:
        adata._inplace_subset_var(adata.varm["mask"].sum(axis=1) > 0)
    adata._inplace_subset_var(
        _shared_counts(
            adata,
            first_layer,
            second_layer,
            sum_layers=(mode == "splicing"),
        )
        >= min_shared_counts
    )
    if adata.n_vars == 0:
        hint = (
            " Input layers did not look like raw integer counts; pass unnormalized raw counts."
            if not raw_looks_valid
            else ""
        )
        raise ValueError(
            f"No genes survived min_shared_counts={min_shared_counts} across "
            f"({first_layer!r}, {second_layer!r}); lower min_shared_counts or check gene symbols."
            f"{hint}"
        )

    for key, size in library_size.items():
        factors = np.median(size) / np.where(size > 0, size, 1.0)
        if key == "X":
            adata.X = _scale_rows(adata.X, factors)
        else:
            adata.layers[key] = _scale_rows(adata.layers[key], factors)

    sc.pp.log1p(adata)
    if n_top_genes is not None:
        sc.pp.highly_variable_genes(adata, n_top_genes=min(n_top_genes, adata.n_vars))
        adata._inplace_subset_var(adata.var["highly_variable"].to_numpy())

    _finalize_program_mask(
        adata,
        min_genes_per_program=min_genes_per_program,
        max_program_overlap=max_program_overlap,
        n_unannotated=n_unannotated,
        raw_looks_valid=raw_looks_valid,
    )

    n_pcs = min(n_pcs, adata.n_vars - 1, adata.n_obs - 1)
    sc.pp.pca(adata, n_comps=n_pcs)
    neighbor_graph(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, batch_key=batch_key)
    moments(
        adata,
        unspliced_layer=first_layer,
        spliced_layer=second_layer,
        unspliced_out="Mu" if mode == "splicing" else "Mn",
        spliced_out="Ms" if mode == "splicing" else "Mt",
    )
    knn_indices(adata, k=k, allow_pad=(batch_key is not None))
    adata.uns["pathvelo_raw_layers"] = {
        "mode": mode,
        "unspliced": first_layer,
        "spliced": second_layer,
    }
    return adata
