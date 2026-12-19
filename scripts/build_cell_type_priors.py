#!/usr/bin/env python3
"""Reproducibly build PathVelo's bundled CC BY 4.0 offline cell-type prior packs.

Sources (all permissive / commercial-safe CC BY 4.0 or CC0):
  1. HuBMAP Human Reference Atlas ASCT+B tables (CC BY 4.0):
       - pancreas v1.5 : https://purl.humanatlas.io/asct-b/pancreas
       - lung v1.6     : https://purl.humanatlas.io/asct-b/lung
  2. HGNC Complete Gene Set (CC0 1.0 Public Domain):
       - https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
  3. Cell Ontology (CL, CC BY 4.0) canonical lineage markers for pan-tissue broad
     compartments (``broad_lineages``) and human PBMC / Bone Marrow immune
     compartments (``pbmc`` and ``immune`` packs).

Usage:
  python scripts/build_cell_type_priors.py [--cache-dir PATH] [--out-dir PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
ASCTB_ORGANS = {
    "asctb_pancreas": "pancreas",
    "asctb_lung": "lung",
}

# Canonical human Cell Ontology (CL, CC BY 4.0) lineage marker priors with explicit
# negative exclusions (`neg`) for pan-tissue broad compartments and human PBMC /
# Bone Marrow immune compartments.
CANONICAL_BROAD_LINEAGES: dict[str, dict[str, Any]] = {
    "Epithelial": {
        "cl_id": "CL:0000066",
        "pos": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "CLDN7"],
        "neg": ["PTPRC", "PECAM1", "COL1A1", "PDGFRB"],
    },
    "Endothelial": {
        "cl_id": "CL:0000115",
        "pos": ["PECAM1", "CDH5", "CLDN5", "VWF", "RAMP2", "EMCN", "CALCRL"],
        "neg": ["PTPRC", "EPCAM", "COL1A1", "ACTA2"],
    },
    "Fibroblast / Stromal": {
        "cl_id": "CL:0000057",
        "pos": ["COL1A1", "COL1A2", "COL3A1", "DCN", "LUM", "PDGFRA"],
        "neg": ["PTPRC", "EPCAM", "PECAM1", "CDH5", "HBB"],
    },
    "Smooth muscle / Mural": {
        "cl_id": "CL:0000192",
        "pos": ["ACTA2", "MYH11", "TAGLN", "RGS5", "PDGFRB", "NOTCH3", "MYL9"],
        "neg": ["PTPRC", "EPCAM", "PECAM1", "CDH5"],
    },
    "T / NK cells": {
        "cl_id": "CL:0000814",
        "pos": ["CD3D", "CD3E", "TRAC", "IL7R", "NKG7", "GNLY", "CCL5"],
        "neg": ["MS4A1", "CD14", "EPCAM", "PECAM1", "COL1A1", "HBB"],
    },
    "B cells": {
        "cl_id": "CL:0000236",
        "pos": ["MS4A1", "CD79A", "CD79B", "CD19", "BANK1", "PAX5"],
        "neg": ["CD3D", "CD14", "EPCAM", "PECAM1", "COL1A1", "SDC1"],
    },
    "Plasma cells": {
        "cl_id": "CL:0000786",
        "pos": ["MZB1", "SDC1", "JCHAIN", "DERL3", "XBP1", "TNFRSF17", "IGKC"],
        "neg": ["CD3D", "CD14", "MS4A1", "EPCAM", "PECAM1", "COL1A1"],
    },
    "Myeloid": {
        "cl_id": "CL:0000766",
        "pos": ["LYZ", "CST3", "CD68", "C1QA", "AIF1", "TYROBP", "FCER1G", "S100A8"],
        "neg": ["CD3D", "CD3E", "MS4A1", "EPCAM", "PECAM1", "COL1A1", "TPSAB1"],
    },
    "Mast cells": {
        "cl_id": "CL:0000097",
        "pos": ["TPSAB1", "TPSB2", "CPA3", "KIT", "MS4A2", "HPGDS"],
        "neg": ["CD3D", "MS4A1", "EPCAM", "PECAM1", "COL1A1"],
    },
    "Erythroid": {
        "cl_id": "CL:0000764",
        "pos": ["HBB", "HBA1", "HBA2", "ALAS2", "AHSP", "GYPA"],
        "neg": ["PTPRC", "EPCAM", "PECAM1", "COL1A1"],
    },
    "Neural / Glial": {
        "cl_id": "CL:0002319",
        "pos": ["SOX10", "S100B", "PLP1", "MPZ", "NGFR", "GFAP", "AQP4"],
        "neg": ["PTPRC", "EPCAM", "PECAM1", "COL1A1"],
    },
}

CANONICAL_PBMC: dict[str, dict[str, Any]] = {
    "CD4+ T cells": {
        "cl_id": "CL:0000624",
        "pos": ["CD3D", "CD3E", "IL7R", "CD40LG", "CD4", "TRAC"],
        "neg": ["CD8A", "CD8B", "MS4A1", "CD14", "FCGR3A"],
    },
    "CD8+ T cells": {
        "cl_id": "CL:0000625",
        "pos": ["CD3D", "CD3E", "IL7R", "TRAC", "CD8A", "CD8B", "CCL5", "GZMK"],
        "neg": ["CD4", "MS4A1", "CD14", "FCGR3A", "CD19"],
    },
    "NK cells": {
        "cl_id": "CL:0000623",
        "pos": ["NKG7", "GNLY", "KLRD1", "KLRB1", "PRF1", "GZMB", "FCGR3A"],
        "neg": ["CD3D", "CD3E", "MS4A1", "CD14", "CD19"],
    },
    "B cells": {
        "cl_id": "CL:0000236",
        "pos": ["MS4A1", "CD79A", "CD19", "CD74", "HLA-DRA", "PAX5"],
        "neg": ["CD3D", "CD3E", "CD14", "NKG7", "FCGR3A"],
    },
    "CD14+ Monocytes": {
        "cl_id": "CL:0001054",
        "pos": ["CD14", "LYZ", "S100A8", "S100A9", "FCN1", "VCAN", "CST3"],
        "neg": ["CD3D", "CD3E", "MS4A1", "NKG7", "FCGR3A"],
    },
    "CD16+ Monocytes": {
        "cl_id": "CL:0002396",
        "pos": ["FCGR3A", "MS4A7", "LST1", "CXCL16", "CST3", "HES4"],
        "neg": ["CD3D", "CD3E", "MS4A1", "NKG7", "GNLY", "S100A8"],
    },
    "Dendritic cells": {
        "cl_id": "CL:0000451",
        "pos": ["FCER1A", "CST3", "CD1C", "CLEC10A", "HLA-DPB1", "HLA-DQA1"],
        "neg": ["CD3D", "CD3E", "MS4A1", "CD14", "FCGR3A", "NKG7", "S100A8"],
    },
}

CANONICAL_IMMUNE: dict[str, dict[str, Any]] = {
    **CANONICAL_PBMC,
    "CD10+ B cells": {
        "cl_id": "CL:0000816",
        "pos": ["MME", "DNTT", "VPREB1", "CD79A", "TCL1A", "SOX4"],
        "neg": ["CD3D", "CD14", "HBB", "SDC1", "MS4A1"],
    },
    "Plasma cells": {
        "cl_id": "CL:0000786",
        "pos": ["MZB1", "SDC1", "DERL3", "JCHAIN", "XBP1", "TNFRSF17"],
        "neg": ["CD3D", "CD14", "MS4A1", "HBB"],
    },
    "Plasmacytoid dendritic cells": {
        "cl_id": "CL:0000784",
        "pos": ["LILRA4", "IL3RA", "IRF8", "PLD4", "GZMB", "SERPINF1"],
        "neg": ["CD3D", "MS4A1", "CD14", "NKG7"],
    },
    "Erythrocytes": {
        "cl_id": "CL:0000232",
        "pos": ["HBB", "HBA1", "HBA2", "ALAS2", "AHSP", "GYPA"],
        "neg": ["PTPRC", "CD3D", "CD14", "MS4A1", "CD34", "MPO"],
    },
    "Erythroid progenitors": {
        "cl_id": "CL:0000038",
        "pos": ["GATA1", "KLF1", "TFRC", "CA1", "CNRIP1", "APOC1"],
        "neg": ["CD3D", "MS4A1", "CD14", "NKG7"],
    },
    "HSPCs": {
        "cl_id": "CL:0000037",
        "pos": ["CD34", "SPINK2", "CRHBP", "AVP", "HLF", "PRSS57"],
        "neg": ["CD3D", "MS4A1", "CD14", "NKG7"],
    },
    "Megakaryocyte progenitors": {
        "cl_id": "CL:0000553",
        "pos": ["PF4", "PPBP", "ITGA2B", "GP9", "CLEC1B", "GATA2"],
        "neg": ["CD3D", "MS4A1", "CD14"],
    },
    "Monocyte progenitors": {
        "cl_id": "CL:0000559",
        "pos": ["MPO", "ELANE", "AZU1", "PRTN3", "CTSG", "MS4A3"],
        "neg": ["CD3D", "MS4A1", "NKG7"],
    },
}


def _load_hgnc_map(cache_dir: Path) -> tuple[dict[str, str], dict[str, str]]:
    hgnc_path = cache_dir / "hgnc_complete_set.txt"
    if not hgnc_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(HGNC_URL, hgnc_path)
    id_to_sym: dict[str, str] = {}
    alias_to_sym: dict[str, str] = {}
    with hgnc_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            hid = row.get("hgnc_id", "").strip()
            sym = row.get("symbol", "").strip()
            if hid and sym:
                id_to_sym[hid] = sym
                alias_to_sym[sym.upper()] = sym
                for col in ("prev_symbol", "alias_symbol"):
                    for alias in row.get(col, "").strip('"').split("|"):
                        alias = alias.strip()
                        if alias and alias.upper() not in alias_to_sym:
                            alias_to_sym[alias.upper()] = sym
    return id_to_sym, alias_to_sym


def _fetch_asctb_json(organ: str, cache_dir: Path) -> dict[str, Any]:
    cached = cache_dir / f"asctb_{organ}.json"
    if not cached.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        url = f"https://purl.humanatlas.io/asct-b/{organ}"
        req = urllib.request.Request(
            url, headers={"Accept": "application/json", "User-Agent": "PathVelo-builder"}
        )
        cached.write_bytes(urllib.request.urlopen(req, timeout=30).read())
    return json.loads(cached.read_text(encoding="utf-8"))


def _build_asctb_pack(
    raw: dict[str, Any],
    organ: str,
    id_to_sym: dict[str, str],
    alias_to_sym: dict[str, str],
    *,
    min_genes: int = 3,
    drop_subsets: bool = True,
) -> dict[str, Any]:
    meta = raw.get("metadata", {})
    data = raw.get("data", {})
    ct_label = {c["id"]: c.get("ccf_pref_label", c["id"]) for c in data.get("cell_types", [])}
    ct_pos: dict[str, set[str]] = defaultdict(set)

    # Parse strictly gene_marker_list (never protein_marker_list isoforms/shifts).
    for rec in data.get("asctb_record", []):
        cts = rec.get("cell_type_list", [])
        if not cts:
            continue
        leaf = cts[-1]
        cid = leaf.get("source_concept") or leaf.get("ccf_pref_label")
        if not cid:
            continue
        if cid not in ct_label:
            ct_label[cid] = leaf.get("ccf_pref_label", cid)
        for bm in rec.get("gene_marker_list", []):
            bid = str(bm.get("source_concept", "")).strip()
            lbl = str(bm.get("ccf_pref_label", "")).strip()
            sym = id_to_sym.get(bid)
            if not sym and lbl:
                sym = alias_to_sym.get(lbl.upper())
            if sym:
                ct_pos[cid].add(sym)

    # Filter to >= min_genes unique official HGNC symbols, keyed deterministically by label.
    by_label: dict[str, tuple[str, set[str]]] = {}
    for cid, genes in sorted(ct_pos.items()):
        if len(genes) < min_genes:
            continue
        label = str(ct_label.get(cid, cid)).strip()
        if label in by_label:
            prev_cid, prev_genes = by_label[label]
            by_label[label] = (prev_cid, prev_genes | genes)
        else:
            by_label[label] = (str(cid), set(genes))

    items = [(lbl, cid, frozenset(gs)) for lbl, (cid, gs) in by_label.items()]
    items.sort(key=lambda t: (-len(t[2]), t[0]))

    kept: list[tuple[str, str, frozenset[str]]] = []
    for lbl, cid, gs in items:
        if drop_subsets and any(gs.issubset(prev_gs) for _, _, prev_gs in kept):
            continue
        kept.append((lbl, cid, gs))

    kept.sort(key=lambda t: t[0])
    cell_types = {
        lbl: {
            "cl_id": cid if cid.startswith("CL:") else None,
            "pos": sorted(gs),
            "neg": [],
        }
        for lbl, cid, gs in kept
    }
    return {
        "format": "pathvelo_cell_type_prior_v1",
        "name": f"asctb_{organ}",
        "source": "HuBMAP ASCT+B",
        "source_url": f"https://purl.humanatlas.io/asct-b/{organ}",
        "title": meta.get("title", f"{organ} ASCT+B"),
        "species": "human",
        "version": meta.get("version", "unknown"),
        "license": "CC BY 4.0",
        "license_url": meta.get("license", "https://creativecommons.org/licenses/by/4.0/"),
        "build_params": {
            "min_genes": min_genes,
            "drop_subsets": drop_subsets,
            "hgnc_resolved": True,
        },
        "cell_types": cell_types,
    }


def _build_canonical_pack(
    name: str, title: str, entries: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    cell_types = {
        lbl: {
            "cl_id": info["cl_id"],
            "pos": list(info["pos"]),
            "neg": list(info["neg"]),
        }
        for lbl, info in entries.items()
    }
    return {
        "format": "pathvelo_cell_type_prior_v1",
        "name": name,
        "source": "Cell Ontology canonical markers (PathVelo)",
        "source_url": "https://obophenotype.github.io/cell-ontology/",
        "title": title,
        "species": "human",
        "version": "1.0",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "build_params": {"has_negatives": True},
        "cell_types": cell_types,
    }


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Build bundled PathVelo cell-type prior packs.")
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=repo_root / ".cache_priors",
        help="Directory for cached HuBMAP JSON-LD and HGNC TSV files.",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "src" / "pathvelo" / "data" / "cell_type_priors",
        help="Destination directory for bundled JSON prior packs.",
    )
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    id_to_sym, alias_to_sym = _load_hgnc_map(args.cache_dir)

    for pack_name, organ in ASCTB_ORGANS.items():
        raw = _fetch_asctb_json(organ, args.cache_dir)
        pack = _build_asctb_pack(raw, organ, id_to_sym, alias_to_sym)
        dest = args.out_dir / f"{pack_name}.json"
        dest.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dest.name}: {len(pack['cell_types'])} cell types ({pack['version']})")

    for pack_name, title, entries in [
        (
            "broad_lineages",
            "Human pan-tissue broad cell lineages (Cell Ontology)",
            CANONICAL_BROAD_LINEAGES,
        ),
        ("pbmc", "Human PBMC canonical lineages (Cell Ontology)", CANONICAL_PBMC),
        (
            "immune",
            "Human PBMC and bone marrow immune lineages (Cell Ontology)",
            CANONICAL_IMMUNE,
        ),
    ]:
        pack = _build_canonical_pack(pack_name, title, entries)
        dest = args.out_dir / f"{pack_name}.json"
        dest.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dest.name}: {len(pack['cell_types'])} cell types")


if __name__ == "__main__":
    main()
