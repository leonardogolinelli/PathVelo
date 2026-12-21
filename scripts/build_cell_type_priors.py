#!/usr/bin/env python3
"""Reproducibly build PathVelo's bundled CC BY 4.0 offline cell-type prior packs.

Sources (all permissive-license CC BY 4.0 or CC0 1.0):
  1. HuBMAP Human Reference Atlas ASCT+B tables (CC BY 4.0):
       - pancreas v1.5 : https://purl.humanatlas.io/asct-b/pancreas
       - lung v1.6     : https://purl.humanatlas.io/asct-b/lung
  2. HGNC Complete Gene Set (CC0 1.0 Public Domain):
       - https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt
  3. Mouse Genome Informatics (MGI) Official Gene List (CC BY 4.0):
       - https://www.informatics.jax.org/downloads/reports/MRK_List2.rpt
  4. Cell Ontology (CL, CC BY 4.0) canonical lineage markers for human
     (``broad_lineages``, ``pbmc``, ``immune``) and MGI-verified mouse
     (``broad_lineages_mouse``, ``immune_mouse``, ``pancreas_mouse``,
     ``brain_mouse``) packs.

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
MGI_URL = "https://www.informatics.jax.org/downloads/reports/MRK_List2.rpt"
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

# Canonical mouse Cell Ontology (CL, CC BY 4.0) + official MGI (CC BY 4.0) lineage
# marker priors using mouse-native orthologs (e.g. Ins1/Ins2, H2-Aa/H2-Ab1, Fcgr4,
# Ly6c2, Ncr1/Klrb1c, Siglech/Bst2, Lyz2, Hbb-bs/Hba-a1). All symbols are verified
# against MGI MRK_List2.rpt (Status == 'O', Marker Type == 'Gene') and stable across
# both mm10 and mm39 annotations.
CANONICAL_BROAD_LINEAGES_MOUSE: dict[str, dict[str, Any]] = {
    "Epithelial": {
        "cl_id": "CL:0000066",
        "pos": ["Epcam", "Krt8", "Krt18", "Krt19", "Cdh1", "Cldn7"],
        "neg": ["Ptprc", "Pecam1", "Col1a1", "Pdgfrb"],
    },
    "Endothelial": {
        "cl_id": "CL:0000115",
        "pos": ["Pecam1", "Cdh5", "Cldn5", "Vwf", "Ramp2", "Emcn", "Kdr"],
        "neg": ["Ptprc", "Epcam", "Col1a1", "Acta2"],
    },
    "Fibroblast / Stromal": {
        "cl_id": "CL:0000057",
        "pos": ["Col1a1", "Col1a2", "Col3a1", "Dcn", "Lum", "Pdgfra"],
        "neg": ["Ptprc", "Epcam", "Pecam1", "Cdh5", "Hbb-bs"],
    },
    "Smooth muscle / Mural": {
        "cl_id": "CL:0000192",
        "pos": ["Acta2", "Myh11", "Tagln", "Rgs5", "Pdgfrb", "Notch3", "Myl9"],
        "neg": ["Ptprc", "Epcam", "Pecam1", "Cdh5"],
    },
    "T / NK cells": {
        "cl_id": "CL:0000814",
        "pos": ["Cd3d", "Cd3e", "Trac", "Il7r", "Nkg7", "Ncr1", "Klrb1c", "Ccl5"],
        "neg": ["Ms4a1", "Cd79a", "Epcam", "Pecam1", "Col1a1", "Hbb-bs", "Csf1r"],
    },
    "B cells": {
        "cl_id": "CL:0000236",
        "pos": ["Ms4a1", "Cd79a", "Cd79b", "Cd19", "Bank1", "Pax5"],
        "neg": ["Cd3d", "Csf1r", "Epcam", "Pecam1", "Col1a1", "Sdc1"],
    },
    "Plasma cells": {
        "cl_id": "CL:0000786",
        "pos": ["Mzb1", "Sdc1", "Jchain", "Derl3", "Xbp1", "Tnfrsf17", "Igkc"],
        "neg": ["Cd3d", "Csf1r", "Ms4a1", "Epcam", "Pecam1", "Col1a1"],
    },
    "Myeloid": {
        "cl_id": "CL:0000766",
        "pos": ["Lyz2", "Cst3", "Csf1r", "Cd68", "C1qa", "Aif1", "Tyrobp", "Fcer1g", "S100a8"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Epcam", "Pecam1", "Col1a1", "Cpa3"],
    },
    "Mast cells": {
        "cl_id": "CL:0000097",
        "pos": ["Cpa3", "Mcpt4", "Tpsb2", "Kit", "Ms4a2", "Hdc"],
        "neg": ["Cd3d", "Ms4a1", "Epcam", "Pecam1", "Col1a1"],
    },
    "Erythroid": {
        "cl_id": "CL:0000764",
        "pos": ["Hbb-bs", "Hbb-bt", "Hba-a1", "Hba-a2", "Alas2", "Gypa"],
        "neg": ["Ptprc", "Epcam", "Pecam1", "Col1a1"],
    },
    "Neural / Glial": {
        "cl_id": "CL:0002319",
        "pos": ["Sox10", "S100b", "Plp1", "Mbp", "Mpz", "Gfap", "Aqp4"],
        "neg": ["Ptprc", "Epcam", "Pecam1", "Col1a1"],
    },
}

CANONICAL_IMMUNE_MOUSE: dict[str, dict[str, Any]] = {
    "CD4+ T cells": {
        "cl_id": "CL:0000624",
        "pos": ["Cd3d", "Cd3e", "Trac", "Il7r", "Cd4", "Cd40lg"],
        "neg": ["Cd8a", "Cd8b1", "Ms4a1", "Csf1r", "Ncr1", "Klrb1c"],
    },
    "CD8+ T cells": {
        "cl_id": "CL:0000625",
        "pos": ["Cd3d", "Cd3e", "Trac", "Il7r", "Cd8a", "Cd8b1", "Gzmk"],
        "neg": ["Cd4", "Ms4a1", "Csf1r", "Ncr1", "Cd19"],
    },
    "NK cells": {
        "cl_id": "CL:0000623",
        "pos": ["Ncr1", "Klrb1c", "Klrk1", "Klrd1", "Prf1", "Gzmb", "Nkg7", "Ccl5"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Csf1r", "Cd19"],
    },
    "B cells": {
        "cl_id": "CL:0000236",
        "pos": ["Ms4a1", "Cd79a", "Cd79b", "Cd19", "Cd74", "H2-Aa", "H2-Ab1", "Pax5"],
        "neg": ["Cd3d", "Cd3e", "Csf1r", "Ncr1", "Sdc1", "Dntt", "Igll1", "Rag1"],
    },
    "B-cell progenitors": {
        "cl_id": "CL:0000816",
        "pos": ["Dntt", "Vpreb3", "Igll1", "Rag1", "Rag2", "Cd79a", "Pax5"],
        "neg": ["Cd3d", "Csf1r", "Hbb-bs", "Sdc1", "Ms4a1"],
    },
    "Plasma cells": {
        "cl_id": "CL:0000786",
        "pos": ["Mzb1", "Sdc1", "Derl3", "Jchain", "Xbp1", "Tnfrsf17"],
        "neg": ["Cd3d", "Csf1r", "Ms4a1", "Hbb-bs"],
    },
    "Classical Monocytes": {
        "cl_id": "CL:0000860",
        "pos": ["Ly6c2", "Ccr2", "Lyz2", "Fn1", "Csf1r", "Itgam", "F13a1"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Ncr1", "Fcgr4", "Csf3r", "C1qa"],
    },
    "Non-classical Monocytes": {
        "cl_id": "CL:0000875",
        "pos": ["Fcgr4", "Cx3cr1", "Nr4a1", "Treml4", "Spn", "Csf1r", "Ms4a7"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Ncr1", "Ly6c2", "Csf3r"],
    },
    "Macrophages": {
        "cl_id": "CL:0000235",
        "pos": ["Adgre1", "C1qa", "C1qb", "C1qc", "Cd68", "Mrc1", "Apoe", "Csf1r"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Ncr1", "Csf3r"],
    },
    "Neutrophils": {
        "cl_id": "CL:0000775",
        "pos": ["S100a8", "S100a9", "Csf3r", "Cxcr2", "Retnlg", "Mmp9", "Ly6g"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Ncr1", "C1qa", "H2-Aa"],
    },
    "Dendritic cells": {
        "cl_id": "CL:0000451",
        "pos": ["H2-Aa", "H2-Ab1", "Cd74", "Flt3", "Zbtb46", "Itgax", "Cd209a", "Clec9a"],
        "neg": ["Cd3d", "Cd3e", "Ms4a1", "Cd19", "Ncr1", "Csf3r", "Siglech"],
    },
    "Plasmacytoid dendritic cells": {
        "cl_id": "CL:0000784",
        "pos": ["Siglech", "Bst2", "Ccr9", "Irf8", "Tcf4", "Pacsin1"],
        "neg": ["Cd3d", "Ms4a1", "Ncr1", "Csf3r", "S100a8"],
    },
    "Erythroid": {
        "cl_id": "CL:0000764",
        "pos": ["Hbb-bs", "Hbb-bt", "Hba-a1", "Hba-a2", "Alas2", "Gypa", "Tfrc", "Klf1", "Gata1"],
        "neg": ["Ptprc", "Cd3d", "Ms4a1", "Csf1r", "Mpo"],
    },
    "HSPCs": {
        "cl_id": "CL:0000037",
        "pos": ["Cd34", "Kit", "Ly6a", "Hlf", "Mecom", "Procr"],
        "neg": ["Cd3d", "Ms4a1", "Csf3r", "Ncr1", "Hbb-bs"],
    },
    "Megakaryocyte progenitors": {
        "cl_id": "CL:0000553",
        "pos": ["Pf4", "Ppbp", "Itga2b", "Gp9", "Clec1b", "Gata2"],
        "neg": ["Cd3d", "Ms4a1", "Csf3r"],
    },
}

CANONICAL_PANCREAS_MOUSE: dict[str, dict[str, Any]] = {
    # Secreted hormones (Ins1/Ins2/Gcg/Sst/Ppy/Ghrl) and digestive enzymes (Prss2/Cpa1)
    # are intentionally excluded from `neg` lists because droplet pancreas libraries carry
    # strong ambient RNA for secreted transcripts; only cell-intrinsic lineage markers are
    # used for negative exclusions.
    "Beta cells": {
        "cl_id": "CL:0000169",
        "pos": ["Ins1", "Ins2", "Iapp", "Slc2a2", "Nkx6-1", "G6pc2", "Pdx1"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "Alpha cells": {
        "cl_id": "CL:0000171",
        "pos": ["Gcg", "Ttr", "Arx", "Irx2", "Mafb", "Slc7a2"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "Delta cells": {
        "cl_id": "CL:0000173",
        "pos": ["Sst", "Hhex", "Rbp4"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "PP cells": {
        "cl_id": "CL:0002275",
        "pos": ["Ppy", "Sertm1", "Etv1", "Meis2"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "Epsilon cells": {
        "cl_id": "CL:0005019",
        "pos": ["Ghrl", "Mboat4", "Arx"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "Acinar cells": {
        "cl_id": "CL:0002064",
        "pos": ["Prss2", "Cpa1", "Ctrb1", "Pnlip", "Cela2a", "Amy2a5"],
        "neg": ["Krt19", "Sox9", "Pecam1", "Col1a1", "Ptprc"],
    },
    "Ductal cells": {
        "cl_id": "CL:0002079",
        "pos": ["Krt19", "Sox9", "Spp1", "Cftr", "Onecut1", "Krt8"],
        "neg": ["Pecam1", "Col1a1", "Ptprc"],
    },
    "Endothelial cells": {
        "cl_id": "CL:0000115",
        "pos": ["Pecam1", "Cdh5", "Cldn5", "Kdr", "Flt1", "Emcn"],
        "neg": ["Epcam", "Ptprc", "Col1a1"],
    },
    "Stellate / Mesenchymal cells": {
        "cl_id": "CL:0002410",
        "pos": ["Col1a1", "Col1a2", "Pdgfrb", "Pdgfra", "Rgs5", "Dcn", "Acta2"],
        "neg": ["Epcam", "Pecam1", "Ptprc"],
    },
    "Immune cells": {
        "cl_id": "CL:0000738",
        "pos": ["Ptprc", "Lyz2", "Cd68", "C1qa", "Cd3e", "Cd79a", "H2-Aa"],
        "neg": ["Epcam", "Pecam1", "Col1a1"],
    },
}

CANONICAL_BRAIN_MOUSE: dict[str, dict[str, Any]] = {
    "Excitatory neurons": {
        "cl_id": "CL:0008030",
        "pos": ["Slc17a7", "Satb2", "Neurod6", "Camk2a", "Tbr1", "Snap25", "Syt1"],
        "neg": ["Gad1", "Gad2", "Slc32a1", "Aqp4", "Plp1", "Pdgfra", "Cx3cr1", "Cldn5"],
    },
    "Inhibitory neurons": {
        "cl_id": "CL:0000498",
        "pos": ["Gad1", "Gad2", "Slc32a1", "Dlx1", "Dlx2", "Snap25", "Syt1"],
        "neg": ["Slc17a7", "Neurod6", "Aqp4", "Plp1", "Pdgfra", "Cx3cr1", "Cldn5"],
    },
    "Astrocytes": {
        "cl_id": "CL:0000127",
        "pos": ["Aqp4", "Aldh1l1", "Slc1a3", "Slc1a2", "Gja1", "Gfap", "Sox9"],
        "neg": ["Snap25", "Plp1", "Mog", "Pdgfra", "Cx3cr1", "Cldn5", "Pdgfrb"],
    },
    "Oligodendrocytes": {
        "cl_id": "CL:0000128",
        "pos": ["Plp1", "Mbp", "Mog", "Mag", "Mobp", "Cnp"],
        "neg": ["Snap25", "Aqp4", "Pdgfra", "Cspg4", "Cx3cr1", "Cldn5"],
    },
    "Oligodendrocyte precursor cells": {
        "cl_id": "CL:0002453",
        "pos": ["Pdgfra", "Cspg4", "Vcan", "Olig1", "Olig2", "Sox10"],
        "neg": ["Mog", "Mag", "Mobp", "Aqp4", "Snap25", "Cx3cr1", "Cldn5"],
    },
    "Microglia": {
        "cl_id": "CL:0000129",
        "pos": ["Cx3cr1", "P2ry12", "Tmem119", "Hexb", "C1qa", "Csf1r", "Aif1"],
        "neg": ["Snap25", "Aqp4", "Plp1", "Cldn5", "Pdgfrb", "Cd3e"],
    },
    "Endothelial cells": {
        "cl_id": "CL:0000115",
        "pos": ["Cldn5", "Pecam1", "Flt1", "Kdr", "Cdh5", "Ly6c1"],
        "neg": ["Snap25", "Aqp4", "Plp1", "Cx3cr1", "Pdgfrb"],
    },
    "Mural / Pericytes": {
        "cl_id": "CL:0000669",
        "pos": ["Pdgfrb", "Rgs5", "Vtn", "Acta2", "Tagln", "Notch3"],
        "neg": ["Cldn5", "Pecam1", "Snap25", "Aqp4", "Plp1", "Cx3cr1"],
    },
    "Ependymal cells": {
        "cl_id": "CL:0000065",
        "pos": ["Foxj1", "Tmem212", "Dynlrb2", "Rsph1", "Rarres2", "Hydin"],
        "neg": ["Snap25", "Plp1", "Cx3cr1", "Cldn5", "Pdgfrb"],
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


def _load_mgi_symbols(cache_dir: Path) -> set[str]:
    mgi_path = cache_dir / "MRK_List2.rpt"
    if not mgi_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MGI_URL, mgi_path)
    official: set[str] = set()
    with mgi_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row.get("Status") == "O" and row.get("Marker Type") == "Gene":
                sym = row.get("Marker Symbol", "").strip()
                if sym:
                    official.add(sym)
    return official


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
    name: str,
    title: str,
    entries: dict[str, dict[str, Any]],
    *,
    species: str = "human",
    valid_symbols: set[str] | None = None,
) -> dict[str, Any]:
    if valid_symbols is not None:
        all_genes = sorted({g for info in entries.values() for g in info["pos"] + info["neg"]})
        missing = [g for g in all_genes if g not in valid_symbols]
        if missing:
            raise ValueError(f"Pack {name!r} ({species}) contains unverified symbols: {missing}")
    cell_types = {
        lbl: {
            "cl_id": info["cl_id"],
            "pos": list(info["pos"]),
            "neg": list(info["neg"]),
        }
        for lbl, info in entries.items()
    }
    build_params: dict[str, Any] = {"has_negatives": True}
    if species == "mouse":
        source = "Cell Ontology + MGI canonical markers (PathVelo)"
        build_params["mgi_verified"] = valid_symbols is not None
    else:
        source = "Cell Ontology canonical markers (PathVelo)"
    return {
        "format": "pathvelo_cell_type_prior_v1",
        "name": name,
        "source": source,
        "source_url": "https://obophenotype.github.io/cell-ontology/",
        "title": title,
        "species": species,
        "version": "1.0",
        "license": "CC BY 4.0",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "build_params": build_params,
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
    mgi_symbols = _load_mgi_symbols(args.cache_dir)

    for pack_name, organ in ASCTB_ORGANS.items():
        raw = _fetch_asctb_json(organ, args.cache_dir)
        pack = _build_asctb_pack(raw, organ, id_to_sym, alias_to_sym)
        dest = args.out_dir / f"{pack_name}.json"
        dest.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dest.name}: {len(pack['cell_types'])} cell types ({pack['version']})")

    for pack_name, title, entries, species in [
        (
            "broad_lineages",
            "Human pan-tissue broad cell lineages (Cell Ontology)",
            CANONICAL_BROAD_LINEAGES,
            "human",
        ),
        ("pbmc", "Human PBMC canonical lineages (Cell Ontology)", CANONICAL_PBMC, "human"),
        (
            "immune",
            "Human PBMC and bone marrow immune lineages (Cell Ontology)",
            CANONICAL_IMMUNE,
            "human",
        ),
        (
            "broad_lineages_mouse",
            "Mouse pan-tissue broad cell lineages (Cell Ontology + MGI)",
            CANONICAL_BROAD_LINEAGES_MOUSE,
            "mouse",
        ),
        (
            "immune_mouse",
            "Mouse blood, spleen, tissue, and bone marrow immune lineages (Cell Ontology + MGI)",
            CANONICAL_IMMUNE_MOUSE,
            "mouse",
        ),
        (
            "pancreas_mouse",
            "Mouse pancreas endocrine, exocrine, and stromal lineages (Cell Ontology + MGI)",
            CANONICAL_PANCREAS_MOUSE,
            "mouse",
        ),
        (
            "brain_mouse",
            "Mouse brain neuronal, glial, vascular, and ependymal lineages (Cell Ontology + MGI)",
            CANONICAL_BRAIN_MOUSE,
            "mouse",
        ),
    ]:
        pack = _build_canonical_pack(
            pack_name,
            title,
            entries,
            species=species,
            valid_symbols=mgi_symbols if species == "mouse" else None,
        )
        dest = args.out_dir / f"{pack_name}.json"
        dest.write_text(json.dumps(pack, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {dest.name} ({species}): {len(pack['cell_types'])} cell types")


if __name__ == "__main__":
    main()
