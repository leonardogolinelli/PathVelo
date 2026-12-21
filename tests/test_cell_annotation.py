"""Tests for v0.19.0 prior-guided cell-type annotation and CC BY 4.0 prior loaders."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import pathvelo as pv


def _make_synthetic_tissue_adata(
    *,
    counts_per_type: dict[str, int] | None = None,
    n_bg_genes: int = 80,
    soup_gene_idx: int | None = None,
    soup_level: float = 0.0,
    batch_labels: list[str] | None = None,
    seed: int = 0,
) -> tuple[ad.AnnData, dict[str, list[str]], dict[str, dict[str, list[str]]]]:
    """Generate raw-count scRNA-seq with distinct pathway programs and non-pathway markers."""
    rng = np.random.default_rng(seed)
    if counts_per_type is None:
        counts_per_type = {"TypeA": 60, "TypeB": 60, "TypeC": 60}

    # 60 Reactome-like pathway genes (4 pathways x 15 genes) + 20 surface markers OUTSIDE pathways
    # + n_bg_genes background genes.
    pw_genes = [f"PW_{i}" for i in range(60)]
    mk_genes = [
        "MKA1",
        "MKA2",
        "MKA3",
        "MKA4",
        "MKB1",
        "MKB2",
        "MKB3",
        "MKB4",
        "MKC1",
        "MKC2",
        "MKC3",
        "MKC4",
        "MKD1",
        "MKD2",
        "MKD3",
        "MKD4",
        "SHAR1",
        "SHAR2",
        "PAN1",
        "PAN2",
    ]
    bg_genes = [f"BG_{i}" for i in range(n_bg_genes)]
    all_genes = pw_genes + mk_genes + bg_genes
    g_idx = {g: i for i, g in enumerate(all_genes)}

    pathway_sets = {f"Pathway_{p}": pw_genes[p * 15 : (p + 1) * 15] for p in range(4)}
    prior_spec = {
        "TypeA": {"pos": ["MKA1", "MKA2", "MKA3", "MKA4"], "neg": ["MKB1", "MKC1"]},
        "TypeB": {"pos": ["MKB1", "MKB2", "MKB3", "MKB4"], "neg": ["MKA1", "MKC1"]},
        "TypeC": {"pos": ["MKC1", "MKC2", "MKC3", "MKC4"], "neg": ["MKA1", "MKB1"]},
        "TypeD": {"pos": ["MKD1", "MKD2", "MKD3", "MKD4"], "neg": ["MKA1", "MKB1", "MKC1"]},
    }

    rows = []
    true_labels = []
    for ct, n_c in counts_per_type.items():
        lam = np.full((n_c, len(all_genes)), 0.03, dtype=np.float64)
        # Background housekeeping expression
        lam[:, g_idx["BG_0"] : g_idx["BG_0"] + 10] = 3.0
        # Pan-expressed marker PAN1/PAN2 across ALL cells (unimodal expressed)
        lam[:, g_idx["PAN1"]] = 8.0
        lam[:, g_idx["PAN2"]] = 7.0
        if ct == "TypeA":
            lam[:, 0:15] = 10.0
            for g in ["MKA1", "MKA2", "MKA3", "MKA4"]:
                lam[:, g_idx[g]] = 9.0
        elif ct == "TypeB":
            lam[:, 15:30] = 10.0
            for g in ["MKB1", "MKB2", "MKB3", "MKB4"]:
                lam[:, g_idx[g]] = 9.0
        elif ct == "TypeC":
            lam[:, 30:45] = 10.0
            for g in ["MKC1", "MKC2", "MKC3", "MKC4"]:
                lam[:, g_idx[g]] = 9.0
        elif ct == "TypeD":
            lam[:, 45:60] = 10.0
            for g in ["MKD1", "MKD2", "MKD3", "MKD4"]:
                lam[:, g_idx[g]] = 9.0
        elif ct == "DualAB":
            # Dual-lineage state co-expressing TypeA + TypeB markers (like NKT)
            lam[:, 0:30] = 7.0
            for g in ["MKA2", "MKA3", "MKA4", "MKB2", "MKB3", "MKB4"]:
                lam[:, g_idx[g]] = 7.0
        elif ct == "NovelCross":
            # Novel cell type in its own pathway island (45:60) weakly expressing 1 marker
            # from TypeA (MKA4) and 1 marker from TypeB (MKB4), ZERO MKA1-3 / MKB1-3
            lam[:, 45:60] = 12.0
            lam[:, g_idx["MKA4"]] = 4.0
            lam[:, g_idx["MKB4"]] = 4.0
            lam[:, g_idx["SHAR1"]] = 8.0

        # Per-cell library size variation
        depth = rng.lognormal(0.0, 0.3, size=(n_c, 1))
        cnt = rng.poisson(lam * depth).astype(np.float32)
        if soup_gene_idx is not None and soup_level > 0:
            # Add lysed-cell ambient soup on non-TypeC cells
            cnt[:, soup_gene_idx] += rng.poisson(soup_level, size=n_c).astype(np.float32)
        rows.append(cnt)
        true_labels.extend([ct] * n_c)

    x = sp.csr_matrix(np.vstack(rows))
    obs = pd.DataFrame({"true_type": true_labels})
    if batch_labels is not None:
        obs["batch"] = batch_labels
    adata = ad.AnnData(X=x, obs=obs)
    adata.var_names = all_genes
    return adata, pathway_sets, prior_spec


def test_builtin_cell_type_priors_and_asctb_parser(tmp_path: Path):
    """Bundled CC BY 4.0 human & mouse priors load offline; parse_asctb_json resolves HGNC."""
    df = pv.pp.list_builtin_cell_type_priors()
    assert set(df["name"]) == {
        "broad_lineages",
        "pbmc",
        "immune",
        "asctb_pancreas",
        "asctb_lung",
        "broad_lineages_mouse",
        "immune_mouse",
        "pancreas_mouse",
        "brain_mouse",
    }
    assert set(df["species"]) == {"human", "mouse"}
    assert (df["license"] == "CC BY 4.0").all()
    assert (df["n_cell_types"] >= 7).all()

    # Species filter returns exact subsets and rejects invalid species names.
    df_h = pv.pp.list_builtin_cell_type_priors(species="human")
    df_m = pv.pp.list_builtin_cell_type_priors(species="mouse")
    assert set(df_h["name"]) == {"broad_lineages", "pbmc", "immune", "asctb_pancreas", "asctb_lung"}
    assert set(df_m["name"]) == {
        "broad_lineages_mouse",
        "immune_mouse",
        "pancreas_mouse",
        "brain_mouse",
    }
    assert (df_h["species"] == "human").all()
    assert (df_m["species"] == "mouse").all()
    with pytest.raises(ValueError, match="Unknown species"):
        pv.pp.list_builtin_cell_type_priors(species="zebrafish")

    # Sources distinguish HuBMAP ASCT+B, human Cell Ontology, and mouse Cell Ontology + MGI.
    src_map = dict(zip(df["name"], df["source"], strict=True))
    assert src_map["asctb_pancreas"] == "HuBMAP ASCT+B"
    assert src_map["asctb_lung"] == "HuBMAP ASCT+B"
    assert "Cell Ontology" in src_map["broad_lineages"]
    assert "Cell Ontology" in src_map["pbmc"]
    assert "Cell Ontology" in src_map["immune"]
    for mpack in ("broad_lineages_mouse", "immune_mouse", "pancreas_mouse", "brain_mouse"):
        assert "Cell Ontology" in src_map[mpack] and "MGI" in src_map[mpack]

    broad, bmeta = pv.pp.load_builtin_cell_type_prior("broad_lineages", include_metadata=True)
    assert {"Epithelial", "Endothelial", "Fibroblast / Stromal", "Myeloid", "T / NK cells"} <= set(
        broad
    )
    assert bmeta["species"] == "human"
    assert bmeta["license"] == "CC BY 4.0"

    pbmc, meta = pv.pp.load_builtin_cell_type_prior("pbmc", include_metadata=True)
    assert "CD4+ T cells" in pbmc and "CD8A" in pbmc["CD4+ T cells"]["neg"]
    assert "CD40LG" in pbmc["CD4+ T cells"]["pos"]
    assert "LTB" not in pbmc["CD4+ T cells"]["pos"]
    assert {"IL7R", "TRAC"} <= set(pbmc["CD4+ T cells"]["pos"])
    assert {"IL7R", "TRAC"} <= set(pbmc["CD8+ T cells"]["pos"])
    assert meta["species"] == "human"
    assert meta["license"] == "CC BY 4.0"
    assert "CD4+ T cells" in meta["cl_ids"]

    panc = pv.pp.load_builtin_cell_type_prior("asctb_pancreas")
    assert "Beta cell" in panc and "INS" in panc["Beta cell"]["pos"]

    # Mouse packs carry mouse-native orthologs and CC BY 4.0 metadata + CL IDs.
    panc_m, pm_meta = pv.pp.load_builtin_cell_type_prior("pancreas_mouse", include_metadata=True)
    assert {"Ins1", "Ins2", "Slc2a2"} <= set(panc_m["Beta cells"]["pos"])
    assert "Prss2" not in panc_m["Beta cells"]["neg"]  # secreted enzymes stay out of neg
    assert pm_meta["species"] == "mouse" and pm_meta["license"] == "CC BY 4.0"
    assert "Beta cells" in pm_meta["cl_ids"]

    imm_m, im_meta = pv.pp.load_builtin_cell_type_prior("immune_mouse", include_metadata=True)
    assert {"Ncr1", "Klrb1c", "Ccl5"} <= set(imm_m["NK cells"]["pos"])
    assert {"H2-Aa", "H2-Ab1"} <= set(imm_m["B cells"]["pos"])
    assert "Fcgr4" in imm_m["Non-classical Monocytes"]["pos"]
    assert "Siglech" in imm_m["Plasmacytoid dendritic cells"]["pos"]
    assert im_meta["species"] == "mouse"

    brain_m, bm_meta = pv.pp.load_builtin_cell_type_prior("brain_mouse", include_metadata=True)
    assert {"Slc17a7", "Gad1", "Aqp4", "Plp1", "Pdgfra", "P2ry12", "Cldn5", "Pdgfrb", "Foxj1"} <= {
        g for info in brain_m.values() for g in info["pos"]
    }
    assert bm_meta["species"] == "mouse"

    with pytest.raises(ValueError, match="Unknown built-in cell-type prior"):
        pv.pp.load_builtin_cell_type_prior("nonexistent_organ")

    # Test parse_asctb_json: HGNC resolution, ignoring protein_marker_list, drop_subsets=True.
    fake_asctb = {
        "metadata": {"title": "synthetic", "version": "v1.0", "license": "CC BY 4.0"},
        "data": {
            "cell_types": [
                {"id": "CL:0000001", "ccf_pref_label": "Alpha"},
                {"id": "CL:0000002", "ccf_pref_label": "Alpha subset"},
                {"id": "CL:0000003", "ccf_pref_label": "Tiny"},
            ],
            "asctb_record": [
                {
                    "cell_type_list": [{"source_concept": "CL:0000001", "ccf_pref_label": "Alpha"}],
                    "gene_marker_list": [
                        {"source_concept": "HGNC:1", "ccf_pref_label": "Prose One"},
                        {"source_concept": "HGNC:2", "ccf_pref_label": "Prose Two"},
                        {"source_concept": "HGNC:3", "ccf_pref_label": "Prose Three"},
                        {"source_concept": "HGNC:4", "ccf_pref_label": "Prose Four"},
                    ],
                    "protein_marker_list": [
                        {"source_concept": "HGNC:99", "ccf_pref_label": "CD45RA-"},
                    ],
                },
                {
                    "cell_type_list": [
                        {"source_concept": "CL:0000002", "ccf_pref_label": "Alpha subset"}
                    ],
                    "gene_marker_list": [
                        {"source_concept": "HGNC:1", "ccf_pref_label": "Prose One"},
                        {"source_concept": "HGNC:2", "ccf_pref_label": "Prose Two"},
                        {"source_concept": "HGNC:3", "ccf_pref_label": "Prose Three"},
                    ],
                },
                {
                    "cell_type_list": [{"source_concept": "CL:0000003", "ccf_pref_label": "Tiny"}],
                    "gene_marker_list": [
                        {"source_concept": "HGNC:5", "ccf_pref_label": "G5"},
                        {"source_concept": "HGNC:6", "ccf_pref_label": "G6"},
                    ],
                },
            ],
        },
    }
    asctb_file = tmp_path / "mini_asctb.json"
    asctb_file.write_text(json.dumps(fake_asctb), encoding="utf-8")
    hgnc = {"HGNC:1": "SYM1", "HGNC:2": "SYM2", "HGNC:3": "SYM3", "HGNC:4": "SYM4"}

    parsed_drop, pmeta = pv.pp.parse_asctb_json(
        asctb_file, hgnc_map=hgnc, min_genes=3, drop_subsets=True, include_metadata=True
    )
    assert list(parsed_drop.keys()) == ["Alpha"]
    assert parsed_drop["Alpha"]["pos"] == ["SYM1", "SYM2", "SYM3", "SYM4"]
    assert parsed_drop["Alpha"]["neg"] == []  # protein_marker_list ignored
    assert pmeta["cl_ids"]["Alpha"] == "CL:0000001"

    parsed_keep = pv.pp.parse_asctb_json(asctb_file, hgnc_map=hgnc, min_genes=3, drop_subsets=False)
    assert set(parsed_keep.keys()) == {"Alpha", "Alpha subset"}


def test_preprocess_save_raw_and_end_to_end_annotation_workflow(tmp_path: Path):
    """pp.preprocess(..., mode='static') preserves full markers in adata.raw at CP10K."""
    adata, pw_sets, prior_spec = _make_synthetic_tissue_adata(
        counts_per_type={"TypeA": 60, "TypeB": 60, "TypeC": 60}, seed=1
    )
    # Markers MKA1..MKC4 are completely outside pw_sets, so HVG/pathway subsetting deletes them!
    pv.pp.preprocess(
        adata,
        pw_sets,
        mode="static",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
    )
    assert "MKA1" not in set(adata.var_names)
    assert adata.raw is not None
    assert "MKA1" in set(adata.raw.var_names)
    assert adata.uns["pathvelo_preprocess"]["raw_saved"] is True
    assert adata.uns["pathvelo_preprocess"]["raw_saved_cp10k"] is True

    model = pv.PathVelo(adata, mode="static", n_hidden=32, n_layers=1, seed=0, device="cpu")
    model.fit(epochs_vae=50, batch_size=64, seed=0)
    model.annotate()

    # Standard workflow reads markers seamlessly from adata.raw and denoises on X_pathvelo!
    summary = pv.tl.annotate_cell_types(adata, prior_spec)
    pred = adata.obs["pathvelo_cell_type"].astype(str).to_numpy()
    truth = adata.obs["true_type"].astype(str).to_numpy()
    acc = float((pred == truth).mean())
    assert acc >= 0.95
    assert "pathvelo_cell_type_confidence" in adata.obs
    assert "pathvelo_cell_type_margin" in adata.obs
    assert "pathvelo_cell_type_status" in adata.obs
    assert "pathvelo_cell_type_runner_up" in adata.obs
    assert float(adata.obs["pathvelo_cell_type_margin"].min()) >= 0.0
    status = adata.obs["pathvelo_cell_type_status"].astype(str).to_numpy()
    runner_up = adata.obs["pathvelo_cell_type_runner_up"].astype(str).to_numpy()
    assert np.all(runner_up != pred)
    assert np.all((pred == "Unassigned") == (status == "unassigned"))
    assert float((status == "confident").mean()) >= 0.90
    # Strict softmax consistency: pred == labels[probs.argmax()] on 100% of cells.
    labels = np.array(adata.uns["pathvelo_cell_type"]["labels"])
    probs = adata.obsm["pathvelo_cell_type_probs"]
    assert np.all(pred == labels[probs.argmax(axis=1)])
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert int(summary["n_cells"].sum()) == adata.n_obs
    assert {"n_confident", "confident_fraction"} <= set(summary.columns)
    assert int(summary["n_confident"].sum()) == int((status == "confident").sum())

    # Also test .gmt prior loading (e.g. MSigDB C8) and case-insensitive mouse-style symbols.
    gmt_path = tmp_path / "custom_c8.gmt"
    gmt_lines = [
        f"{ct}\tdesc\t" + "\t".join(g.lower() for g in info["pos"])
        for ct, info in prior_spec.items()
    ]
    gmt_path.write_text("\n".join(gmt_lines) + "\n", encoding="utf-8")
    pv.tl.annotate_cell_types(adata, gmt_path, key_added="gmt_ct", case_sensitive=False)
    assert float((adata.obs["gmt_ct"].astype(str).to_numpy() == truth).mean()) >= 0.95

    with pytest.raises(ValueError, match="No cell types in prior had enough matched markers"):
        pv.tl.annotate_cell_types(adata, gmt_path, key_added="cs_ct", case_sensitive=True)


def test_scale_parity_save_raw_false_preexisting_raw_and_scaled_negative():
    """Fallback target_sum->1e4 rescaling, pre-existing raw counts, and scaled_negative guard."""
    raw_ad, pw_sets, prior_spec = _make_synthetic_tissue_adata(
        counts_per_type={"TypeA": 40, "TypeB": 40}, seed=2
    )
    # Include markers inside a pathway so they survive save_raw=False subsetting.
    pw_plus = {
        **pw_sets,
        "Surface": ["MKA1", "MKA2", "MKA3", "MKA4", "MKB1", "MKB2", "MKB3", "MKB4", "BG_0", "BG_1"],
    }
    ad_noraw = raw_ad.copy()
    pv.pp.preprocess(
        ad_noraw,
        pw_plus,
        mode="static",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=8,
        save_raw=False,
    )
    assert ad_noraw.raw is None
    assert ad_noraw.uns["pathvelo_preprocess"]["raw_saved"] is False
    # Fallback adata.X with analytic target_sum -> 1e4 rescaling works cleanly.
    with pytest.warns(UserWarning, match="dropped"):
        pv.tl.annotate_cell_types(ad_noraw, prior_spec, use_rep=None)
    assert (
        float((ad_noraw.obs["pathvelo_cell_type"].astype(str) == ad_noraw.obs["true_type"]).mean())
        >= 0.92
    )

    # Pre-existing raw-count adata.raw must NOT be overwritten and must CP10K-normalize.
    ad_pre = raw_ad.copy()
    ad_pre.raw = raw_ad.copy()
    pv.pp.preprocess(
        ad_pre,
        pw_sets,
        mode="static",
        n_top_genes=None,
        min_counts=5,
        min_genes_per_program=10,
        save_raw=True,
    )
    assert ad_pre.uns["pathvelo_preprocess"]["raw_saved"] is False
    assert ad_pre.raw.n_vars == raw_ad.n_vars
    pv.tl.annotate_cell_types(ad_pre, prior_spec, use_rep=None)
    assert (
        float((ad_pre.obs["pathvelo_cell_type"].astype(str) == ad_pre.obs["true_type"]).mean())
        >= 0.92
    )

    # scaled_negative (z-scored matrix) must fail fast with ValueError.
    ad_z = raw_ad.copy()
    x_d = ad_z.X.toarray().astype(np.float32)
    ad_z.X = (x_d - x_d.mean(axis=0)) / np.maximum(x_d.std(axis=0), 1e-3)
    with pytest.raises(ValueError, match="negative values"):
        pv.tl.annotate_cell_types(ad_z, prior_spec, use_rep=None)

    # Full-transcriptome (>=5000 genes) already-log1p matrix at non-10K scale (e.g. Scanpy
    # median target_sum=2000) must automatically rescale back to exact log1p(CP10K) parity.
    n_cells_ft, n_genes_ft = 20, 5010
    x_cnt = np.full((n_cells_ft, n_genes_ft), 0.4, dtype=np.float32)
    x_cnt[:10, 0:4] = 8.0
    x_cnt[10:, 4:8] = 8.0
    lib_ft = x_cnt.sum(axis=1, keepdims=True)
    x_log_2k = np.log1p(x_cnt * (2000.0 / lib_ft)).astype(np.float32)
    x_log_10k = np.log1p(x_cnt * (10000.0 / lib_ft)).astype(np.float32)
    ft_names = [
        "MKA1",
        "MKA2",
        "MKA3",
        "MKA4",
        "MKB1",
        "MKB2",
        "MKB3",
        "MKB4",
    ] + [f"BG_{i}" for i in range(n_genes_ft - 8)]
    ad_2k = ad.AnnData(X=sp.csr_matrix(x_log_2k))
    ad_2k.var_names = ft_names
    ad_2k.uns["log1p"] = {"base": None}
    ad_10k = ad.AnnData(X=sp.csr_matrix(x_log_10k))
    ad_10k.var_names = ft_names
    ad_10k.uns["log1p"] = {"base": None}
    pr_ab = {
        "TypeA": {"pos": ["MKA1", "MKA2", "MKA3", "MKA4"], "neg": ["MKB1"]},
        "TypeB": {"pos": ["MKB1", "MKB2", "MKB3", "MKB4"], "neg": ["MKA1"]},
    }
    pv.tl.annotate_cell_types(ad_2k, pr_ab, use_rep=None, ambient_correction=False)
    pv.tl.annotate_cell_types(ad_10k, pr_ab, use_rep=None, ambient_correction=False)
    assert np.allclose(
        ad_2k.obsm["pathvelo_cell_type_scores"],
        ad_10k.obsm["pathvelo_cell_type_scores"],
        atol=1e-4,
    )

    # Non-e log1p base (e.g. sc.pp.log1p(adata, base=2)) must convert cleanly to natural-log CP10K.
    x_log2_2k = (x_log_2k / np.log(2.0)).astype(np.float32)
    ad_b2 = ad.AnnData(X=sp.csr_matrix(x_log2_2k))
    ad_b2.var_names = ft_names
    ad_b2.uns["log1p"] = {"base": 2}
    pv.tl.annotate_cell_types(ad_b2, pr_ab, use_rep=None, ambient_correction=False)
    assert np.allclose(
        ad_b2.obsm["pathvelo_cell_type_scores"],
        ad_10k.obsm["pathvelo_cell_type_scores"],
        atol=1e-4,
    )


def test_skewed_biopsy_ambient_soup_and_map_query_integration():
    """Zero-anchored scoring resists 95% skew, strips bimodal soup, and works after map_query."""
    # 1. Skewed biopsy: 95% TypeA / 5% TypeB / 0% TypeC / 0% TypeD.
    ad_skew, pw_sets, prior_spec = _make_synthetic_tissue_adata(
        counts_per_type={"TypeA": 190, "TypeB": 10}, seed=3
    )
    pv.pp.preprocess(
        ad_skew,
        pw_sets,
        mode="static",
        n_top_genes=None,
        min_counts=1,
        min_genes_per_program=10,
    )
    m = pv.PathVelo(ad_skew, mode="static", n_hidden=24, n_layers=1, seed=0, device="cpu")
    m.fit(epochs_vae=40, batch_size=64, seed=0)
    m.annotate()
    pv.tl.annotate_cell_types(ad_skew, prior_spec)
    pred = ad_skew.obs["pathvelo_cell_type"].astype(str).to_numpy()
    truth = ad_skew.obs["true_type"].astype(str).to_numpy()
    assert float((pred == truth).mean()) >= 0.95
    assert float(np.isin(pred, ["TypeC", "TypeD"]).mean()) <= 0.02

    # 2. Bimodal ambient soup subtraction: inject soup on MKC1..MKC4 while PAN1/PAN2 stay unimodal.
    ad_soup, _, prior_soup = _make_synthetic_tissue_adata(
        counts_per_type={"TypeA": 80, "TypeB": 80, "TypeC": 12}, seed=4
    )
    x_s = ad_soup.X.toarray().astype(np.float32)
    # Give TypeC strong MKC1..MKC4 expression (~7.5 log1p CP10K) and all other cells
    # realistic lysed-cell ambient soup (~2.5 log1p CP10K) over a ~2,000-UMI library.
    vmap = {g: i for i, g in enumerate(ad_soup.var_names)}
    is_c = (ad_soup.obs["true_type"] == "TypeC").to_numpy()
    x_s[:, vmap["BG_0"] : vmap["BG_0"] + 20] += 80.0
    for g in ["MKC1", "MKC2", "MKC3", "MKC4"]:
        x_s[:, vmap[g]] = np.where(is_c, 800.0, 3.0)
    ad_soup.X = sp.csr_matrix(x_s)
    prior_with_pan = {
        **prior_soup,
        "TypeA": {"pos": ["MKA1", "MKA2", "MKA3", "PAN1"], "neg": ["MKB1"]},
    }
    pv.tl.annotate_cell_types(ad_soup, prior_with_pan, use_rep=None, ambient_correction=True)
    soup_log = ad_soup.uns["pathvelo_cell_type"]["soup_subtracted"]
    all_triggered = " ".join(soup_log.get("_all", []))
    assert "MKC1" in all_triggered
    assert "PAN1" not in all_triggered  # Unimodal pan-expressed marker untouched!
    assert (
        float((ad_soup.obs["pathvelo_cell_type"].astype(str) == ad_soup.obs["true_type"]).mean())
        >= 0.90
    )

    # 3. Seamless integration with map_query() on unsubsetted query_adata.
    qry_raw, _, _ = _make_synthetic_tissue_adata(counts_per_type={"TypeA": 30, "TypeB": 30}, seed=5)
    q = m.map_query(qry_raw, epochs=10, seed=0)
    q.annotate()
    pv.tl.annotate_cell_types(qry_raw, prior_spec)
    assert (
        float((qry_raw.obs["pathvelo_cell_type"].astype(str) == qry_raw.obs["true_type"]).mean())
        >= 0.93
    )


def test_ood_abstention_multi_class_consistency_and_dual_lineage_margin():
    """OOD checks ALL (i,c) pairs (no 2nd-best flip), pred==argmax(probs), dual has low margin."""
    # Construct explicit latent + marker geometry where NovelCross cross-reacts weakly with BOTH
    # TypeA and TypeB above unassigned_threshold, far outside both TypeA and TypeB cores.
    n_a, n_b, n_dual, n_nov = 50, 50, 30, 40
    n_tot = n_a + n_b + n_dual + n_nov
    rng = np.random.default_rng(11)
    genes = ["MKA1", "MKA2", "MKA3", "MKA4", "MKB1", "MKB2", "MKB3", "MKB4", "BG1", "BG2"]
    x = np.zeros((n_tot, len(genes)), dtype=np.float32)
    z = np.zeros((n_tot, 6), dtype=np.float32)
    # TypeA core at z = [+5, 0, ...]
    x[:n_a, 0:4] = 3.0 + rng.uniform(0.0, 0.3, size=(n_a, 4))
    z[:n_a, 0] = 5.0
    z[:n_a] += rng.normal(0.0, 0.25, size=(n_a, 6))
    # TypeB core at z = [-5, 0, ...]
    s1, e1 = n_a, n_a + n_b
    x[s1:e1, 4:8] = 3.0 + rng.uniform(0.0, 0.3, size=(n_b, 4))
    z[s1:e1, 0] = -5.0
    z[s1:e1] += rng.normal(0.0, 0.25, size=(n_b, 6))
    # DualAB at z = [0, +3, ...] expressing BOTH TypeA and TypeB markers strongly
    s2, e2 = e1, e1 + n_dual
    x[s2:e2, 0:8] = 2.8 + rng.uniform(0.0, 0.2, size=(n_dual, 8))
    z[s2:e2, 1] = 3.0
    z[s2:e2] += rng.normal(0.0, 0.25, size=(n_dual, 6))
    # NovelCross far away at z = [0, 0, +15, ...] cross-reacting with 2/4 of TypeA AND 2/4 of TypeB
    s3, e3 = e2, n_tot
    x[s3:e3, [0, 1]] = 1.6  # gives TypeA ~0.35 > 0.25 (af=0.50 <= 0.55 -> excluded from core!)
    x[s3:e3, [4, 5]] = 1.4  # gives TypeB ~0.31 > 0.25 (af=0.50 <= 0.55 -> excluded from core!)
    z[s3:e3, 2] = 15.0
    z[s3:e3] += rng.normal(0.0, 0.25, size=(n_nov, 6))

    ad_t = ad.AnnData(X=x)
    ad_t.var_names = genes
    ad_t.obsm["X_pathvelo"] = z
    ad_t.uns["log1p"] = {"base": None}
    prior_ab = {
        "TypeA": {"pos": ["MKA1", "MKA2", "MKA3", "MKA4"], "neg": []},
        "TypeB": {"pos": ["MKB1", "MKB2", "MKB3", "MKB4"], "neg": []},
    }
    pv.tl.annotate_cell_types(
        ad_t, prior_ab, use_rep="X_pathvelo", ambient_correction=False, n_diffusion_steps=1
    )
    pred = ad_t.obs["pathvelo_cell_type"].astype(str).to_numpy()
    probs = ad_t.obsm["pathvelo_cell_type_probs"]
    margin = ad_t.obs["pathvelo_cell_type_margin"].to_numpy()
    labels = np.array(ad_t.uns["pathvelo_cell_type"]["labels"])

    # Exact softmax consistency across 100% of cells including OOD-abstained cells.
    assert np.all(pred == labels[probs.argmax(axis=1)])
    # NovelCross cells cross-reacting with BOTH TypeA and TypeB must abstain (NOT flip to TypeB!).
    assert float((pred[s3:e3] == "Unassigned").mean()) >= 0.95
    # Core TypeA and TypeB retain accurate labels.
    assert float((pred[:n_a] == "TypeA").mean()) >= 0.95
    assert float((pred[s1:e1] == "TypeB").mean()) >= 0.95
    # DualAB cells report strictly lower margin than pure TypeA/TypeB cells.
    assert float(np.median(margin[s2:e2])) < 0.5 * float(np.median(margin[:n_a]))


def test_min_markers_present_guard_and_kinetic_preprocess_isolation():
    """1-gene accidental match on multi-gene class is dropped; kinetic preprocess leaves raw."""
    ad_small = ad.AnnData(X=np.array([[2.0, 0.0], [2.5, 0.0], [0.0, 2.0]], dtype=np.float32))
    ad_small.var_names = ["G1", "G2"]
    ad_small.uns["log1p"] = {"base": None}
    # Multi-gene class A has only 1/3 markers present -> dropped; 1-gene class Single is allowed.
    prior_mix = {"MultiDropped": ["G1", "MISS1", "MISS2"], "SingleAllowed": ["G2"]}
    with pytest.warns(UserWarning, match="dropped 1 cell type"):
        pv.tl.annotate_cell_types(ad_small, prior_mix, use_rep=None, ambient_correction=False)
    assert "MultiDropped" in ad_small.uns["pathvelo_cell_type"]["dropped_cell_types"]
    assert "SingleAllowed" in ad_small.uns["pathvelo_cell_type"]["cell_types"]

    # Kinetic mode='splicing' must leave adata.raw strictly untouched (None).
    sim = pv.datasets.simulate(n_cells=60, n_genes=60, n_programs=4, seed=0)
    assert sim.raw is None
    sim.layers["unspliced"] = np.rint(np.maximum(sim.layers["Mu"] * 10.0, 0.0)).astype(np.float32)
    sim.layers["spliced"] = np.rint(np.maximum(sim.layers["Ms"] * 10.0, 0.0)).astype(np.float32)
    gsets = {f"P{i}": list(sim.var_names[i * 15 : (i + 1) * 15]) for i in range(4)}
    pv.pp.preprocess(
        sim, gsets, mode="splicing", n_top_genes=None, min_shared_counts=1, min_genes_per_program=10
    )
    assert sim.raw is None


def test_status_gating_specific_markers_dual_lineage_and_mouse_warning():
    """Specific-marker gating, NKT-like dual-lineage demotion, and mouse-symbol warning."""
    # 1. Specific-marker firing (freq == 1): cells expressing only shared markers (no unique
    # marker active) must be demoted to 'ambiguous', never 'confident'.
    genes_sib = ["SH1", "SH2", "SH3", "UNIQ_A", "UNIQ_B1", "UNIQ_B2", "UNIQ_B3"]
    x_sib = np.array(
        [
            [3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0],  # True SubA (fires UNIQ_A)
            [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0],  # Shared-only (no UNIQ_A -> must be ambiguous)
            [3.0, 3.0, 3.0, 0.0, 3.0, 3.0, 3.0],  # True SubB (fires UNIQ_B*)
        ],
        dtype=np.float32,
    )
    ad_sib = ad.AnnData(X=x_sib)
    ad_sib.var_names = genes_sib
    ad_sib.uns["log1p"] = {"base": None}
    prior_sib = {
        "SubA": {"pos": ["SH1", "SH2", "SH3", "UNIQ_A"], "neg": ["UNIQ_B1"]},
        "SubB": {"pos": ["SH1", "SH2", "SH3", "UNIQ_B1", "UNIQ_B2", "UNIQ_B3"], "neg": ["UNIQ_A"]},
    }
    pv.tl.annotate_cell_types(ad_sib, prior_sib, use_rep=None, ambient_correction=False)
    st_sib = ad_sib.obs["pathvelo_cell_type_status"].astype(str).tolist()
    pred_sib = ad_sib.obs["pathvelo_cell_type"].astype(str).tolist()
    assert pred_sib[0] == "SubA" and st_sib[0] == "confident"
    assert pred_sib[1] == "SubA" and st_sib[1] == "ambiguous"
    assert pred_sib[2] == "SubB" and st_sib[2] == "confident"

    # 2. Dual-lineage conflict (NKT-like): TypeT vetoes TypeNK via neg=['T1', 'T2'], creating a
    # high net margin for TypeT, yet strong unvetoed pos_s(TypeNK) must demote to 'ambiguous'
    # and report runner_up == 'TypeNK'.
    genes_nkt = ["T1", "T2", "T3", "T4", "NK1", "NK2", "NK3", "NK4"]
    x_nkt = np.array(
        [
            [3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0],  # Pure TypeT -> confident
            [0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0],  # Pure TypeNK -> confident
            [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0],  # Dual NKT -> ambiguous, runner_up=TypeNK
        ],
        dtype=np.float32,
    )
    ad_nkt = ad.AnnData(X=x_nkt)
    ad_nkt.var_names = genes_nkt
    ad_nkt.uns["log1p"] = {"base": None}
    prior_nkt = {
        "TypeT": {"pos": ["T1", "T2", "T3", "T4"], "neg": []},
        "TypeNK": {"pos": ["NK1", "NK2", "NK3", "NK4"], "neg": ["T1", "T2"]},
    }
    pv.tl.annotate_cell_types(ad_nkt, prior_nkt, use_rep=None, ambient_correction=False)
    st_nkt = ad_nkt.obs["pathvelo_cell_type_status"].astype(str).tolist()
    ru_nkt = ad_nkt.obs["pathvelo_cell_type_runner_up"].astype(str).tolist()
    assert st_nkt == ["confident", "confident", "ambiguous"]
    assert ru_nkt[2] == "TypeNK"

    # 3. Bidirectional species-mismatch warnings and clean matched mouse scoring.
    ad_mouse = ad.AnnData(
        X=np.array(
            [
                [3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [3.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0],
            ],
            dtype=np.float32,
        )
    )
    ad_mouse.var_names = [
        "Ins1",
        "Ins2",
        "Slc2a2",
        "G6pc2",
        "Gcg",
        "Arx",
        "Irx2",
        "Prss2",
        "Cpa1",
        "Ctrb1",
    ]
    ad_mouse.uns["log1p"] = {"base": None}
    # Human pack on mouse symbols warns and recommends the built-in mouse pack.
    with pytest.warns(UserWarning, match="mouse-style gene symbols.*pancreas_mouse"):
        pv.tl.annotate_cell_types(
            ad_mouse, "asctb_pancreas", use_rep=None, ambient_correction=False
        )
    # Matching mouse pack scores accurately without any species-mismatch warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pv.tl.annotate_cell_types(
            ad_mouse, "pancreas_mouse", use_rep=None, ambient_correction=False
        )
    assert not any("species='mouse'" in str(w.message) for w in caught)
    assert ad_mouse.obs["pathvelo_cell_type"].astype(str).tolist() == [
        "Beta cells",
        "Beta cells",
        "Alpha cells",
        "Alpha cells",
        "Acinar cells",
        "Acinar cells",
    ]
    assert (ad_mouse.obs["pathvelo_cell_type_status"].astype(str) == "confident").all()

    # Mouse pack on human ALL-CAPS symbols warns and recommends the built-in human pack.
    ad_human = ad.AnnData(
        X=np.tile(np.array([[2.5, 2.5, 2.5, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), (4, 1))
    )
    ad_human.var_names = ["CD3D", "CD3E", "IL7R", "HLA-DRA", "HLA-DPB1", "MS4A1", "PTPRC"]
    ad_human.uns["log1p"] = {"base": None}
    with pytest.warns(UserWarning, match="human-style ALL-CAPS gene symbols.*'immune'"):
        pv.tl.annotate_cell_types(ad_human, "immune_mouse", use_rep=None, ambient_correction=False)

    # Synthetic mouse fixture mixing mouse orthologs with uppercase placeholder names (G0..G20)
    # must not trigger the human-symbol warning (and vice versa).
    synth_mouse_vars = ["Ins1", "Ins2", "Slc2a2"] + [f"G{i}" for i in range(20)]
    assert pv.tl._looks_like_mouse_symbols(synth_mouse_vars)
    assert not pv.tl._looks_like_human_symbols(synth_mouse_vars)
    synth_human_vars = ["INS", "HLA-DRA", "MS4A1"] + [f"Gene{i}" for i in range(20)]
    assert pv.tl._looks_like_human_symbols(synth_human_vars)
    assert not pv.tl._looks_like_mouse_symbols(synth_human_vars)
