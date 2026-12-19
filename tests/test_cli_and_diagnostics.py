"""Tests for enriched model.diagnostics() and the pathvelo CLI."""

from __future__ import annotations

import json

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import pathvelo as pv
from pathvelo import cli

from .conftest import FAST


def test_diagnostics_enrichment_and_non_mutation(adata):
    """diagnostics() reports coherence, program CBDir, residual & pseudotime without mutating."""
    ad_copy = adata.copy()
    ad_copy.varm["mask"] = ad_copy.varm["mask"][:, :4].copy()
    ad_copy.uns["terms"] = list(ad_copy.uns["terms"][:4])
    transitions = [("early", "mid"), ("mid", "late"), ("late", "end")]

    model = pv.PathVelo(ad_copy, n_hidden=24, seed=0, device="cpu")
    model.fit(**FAST, seed=0)

    # Before annotate(): diagnostics() must not mutate adata layers
    base = model.diagnostics()
    assert "velocity" not in ad_copy.layers
    assert "coherence_gene" not in base.index
    assert "direction_mean" not in base.index
    assert "n_residual_programs" not in base.index
    assert "pseudotime_gradient_fraction" not in base.index

    # With cluster_key only: includes gene & program coherence, still no direction_mean
    with_cluster = model.diagnostics(cluster_key="stage")
    assert -1.0 <= with_cluster["coherence_gene"] <= 1.0
    assert -1.0 <= with_cluster["coherence_program"] <= 1.0
    assert "direction_mean" not in with_cluster.index

    # After annotate(), fit_residual_programs(), and tl.pseudotime(): full report populated
    model.annotate()
    model.fit_residual_programs(n_residual=2, steps=30, seed=0)
    pv.tl.pseudotime(ad_copy, space="program", n_neighbors=15)

    full = model.diagnostics(cluster_key="stage", transitions=transitions)
    assert full["direction_min"] <= full["direction_mean"] <= 1.0
    assert full["direction_program_min"] <= full["direction_program_mean"] <= 1.0
    assert full["n_residual_programs"] == 2
    assert full["r2_after_residual"] <= 1.0
    assert "r2_val_after_residual" in full.index
    assert 0.0 <= full["pseudotime_gradient_fraction"] <= 1.0
    assert 0.0 <= full["pseudotime_backflow_fraction"] <= 1.0
    assert 0.0 <= full["pseudotime_wrap_fraction"] <= 1.0
    assert 0.0 <= full["pseudotime_mean_alignment"] <= 1.0


def test_cli_panels_and_inspect(tmp_path, capsys):
    """pathvelo panels and inspect report valid strict JSON, rawness checks, and panel coverage."""
    assert cli.main(["panels", "--json"]) == 0
    panels_out = json.loads(capsys.readouterr().out)
    assert [p["name"] for p in panels_out["panels"]] == ["reactome", "hallmark", "go_bp"]
    assert all(p["n_programs"] > 0 and p["n_unique_genes"] > 0 for p in panels_out["panels"])

    # Raw splicing dataset with Reactome gene symbols
    reactome = pv.pp.load_builtin_gene_sets("reactome")
    genes = sorted({g for gs in list(reactome.values())[:6] for g in gs})[:60]
    rng = np.random.default_rng(0)
    u = rng.poisson(4.0, size=(80, len(genes))).astype(np.float32) + 1.0
    s = rng.poisson(8.0, size=(80, len(genes))).astype(np.float32) + 1.0
    raw = ad.AnnData(
        X=np.zeros((80, len(genes)), dtype=np.float32),
        obs={"clusters": ["A"] * 40 + ["B"] * 40, "time": np.linspace(0, 1, 80)},
        layers={"unspliced": sp.csr_matrix(u), "spliced": sp.csr_matrix(s)},
    )
    raw.var_names = genes
    raw_path = tmp_path / "raw_splicing.h5ad"
    raw.write_h5ad(raw_path)

    assert cli.main(["inspect", str(raw_path), "--min-genes", "5", "--json"]) == 0
    insp = json.loads(capsys.readouterr().out)
    assert insp["detected_mode"] == "splicing"
    assert insp["raw_counts_check"]["looks_raw"] is True
    assert insp["panel_coverage"]["reactome"]["n_programs_passing"] >= 1
    assert "matched_expressed_gene_fraction" in insp["panel_coverage"]["reactome"]
    assert "--cluster-key clusters" in insp["recommended_command"]
    assert any(c["name"] == "clusters" and c["kind"] == "categorical" for c in insp["obs_columns"])
    assert any(c["name"] == "time" and c["kind"] == "numeric" for c in insp["obs_columns"])

    # Already library-size normalized counts should fail looks_raw and produce a warning
    norm = raw.copy()
    row_sums = np.asarray(s.sum(axis=1)).ravel()
    norm.layers["spliced"] = sp.csr_matrix((s / row_sums[:, None] * 1e4).astype(np.float32))
    norm_path = tmp_path / "norm_splicing.h5ad"
    norm.write_h5ad(norm_path)
    assert cli.main(["inspect", str(norm_path), "--json"]) == 0
    insp_norm = json.loads(capsys.readouterr().out)
    assert insp_norm["raw_counts_check"]["looks_raw"] is False
    assert any("does not look like raw" in w for w in insp_norm["warnings"])

    # Preprocessed labeling dataset detection
    sim_lab = pv.datasets.simulate_labeling(n_cells=60, n_genes=30, n_programs=3, seed=0)
    lab_path = tmp_path / "sim_lab.h5ad"
    sim_lab.write_h5ad(lab_path)
    assert cli.main(["inspect", str(lab_path), "--json"]) == 0
    insp_lab = json.loads(capsys.readouterr().out)
    assert insp_lab["detected_mode"] == "preprocessed_labeling"
    assert "--mode labeling" in insp_lab["recommended_command"]
    assert "--skip-preprocess" in insp_lab["recommended_command"]


def test_cli_run_splicing_and_labeling_end_to_end(tmp_path, capsys):
    """pathvelo run executes end-to-end on preprocessed splicing, raw counts, and labeling modes."""
    # 1. Preprocessed splicing with transitions, residual programs, pseudotime, and plots
    sim = pv.datasets.simulate(n_cells=120, n_genes=60, n_programs=6, seed=0)
    sim.varm["mask"] = sim.varm["mask"][:, :4].copy()
    sim.uns["terms"] = list(sim.uns["terms"][:4])
    sim_path = tmp_path / "sim_splicing.h5ad"
    sim.write_h5ad(sim_path)

    out_dir = tmp_path / "run_splicing"
    rc = cli.main(
        [
            "run",
            str(sim_path),
            "--out",
            str(out_dir),
            "--skip-preprocess",
            "--cluster-key",
            "stage",
            "--transitions",
            "early->mid",
            "mid->late",
            "late->end",
            "--epochs-vae",
            "4",
            "--epochs-velocity",
            "4",
            "--fit-residual",
            "2",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["data"]["n_obs"] == 120
    assert summary["data"]["n_programs"] == 4
    assert summary["residual"]["n_residual"] == 2
    assert "pseudotime_gradient_fraction" in summary["diagnostics"]
    assert "coherence_program" in summary["diagnostics"]
    assert len(summary["cross_boundary"]["program"]) == 3
    assert set(summary["top_differential_programs"].keys()) == {"early", "mid", "late", "end"}
    for fname in (
        "summary.json",
        "model.pt",
        "annotated.h5ad",
        "history.csv",
        "pseudotime.csv",
        "differential_program_velocity.csv",
        "residual_summary.csv",
        "cross_boundary_gene.csv",
        "cross_boundary_program.csv",
        "loss_curves.png",
        "program_trends.png",
    ):
        assert (out_dir / fname).is_file(), f"missing artifact {fname}"
    reloaded = ad.read_h5ad(out_dir / "annotated.h5ad")
    assert "velocity" in reloaded.layers and "velocity_gp" in reloaded.obsm
    assert "notes" in summary

    # 2. Raw counts with local GMT (full pp.preprocess via CLI)
    rng = np.random.default_rng(1)
    raw = ad.AnnData(
        X=np.zeros(sim.shape, dtype=np.float32),
        obs=sim.obs.copy(),
        var=sim.var.copy(),
        layers={
            "unspliced": sp.csr_matrix(rng.poisson(10.0 * sim.layers["Mu"]).astype(np.float32)),
            "spliced": sp.csr_matrix(rng.poisson(10.0 * sim.layers["Ms"]).astype(np.float32)),
        },
    )
    raw_path = tmp_path / "raw_counts.h5ad"
    raw.write_h5ad(raw_path)
    gmt_path = tmp_path / "toy.gmt"
    gmt_lines = [
        f"set_{k}\t\t" + "\t".join(sim.var_names[sim.varm["mask"][:, k] == 1]) for k in range(4)
    ]
    gmt_path.write_text("\n".join(gmt_lines) + "\n", encoding="utf-8")

    out_raw = tmp_path / "run_raw"
    rc_raw = cli.main(
        [
            "run",
            str(raw_path),
            "--out",
            str(out_raw),
            "--panel",
            str(gmt_path),
            "--min-shared-counts",
            "1",
            "--min-genes-per-program",
            "5",
            "--n-neighbors",
            "15",
            "--k",
            "10",
            "--epochs-vae",
            "3",
            "--epochs-velocity",
            "3",
            "--fit-residual",
            "none",
            "--no-plots",
            "--no-save-adata",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc_raw == 0
    raw_summary = json.loads(capsys.readouterr().out)
    assert raw_summary["residual"] is None
    assert not (out_raw / "annotated.h5ad").exists()
    assert (out_raw / "summary.json").is_file()

    # 3. Labeling mode with batch_key and labeling_time_key
    sim_lab = pv.datasets.simulate_labeling(n_cells=120, n_genes=60, n_programs=4, seed=2)
    sim_lab.obs["pulse_batch"] = sim_lab.obs["labeling_time"].astype(str)
    lab_path = tmp_path / "sim_labeling.h5ad"
    sim_lab.write_h5ad(lab_path)
    out_lab = tmp_path / "run_labeling"
    rc_lab = cli.main(
        [
            "run",
            str(lab_path),
            "--out",
            str(out_lab),
            "--mode",
            "labeling",
            "--skip-preprocess",
            "--batch-key",
            "pulse_batch",
            "--labeling-time-key",
            "labeling_time",
            "--epochs-vae",
            "3",
            "--epochs-velocity",
            "3",
            "--fit-residual",
            "none",
            "--no-plots",
            "--no-save-adata",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc_lab == 0
    lab_summary = json.loads(capsys.readouterr().out)
    assert lab_summary["params"]["mode"] == "labeling"
    assert lab_summary["pseudotime"]["space"] == "program"

    # 4. Invalid CLI user inputs exit cleanly with status 2 (no raw Python traceback)
    with pytest.raises(SystemExit) as exc1:
        cli.main(
            [
                "run",
                str(sim_path),
                "--out",
                str(tmp_path / "bad1"),
                "--cluster-key",
                "stage",
                "--transitions",
                "early_to_mid",
            ]
        )
    assert exc1.value.code == 2
    assert "SOURCE->TARGET" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc2:
        cli.main(
            [
                "run",
                str(sim_path),
                "--out",
                str(tmp_path / "bad2"),
                "--transitions",
                "early->mid",
            ]
        )
    assert exc2.value.code == 2
    assert "cluster-key" in capsys.readouterr().err

    # 5. Zero residual programs is an informational note, not a warning
    m_note = pv.PathVelo(sim, n_hidden=16, device="cpu")
    m_note.fit(epochs_vae=1, epochs_velocity=1)
    warns, notes = cli._collect_run_messages(
        m_note.diagnostics(),
        sim,
        {"n_residual": 0},
    )
    assert not any("0 residual programs" in w for w in warns)
    assert any("0 residual programs" in n for n in notes)

    # 6. Pre-normalized / log1p input layers emit a warning and record it in summary.json
    log_ad = raw.copy()
    log_ad.layers["unspliced"] = sp.csr_matrix(np.log1p(raw.layers["unspliced"].toarray()))
    log_ad.layers["spliced"] = sp.csr_matrix(np.log1p(raw.layers["spliced"].toarray()))
    log_path = tmp_path / "log1p_counts.h5ad"
    log_ad.write_h5ad(log_path)
    out_log = tmp_path / "run_log1p"
    with pytest.warns(UserWarning, match="does not look like raw integer counts"):
        rc_log = cli.main(
            [
                "run",
                str(log_path),
                "--out",
                str(out_log),
                "--panel",
                str(gmt_path),
                "--min-shared-counts",
                "1",
                "--min-genes-per-program",
                "5",
                "--n-neighbors",
                "15",
                "--k",
                "10",
                "--epochs-vae",
                "1",
                "--epochs-velocity",
                "1",
                "--fit-residual",
                "none",
                "--no-pseudotime",
                "--no-plots",
                "--no-save-adata",
                "--device",
                "cpu",
                "--json",
            ]
        )
    assert rc_log == 0
    log_summary = json.loads(capsys.readouterr().out)
    assert any("does not look like raw integer counts" in w for w in log_summary["warnings"])

    # 7. --skip-preprocess with varm['mask'] but without uns['terms'] falls back to GP_0..GP_{P-1}
    no_terms = sim.copy()
    no_terms.uns.pop("terms", None)
    assert list(pv.pp.program_overlap(no_terms).index) == [
        f"GP_{i}" for i in range(no_terms.varm["mask"].shape[1])
    ]
    no_terms_path = tmp_path / "no_terms.h5ad"
    no_terms.write_h5ad(no_terms_path)
    out_noterms = tmp_path / "run_no_terms"
    rc_nt = cli.main(
        [
            "run",
            str(no_terms_path),
            "--out",
            str(out_noterms),
            "--skip-preprocess",
            "--epochs-vae",
            "1",
            "--epochs-velocity",
            "1",
            "--fit-residual",
            "none",
            "--no-pseudotime",
            "--no-plots",
            "--no-save-adata",
            "--device",
            "cpu",
            "--json",
        ]
    )
    assert rc_nt == 0
    nt_summary = json.loads(capsys.readouterr().out)
    assert nt_summary["data"]["n_programs"] == no_terms.varm["mask"].shape[1]
