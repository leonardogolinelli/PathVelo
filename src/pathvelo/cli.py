"""Command-line interface for PathVelo (agent- and pipeline-friendly)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np
import pandas as pd

from . import __version__, metrics, pp, tl
from . import model as pv_model
from ._utils import ALL_USER_MODES, resolve_model_mode, resolve_preprocess_mode

_PANEL_LICENSES: dict[str, str] = {
    "reactome": "CC0 1.0",
    "hallmark": "CC BY 4.0",
    "go_bp": "CC BY 4.0",
}
_CLUSTER_KEY_CANDIDATES: tuple[str, ...] = (
    "clusters",
    "cell_type",
    "celltype",
    "cell_types",
    "cell_anno",
    "annotation",
    "stage",
    "leiden",
    "louvain",
)


def _json_clean(obj: Any) -> Any:
    """Recursively convert numpy/pandas values to strict JSON-safe Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _json_clean(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if not math.isfinite(val) else val
    if isinstance(obj, pd.Series):
        return _json_clean(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return _json_clean(obj.to_dict(orient="records"))
    return obj


_check_counts_raw = pp._check_counts_raw


def _panel_coverage(
    var_names: Sequence[str],
    panel_spec: str | Path,
    min_genes: int = 12,
    expressed_var_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Count matched genes and surviving programs for a gene-set panel on ``var_names``."""
    gene_sets = pp._resolve_gene_sets(panel_spec)
    var_upper = {str(g).upper() for g in var_names}
    expr_upper = (
        {str(g).upper() for g in expressed_var_names}
        if expressed_var_names is not None and len(expressed_var_names) > 0
        else var_upper
    )
    matched_genes: set[str] = set()
    n_passing = 0
    for genes in gene_sets.values():
        hits = {g.upper() for g in genes if g.upper() in var_upper}
        if len(hits) >= min_genes:
            n_passing += 1
            matched_genes.update(hits)
    n_vars = max(len(var_upper), 1)
    n_expr = max(len(expr_upper), 1)
    matched_expr = len(matched_genes & expr_upper)
    return {
        "n_sets_total": len(gene_sets),
        "n_programs_passing": n_passing,
        "n_matched_genes": len(matched_genes),
        "matched_gene_fraction": round(len(matched_genes) / n_vars, 4),
        "n_expressed_genes": len(expr_upper),
        "matched_expressed_gene_fraction": round(matched_expr / n_expr, 4),
    }


def _parse_transitions(raw: Sequence[str] | None) -> list[tuple[str, str]] | None:
    """Parse ``'SRC->DST'`` strings into ``(source, target)`` cluster pairs."""
    if not raw:
        return None
    pairs: list[tuple[str, str]] = []
    for item in raw:
        if "->" not in item:
            raise ValueError(
                f"Invalid transition {item!r}; expected 'SOURCE->TARGET' (e.g. 'Ductal->Beta')."
            )
        src, dst = (part.strip() for part in item.split("->", 1))
        if not src or not dst:
            raise ValueError(f"Invalid transition {item!r}; both source and target are required.")
        pairs.append((src, dst))
    return pairs


def _cmd_panels(args: argparse.Namespace) -> int:
    rows = []
    for name in pp.list_builtin_gene_sets():
        sets = pp.load_builtin_gene_sets(name)
        unique_genes = {g.upper() for genes in sets.values() for g in genes}
        rows.append(
            {
                "name": name,
                "n_programs": len(sets),
                "n_unique_genes": len(unique_genes),
                "license": _PANEL_LICENSES.get(name, "unknown"),
            }
        )
    if args.json:
        print(json.dumps({"panels": rows}, indent=2))
    else:
        print("Built-in offline PathVelo gene-set panels:")
        for r in rows:
            print(
                f"  {r['name']:<10} {r['n_programs']:>5} programs  "
                f"{r['n_unique_genes']:>6} unique genes  ({r['license']})"
            )
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    path = Path(args.input)
    adata = ad.read_h5ad(path)
    layers = sorted(k for k in adata.layers.keys() if k is not None)  # anndata>=0.13: X is None
    layer_set = set(layers)

    inspect_layer = getattr(args, "layer", None)
    if inspect_layer is not None:
        if inspect_layer not in adata.layers:
            raise KeyError(f"adata.layers[{inspect_layer!r}] not found.")
        pre_meta = adata.uns.get("pathvelo_preprocess")
        if "mask" in adata.varm or (
            isinstance(pre_meta, dict) and pre_meta.get("mode") in ("static", "expression")
        ):
            detected_mode = "preprocessed_static"
        else:
            detected_mode = "static"
        check_layer = inspect_layer
    elif {"unspliced", "spliced"} <= layer_set:
        detected_mode = "splicing"
        check_layer = "spliced"
    elif {"new", "total"} <= layer_set:
        detected_mode = "labeling"
        check_layer = "total"
    elif {"Mu", "Ms"} <= layer_set:
        detected_mode = "preprocessed_splicing"
        check_layer = "Ms"
    elif {"Mn", "Mt"} <= layer_set:
        detected_mode = "preprocessed_labeling"
        check_layer = "Mt"
    elif adata.X is not None and adata.n_vars > 0:
        pre_meta = adata.uns.get("pathvelo_preprocess")
        if "mask" in adata.varm or (
            isinstance(pre_meta, dict) and pre_meta.get("mode") in ("static", "expression")
        ):
            detected_mode = "preprocessed_static"
        else:
            detected_mode = "static"
        check_layer = "X"
    else:
        detected_mode = "unknown"
        check_layer = None

    if check_layer in ("spliced", "total"):
        raw_check = _check_counts_raw(adata.layers[check_layer])
    elif detected_mode == "static" and inspect_layer is not None:
        raw_check = _check_counts_raw(adata.layers[inspect_layer])
    elif check_layer == "X" and detected_mode == "static":
        raw_check = _check_counts_raw(adata.X)
    else:
        raw_check = None

    obs_summary: list[dict[str, Any]] = []
    for col in adata.obs.columns:
        s = adata.obs[col]
        n_unique = int(s.nunique(dropna=True))
        is_num = bool(
            pd.api.types.is_numeric_dtype(s) and not isinstance(s.dtype, pd.CategoricalDtype)
        )
        entry: dict[str, Any] = {
            "name": str(col),
            "dtype": str(s.dtype),
            "n_unique": n_unique,
            "kind": "numeric" if is_num else "categorical",
        }
        if is_num:
            vals = pd.to_numeric(s, errors="coerce").dropna()
            if len(vals):
                entry["min"] = float(vals.min())
                entry["max"] = float(vals.max())
        elif n_unique <= 50:
            entry["examples"] = [str(v) for v in s.dropna().unique()[:8]]
        obs_summary.append(entry)

    expressed_names: Sequence[str] | None = None
    if detected_mode in ("splicing", "labeling"):
        l1 = "unspliced" if detected_mode == "splicing" else "new"
        l2 = "spliced" if detected_mode == "splicing" else "total"
        shared = pp._shared_counts(adata, l1, l2, sum_layers=(detected_mode == "splicing"))
        expr_mask = shared >= 20
        if int(expr_mask.sum()) >= 50:
            expressed_names = list(adata.var_names[expr_mask])
    elif detected_mode == "static":
        expr_mat = adata.layers[inspect_layer] if inspect_layer is not None else adata.X
        if expr_mat is not None:
            if raw_check is not None and raw_check["looks_raw"]:
                expr_mask = np.asarray(expr_mat.sum(axis=0)).ravel() >= 20
            else:
                expr_mask = np.asarray((expr_mat > 0).sum(axis=0)).ravel() >= min(3, adata.n_obs)
            if int(expr_mask.sum()) >= 50:
                expressed_names = list(adata.var_names[expr_mask])

    panels_to_check: list[str] = list(pp.list_builtin_gene_sets())
    if args.panel and args.panel not in panels_to_check:
        panels_to_check.append(args.panel)
    coverage = {
        str(p): _panel_coverage(
            adata.var_names,
            p,
            min_genes=args.min_genes,
            expressed_var_names=expressed_names,
        )
        for p in panels_to_check
    }

    warnings_list: list[str] = []
    if detected_mode == "unknown":
        warnings_list.append(
            "No standard count layers or expression matrix found; expected raw "
            "('unspliced', 'spliced') for splicing, ('new', 'total') for metabolic labeling, "
            "or an expression matrix in adata.X for static mode."
        )
    if (
        detected_mode in ("splicing", "labeling")
        and raw_check is not None
        and not raw_check["looks_raw"]
    ):
        warnings_list.append(
            f"Layer {check_layer!r} does not look like raw integer counts "
            f"({raw_check.get('reason', 'non-integer')}); pass raw counts so shared "
            "normalization preserves cellular intron/new-RNA fractions."
        )
    if adata.n_obs < 100:
        warnings_list.append(
            f"Dataset has only {adata.n_obs} cells; reduce --n-neighbors / --k if needed."
        )
    default_panel = args.panel or "reactome"
    if default_panel in coverage:
        cov = coverage[default_panel]
        eff_frac = cov["matched_expressed_gene_fraction"]
        if cov["n_programs_passing"] == 0:
            warnings_list.append(
                f"No programs in {default_panel!r} passed min_genes={args.min_genes}; "
                "check gene symbols (e.g. Ensembl IDs vs HGNC/MGI symbols) or lower "
                "--min-genes-per-program."
            )
        elif eff_frac < 0.25:
            warnings_list.append(
                f"Panel {default_panel!r} covers {eff_frac:.1%} of expressed genes; "
                "consider --n-unannotated 16 to retain dynamic unannotated HVGs."
            )

    cat_by_lower = {
        c["name"].lower(): c["name"]
        for c in obs_summary
        if c["kind"] == "categorical" and 1 < int(c["n_unique"]) <= 200
    }
    detected_cluster_key = next(
        (cat_by_lower[cand] for cand in _CLUSTER_KEY_CANDIDATES if cand in cat_by_lower),
        None,
    )

    rec_parts = ["pathvelo", "run", str(path), "--out", "outputs/pathvelo"]
    if detected_mode in ("labeling", "preprocessed_labeling"):
        rec_parts.extend(["--mode", "labeling"])
    elif detected_mode in ("static", "preprocessed_static"):
        rec_parts.extend(["--mode", "static"])
        if inspect_layer is not None:
            rec_parts.extend(["--layer", str(inspect_layer)])
    if detected_mode in (
        "preprocessed_splicing",
        "preprocessed_labeling",
        "preprocessed_static",
    ):
        rec_parts.append("--skip-preprocess")
    if args.panel:
        rec_parts.extend(["--panel", str(args.panel)])
    if detected_cluster_key is not None:
        rec_parts.extend(["--cluster-key", detected_cluster_key])
    rec_parts.append("--json")

    payload = _json_clean(
        {
            "version": __version__,
            "path": str(path),
            "n_obs": int(adata.n_obs),
            "n_vars": int(adata.n_vars),
            "layers": layers,
            "obsm_keys": sorted(adata.obsm.keys()),
            "varm_keys": sorted(adata.varm.keys()),
            "detected_mode": detected_mode,
            "raw_counts_check": raw_check,
            "obs_columns": obs_summary,
            "panel_coverage": coverage,
            "warnings": warnings_list,
            "recommended_command": " ".join(rec_parts),
        }
    )

    if args.json:
        print(json.dumps(payload, indent=2, allow_nan=False))
    else:
        print(f"Dataset: {path}  ({payload['n_obs']} cells x {payload['n_vars']} genes)")
        print(f"Detected mode: {detected_mode}")
        print(f"Layers: {', '.join(layers) or '(none)'}")
        if raw_check is not None:
            status = "raw integer counts" if raw_check["looks_raw"] else raw_check.get("reason")
            print(f"Count check ({check_layer}): {status}")
        print("Panel coverage (min_genes=" + str(args.min_genes) + "):")
        for pname, cov in coverage.items():
            print(
                f"  {pname:<12} {cov['n_programs_passing']:>4} programs  "
                f"{cov['n_matched_genes']:>5} genes "
                f"({cov['matched_expressed_gene_fraction']:.1%} of expressed, "
                f"{cov['matched_gene_fraction']:.1%} of all)"
            )
        if obs_summary:
            cat_cols = [c["name"] for c in obs_summary if c["kind"] == "categorical"]
            num_cols = [c["name"] for c in obs_summary if c["kind"] == "numeric"]
            print(f"obs categorical: {', '.join(cat_cols[:10]) or '(none)'}")
            print(f"obs numeric:     {', '.join(num_cols[:10]) or '(none)'}")
        if warnings_list:
            print("Warnings:")
            for w in warnings_list:
                print(f"  - {w}")
        print(f"Suggested run:   {payload['recommended_command']}")
    return 0


def _collect_run_messages(
    diag: pd.Series,
    adata: ad.AnnData,
    residual: dict[str, Any] | None,
) -> tuple[list[str], list[str]]:
    """Return ``(warnings, notes)`` separating anomalies from normal informational outcomes."""
    warnings_list: list[str] = []
    notes_list: list[str] = []
    if diag.get("n_genes", 0) < 100 or diag.get("n_programs", 0) < 5:
        warnings_list.append(
            f"Small model size ({int(diag['n_genes'])} genes, {int(diag['n_programs'])} programs); "
            "consider lowering --min-shared-counts or setting --n-unannotated 16."
        )
    if diag.get("steady_state_agreement", 0.0) < 0.0:
        warnings_list.append(
            f"Negative median steady-state agreement ({diag['steady_state_agreement']:.3f}); "
            "inspect phase portraits and known lineage transitions."
        )
    if "pseudotime_gradient_fraction" in diag and diag["pseudotime_gradient_fraction"] < 0.35:
        warnings_list.append(
            f"Low Hodge gradient_fraction ({diag['pseudotime_gradient_fraction']:.3f}); "
            "population may be steady-state/null or cyclic — check against a shuffled null."
        )
    if (
        diag.get("pseudotime_backflow_fraction", 0.0) > 0.25
        or diag.get("pseudotime_wrap_fraction", 0.0) > 0.05
    ):
        warnings_list.append(
            "Elevated backflow or wrap seam in pseudotime "
            f"(backflow={diag.get('pseudotime_backflow_fraction', 0.0):.3f}, "
            f"wrap={diag.get('pseudotime_wrap_fraction', 0.0):.3f}); "
            "may indicate a cell cycle or non-gradient dynamics."
        )
    if "direction_mean" in diag and diag["direction_mean"] < 0.0:
        warnings_list.append(
            f"Negative mean gene-space net CBDir ({diag['direction_mean']:.3f}) on supplied "
            "transitions."
        )
    if "direction_program_mean" in diag and diag["direction_program_mean"] < 0.0:
        warnings_list.append(
            f"Negative mean program-space net CBDir ({diag['direction_program_mean']:.3f}) on "
            "supplied transitions."
        )
    if residual is not None and residual.get("n_residual") == 0:
        notes_list.append(
            "fit_residual_programs('auto') selected 0 residual programs (annotated panel already "
            "captures structured variance above Horn's parallel-analysis null)."
        )
    if adata.uns.get("n_annotated_programs") is not None:
        n_ann = int(adata.uns["n_annotated_programs"])
        notes_list.append(
            f"Model includes {adata.varm['mask'].shape[1] - n_ann} trailing unannotated_* "
            "orphan factors alongside annotated programs."
        )
    return warnings_list, notes_list


def _cmd_run(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    transitions = _parse_transitions(args.transitions)

    if transitions and not args.cluster_key:
        raise ValueError("--transitions requires --cluster-key.")

    adata = ad.read_h5ad(in_path)
    if args.skip_preprocess:
        mode = resolve_model_mode(
            adata,
            args.mode,
            layer=args.layer,
            labeling_time_key=args.labeling_time_key,
            cluster_key=None,
            warn=True,
            stacklevel=2,
        )
    else:
        mode = resolve_preprocess_mode(
            adata,
            args.mode,
            layer=args.layer,
            new_layer=args.new_layer,
            total_layer=args.total_layer,
            warn=True,
            stacklevel=2,
        )

    if transitions and mode == "static":
        raise ValueError("--transitions requires a kinetic mode ('splicing' or 'labeling').")

    epochs_velocity = (
        (0 if mode == "static" else 250)
        if args.epochs_velocity is None
        else int(args.epochs_velocity)
    )

    pre_warnings: list[str] = []
    if not args.skip_preprocess:
        if mode == "static":
            pp.preprocess(
                adata,
                args.panel,
                mode="static",
                layer=args.layer,
                n_top_genes=args.n_top_genes,
                min_shared_counts=args.min_shared_counts,
                min_genes_per_program=args.min_genes_per_program,
                max_genes_per_program=args.max_genes_per_program,
                max_program_overlap=args.max_program_overlap,
                n_unannotated=args.n_unannotated,
                batch_key=args.batch_key,
            )
        else:
            first_l = "unspliced" if mode == "splicing" else args.new_layer
            second_l = "spliced" if mode == "splicing" else args.total_layer
            for layer_name in (first_l, second_l):
                if layer_name in adata.layers:
                    chk = _check_counts_raw(adata.layers[layer_name])
                    if not chk["looks_raw"] and chk.get("reason") not in ("empty", "all zeros"):
                        pre_warnings.append(
                            f"adata.layers[{layer_name!r}] does not look like raw integer counts "
                            f"({chk.get('reason', 'non-integer')}); pass raw counts so shared "
                            "normalization preserves cellular intron/new-RNA fractions."
                        )
            pp.preprocess(
                adata,
                args.panel,
                mode=mode,
                n_top_genes=args.n_top_genes,
                min_shared_counts=args.min_shared_counts,
                min_genes_per_program=args.min_genes_per_program,
                max_genes_per_program=args.max_genes_per_program,
                max_program_overlap=args.max_program_overlap,
                n_unannotated=args.n_unannotated,
                n_neighbors=args.n_neighbors,
                k=args.k,
                batch_key=args.batch_key,
                new_layer=args.new_layer,
                total_layer=args.total_layer,
            )

    prog_summary = pp.program_summary(adata) if "mask" in adata.varm else None

    model_layer = args.layer if (mode == "static" and args.skip_preprocess) else None
    model = pv_model.PathVelo(
        adata,
        mode=mode,
        layer=model_layer,
        batch_key=args.batch_key,
        labeling_time_key=args.labeling_time_key,
        program_projection=args.program_projection,
        seed=args.seed,
        device=args.device,
    )
    history = model.fit(
        epochs_vae=args.epochs_vae,
        epochs_velocity=epochs_velocity,
        batch_size=args.batch_size,
        seed=args.seed,
        verbose=args.verbose,
    )
    model.annotate()

    artifacts: dict[str, str] = {}
    history_path = out_dir / "history.csv"
    history.to_csv(history_path, index=False)
    artifacts["history"] = str(history_path)

    residual_res: dict[str, Any] | None = None
    residual_summary_payload: dict[str, Any] | None = None
    fit_res_arg = str(args.fit_residual).strip().lower()
    if fit_res_arg not in ("none", "0", "false", "skip"):
        n_res: int | str = "auto" if fit_res_arg == "auto" else int(fit_res_arg)
        residual_res = model.fit_residual_programs(n_res, seed=args.seed)
        res_df = model.residual_summary()
        residual_summary_payload = {
            "n_residual": int(residual_res["n_residual"]),
            "mode": str(residual_res["n_residual_mode"]),
            "r2_before": float(residual_res["r2_before"]),
            "r2_after": float(residual_res["r2_after"]),
            "r2_val_before": residual_res.get("r2_val_before"),
            "r2_val_after": residual_res.get("r2_val_after"),
            "max_orth_err": float(residual_res["max_orth_err"]),
            "programs": res_df.reset_index().to_dict(orient="records"),
        }
        if len(res_df) > 0:
            res_csv = out_dir / "residual_summary.csv"
            res_df.to_csv(res_csv)
            artifacts["residual_summary"] = str(res_csv)

    pt_meta: dict[str, Any] | None = None
    if not args.no_pseudotime and model._has_velocity:
        pt_df = tl.pseudotime(adata, space=args.pseudotime_space)
        pt_csv = out_dir / "pseudotime.csv"
        pt_df.to_csv(pt_csv)
        artifacts["pseudotime"] = str(pt_csv)
        pt_meta = dict(adata.uns.get("pathvelo_pseudotime", {}))

    diag = model.diagnostics(cluster_key=args.cluster_key, transitions=transitions)

    top_diff: dict[str, list[dict[str, Any]]] | None = None
    diff_df: pd.DataFrame | None = None
    if args.cluster_key is not None:
        if model._has_velocity:
            diff_df = tl.differential(adata, args.cluster_key, key="velocity_gp")
            diff_csv = out_dir / "differential_program_velocity.csv"
            diff_key = "differential_program_velocity"
        else:
            diff_df = tl.differential(adata, args.cluster_key, key="X_pathvelo")
            diff_csv = out_dir / "differential_program_activity.csv"
            diff_key = "differential_program_activity"
        diff_df.to_csv(diff_csv, index=False)
        artifacts[diff_key] = str(diff_csv)
        top_diff = {}
        for grp, part in diff_df.groupby("group", sort=False):
            pos = part[part["difference"] > 0].head(5)
            chosen = pos if len(pos) else part.head(5)
            top_diff[str(grp)] = chosen[["feature", "difference", "padj"]].to_dict(orient="records")

    cb_payload: dict[str, Any] | None = None
    if args.cluster_key is not None and transitions is not None:
        s_layer = model._hparams["spliced_layer"]
        cb_gene = metrics.cross_boundary_correctness(
            adata, args.cluster_key, transitions, state=s_layer, velocity="velocity"
        )
        cb_prog = metrics.cross_boundary_correctness(
            adata, args.cluster_key, transitions, state="X_pathvelo", velocity="velocity_gp"
        )
        cb_gene_path = out_dir / "cross_boundary_gene.csv"
        cb_prog_path = out_dir / "cross_boundary_program.csv"
        cb_gene.to_csv(cb_gene_path, index=False)
        cb_prog.to_csv(cb_prog_path, index=False)
        artifacts["cross_boundary_gene"] = str(cb_gene_path)
        artifacts["cross_boundary_program"] = str(cb_prog_path)
        cb_payload = {
            "gene": cb_gene.to_dict(orient="records"),
            "program": cb_prog.to_dict(orient="records"),
        }

    model_path = out_dir / "model.pt"
    model.save(model_path)
    artifacts["model"] = str(model_path)

    if not args.no_save_adata:
        adata_path = out_dir / "annotated.h5ad"
        adata.write_h5ad(adata_path, compression="gzip")
        artifacts["annotated_adata"] = str(adata_path)

    if args.plots:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt

        from . import pl

        pl.loss_curves(history)
        loss_png = out_dir / "loss_curves.png"
        plt.savefig(loss_png, dpi=150)
        plt.close("all")
        artifacts["loss_curves"] = str(loss_png)

        if model._has_velocity and not args.no_pseudotime and len(model.program_names) > 0:
            if diff_df is not None and len(diff_df):
                top_progs = list(dict.fromkeys(diff_df["feature"].head(12).tolist()))[:4]
            else:
                v_var = np.var(adata.obsm["velocity_gp"], axis=0)
                top_idx = np.argsort(-v_var)[: min(4, len(model.program_names))]
                top_progs = [model.program_names[int(i)] for i in top_idx]
            pl.program_trends(
                adata,
                top_progs,
                time_key="pathvelo_pseudotime",
                color=args.cluster_key,
            )
            trends_png = out_dir / "program_trends.png"
            plt.savefig(trends_png, dpi=150)
            plt.close("all")
            artifacts["program_trends"] = str(trends_png)
        elif not model._has_velocity and len(model.program_names) > 0:
            if diff_df is not None and len(diff_df):
                top_progs = list(dict.fromkeys(diff_df["feature"].head(12).tolist()))[:4]
            else:
                z_var = np.var(adata.obsm["X_pathvelo"], axis=0)
                top_idx = np.argsort(-z_var)[: min(4, len(model.program_names))]
                top_progs = [model.program_names[int(i)] for i in top_idx]
            pl.program_hist(adata, top_progs, groupby=args.cluster_key)
            hist_png = out_dir / "program_hist.png"
            plt.savefig(hist_png, dpi=150)
            plt.close("all")
            artifacts["program_hist"] = str(hist_png)
            if len(top_progs) >= 2:
                pl.program_scatter(adata, top_progs[0], top_progs[1], color=args.cluster_key)
                scatter_png = out_dir / "program_scatter.png"
                plt.savefig(scatter_png, dpi=150)
                plt.close("all")
                artifacts["program_scatter"] = str(scatter_png)

    run_warnings, run_notes = _collect_run_messages(diag, adata, residual_res)
    if pre_warnings:
        run_warnings = pre_warnings + [w for w in run_warnings if w not in pre_warnings]

    summary = _json_clean(
        {
            "version": __version__,
            "input": str(in_path),
            "out_dir": str(out_dir),
            "params": {
                "mode": mode,
                "layer": args.layer,
                "panel": args.panel,
                "skip_preprocess": bool(args.skip_preprocess),
                "cluster_key": args.cluster_key,
                "batch_key": args.batch_key,
                "labeling_time_key": args.labeling_time_key,
                "program_projection": args.program_projection,
                "epochs_vae": args.epochs_vae,
                "epochs_velocity": epochs_velocity,
                "seed": args.seed,
            },
            "data": {
                "n_obs": int(adata.n_obs),
                "n_vars": int(adata.n_vars),
                "n_programs": len(model.program_names),
                "program_summary": prog_summary,
            },
            "diagnostics": diag,
            "pseudotime": pt_meta,
            "residual": residual_summary_payload,
            "top_differential_programs": top_diff,
            "cross_boundary": cb_payload,
            "warnings": run_warnings,
            "notes": run_notes,
            "artifacts": artifacts,
        }
    )

    summary_path = out_dir / "summary.json"
    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")
    summary["artifacts"]["summary"] = str(summary_path)
    summary_text = json.dumps(summary, indent=2, allow_nan=False)
    summary_path.write_text(summary_text + "\n", encoding="utf-8")

    if args.json:
        print(summary_text)
    else:
        print(
            f"PathVelo v{__version__} finished: "
            f"{adata.n_obs} cells, {adata.n_vars} genes, {len(model.program_names)} programs"
        )
        if "steady_state_agreement" in diag:
            print(
                f"  median_gene_r2={diag['median_gene_r2']:.3f}  "
                f"steady_state_agreement={diag['steady_state_agreement']:.3f}"
            )
        else:
            wb_str = (
                f"  median_within_batch_gene_r2={diag['median_within_batch_gene_r2']:.3f}"
                if "median_within_batch_gene_r2" in diag
                else ""
            )
            print(
                f"  median_gene_r2={diag['median_gene_r2']:.3f}{wb_str}  "
                f"programs_in_use={int(diag['programs_in_use'])}/{int(diag['n_programs'])}"
            )
        if "coherence_program" in diag:
            print(
                f"  coherence_gene={diag['coherence_gene']:.3f}  "
                f"coherence_program={diag['coherence_program']:.3f}"
            )
        if "direction_mean" in diag:
            print(
                f"  net_cbdir_gene={diag['direction_mean']:.3f}  "
                f"net_cbdir_program={diag['direction_program_mean']:.3f}"
            )
        if "pseudotime_gradient_fraction" in diag:
            print(
                f"  pseudotime gradient_fraction={diag['pseudotime_gradient_fraction']:.3f}  "
                f"backflow={diag['pseudotime_backflow_fraction']:.3f}"
            )
        if residual_summary_payload is not None:
            print(
                f"  residual programs={residual_summary_payload['n_residual']}  "
                f"r2={residual_summary_payload['r2_before']:.3f}->"
                f"{residual_summary_payload['r2_after']:.3f}"
            )
        if run_warnings:
            print("Warnings:")
            for w in run_warnings:
                print(f"  - {w}")
        if run_notes:
            print("Notes:")
            for n in run_notes:
                print(f"  - {n}")
        print(f"Outputs written to {out_dir}/ (summary: {summary_path})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pathvelo",
        description="PathVelo: RNA velocity resolved at the level of gene programs.",
    )
    parser.add_argument("--version", action="version", version=f"pathvelo {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_panels = sub.add_parser("panels", help="List bundled offline gene-set panels.")
    p_panels.add_argument("--json", action="store_true", help="Emit JSON to stdout.")
    p_panels.set_defaults(func=_cmd_panels)

    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect an AnnData (.h5ad) file before running PathVelo (layers, rawness, coverage).",
    )
    p_inspect.add_argument("input", type=Path, help="Input .h5ad file.")
    p_inspect.add_argument(
        "--panel",
        default=None,
        help="Optional extra built-in panel or local .gmt path to evaluate coverage for.",
    )
    p_inspect.add_argument(
        "--min-genes",
        type=int,
        default=12,
        help="Minimum genes per program for coverage count (default: 12).",
    )
    p_inspect.add_argument(
        "--layer",
        default=None,
        help="Optional adata.layers key to inspect for mode='static' (e.g. 'counts').",
    )
    p_inspect.add_argument("--json", action="store_true", help="Emit JSON to stdout.")
    p_inspect.set_defaults(func=_cmd_inspect)

    p_run = sub.add_parser(
        "run",
        help="Run end-to-end PathVelo analysis on an .h5ad file and write summary.json + outputs.",
    )
    p_run.add_argument("input", type=Path, help="Input .h5ad file.")
    p_run.add_argument("--out", type=Path, required=True, help="Output directory.")
    p_run.add_argument(
        "--panel",
        default="reactome",
        help="Built-in panel ('reactome', 'hallmark', 'go_bp') or path to local .gmt.",
    )
    p_run.add_argument(
        "--mode",
        choices=ALL_USER_MODES,
        default="auto",
        help="Model mode: 'auto' (default, infers from layers), 'splicing' "
        "(unspliced/spliced), 'labeling' (new/total), or 'static' (single expression "
        "matrix, Regime 1 only; legacy 'expression' accepted with FutureWarning).",
    )
    p_run.add_argument(
        "--layer",
        default=None,
        help="Optional adata.layers key to read in mode='static' (defaults to adata.X).",
    )
    p_run.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip pp.preprocess (use if layers/X and varm['mask'] are already prepared).",
    )
    p_run.add_argument("--cluster-key", default=None, help="obs column with cell-type labels.")
    p_run.add_argument(
        "--batch-key",
        default=None,
        help="obs column with technical batches/platforms (in kinetic modes, replicate batches "
        "only — do NOT pass developmental timepoints; in mode='static', enables multi-batch "
        "integration).",
    )
    p_run.add_argument(
        "--labeling-time-key",
        default=None,
        help="obs column with numeric pulse durations (mode='labeling' only).",
    )
    p_run.add_argument(
        "--transitions",
        nargs="+",
        default=None,
        help="Known lineage edges as 'SOURCE->TARGET' pairs for net CBDir scoring.",
    )
    p_run.add_argument("--n-top-genes", type=int, default=2000)
    p_run.add_argument("--min-shared-counts", type=int, default=20)
    p_run.add_argument("--min-genes-per-program", type=int, default=12)
    p_run.add_argument("--max-genes-per-program", type=int, default=None)
    p_run.add_argument("--max-program-overlap", type=float, default=None)
    p_run.add_argument(
        "--n-unannotated",
        type=int,
        default=0,
        help="Block-diagonal orphan factors for sparse/focused GMTs (e.g. 16).",
    )
    p_run.add_argument("--n-neighbors", type=int, default=30)
    p_run.add_argument("--k", type=int, default=20)
    p_run.add_argument("--new-layer", default="new")
    p_run.add_argument("--total-layer", default="total")
    p_run.add_argument(
        "--program-projection",
        choices=("pinv", "jvp", "dual"),
        default="pinv",
    )
    p_run.add_argument("--epochs-vae", type=int, default=400)
    p_run.add_argument(
        "--epochs-velocity",
        type=int,
        default=None,
        help="Velocity epochs (default: 250 in kinetic modes, 0 in mode='static').",
    )
    p_run.add_argument("--batch-size", type=int, default=256)
    p_run.add_argument("--seed", type=int, default=0)
    p_run.add_argument("--device", default=None, help="Torch device ('cuda', 'cpu', or auto).")
    p_run.add_argument(
        "--fit-residual",
        default="auto",
        help="Residual programs: 'auto' (default), integer, or 'none' to skip.",
    )
    p_run.add_argument("--no-pseudotime", action="store_true", help="Skip tl.pseudotime.")
    p_run.add_argument("--pseudotime-space", choices=("program", "gene"), default="program")
    p_run.add_argument("--no-save-adata", action="store_true", help="Do not write annotated.h5ad.")
    p_run.add_argument(
        "--plots",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Save diagnostic plots (loss_curves.png plus program_trends.png in kinetic modes, "
            "or program_hist.png and program_scatter.png in static mode; default: enabled)."
        ),
    )
    p_run.add_argument("--json", action="store_true", help="Print summary.json to stdout.")
    p_run.add_argument("--verbose", action="store_true", help="Print epoch progress during fit.")
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, FileNotFoundError) as exc:
        msg = exc.args[0] if isinstance(exc, KeyError) and exc.args else str(exc)
        parser.error(str(msg))


if __name__ == "__main__":
    sys.exit(main())
