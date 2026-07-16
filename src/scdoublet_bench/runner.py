from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import anndata as ad
import numpy as np


DEFAULT_PARAMETERS: dict[str, Any] = {
    "expected_doublet_rate": 0.1,
    "sim_doublet_ratio": 2.0,
    "min_counts": 3,
    "min_cells": 3,
    "min_gene_variability_pctl": 85.0,
    "n_prin_comps": 10,
    "random_state": 0,
}


def run_scrublet(probe_path: Path, output_dir: Path, *, parameters: dict[str, Any] | None = None) -> Path:
    import scrublet

    values = validate_parameters(parameters or {})
    adata = ad.read_h5ad(probe_path)
    if "ground_truth_doublet" not in adata.obs:
        raise ValueError("probe lacks ground_truth_doublet labels")
    scrub = scrublet.Scrublet(
        adata.X,
        sim_doublet_ratio=values["sim_doublet_ratio"],
        expected_doublet_rate=values["expected_doublet_rate"],
        random_state=values["random_state"],
    )
    scores, predicted = scrub.scrub_doublets(
        min_counts=values["min_counts"],
        min_cells=values["min_cells"],
        min_gene_variability_pctl=values["min_gene_variability_pctl"],
        n_prin_comps=values["n_prin_comps"],
        verbose=False,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "doublet_results.tsv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["obs_id", "doublet_score", "predicted_doublet", "ground_truth_doublet"])
        writer.writeheader()
        for obs_id, score, call, truth in zip(adata.obs_names, np.asarray(scores), np.asarray(predicted), adata.obs["ground_truth_doublet"].astype(bool)):
            writer.writerow({"obs_id": str(obs_id), "doublet_score": repr(float(score)), "predicted_doublet": str(bool(call)).lower(), "ground_truth_doublet": str(bool(truth)).lower()})
    (output_dir / "parameters.json").write_text(json.dumps(values, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def validate_parameters(parameters: dict[str, Any]) -> dict[str, Any]:
    unknown = sorted(set(parameters) - set(DEFAULT_PARAMETERS))
    if unknown:
        raise ValueError("unknown Scrublet parameters: " + ", ".join(unknown))
    values = {**DEFAULT_PARAMETERS, **parameters}
    if not 0.001 <= float(values["expected_doublet_rate"]) <= 0.25:
        raise ValueError("expected_doublet_rate outside allowed range")
    if not 1.0 <= float(values["sim_doublet_ratio"]) <= 10.0:
        raise ValueError("sim_doublet_ratio outside allowed range")
    if not 2 <= int(values["n_prin_comps"]) <= 100:
        raise ValueError("n_prin_comps outside allowed range")
    return values
