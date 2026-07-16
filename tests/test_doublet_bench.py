import csv
import hashlib

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from scdoublet_bench import SyntheticDoubletProbeBuilder, decide, evaluate_predictions
from scdoublet_bench.models import CandidateEvaluation, MetricSummary


def _source(path):
    rng = np.random.default_rng(7)
    adata = ad.AnnData(
        X=sparse.csr_matrix(rng.poisson(2, size=(80, 20))),
        obs=pd.DataFrame({"cluster": np.repeat(["a", "b"], 40)}, index=[f"c{i}" for i in range(80)]),
        var=pd.DataFrame(index=[f"g{i}" for i in range(20)]),
    )
    adata.uns["sckg_fixture"] = {"fixture_id": "test", "synthetic": True, "maintainer_approved": True, "user_data": False}
    adata.write_h5ad(path)
    return path


def test_probe_is_deterministic_and_preserves_source(tmp_path):
    source = _source(tmp_path / "source.h5ad")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    first = SyntheticDoubletProbeBuilder().build(source_path=source, output_dir=tmp_path / "out/a", fixture_id="test", pairing_strategy="mixed", cluster_key="cluster", allowed_output_root=tmp_path / "out")
    second = SyntheticDoubletProbeBuilder().build(source_path=source, output_dir=tmp_path / "out/b", fixture_id="test", pairing_strategy="mixed", cluster_key="cluster", allowed_output_root=tmp_path / "out")
    assert first.selected_obs_indices_hash == second.selected_obs_indices_hash
    assert first.ground_truth_hash == second.ground_truth_hash
    assert hashlib.sha256(source.read_bytes()).hexdigest() == before


def test_evaluation_freezes_threshold(tmp_path):
    path = tmp_path / "results.tsv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["obs_id", "doublet_score", "predicted_doublet", "ground_truth_doublet"])
        writer.writerows([["a", 0.05, "false", "false"], ["b", 0.2, "false", "false"], ["c", 0.8, "true", "true"], ["d", 0.95, "true", "true"]])
    development = evaluate_predictions(path, split_role="development", bootstrap_iterations=20)
    evaluation = evaluate_predictions(path, split_role="evaluation", frozen_threshold=development.threshold, bootstrap_iterations=20)
    assert development.metrics["auprc"] == 1.0
    assert evaluation.threshold == development.threshold
    assert evaluation.threshold_source == "frozen_from_development"


def test_pareto_changes_with_preference():
    fast = _candidate("fast", performance=0.7, runtime=0.2, memory=20)
    accurate = _candidate("accurate", performance=0.95, runtime=8, memory=500)
    assert decide([fast, accurate], preference="performance").recommended_candidate_id == accurate.candidate_id
    assert decide([fast, accurate], preference="resource").recommended_candidate_id == fast.candidate_id


def _candidate(name, *, performance, runtime, memory):
    return CandidateEvaluation(
        candidate_id=f"Scrublet:0.2.3:{name}", tool_name="Scrublet", tool_version="0.2.3",
        configuration_hash=(name[0] * 64), metric_summaries={"auprc": MetricSummary(count=3, mean=performance, median=performance)},
        seed_stability=0.9, runtime_summary=MetricSummary(count=3, mean=runtime, median=runtime),
        peak_memory_summary=MetricSummary(count=3, mean=memory, median=memory),
        execution_success_rate=1.0, eligible_for_decision=True,
    )
