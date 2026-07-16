from __future__ import annotations

import argparse
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from .evaluator import evaluate_predictions
from .probe import SyntheticDoubletProbeBuilder
from .reporting import write_evaluation
from .runner import run_scrublet


def main() -> None:
    parser = argparse.ArgumentParser(prog="scdoublet-bench", description="单细胞双细胞检测评测与参数优化")
    sub = parser.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo")
    demo.add_argument("--output", type=Path, default=Path("outputs/demo"))
    probe = sub.add_parser("build-probe")
    probe.add_argument("input", type=Path)
    probe.add_argument("--fixture-id", required=True)
    probe.add_argument("--output", type=Path, required=True)
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("results", type=Path)
    evaluate.add_argument("--split-role", choices=["development", "evaluation"], required=True)
    evaluate.add_argument("--frozen-threshold", type=float)
    evaluate.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build-probe":
        spec = SyntheticDoubletProbeBuilder().build(source_path=args.input, output_dir=args.output, fixture_id=args.fixture_id, allowed_output_root=args.output.parent)
        print(spec.model_dump_json())
        return
    if args.command == "evaluate":
        result = evaluate_predictions(args.results, split_role=args.split_role, frozen_threshold=args.frozen_threshold)
        write_evaluation(result, args.output)
        print(result.model_dump_json())
        return
    source = _create_demo_source(args.output / "input")
    probe_spec = SyntheticDoubletProbeBuilder().build(source_path=source, output_dir=args.output / "probe", fixture_id="doublet-demo", max_cells=240, pairing_strategy="mixed", cluster_key="cluster", split_role="development", allowed_output_root=args.output)
    result_path = run_scrublet(Path(probe_spec.probe_artifact_path), args.output / "scrublet")
    result = evaluate_predictions(result_path, split_role="development", bootstrap_iterations=100)
    write_evaluation(result, args.output / "evaluation")
    print(json.dumps({"probe": probe_spec.probe_artifact_path, "results": str(result_path), "auprc": result.metrics["auprc"], "output": str(args.output)}, ensure_ascii=False))


def _create_demo_source(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20260716)
    counts = rng.negative_binomial(3, 0.55, size=(320, 120)).astype(np.int32)
    obs = pd.DataFrame({"cluster": np.repeat(["A", "B", "C", "D"], 80)}, index=[f"cell-{index:04d}" for index in range(320)])
    adata = ad.AnnData(X=sparse.csr_matrix(counts), obs=obs, var=pd.DataFrame(index=[f"gene-{index:04d}" for index in range(120)]))
    adata.uns["sckg_fixture"] = {"fixture_id": "doublet-demo", "synthetic": True, "maintainer_approved": True, "user_data": False}
    path = output_dir / "source.h5ad"
    adata.write_h5ad(path)
    return path


if __name__ == "__main__":
    main()
