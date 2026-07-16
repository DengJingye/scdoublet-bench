from __future__ import annotations

import hashlib

from .models import CandidateEvaluation, DecisionResult, PreferenceProfile


WEIGHTS = {
    "performance": {"performance": 0.55, "stability": 0.25, "success": 0.15, "resource": 0.05},
    "stability": {"performance": 0.30, "stability": 0.45, "success": 0.20, "resource": 0.05},
    "resource": {"performance": 0.20, "stability": 0.15, "success": 0.15, "resource": 0.50},
    "fast_local": {"performance": 0.25, "stability": 0.15, "success": 0.15, "resource": 0.45},
}


def decide(candidates: list[CandidateEvaluation], *, preference: str = "performance") -> DecisionResult:
    if preference not in WEIGHTS:
        raise ValueError(f"unsupported preference: {preference}")
    eligible = [item for item in candidates if item.eligible_for_decision]
    vectors = {item.candidate_id: _vector(item) for item in eligible}
    pareto = [item for item in eligible if not any(_dominates(vectors[other.candidate_id], vectors[item.candidate_id]) for other in eligible if other.candidate_id != item.candidate_id)]
    recommended = None
    if pareto:
        scores = {item.candidate_id: _score(vectors[item.candidate_id], WEIGHTS[preference]) for item in pareto}
        recommended = max(pareto, key=lambda item: (scores[item.candidate_id], _primary(item), item.candidate_id)).candidate_id
    elimination = {}
    pareto_ids = {item.candidate_id for item in pareto}
    for item in candidates:
        if not item.eligible_for_decision:
            elimination[item.candidate_id] = item.limitations or ["not_eligible"]
        elif item.candidate_id not in pareto_ids:
            elimination[item.candidate_id] = ["dominated_on_performance_stability_resource_objectives"]
        else:
            elimination[item.candidate_id] = []
    seed = "|".join(sorted(item.candidate_id for item in candidates)) + "|" + preference
    alternatives = [item.candidate_id for item in pareto if item.candidate_id != recommended]
    return DecisionResult(
        decision_id="decision_" + hashlib.sha256(seed.encode()).hexdigest()[:16],
        eligible_candidate_ids=[item.candidate_id for item in eligible],
        pareto_candidate_ids=[item.candidate_id for item in pareto],
        recommended_candidate_id=recommended,
        alternative_candidate_ids=alternatives,
        elimination_reasons=elimination,
        preference_profile=PreferenceProfile(preference),
        limitations=["Decision is scoped to supplied tools, parameters, seeds and datasets."],
    )


def _primary(candidate):
    for key in ("auprc", "synthetic_engineering_f1", "f1", "auroc"):
        if key in candidate.metric_summaries:
            return candidate.metric_summaries[key].median or candidate.metric_summaries[key].mean or 0.0
    return 0.0


def _vector(candidate):
    runtime = candidate.runtime_summary.median or candidate.runtime_summary.mean or 0.0
    memory = candidate.peak_memory_summary.median or candidate.peak_memory_summary.mean or 0.0
    resource = 1.0 / (1.0 + max(runtime, 0.0) + max(memory, 0.0) / 1000.0)
    return {"performance": _primary(candidate), "stability": candidate.seed_stability, "success": candidate.execution_success_rate, "resource": resource}


def _dominates(left, right):
    return all(left[key] >= right[key] for key in left) and any(left[key] > right[key] for key in left)


def _score(vector, weights):
    return sum(vector[key] * weights[key] for key in weights)
