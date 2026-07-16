from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", use_enum_values=True)


class ProbeSpec(StrictModel):
    probe_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    profile_id: str
    source_fixture_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    max_cells: int = Field(gt=0)
    random_seed: int = Field(ge=0)
    selected_obs_indices_hash: str = Field(min_length=64, max_length=64)
    synthetic_doublet_ratio: float = Field(gt=0.0, le=1.0)
    pairing_strategy: Literal["random", "within_cluster", "between_cluster", "mixed"] = "random"
    split_role: Literal["engineering", "development", "evaluation"] = "engineering"
    cluster_key: str | None = None
    ground_truth_hash: str = Field(min_length=64, max_length=64)
    n_source_cells: int = Field(gt=0)
    n_synthetic_doublets: int = Field(gt=0)
    n_probe_cells: int = Field(gt=0)
    probe_artifact_path: str
    probe_hash: str = Field(min_length=64, max_length=64)
    metadata_path: str
    source_input_hash: str = Field(min_length=64, max_length=64)
    source_unchanged: bool = True
    scientific_claim_allowed: bool = False


class BootstrapInterval(StrictModel):
    metric: str
    estimate: float
    lower: float
    upper: float
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)
    bootstrap_iterations: int = Field(gt=0)


class EvaluationResult(StrictModel):
    evaluation_id: str
    split_role: Literal["development", "evaluation"]
    threshold: float
    threshold_source: Literal["development_optimized", "frozen_from_development"]
    metrics: dict[str, float]
    confusion_matrix: dict[str, int]
    bootstrap_ci: dict[str, BootstrapInterval]
    runtime_seconds: float = Field(default=0.0, ge=0.0)
    peak_memory_mb: float | None = Field(default=None, ge=0.0)
    limitations: list[str] = Field(default_factory=list)


class MetricSummary(StrictModel):
    count: int = Field(ge=0)
    mean: float | None = None
    median: float | None = None
    standard_deviation: float | None = Field(default=None, ge=0.0)
    minimum: float | None = None
    maximum: float | None = None


class CandidateEvaluation(StrictModel):
    candidate_id: str = Field(pattern=r"^[A-Za-z0-9_.:-]+$")
    tool_name: str
    tool_version: str
    configuration_hash: str = Field(min_length=64, max_length=64)
    parameters: dict[str, Any] = Field(default_factory=dict)
    metric_summaries: dict[str, MetricSummary]
    seed_stability: float = Field(ge=0.0, le=1.0)
    runtime_summary: MetricSummary
    peak_memory_summary: MetricSummary
    execution_success_rate: float = Field(ge=0.0, le=1.0)
    eligible_for_decision: bool = False
    limitations: list[str] = Field(default_factory=list)


class PreferenceProfile(str, Enum):
    PERFORMANCE = "performance"
    STABILITY = "stability"
    RESOURCE = "resource"
    FAST_LOCAL = "fast_local"


class DecisionResult(StrictModel):
    decision_id: str
    eligible_candidate_ids: list[str]
    pareto_candidate_ids: list[str]
    recommended_candidate_id: str | None
    alternative_candidate_ids: list[str]
    elimination_reasons: dict[str, list[str]]
    preference_profile: PreferenceProfile
    limitations: list[str] = Field(default_factory=list)
