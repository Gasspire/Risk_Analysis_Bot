"""Structured output Pydantic schemas used exclusively for LLM responses."""

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator

from core.llm_utils import clean_optional_str
from models import ExtractedAssetRecord, IntentType, NonEmptyStr


class IntentOutput(BaseModel):
    intent: IntentType = Field(
        description="The identified intent. Must be exactly one of the defined Enum values."
    )
    extracted_entities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Any extracted entities from the user prompt like threat name, affected assets, or security measures.",
    )


class MeasureAnalysis(BaseModel):
    measure_name: NonEmptyStr = Field(
        description="The exact name of the security measure from the input."
    )
    is_preventive: bool = Field(
        description="True if the measure acts BEFORE the incident to reduce its probability."
    )
    preventive_rationale: str = Field(
        description="Brief explanation of why it acts preventively, or 'N/A' if it does not."
    )
    is_mitigative: bool = Field(
        description="True if the measure acts DURING or AFTER the incident (including detection) to reduce damage."
    )
    mitigative_rationale: str = Field(
        description="Brief explanation of why it acts mitigatively, or 'N/A' if it does not."
    )


class TypeOfMeasures(BaseModel):
    measures: List[MeasureAnalysis] = Field(
        description="List containing the analysis for EVERY security measure provided in the input."
    )


class ImpactOutput(BaseModel):
    worst_case_scenario: str = Field(
        description="Describe the worst credible physical, logical, or data damage to the explicitly affected assets, assuming the threat is fully successful."
    )
    mitigative_controls_evaluation: str = Field(
        description="Evaluate if the provided mitigative controls actually limit the physical/business damage, or if they merely detect/record it."
    )
    human_safety_and_business_impact: str = Field(
        description="Assess the specific consequences on human life, physical property, data confidentiality, and organizational continuity based on the mitigated worst-case scenario."
    )
    impact_reasoning: NonEmptyStr = Field(
        description="A concise summary (max 60 words) combining the previous three points to justify the final impact level."
    )
    impact_score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Integer value from 1 to 5 representing the final impact score based strictly on the scales.",
    )


class LikelihoodOutput(BaseModel):
    historical_frequency_analysis: str = Field(
        description="Analyze the natural or historical frequency of the threat. Is it continuous, frequent, occasional, or rare?"
    )
    preventive_controls_evaluation: str = Field(
        description="Evaluate how the explicitly provided preventive controls obstruct the threat."
    )
    ease_of_execution: str = Field(
        description="Assess how easily the threat can materialize given the specific environment and remaining vulnerabilities."
    )
    likelihood_reasoning: NonEmptyStr = Field(
        description="A concise summary (max 60 words) combining the previous three points to justify the final likelihood level."
    )
    likelihood_score: int = Field(
        ...,
        ge=1,
        le=5,
        description="Integer value from 1 to 5 representing the final likelihood score based strictly on the scales.",
    )


class SynthesisOutput(BaseModel):
    synthesized_reasoning: NonEmptyStr = Field(
        description="A coherent, single reasoning of max 80 words that strictly justifies the provided Final Score, ignoring conflicting information."
    )


class ClusterAssetEvaluation(BaseModel):
    cluster_id: int = Field(
        description="The integer ID of the evaluated semantic cluster."
    )
    contains_protectable_assets: bool = Field(
        description="True if the cluster contains hardware, software, data, network, facility, or human/clinical assets that require protection in a risk assessment."
    )
    extracted_assets: List[str] = Field(
        description="Clean, canonical names of the protectable assets identified within this cluster (empty list if contains_protectable_assets is False)."
    )


class AssetExtractionOutput(BaseModel):
    clusters_evaluation: List[ClusterAssetEvaluation] = Field(
        description="Non-empty list containing the evaluation for EVERY semantic cluster provided in the input."
    )


class AssetDescriptionsOutput(BaseModel):
    assets: List[ExtractedAssetRecord] = Field(
        description="List containing each input asset name paired with its context-grounded description."
    )


class StateExtractionSchema(BaseModel):
    """Validated schema for extracting the 3 parameters of a single threat."""

    threat: Optional[str] = None
    affected_assets: Optional[str] = None
    security_measures: Optional[str] = None

    @field_validator("threat", "affected_assets", mode="before")
    @classmethod
    def _normalize_standard_fields(cls, value: Any) -> Optional[str]:
        return clean_optional_str(value, allow_none_literal=False)

    @field_validator("security_measures", mode="before")
    @classmethod
    def _normalize_security_measures(cls, value: Any) -> Optional[str]:
        return clean_optional_str(value, allow_none_literal=True)


class ReevaluateExtractionSchema(BaseModel):
    """Validated schema for extracting re-evaluation filters and temporary rules."""

    filter_keyword: Optional[str] = None
    additional_rule_l: Optional[str] = None
    additional_rule_i: Optional[str] = None
    general_observation: Optional[str] = None

    @field_validator(
        "filter_keyword",
        "additional_rule_l",
        "additional_rule_i",
        "general_observation",
        mode="before",
    )
    @classmethod
    def _normalize_optional_fields(cls, value: Any) -> Optional[str]:
        return clean_optional_str(value, allow_none_literal=False)


class DiscussModifySchema(BaseModel):
    """Validated schema for the 16 fields expected from DISCUSS_MODIFY_PROMPT."""

    is_finished: bool = False
    show_current_state: bool = False
    keep_likelihood_unchanged: bool = False
    keep_impact_unchanged: bool = False
    updated_affected_assets: Optional[str] = None
    updated_security_measures: Optional[str] = None
    updated_preventive_measures: Optional[str] = None
    updated_mitigative_measures: Optional[str] = None
    updated_likelihood: Optional[int] = None
    updated_impact: Optional[int] = None
    updated_likelihood_reasoning: Optional[str] = None
    updated_impact_reasoning: Optional[str] = None
    additional_rule_l: Optional[str] = None
    additional_rule_i: Optional[str] = None
    general_observation: Optional[str] = None
    response_text: str = ""

    @field_validator(
        "is_finished",
        "show_current_state",
        "keep_likelihood_unchanged",
        "keep_impact_unchanged",
        mode="before",
    )
    @classmethod
    def _coerce_bool(cls, value: Any) -> bool:
        if value is None:
            return False
        return bool(value)

    @field_validator("updated_likelihood", "updated_impact", mode="before")
    @classmethod
    def _validate_score_bounds(cls, value: Any) -> Optional[int]:
        if value is None or isinstance(value, bool):
            return None
        try:
            score = int(value)
        except (TypeError, ValueError):
            return None
        if 1 <= score <= 5:
            return score
        return None

    @field_validator(
        "updated_security_measures",
        "updated_preventive_measures",
        "updated_mitigative_measures",
        mode="before",
    )
    @classmethod
    def _normalize_measures_fields(cls, value: Any) -> Optional[str]:
        return clean_optional_str(value, allow_none_literal=True)

    @field_validator(
        "updated_affected_assets",
        "updated_likelihood_reasoning",
        "updated_impact_reasoning",
        "additional_rule_l",
        "additional_rule_i",
        "general_observation",
        mode="before",
    )
    @classmethod
    def _normalize_text_fields(cls, value: Any) -> Optional[str]:
        return clean_optional_str(value, allow_none_literal=False)

    @field_validator("response_text", mode="before")
    @classmethod
    def _coerce_response_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return str(value)
