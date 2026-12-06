from typing import Any, Optional

from pydantic import BaseModel, field_validator

from llm_handler.handlers.common import clean_optional_str


class StateExtractionSchema(BaseModel):
    """Schema validato per l'estrazione dei 3 parametri di una singola minaccia."""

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
    """Schema validato per l'estrazione di filtri e regole di rivalutazione."""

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
    """Schema validato dei 16 campi attesi da DISCUSS_MODIFY_PROMPT."""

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
