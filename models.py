"""Core domain models, state enums, and domain constants for Risk Analysis Bot."""

from enum import Enum
from typing import Annotated, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints, model_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

DEFAULT_UNCLASSIFIED_MEASURES = "Not yet classified"
DEFAULT_PENDING_REASONING = "Pending evaluation."
DEFAULT_UNAVAILABLE_DESCRIPTION = "Description not available."


class BotStateEnum(str, Enum):
    IDLE = "IDLE"
    AWAITING_THREAT_DETAILS = "AWAITING_THREAT_DETAILS"
    AWAITING_THREAT_CONFIRMATION = "AWAITING_THREAT_CONFIRMATION"
    AWAITING_THREAT_SELECTION = "AWAITING_THREAT_SELECTION"
    DISCUSSING_THREAT = "DISCUSSING_THREAT"


class EvaluationStatus(str, Enum):
    """Explicit evaluation lifecycle status of a threat record."""

    PENDING = "PENDING"
    EVALUATED = "EVALUATED"
    ERROR = "ERROR"


class IntentType(str, Enum):
    RAG_INFO = "rag_info"
    SINGLE_THREAT_ANALYSIS = "single_threat_analysis"
    BATCH_ASSESSMENT = "batch_assessment"
    REEVALUATE_FILTERED = "reevaluate_filtered"
    DISCUSS_MODIFY = "discuss_modify"
    ASSET_EXTRACT = "asset_extract"
    UNKNOWN = "unknown"


class ThreatRecord(BaseModel):
    """Represents a single threat with risk scores, reasoning, and evaluation status."""

    id: NonEmptyStr
    threat: NonEmptyStr
    affected_assets: NonEmptyStr
    security_measures: NonEmptyStr
    preventive_measures: str = DEFAULT_UNCLASSIFIED_MEASURES
    mitigative_measures: str = DEFAULT_UNCLASSIFIED_MEASURES
    likelihood: int = Field(default=1, ge=1, le=5)
    impact: int = Field(default=1, ge=1, le=5)
    risk_factor: int = Field(default=1, ge=1, le=25)
    likelihood_reasoning: str = DEFAULT_PENDING_REASONING
    impact_reasoning: str = DEFAULT_PENDING_REASONING
    status: EvaluationStatus = Field(default=EvaluationStatus.PENDING)
    error_message: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _sync_risk_factor(self) -> "ThreatRecord":
        """Enforce the domain invariant risk_factor == likelihood * impact."""
        self.risk_factor = self.likelihood * self.impact
        return self

    def has_classified_measures(self) -> bool:
        """Return True if both preventive and mitigative measures have been classified."""
        return (
            self.preventive_measures.strip() != DEFAULT_UNCLASSIFIED_MEASURES
            and self.mitigative_measures.strip() != DEFAULT_UNCLASSIFIED_MEASURES
        )

    def has_reasoning(
        self, dimension: Optional[Literal["likelihood", "impact"]] = None
    ) -> bool:
        """Return True if the requested reasoning dimension (or both) is populated."""

        def _is_populated(text: Optional[str]) -> bool:
            return bool(text and text.strip() not in ("", DEFAULT_PENDING_REASONING))

        if dimension == "likelihood":
            return _is_populated(self.likelihood_reasoning)
        if dimension == "impact":
            return _is_populated(self.impact_reasoning)
        return _is_populated(self.likelihood_reasoning) and _is_populated(
            self.impact_reasoning
        )

    def update_scores(
        self,
        likelihood: Optional[int] = None,
        impact: Optional[int] = None,
        status: Optional[EvaluationStatus] = None,
        clear_error: bool = False,
    ) -> "ThreatRecord":
        """Atomically update validated scores and evaluation status."""
        for field_name, value in (("likelihood", likelihood), ("impact", impact)):
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not (1 <= value <= 5)
                ):
                    raise ValueError(
                        f"{field_name} must be an integer between 1 and 5, got: {value!r}"
                    )

        if likelihood is not None:
            self.likelihood = likelihood
        if impact is not None:
            self.impact = impact
        self.risk_factor = self.likelihood * self.impact

        if status is not None:
            self.status = status
        if clear_error:
            self.error_message = None

        return self


class ExtractedAssetRecord(BaseModel):
    name: NonEmptyStr = Field(
        description="The canonical name of the protectable asset."
    )
    description: str = Field(
        default=DEFAULT_UNAVAILABLE_DESCRIPTION,
        description="A concise 1-2 sentence description of the asset's role and function based strictly on the system documents.",
    )


class SessionStateData(BaseModel):
    bot_state: BotStateEnum = BotStateEnum.IDLE
    pending_threat: Optional[Dict[str, Optional[str]]] = None
    pending_discussion_candidates: Optional[List[str]] = None
    pending_discussion_input: Optional[str] = None
    active_threat_id: Optional[str] = None
    active_threat_backup: Optional[ThreatRecord] = None
    assessment_results: List[ThreatRecord] = Field(default_factory=list)
    extracted_assets: List[ExtractedAssetRecord] = Field(default_factory=list)
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    general_context: str = ""
    custom_rules_likelihood: str = ""
    custom_rules_impact: str = ""
    num_iterations: int = Field(default=1, ge=1, le=10)
    asset_extraction_mode: Literal["contextual", "clustering"] = "contextual"

    def active_intent(self) -> Optional[IntentType]:
        """Return the active multi-turn IntentType implied by current bot_state/flow fields."""
        if (
            self.bot_state
            in (
                BotStateEnum.AWAITING_THREAT_DETAILS,
                BotStateEnum.AWAITING_THREAT_CONFIRMATION,
            )
            or self.pending_threat is not None
        ):
            return IntentType.SINGLE_THREAT_ANALYSIS

        if (
            self.bot_state
            in (
                BotStateEnum.AWAITING_THREAT_SELECTION,
                BotStateEnum.DISCUSSING_THREAT,
            )
            or bool(self.pending_discussion_candidates)
            or self.active_threat_id is not None
        ):
            return IntentType.DISCUSS_MODIFY

        return None


# Backward-compatible re-exports of LLM output schemas (canonical home: core.schemas)
from core.schemas import (  # noqa: E402, F401
    AssetDescriptionsOutput,
    AssetExtractionOutput,
    ClusterAssetEvaluation,
    ImpactOutput,
    IntentOutput,
    LikelihoodOutput,
    MeasureAnalysis,
    SynthesisOutput,
    TypeOfMeasures,
)
