from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, StringConstraints, model_validator

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class BotStateEnum(str, Enum):
    IDLE = "IDLE"
    AWAITING_THREAT_DETAILS = "AWAITING_THREAT_DETAILS"
    AWAITING_THREAT_CONFIRMATION = "AWAITING_THREAT_CONFIRMATION"
    AWAITING_THREAT_SELECTION = "AWAITING_THREAT_SELECTION"
    DISCUSSING_THREAT = "DISCUSSING_THREAT"


class EvaluationStatus(str, Enum):
    """Stato esplicito di valutazione di un record di minaccia."""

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


class IntentOutput(BaseModel):
    intent: IntentType = Field(
        description="The identified intent. Must be exactly one of the defined Enum values."
    )
    extracted_entities: Dict[str, Any] = Field(
        default_factory=dict,
        description="Any extracted entities from the user prompt like threat name, affected assets, or security measures.",
    )


class ThreatRecord(BaseModel):
    """Rappresenta una singola minaccia con i relativi punteggi e stato di valutazione."""

    id: NonEmptyStr
    threat: NonEmptyStr
    affected_assets: NonEmptyStr
    security_measures: NonEmptyStr
    preventive_measures: str = "Non ancora classificate"
    mitigative_measures: str = "Non ancora classificate"
    likelihood: int = Field(default=1, ge=1, le=5)
    impact: int = Field(default=1, ge=1, le=5)
    risk_factor: int = Field(default=1, ge=1, le=25)
    likelihood_reasoning: str = "Da valutare."
    impact_reasoning: str = "Da valutare."
    status: EvaluationStatus = Field(default=EvaluationStatus.PENDING)
    error_message: Optional[str] = Field(default=None)

    @model_validator(mode="after")
    def _sync_risk_factor(self) -> "ThreatRecord":
        """Garantisce l'invariante di dominio risk_factor == likelihood * impact."""
        self.risk_factor = self.likelihood * self.impact
        return self

    def update_scores(
        self,
        likelihood: Optional[int] = None,
        impact: Optional[int] = None,
        status: Optional[EvaluationStatus] = None,
        clear_error: bool = False,
    ) -> "ThreatRecord":
        """Aggiorna in modo validato e atomico i punteggi e lo stato della minaccia."""
        for field_name, value in (("likelihood", likelihood), ("impact", impact)):
            if value is not None:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, int)
                    or not (1 <= value <= 5)
                ):
                    raise ValueError(
                        f"{field_name} deve essere un intero compreso tra 1 e 5, ricevuto: {value!r}"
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
        default="Descrizione non disponibile.",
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
