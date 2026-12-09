import pytest
from pydantic import ValidationError

from models import (
    BotStateEnum,
    EvaluationStatus,
    IntentType,
    IntentOutput,
    ThreatRecord,
    ExtractedAssetRecord,
    SessionStateData,
    MeasureAnalysis,
    TypeOfMeasures,
    ImpactOutput,
    LikelihoodOutput,
    SynthesisOutput,
    ClusterAssetEvaluation,
    AssetExtractionOutput,
    AssetDescriptionsOutput,
)


def test_enums_values():
    assert BotStateEnum.IDLE.value == "IDLE"
    assert BotStateEnum.AWAITING_THREAT_DETAILS.value == "AWAITING_THREAT_DETAILS"
    assert (
        BotStateEnum.AWAITING_THREAT_CONFIRMATION.value
        == "AWAITING_THREAT_CONFIRMATION"
    )
    assert BotStateEnum.AWAITING_THREAT_SELECTION.value == "AWAITING_THREAT_SELECTION"
    assert BotStateEnum.DISCUSSING_THREAT.value == "DISCUSSING_THREAT"

    assert IntentType.RAG_INFO.value == "rag_info"
    assert IntentType.SINGLE_THREAT_ANALYSIS.value == "single_threat_analysis"
    assert IntentType.BATCH_ASSESSMENT.value == "batch_assessment"
    assert IntentType.REEVALUATE_FILTERED.value == "reevaluate_filtered"
    assert IntentType.DISCUSS_MODIFY.value == "discuss_modify"
    assert IntentType.ASSET_EXTRACT.value == "asset_extract"
    assert IntentType.UNKNOWN.value == "unknown"


def test_threat_record_and_session_state_defaults():
    record = ThreatRecord(
        id="t1",
        threat="Threat Alpha",
        affected_assets="Primary Service",
        security_measures="Access Control",
    )
    assert record.likelihood == 1
    assert record.impact == 1
    assert record.risk_factor == 1
    assert record.preventive_measures == "Not yet classified"
    assert record.mitigative_measures == "Not yet classified"

    asset = ExtractedAssetRecord(name="Core Database")
    assert asset.description == "Description not available."

    state = SessionStateData()
    assert state.bot_state == BotStateEnum.IDLE
    assert state.pending_threat is None
    assert state.active_threat_id is None
    assert state.assessment_results == []
    assert state.extracted_assets == []
    assert state.chat_history == []
    assert state.num_iterations == 1


def test_llm_output_models():
    intent_out = IntentOutput(
        intent=IntentType.RAG_INFO,
        extracted_entities={"topic": "Policy A"},
    )
    assert intent_out.intent == IntentType.RAG_INFO
    assert intent_out.extracted_entities["topic"] == "Policy A"

    measure = MeasureAnalysis(
        measure_name="Control X",
        is_preventive=True,
        preventive_rationale="Prevents unauthorized events",
        is_mitigative=False,
        mitigative_rationale="N/A",
    )
    measures_out = TypeOfMeasures(measures=[measure])
    assert len(measures_out.measures) == 1

    impact_out = ImpactOutput(
        worst_case_scenario="Service outage",
        mitigative_controls_evaluation="Partial",
        human_safety_and_business_impact="Operational downtime",
        impact_reasoning="Significant operational impact.",
        impact_score=4,
    )
    assert impact_out.impact_score == 4

    likelihood_out = LikelihoodOutput(
        historical_frequency_analysis="Occasional",
        preventive_controls_evaluation="Strong controls",
        ease_of_execution="Moderate",
        likelihood_reasoning="Controls reduce probability.",
        likelihood_score=2,
    )
    assert likelihood_out.likelihood_score == 2

    synth = SynthesisOutput(synthesized_reasoning="Combined summary.")
    assert synth.synthesized_reasoning == "Combined summary."

    cluster_eval = ClusterAssetEvaluation(
        cluster_id=0,
        contains_protectable_assets=True,
        extracted_assets=["App Server", "Object Store"],
    )
    asset_ext = AssetExtractionOutput(clusters_evaluation=[cluster_eval])
    assert asset_ext.clusters_evaluation[0].extracted_assets == [
        "App Server",
        "Object Store",
    ]

    desc_out = AssetDescriptionsOutput(
        assets=[
            ExtractedAssetRecord(name="App Server", description="Handles requests.")
        ]
    )
    assert desc_out.assets[0].name == "App Server"


def test_evaluation_status_and_threat_record_defaults():
    assert EvaluationStatus.PENDING.value == "PENDING"
    assert EvaluationStatus.EVALUATED.value == "EVALUATED"
    assert EvaluationStatus.ERROR.value == "ERROR"

    record = ThreatRecord(
        id="  t-default  ",
        threat="  Unauthorized Access  ",
        affected_assets="  Auth Service  ",
        security_measures="  MFA  ",
    )
    assert record.id == "t-default"
    assert record.threat == "Unauthorized Access"
    assert record.affected_assets == "Auth Service"
    assert record.security_measures == "MFA"
    assert record.status == EvaluationStatus.PENDING
    assert record.error_message is None
    assert record.likelihood_reasoning == "Pending evaluation."
    assert record.impact_reasoning == "Pending evaluation."
    assert record.preventive_measures == "Not yet classified"
    assert record.mitigative_measures == "Not yet classified"
    assert record.has_classified_measures() is False
    assert record.has_reasoning() is False

    record.preventive_measures = "MFA"
    record.mitigative_measures = "SIEM"
    record.likelihood_reasoning = "Strong MFA reduces likelihood."
    assert record.has_classified_measures() is True
    assert record.has_reasoning("likelihood") is True
    assert record.has_reasoning("impact") is False
    assert record.has_reasoning() is False

    err_record = ThreatRecord(
        id="t-err",
        threat="Service Outage",
        affected_assets="API Gateway",
        security_measures="Rate Limiting",
        status=EvaluationStatus.ERROR,
        error_message="LLM timeout",
    )
    assert err_record.status == EvaluationStatus.ERROR
    assert err_record.error_message == "LLM timeout"


@pytest.mark.parametrize(
    "invalid_kwargs",
    [
        {"likelihood": 0},
        {"likelihood": 6},
        {"impact": 0},
        {"impact": -1},
        {"impact": 6},
        {"risk_factor": 0},
        {"risk_factor": 26},
        {"threat": "   "},
        {"id": ""},
        {"affected_assets": "  "},
        {"security_measures": ""},
        {"affected_assets": None},
    ],
)
def test_threat_record_validation_errors(invalid_kwargs):
    base_kwargs = {
        "id": "t1",
        "threat": "Credential Stuffing",
        "affected_assets": "Auth Service",
        "security_measures": "MFA",
    }
    base_kwargs.update(invalid_kwargs)
    with pytest.raises(ValidationError):
        ThreatRecord(**base_kwargs)


def test_threat_record_risk_factor_auto_sync():
    rec_omitted = ThreatRecord(
        id="t1",
        threat="Data Tampering",
        affected_assets="Database",
        security_measures="Integrity Checks",
        likelihood=4,
        impact=5,
    )
    assert rec_omitted.risk_factor == 20

    rec_inconsistent = ThreatRecord(
        id="t2",
        threat="Data Tampering",
        affected_assets="Database",
        security_measures="Integrity Checks",
        likelihood=4,
        impact=5,
        risk_factor=1,
    )
    assert rec_inconsistent.risk_factor == 20


@pytest.mark.parametrize("bad_score", [0, 6])
def test_impact_and_likelihood_score_bounds(bad_score):
    with pytest.raises(ValidationError):
        ImpactOutput(
            worst_case_scenario="Data loss",
            mitigative_controls_evaluation="Backups",
            human_safety_and_business_impact="Downtime",
            impact_reasoning="Valid reasoning.",
            impact_score=bad_score,
        )

    with pytest.raises(ValidationError):
        LikelihoodOutput(
            historical_frequency_analysis="Rare",
            preventive_controls_evaluation="MFA",
            ease_of_execution="Hard",
            likelihood_reasoning="Valid reasoning.",
            likelihood_score=bad_score,
        )


def test_llm_and_asset_string_validators():
    with pytest.raises(ValidationError):
        ImpactOutput(
            worst_case_scenario="Data loss",
            mitigative_controls_evaluation="Backups",
            human_safety_and_business_impact="Downtime",
            impact_reasoning="   ",
            impact_score=3,
        )

    with pytest.raises(ValidationError):
        LikelihoodOutput(
            historical_frequency_analysis="Rare",
            preventive_controls_evaluation="MFA",
            ease_of_execution="Hard",
            likelihood_reasoning="",
            likelihood_score=3,
        )

    with pytest.raises(ValidationError):
        SynthesisOutput(synthesized_reasoning=" ")

    with pytest.raises(ValidationError):
        ExtractedAssetRecord(name="  ")

    with pytest.raises(ValidationError):
        MeasureAnalysis(
            measure_name="",
            is_preventive=True,
            preventive_rationale="Blocks access",
            is_mitigative=False,
            mitigative_rationale="N/A",
        )


@pytest.mark.parametrize("bad_iterations", [0, 11])
def test_session_state_num_iterations_bounds(bad_iterations):
    with pytest.raises(ValidationError):
        SessionStateData(num_iterations=bad_iterations)

    assert SessionStateData(num_iterations=10).num_iterations == 10


def test_session_state_legacy_json_backward_compatibility():
    legacy_payload = {
        "bot_state": "IDLE",
        "general_context": "Legacy system context",
        "num_iterations": 3,
        "assessment_results": [
            {
                "id": "legacy-1",
                "threat": "Legacy Threat",
                "affected_assets": "Legacy Server",
                "security_measures": "Firewall",
                "preventive_measures": "Firewall",
                "mitigative_measures": "None",
                "likelihood": 3,
                "impact": 4,
                "risk_factor": 12,
                "likelihood_reasoning": "Moderate exposure.",
                "impact_reasoning": "High operational impact.",
            }
        ],
        "extracted_assets": [{"name": "Legacy Server"}],
    }

    restored = SessionStateData.model_validate(legacy_payload)
    assert restored.num_iterations == 3
    assert len(restored.assessment_results) == 1
    threat = restored.assessment_results[0]
    assert threat.id == "legacy-1"
    assert threat.risk_factor == 12
    assert threat.status == EvaluationStatus.PENDING
    assert threat.error_message is None
    assert restored.extracted_assets[0].description == "Description not available."


def test_threat_record_update_scores_valid_and_clear_error():
    record = ThreatRecord(
        id="t-upd",
        threat="Brute Force",
        affected_assets="SSH Bastion",
        security_measures="Fail2Ban",
        status=EvaluationStatus.ERROR,
        error_message="Previous transient failure",
    )

    returned = record.update_scores(
        likelihood=3,
        impact=4,
        status=EvaluationStatus.EVALUATED,
        clear_error=True,
    )
    assert returned is record
    assert record.likelihood == 3
    assert record.impact == 4
    assert record.risk_factor == 12
    assert record.status == EvaluationStatus.EVALUATED
    assert record.error_message is None

    record.update_scores(likelihood=5)
    assert record.likelihood == 5
    assert record.impact == 4
    assert record.risk_factor == 20


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"likelihood": 0},
        {"likelihood": 6},
        {"impact": 0},
        {"impact": 9},
        {"likelihood": True},
        {"impact": "4"},
    ],
)
def test_threat_record_update_scores_invalid_values(bad_kwargs):
    record = ThreatRecord(
        id="t-bad",
        threat="SQL Injection",
        affected_assets="Web App",
        security_measures="WAF",
        likelihood=2,
        impact=3,
    )
    with pytest.raises(ValueError):
        record.update_scores(**bad_kwargs)
    assert record.likelihood == 2
    assert record.impact == 3
    assert record.risk_factor == 6
