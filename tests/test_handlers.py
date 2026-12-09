from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.asset_extractor import AssetExtractionPipelineResult
from llm_handler.handlers import (
    handle_asset_extract,
    handle_batch_assessment,
    handle_discuss_modify,
    handle_rag_info,
    handle_reevaluate_filtered,
    handle_single_threat_analysis,
)
from llm_handler.handlers.common import (
    clean_optional_str,
    format_recent_history,
    invoke_structured_prompt,
)
from llm_handler.handlers.reevaluate import filter_threats_by_condition
from llm_handler.handlers.schemas import (
    DiscussModifySchema,
    ReevaluateExtractionSchema,
    StateExtractionSchema,
)
from models import (
    BotStateEnum,
    EvaluationStatus,
    ExtractedAssetRecord,
    SessionStateData,
)


def test_common_helpers_and_schemas():
    assert clean_optional_str("  Token Theft  ") == "Token Theft"
    assert clean_optional_str("null") is None
    assert clean_optional_str("none") is None
    assert clean_optional_str("none", allow_none_literal=True) == "None"
    assert clean_optional_str("   ", allow_none_literal=True) is None
    assert clean_optional_str(None) is None

    assert format_recent_history([]) == ""
    long_msg = "x" * 600
    history = [
        {"role": "user", "content": "First"},
        {"role": "assistant", "content": long_msg},
    ]
    formatted = format_recent_history(history, max_messages=2)
    assert "user: First" in formatted
    assert "assistant: " + ("x" * 497) + "..." in formatted

    state_schema = StateExtractionSchema.model_validate(
        {
            "threat": "none",
            "affected_assets": "null",
            "security_measures": "none",
        }
    )
    assert state_schema.threat is None
    assert state_schema.affected_assets is None
    assert state_schema.security_measures == "None"

    reeval_schema = ReevaluateExtractionSchema.model_validate(
        {
            "filter_keyword": "database",
            "additional_rule_l": "null",
            "additional_rule_i": "",
            "general_observation": "Critical SLA",
        }
    )
    assert reeval_schema.filter_keyword == "database"
    assert reeval_schema.additional_rule_l is None
    assert reeval_schema.additional_rule_i is None
    assert reeval_schema.general_observation == "Critical SLA"

    discuss_schema = DiscussModifySchema.model_validate(
        {
            "updated_likelihood": 99,
            "updated_impact": 4,
            "is_finished": None,
            "response_text": None,
        }
    )
    assert discuss_schema.updated_likelihood is None
    assert discuss_schema.updated_impact == 4
    assert discuss_schema.is_finished is False
    assert discuss_schema.response_text == ""


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_invoke_structured_prompt_direct_and_fallback(mock_prompt_cls):
    factory = MagicMock()
    llm = MagicMock()
    factory.get_llm.return_value = llm

    # 1) Direct structured output returning Pydantic instance
    structured_chain = MagicMock()
    structured_chain.invoke.return_value = StateExtractionSchema(
        threat="Phishing", affected_assets="Email", security_measures="None"
    )
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value = structured_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    res = invoke_structured_prompt(
        factory, "sys", {"input": "x"}, StateExtractionSchema
    )
    assert isinstance(res, StateExtractionSchema)
    assert res.threat == "Phishing"
    assert res.security_measures == "None"

    # 2) Fallback to JsonOutputParser when structured output raises
    structured_chain.invoke.side_effect = RuntimeError("no structured support")
    fallback_chain = MagicMock()
    fallback_chain.invoke.return_value = {
        "threat": "SQLi",
        "affected_assets": "DB",
        "security_measures": "WAF",
    }
    mock_prompt.__or__.return_value.__or__.return_value = fallback_chain

    res2 = invoke_structured_prompt(
        factory, "sys", {"input": "x"}, StateExtractionSchema
    )
    assert isinstance(res2, StateExtractionSchema)
    assert res2.threat == "SQLi"


def test_handle_rag_info_success_history_and_error(mock_rag_engine):
    state = SessionStateData(general_context="Synthetic Platform")
    factory = MagicMock()
    chain = MagicMock()
    chain.invoke.return_value = SimpleNamespace(content="Reference policy summary.")
    factory.get_rag_info_chain.return_value = chain

    resp, _ = handle_rag_info("Explain policy", state, mock_rag_engine, factory)
    assert "Reference policy summary." in resp
    assert chain.invoke.call_args[0][0]["user_input"] == "Explain policy"

    state_with_history = SessionStateData(
        general_context="Synthetic Platform",
        chat_history=[
            {"role": "user", "content": "What is the DMZ?"},
            {"role": "assistant", "content": "Perimeter network segment."},
        ],
    )
    resp_hist, _ = handle_rag_info(
        "Which firewall protects it?", state_with_history, mock_rag_engine, factory
    )
    assert "Reference policy summary." in resp_hist
    invoked_input = chain.invoke.call_args[0][0]["user_input"]
    assert "Recent Conversation History:" in invoked_input
    assert "What is the DMZ?" in invoked_input
    assert "Current Question:\nWhich firewall protects it?" in invoked_input

    chain.invoke.side_effect = [
        RuntimeError("Transient Ollama timeout"),
        SimpleNamespace(content="Recovered after retry."),
    ]
    retry_resp, _ = handle_rag_info("Explain policy", state, mock_rag_engine, factory)
    assert retry_resp == "Recovered after retry."

    chain.invoke.side_effect = RuntimeError("LLM unreachable")
    err_resp, _ = handle_rag_info("Explain policy", state, mock_rag_engine, factory)
    assert "An error occurred while querying the knowledge base" in err_resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_single_threat_full_flow_missing_none_recap_modify_confirm(
    mock_prompt_cls, sample_threat_factory
):
    state = SessionStateData()
    analyzer = MagicMock()
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    # Step 1: Only threat extracted -> shows current fields + missing fields
    mock_chain.invoke.return_value = {
        "threat": "Token Theft",
        "affected_assets": "null",
        "security_measures": None,
    }
    resp, state = handle_single_threat_analysis(
        "Analyze token theft", state, analyzer, factory, {}
    )
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_DETAILS
    assert state.pending_threat["threat"] == "Token Theft"
    assert "Token Theft" in resp
    assert "affected assets" in resp
    assert "*(missing)*" in resp
    analyzer.evaluate_single_threat.assert_not_called()

    # Step 2: Provide affected assets -> still missing security measures
    mock_chain.invoke.return_value = {
        "threat": "Token Theft",
        "affected_assets": "Auth Gateway",
        "security_measures": None,
    }
    resp_assets, state = handle_single_threat_analysis(
        "Auth Gateway", state, analyzer, factory, {}
    )
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_DETAILS
    assert "Token Theft" in resp_assets
    assert "Auth Gateway" in resp_assets
    assert "security measures" in resp_assets

    # Step 3: User answers "none" -> fast-path sets security_measures="None" and enters confirmation
    factory.get_llm.reset_mock()
    resp_none, state = handle_single_threat_analysis(
        "none", state, analyzer, factory, {}
    )
    factory.get_llm.assert_not_called()
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_CONFIRMATION
    assert state.pending_threat["security_measures"] == "None"
    assert "Token Theft" in resp_none
    assert "Auth Gateway" in resp_none
    assert "None" in resp_none
    analyzer.evaluate_single_threat.assert_not_called()

    # Step 4: User modifies security measures during AWAITING_THREAT_CONFIRMATION
    mock_chain.invoke.return_value = {
        "threat": "Token Theft",
        "affected_assets": "Auth Gateway",
        "security_measures": "MFA",
    }
    resp_mod, state = handle_single_threat_analysis(
        "Actually add MFA as security measure", state, analyzer, factory, {}
    )
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_CONFIRMATION
    assert state.pending_threat["security_measures"] == "MFA"
    assert "MFA" in resp_mod
    analyzer.evaluate_single_threat.assert_not_called()

    # Step 5: User replies "confirm" -> runs evaluate_single_threat and returns to IDLE
    analyzer.evaluate_single_threat.return_value = sample_threat_factory(
        threat_id="t1",
        threat="Token Theft",
        affected_assets="Auth Gateway",
        security_measures="MFA",
    )
    resp_final, state = handle_single_threat_analysis(
        "confirm", state, analyzer, factory, {}
    )
    analyzer.evaluate_single_threat.assert_called_once()
    assert state.bot_state == BotStateEnum.IDLE
    assert state.pending_threat is None
    assert len(state.assessment_results) == 1
    assert "Threat Analysis Completed" in resp_final


def test_handle_single_threat_fast_path_complete_first_message(sample_threat_factory):
    state = SessionStateData()
    analyzer = MagicMock()
    factory = MagicMock()

    resp, updated = handle_single_threat_analysis(
        "Analyze SQLi on DB with WAF",
        state,
        analyzer,
        factory,
        {
            "threat_name": "SQLi",
            "affected_assets": "DB",
            "security_measures": "WAF",
        },
    )
    factory.get_llm.assert_not_called()
    analyzer.evaluate_single_threat.assert_not_called()
    assert updated.bot_state == BotStateEnum.AWAITING_THREAT_CONFIRMATION
    assert updated.pending_threat == {
        "threat": "SQLi",
        "affected_assets": "DB",
        "security_measures": "WAF",
    }
    assert "SQLi" in resp
    assert "DB" in resp
    assert "WAF" in resp

    # Confirming with English "confirm" executes analysis
    analyzer.evaluate_single_threat.return_value = sample_threat_factory(
        threat_id="t-sqli",
        threat="SQLi",
        affected_assets="DB",
        security_measures="WAF",
    )
    resp_done, final_state = handle_single_threat_analysis(
        "confirm", updated, analyzer, factory, {}
    )
    analyzer.evaluate_single_threat.assert_called_once()
    assert final_state.bot_state == BotStateEnum.IDLE
    assert "Threat Analysis Completed" in resp_done


def test_handle_batch_assessment(sample_threat_factory):
    analyzer = MagicMock()

    empty_resp, _ = handle_batch_assessment(SessionStateData(), analyzer)
    assert "No threats present" in empty_resp

    r1 = sample_threat_factory(
        threat_id="1", threat="LowThreat", likelihood=1, impact=2, risk_factor=2
    )
    r2 = sample_threat_factory(
        threat_id="2", threat="HighThreat", likelihood=4, impact=5, risk_factor=20
    )
    r_err = sample_threat_factory(
        threat_id="3", threat="BrokenThreat", likelihood=1, impact=1, risk_factor=1
    ).model_copy(
        update={"status": EvaluationStatus.ERROR, "error_message": "LLM timeout"}
    )
    analyzer.evaluate_list_of_threats.return_value = [r1, r2, r_err]
    state = SessionStateData(assessment_results=[r1, r2, r_err])

    resp, _ = handle_batch_assessment(state, analyzer)
    assert "Batch Assessment Completed (3 threats processed)" in resp
    assert resp.index("HighThreat") < resp.index("LowThreat")
    assert "BrokenThreat" in resp
    assert "ERROR" in resp
    assert "LLM timeout" in resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_reevaluate_filtered_variants(mock_prompt_cls, sample_session_state):
    analyzer = MagicMock()
    empty_resp, _ = handle_reevaluate_filtered(SessionStateData(), analyzer, {})
    assert "No threats present" in empty_resp

    r1, r2 = sample_session_state.assessment_results

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt
    mock_chain.invoke.return_value = {
        "filter_keyword": "Auth",
        "additional_rule_l": "Assume public exposure",
        "additional_rule_i": "null",
        "general_observation": "High-priority environment",
    }

    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()
    analyzer.evaluate_list_of_threats.return_value = [
        r1.model_copy(update={"likelihood": 5, "risk_factor": 20})
    ]

    resp, updated = handle_reevaluate_filtered(
        sample_session_state,
        analyzer,
        {},
        user_input="Reevaluate Auth",
        chain_factory=factory,
    )
    assert "1 threats re-assessed" in resp
    assert updated.assessment_results[0].risk_factor == 20
    assert updated.assessment_results[1].risk_factor == 4


def test_handle_reevaluate_filtered_zero_matches_does_not_reevaluate(
    sample_session_state,
):
    analyzer = MagicMock()
    resp, updated = handle_reevaluate_filtered(
        sample_session_state,
        analyzer,
        {"filter_target": "affected_assets", "filter_value": "NonExistentAssetXYZ"},
        user_input="Re-evaluate threats affecting NonExistentAssetXYZ",
    )
    assert "No threats in the assessment report matched" in resp
    analyzer.evaluate_list_of_threats.assert_not_called()
    assert len(updated.assessment_results) == 2


def test_handle_reevaluate_filtered_numeric_operators(sample_threat_factory):
    r_high = sample_threat_factory(
        threat_id="1", threat="HighRisk", likelihood=4, impact=4, risk_factor=16
    )
    r_low = sample_threat_factory(
        threat_id="2", threat="LowRisk", likelihood=2, impact=2, risk_factor=4
    )
    records = [r_high, r_low]

    assert [r.id for r in filter_threats_by_condition(records, "impact >= 4")] == ["1"]
    assert [r.id for r in filter_threats_by_condition(records, "likelihood <= 2")] == [
        "2"
    ]
    assert [r.id for r in filter_threats_by_condition(records, "risk_factor > 10")] == [
        "1"
    ]
    assert [r.id for r in filter_threats_by_condition(records, "impact == 4")] == ["1"]
    assert [
        r.id for r in filter_threats_by_condition(records, "risk factor >= 12")
    ] == ["1"]

    analyzer = MagicMock()
    analyzer.evaluate_list_of_threats.return_value = [r_high]
    resp, _ = handle_reevaluate_filtered(
        SessionStateData(assessment_results=records),
        analyzer,
        {"filter_condition": "risk_factor > 10"},
    )
    assert "1 threats re-assessed" in resp
    assert analyzer.evaluate_list_of_threats.call_args.kwargs["threat_list"] == [r_high]


def test_handle_asset_extract_branches():
    extractor = MagicMock()
    state = SessionStateData(
        general_context="Synthetic Platform",
        extracted_assets=[
            ExtractedAssetRecord(
                name="Auth Gateway", description="Descrizione non disponibile."
            )
        ],
    )

    extractor.extract_assets_pipeline.side_effect = RuntimeError("NLP error")
    err_resp, _ = handle_asset_extract(state, extractor)
    assert "An error occurred during asset extraction" in err_resp

    extractor.extract_assets_pipeline.side_effect = None
    extractor.extract_assets_pipeline.return_value = AssetExtractionPipelineResult(
        candidate_terms_count=0
    )
    zero_resp, _ = handle_asset_extract(state, extractor)
    assert "No system documents or general context found" in zero_resp

    extractor.extract_assets_pipeline.return_value = AssetExtractionPipelineResult(
        candidate_terms_count=10, clusters_after_merge=2, final_assets=[]
    )
    none_resp, _ = handle_asset_extract(state, extractor)
    assert "no protectable assets were selected" in none_resp

    extractor.extract_assets_pipeline.return_value = AssetExtractionPipelineResult(
        candidate_terms_count=10,
        optimal_k=3,
        best_silhouette_score=0.5,
        clusters_after_merge=2,
        selected_clusters=[],
        final_assets=["Auth Gateway", "Billing DB"],
        described_assets=[
            ExtractedAssetRecord(
                name="Auth Gateway", description="Handles auth tokens"
            ),
            ExtractedAssetRecord(name="Billing DB", description="Stores invoices"),
        ],
    )
    ok_resp, updated = handle_asset_extract(state, extractor)
    assert "Asset Extraction Completed" in ok_resp
    assert len(updated.extracted_assets) == 2
    assert updated.extracted_assets[0].description == "Handles auth tokens"


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_flows(mock_prompt_cls, sample_threat_factory):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()
    analyzer = MagicMock()

    empty_resp, _ = handle_discuss_modify("discuss", SessionStateData(), factory, {})
    assert "No evaluated threats" in empty_resp

    rec = sample_threat_factory(
        threat_id="t1",
        threat="API Injection",
        affected_assets="Core API",
        security_measures="WAF",
        likelihood=3,
        impact=4,
        risk_factor=12,
    )
    rec.preventive_measures = "WAF"
    rec.mitigative_measures = "Logging"
    state = SessionStateData(assessment_results=[rec])

    nf_resp, _ = handle_discuss_modify(
        "discuss unknown", state, factory, {"threat_name": "XYZ"}
    )
    assert "not present in the assessment report" in nf_resp

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    mock_chain.invoke.return_value = {
        "updated_likelihood": 2,
        "updated_likelihood_reasoning": "WAF blocks common payloads.",
        "is_finished": False,
        "response_text": "",
    }
    resp, updated = handle_discuss_modify(
        "Discuss API Injection",
        state,
        factory,
        {"threat_name": "API Injection"},
        analyzer,
    )
    assert updated.bot_state == BotStateEnum.DISCUSSING_THREAT
    assert updated.active_threat_id == "t1"
    assert updated.assessment_results[0].likelihood == 2
    assert updated.assessment_results[0].risk_factor == 8
    assert "cancel" in resp

    # Follow-up with chat_history includes recent history in prompt input
    updated.chat_history = [
        {"role": "user", "content": "Discuss API Injection"},
        {"role": "assistant", "content": "Current Assessment..."},
    ]
    mock_chain.invoke.return_value = {
        "additional_rule_l": "Consider WAF",
        "is_finished": True,
        "response_text": "",
    }
    resp2, updated2 = handle_discuss_modify(
        "Re-evaluate with WAF and close", updated, factory, {}, analyzer
    )
    invoked_payload = mock_chain.invoke.call_args[0][0]
    assert "Recent Conversation History:" in invoked_payload["input"]
    analyzer.evaluate_single_threat.assert_called_once()
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("reclassify_measures")
        is False
    )
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("eval_likelihood") is True
    )
    assert analyzer.evaluate_single_threat.call_args.kwargs.get("eval_impact") is False
    assert updated2.bot_state == BotStateEnum.IDLE
    assert updated2.active_threat_id is None
    assert "Discussion closed" in resp2


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_disambiguation(mock_prompt_cls, sample_threat_factory):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt
    mock_chain.invoke.return_value = {
        "is_finished": False,
        "response_text": "",
    }

    rec1 = sample_threat_factory(
        threat_id="t1",
        threat="SQL Injection",
        affected_assets="Database",
    )
    rec2 = sample_threat_factory(
        threat_id="t2",
        threat="API Injection",
        affected_assets="Core API",
    )
    state = SessionStateData(assessment_results=[rec1, rec2])

    resp, state = handle_discuss_modify(
        "Discuss Injection", state, factory, {"threat_name": "Injection"}
    )
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_SELECTION
    assert state.pending_discussion_candidates == ["t1", "t2"]
    assert "1. **SQL Injection**" in resp
    assert "2. **API Injection**" in resp

    invalid_resp, state = handle_discuss_modify("99", state, factory, {})
    assert state.bot_state == BotStateEnum.AWAITING_THREAT_SELECTION
    assert "Invalid selection" in invalid_resp

    sel_resp, state = handle_discuss_modify("2", state, factory, {})
    assert state.bot_state == BotStateEnum.DISCUSSING_THREAT
    assert state.active_threat_id == "t2"
    assert state.pending_discussion_candidates is None
    assert "API Injection" in sel_resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_first_message_includes_state(
    mock_prompt_cls, sample_threat_factory
):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt
    mock_chain.invoke.return_value = {
        "is_finished": False,
        "response_text": "Let's review this threat together.",
    }

    rec = sample_threat_factory(
        threat_id="t1",
        threat="Phishing",
        affected_assets="Email Gateway",
        security_measures="MFA",
        likelihood=3,
        impact=4,
        risk_factor=12,
    )
    state = SessionStateData(assessment_results=[rec])

    resp, updated = handle_discuss_modify(
        "Discuss Phishing", state, factory, {"threat_name": "Phishing"}
    )
    assert updated.bot_state == BotStateEnum.DISCUSSING_THREAT
    assert "Current Assessment for: **Phishing**" in resp
    assert "Email Gateway" in resp
    assert "MFA" in resp
    assert "3/5" in resp
    assert "4/5" in resp
    assert "12/25" in resp
    assert "Let's review this threat together." in resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_final_message_includes_new_state_and_diff(
    mock_prompt_cls, sample_threat_factory
):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    rec = sample_threat_factory(
        threat_id="t1",
        threat="Phishing",
        affected_assets="Email Gateway",
        security_measures="MFA",
        likelihood=3,
        impact=4,
        risk_factor=12,
    )
    state = SessionStateData(assessment_results=[rec])

    mock_chain.invoke.return_value = {
        "updated_likelihood": 2,
        "updated_likelihood_reasoning": "MFA blocks credential reuse.",
        "is_finished": False,
        "response_text": "Likelihood lowered to 2.",
    }
    _, state = handle_discuss_modify(
        "Discuss Phishing and lower likelihood to 2",
        state,
        factory,
        {"threat_name": "Phishing"},
    )

    mock_chain.invoke.return_value = {
        "is_finished": True,
        "response_text": "Confirmed lower likelihood due to MFA enforcement.",
    }
    final_resp, final_state = handle_discuss_modify(
        "Confirm and close", state, factory, {}
    )

    assert final_state.bot_state == BotStateEnum.IDLE
    assert final_state.active_threat_id is None
    assert final_state.active_threat_backup is None
    assert "Updated Assessment for: **Phishing**" in final_resp
    assert "### Modifications Applied" in final_resp
    assert "`3/5` → `2/5`" in final_resp
    assert "`12/25` → `8/25`" in final_resp
    assert (
        "**Explanation:** Confirmed lower likelihood due to MFA enforcement."
        in final_resp
    )
    assert "Discussion closed." in final_resp
    assert final_resp.index("Updated Assessment for") < final_resp.index(
        "### Modifications Applied"
    )


def test_handle_discuss_modify_direct_close_command(sample_threat_factory):
    factory = MagicMock()
    rec = sample_threat_factory(
        threat_id="t1",
        threat="Phishing",
        likelihood=3,
        impact=4,
        risk_factor=12,
    )
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        active_threat_id="t1",
        active_threat_backup=rec.model_copy(deep=True),
        assessment_results=[rec],
    )

    resp, updated = handle_discuss_modify("confirm", state, factory, {})
    factory.get_llm.assert_not_called()
    assert updated.bot_state == BotStateEnum.IDLE
    assert updated.active_threat_id is None
    assert "Updated Assessment for: **Phishing**" in resp
    assert "Discussion closed." in resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_assets_and_measures_reassessment(
    mock_prompt_cls, sample_threat_factory
):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()
    analyzer = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    rec = sample_threat_factory(
        threat_id="t1",
        threat="Ransomware",
        affected_assets="File Server",
        security_measures="Firewall, Backups",
        likelihood=3,
        impact=4,
        risk_factor=12,
    )
    rec.preventive_measures = "Firewall"
    rec.mitigative_measures = "Backups"
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        active_threat_id="t1",
        active_threat_backup=rec.model_copy(deep=True),
        assessment_results=[rec],
    )

    # 1) Modifica asset -> ricalcola senza riclassificare misure
    mock_chain.invoke.return_value = {
        "updated_affected_assets": "File Server, Database",
        "is_finished": False,
        "response_text": "Added Database.",
    }
    resp1, state = handle_discuss_modify(
        "Add Database to affected assets", state, factory, {}, analyzer
    )
    assert state.assessment_results[0].affected_assets == "File Server, Database"
    assert analyzer.evaluate_single_threat.call_count == 1
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("reclassify_measures")
        is False
    )
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("eval_likelihood") is True
    )
    assert analyzer.evaluate_single_threat.call_args.kwargs.get("eval_impact") is True
    assert "File Server, Database" in resp1

    # 2) Modifica tutte le misure di sicurezza -> ricalcola riclassificando
    mock_chain.invoke.return_value = {
        "updated_security_measures": "Firewall, Backups, EDR",
        "is_finished": False,
        "response_text": "Added EDR.",
    }
    _, state = handle_discuss_modify(
        "Add EDR to security measures", state, factory, {}, analyzer
    )
    assert state.assessment_results[0].security_measures == "Firewall, Backups, EDR"
    assert analyzer.evaluate_single_threat.call_count == 2
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("reclassify_measures")
        is True
    )

    # 3) Modifica solo preventive/mitigative -> ricalcola senza riclassificare
    mock_chain.invoke.return_value = {
        "updated_preventive_measures": "Firewall, MFA",
        "updated_mitigative_measures": "Backups, Immutable Snapshots",
        "is_finished": False,
        "response_text": "Updated preventive and mitigative measures.",
    }
    _, state = handle_discuss_modify(
        "Set preventive to Firewall, MFA and mitigative to Backups, Immutable Snapshots",
        state,
        factory,
        {},
        analyzer,
    )
    assert state.assessment_results[0].preventive_measures == "Firewall, MFA"
    assert (
        state.assessment_results[0].mitigative_measures
        == "Backups, Immutable Snapshots"
    )
    assert analyzer.evaluate_single_threat.call_count == 3
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("reclassify_measures")
        is False
    )
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("eval_likelihood") is True
    )
    assert analyzer.evaluate_single_threat.call_args.kwargs.get("eval_impact") is True

    # 4) Modifica solo mitigative_measures -> ricalcola SOLO impact, NON likelihood
    mock_chain.invoke.return_value = {
        "updated_mitigative_measures": "Backups, Immutable Snapshots, Network isolation",
        "is_finished": False,
        "response_text": "Added Network isolation to mitigative measures.",
    }
    _, state = handle_discuss_modify(
        "Add Network isolation to mitigative measures", state, factory, {}, analyzer
    )
    assert analyzer.evaluate_single_threat.call_count == 4
    assert (
        analyzer.evaluate_single_threat.call_args.kwargs.get("eval_likelihood") is False
    )
    assert analyzer.evaluate_single_threat.call_args.kwargs.get("eval_impact") is True

    # 5) Modifica security_measures con punteggi bloccati -> riclassifica misure senza ricalcolare i punteggi
    analyzer.classify_security_measures.return_value = (
        "Anti-Virus",
        "Anti-Virus, Backup",
    )
    mock_chain.invoke.return_value = {
        "updated_security_measures": "Anti-Virus, Backup",
        "updated_likelihood": 3,
        "updated_impact": 4,
        "is_finished": False,
        "response_text": "Removed Network isolation while keeping scores.",
    }
    _, state = handle_discuss_modify(
        "Remove Network isolation, keep likelihood 3 and impact 4",
        state,
        factory,
        {},
        analyzer,
    )
    analyzer.classify_security_measures.assert_called_once_with(
        "Ransomware", "File Server, Database", "Anti-Virus, Backup"
    )
    assert analyzer.evaluate_single_threat.call_count == 4
    assert state.assessment_results[0].preventive_measures == "Anti-Virus"
    assert state.assessment_results[0].mitigative_measures == "Anti-Virus, Backup"

    # 6) Modifica security_measures con keep_likelihood_unchanged / keep_impact_unchanged
    analyzer.classify_security_measures.reset_mock()
    analyzer.classify_security_measures.return_value = ("Anti-Virus", "Backup")
    mock_chain.invoke.return_value = {
        "updated_security_measures": "Anti-Virus, Backup",
        "keep_likelihood_unchanged": True,
        "keep_impact_unchanged": True,
        "is_finished": False,
        "response_text": "Scores kept unchanged.",
    }
    state.assessment_results[0].security_measures = "Anti-Virus, Firewall, Backup"
    _, state = handle_discuss_modify(
        "Eliminate Firewall, let the scores unchanged",
        state,
        factory,
        {},
        analyzer,
    )
    analyzer.classify_security_measures.assert_called_once_with(
        "Ransomware", "File Server, Database", "Anti-Virus, Backup"
    )
    assert analyzer.evaluate_single_threat.call_count == 4
    assert state.assessment_results[0].preventive_measures == "Anti-Virus"
    assert state.assessment_results[0].mitigative_measures == "Backup"


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_invoke_structured_prompt_primary_without_json_format_and_xml_wrapping(
    mock_prompt_cls,
):
    factory = MagicMock()
    primary_llm = MagicMock()
    fallback_llm = MagicMock()
    factory.get_llm.side_effect = [primary_llm, fallback_llm]

    structured_chain = MagicMock()
    structured_chain.invoke.return_value = StateExtractionSchema(
        threat="XSS", affected_assets="Web UI", security_measures="CSP"
    )
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value = structured_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    res = invoke_structured_prompt(
        factory, "sys", {"input": "Analyze XSS"}, StateExtractionSchema
    )
    assert isinstance(res, StateExtractionSchema)
    assert res.threat == "XSS"
    factory.get_llm.assert_called_once_with()
    primary_llm.with_structured_output.assert_called_once_with(StateExtractionSchema)
    messages = mock_prompt_cls.from_messages.call_args[0][0]
    assert messages[1][0] == "human"
    assert "<user_input>" in messages[1][1]
    assert "{input}" in messages[1][1]


def test_handle_discuss_modify_orphan_active_threat_id_resets_state(
    sample_threat_factory,
):
    factory = MagicMock()
    rec = sample_threat_factory(threat_id="other-id", threat="Phishing")
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        active_threat_id="missing-id",
        active_threat_backup=rec.model_copy(deep=True),
        assessment_results=[rec],
    )

    resp, updated = handle_discuss_modify("hello", state, factory, {})
    factory.get_llm.assert_not_called()
    assert updated.active_threat_id is None
    assert updated.active_threat_backup is None
    assert updated.bot_state == BotStateEnum.IDLE
    assert "no longer available" in resp
    assert "reset" in resp


def test_handle_reevaluate_filtered_short_keywords_and_intersection_and_rischio_and_error(
    sample_threat_factory,
):
    db_low = sample_threat_factory(
        threat_id="db-low",
        threat="DB Misconfig",
        affected_assets="Database",
        likelihood=2,
        impact=2,
        risk_factor=4,
    )
    db_high = sample_threat_factory(
        threat_id="db-high",
        threat="DB Dump",
        affected_assets="Database",
        likelihood=3,
        impact=5,
        risk_factor=15,
    )
    ai_threat = sample_threat_factory(
        threat_id="ai-1",
        threat="AI Prompt Injection",
        affected_assets="AI Gateway",
        likelihood=4,
        impact=3,
        risk_factor=12,
    )

    # 1) "risk factor >= 12" numeric filter
    assert [
        r.id
        for r in filter_threats_by_condition(
            [db_low, db_high, ai_threat], "risk factor >= 12"
        )
    ] == ["db-high", "ai-1"]

    # 2) 2-char keywords ("DB", "AI")
    analyzer = MagicMock()
    analyzer.evaluate_list_of_threats.return_value = [ai_threat]
    resp_ai, _ = handle_reevaluate_filtered(
        SessionStateData(assessment_results=[db_low, ai_threat]),
        analyzer,
        {"filter_value": "AI"},
    )
    assert "1 threats re-assessed" in resp_ai
    assert analyzer.evaluate_list_of_threats.call_args.kwargs["threat_list"] == [
        ai_threat
    ]

    # 3) Combined keyword + numeric AND intersection ("Database" + "impact >= 4")
    analyzer.evaluate_list_of_threats.reset_mock()
    err_db_high = db_high.model_copy(
        update={"status": EvaluationStatus.ERROR, "error_message": "Timeout error"}
    )
    analyzer.evaluate_list_of_threats.return_value = [err_db_high]
    resp_and, _ = handle_reevaluate_filtered(
        SessionStateData(assessment_results=[db_low, db_high, ai_threat]),
        analyzer,
        {"filter_value": "Database", "filter_condition": "impact >= 4"},
        user_input="Reevaluate Database with impact >= 4",
    )
    assert analyzer.evaluate_list_of_threats.call_args.kwargs["threat_list"] == [
        db_high
    ]
    # 4) ERROR status highlighted in summary
    assert "ERROR" in resp_and
    assert "Timeout error" in resp_and


def test_handle_single_threat_error_status_report(sample_threat_factory):
    state = SessionStateData(
        bot_state=BotStateEnum.AWAITING_THREAT_CONFIRMATION,
        pending_threat={
            "threat": "SQLi",
            "affected_assets": "DB",
            "security_measures": "WAF",
        },
    )
    analyzer = MagicMock()
    analyzer.evaluate_single_threat.return_value = sample_threat_factory(
        threat_id="err-1",
        threat="SQLi",
        affected_assets="DB",
        security_measures="WAF",
    ).model_copy(
        update={
            "status": EvaluationStatus.ERROR,
            "error_message": "Model connection failed",
        }
    )
    factory = MagicMock()

    resp, updated = handle_single_threat_analysis(
        "confirm", state, analyzer, factory, {}
    )
    assert updated.bot_state == BotStateEnum.IDLE
    assert "Threat Analysis Failed" in resp
    assert "ERROR" in resp
    assert "Model connection failed" in resp
    assert "successfully analyzed" not in resp


@patch("llm_handler.handlers.common.ChatPromptTemplate")
def test_handle_discuss_modify_word_boundary_show_state_override_and_reeval_priority(
    mock_prompt_cls, sample_threat_factory
):
    factory = MagicMock()
    factory.get_llm.return_value = MagicMock()
    analyzer = MagicMock()

    mock_chain = MagicMock()
    mock_prompt = MagicMock()
    mock_prompt.__or__.return_value.__or__.return_value = mock_chain
    mock_prompt_cls.from_messages.return_value = mock_prompt

    # 1) "AI" must not match "email"
    ai_rec = sample_threat_factory(
        threat_id="t-ai",
        threat="AI",
        affected_assets="LLM",
        likelihood=3,
        impact=3,
        risk_factor=9,
    )
    state_ai = SessionStateData(assessment_results=[ai_rec])
    nf_resp, _ = handle_discuss_modify(
        "Discuss email security", state_ai, factory, {}, analyzer
    )
    assert "not present in the assessment report" in nf_resp

    # 2) show_current_state=True preserves response_text
    rec = sample_threat_factory(
        threat_id="t1",
        threat="Phishing",
        affected_assets="Email Gateway",
        likelihood=3,
        impact=4,
        risk_factor=12,
    ).model_copy(update={"status": EvaluationStatus.ERROR, "error_message": "Old err"})
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        active_threat_id="t1",
        active_threat_backup=rec.model_copy(deep=True),
        assessment_results=[rec],
    )
    mock_chain.invoke.return_value = {
        "show_current_state": True,
        "is_finished": False,
        "response_text": "Here is the current assessment as requested.",
    }
    show_resp, state = handle_discuss_modify(
        "Show current state", state, factory, {}, analyzer
    )
    assert "Current Assessment for: **Phishing**" in show_resp
    assert "Here is the current assessment as requested." in show_resp

    # 3) Manual override sets status=EVALUATED and clears error_message
    mock_chain.invoke.return_value = {
        "updated_likelihood": 2,
        "is_finished": False,
        "response_text": "Lowered likelihood to 2.",
    }
    _, state = handle_discuss_modify(
        "Set likelihood to 2", state, factory, {}, analyzer
    )
    assert state.assessment_results[0].likelihood == 2
    assert state.assessment_results[0].status == EvaluationStatus.EVALUATED
    assert state.assessment_results[0].error_message is None

    # 4) suggested_score does not overwrite re-evaluated score and pre-reeval response_text is cleared even when is_finished=True
    def _reeval_side_effect(**kwargs):
        kwargs["record"].likelihood = 5
        kwargs["record"].risk_factor = 20
        return kwargs["record"]

    analyzer.evaluate_single_threat.side_effect = _reeval_side_effect
    mock_chain.invoke.return_value = {
        "additional_rule_l": "Assume internet exposure",
        "is_finished": True,
        "response_text": "Stale pre-reeval text.",
    }
    fin_resp, fin_state = handle_discuss_modify(
        "Re-evaluate likelihood with internet exposure and close",
        state,
        factory,
        {"target_parameter": "likelihood", "suggested_score": 1},
        analyzer,
    )
    assert fin_state.assessment_results[0].likelihood == 5
    assert fin_state.assessment_results[0].risk_factor == 20
    assert "Stale pre-reeval text." not in fin_resp


def test_handle_asset_extract_avoids_duplicate_general_context():
    extractor = MagicMock()
    extractor.extract_assets_pipeline.return_value = AssetExtractionPipelineResult(
        candidate_terms_count=0
    )
    state = SessionStateData(general_context="System context text")

    extractor.list_documents.return_value = ["arch.txt"]
    handle_asset_extract(state, extractor)
    assert extractor.extract_assets_pipeline.call_args.kwargs["extra_text"] == ""
    assert (
        extractor.extract_assets_pipeline.call_args.kwargs["general_context"]
        == "System context text"
    )

    extractor.list_documents.return_value = []
    handle_asset_extract(state, extractor)
    assert (
        extractor.extract_assets_pipeline.call_args.kwargs["extra_text"]
        == "System context text"
    )
