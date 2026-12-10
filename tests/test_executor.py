from unittest.mock import MagicMock

from llm_handler.executor import (
    RiskAgentExecutor,
    build_default_executor,
    cancel_active_flow,
    is_cancel_command,
)
from llm_handler.handlers import IntentHandler, IntentRequest
from models import BotStateEnum, IntentOutput, IntentType, SessionStateData


def test_is_cancel_command():
    assert is_cancel_command("cancel") is True
    assert is_cancel_command(" /Cancel! ") is True
    assert is_cancel_command("never mind.") is True
    assert is_cancel_command("abort") is True
    assert is_cancel_command("annulla") is False
    assert is_cancel_command("analyze threat alpha") is False


def test_cancel_active_flow(sample_threat_factory):
    backup = sample_threat_factory(
        threat_id="t1",
        threat="Threat Alpha",
        affected_assets="Service A",
        security_measures="Control A",
        likelihood=2,
        impact=3,
        risk_factor=6,
    )
    modified = backup.model_copy(update={"likelihood": 5, "risk_factor": 15})
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        pending_threat={"threat": "Threat Beta"},
        active_threat_id="t1",
        active_threat_backup=backup,
        assessment_results=[modified],
    )
    msg, updated = cancel_active_flow(state)
    assert updated.bot_state == BotStateEnum.IDLE
    assert updated.pending_threat is None
    assert updated.active_threat_id is None
    assert updated.active_threat_backup is None
    assert updated.assessment_results[0].likelihood == 2
    assert "Pending threat analysis cancelled" in msg
    assert "Threat Alpha" in msg

    msg_idle, _ = cancel_active_flow(SessionStateData())
    assert msg_idle == "Operation cancelled."


def test_session_state_active_intent():
    assert SessionStateData().active_intent() is None
    assert (
        SessionStateData(pending_threat={"threat": "T1"}).active_intent()
        == IntentType.SINGLE_THREAT_ANALYSIS
    )
    assert (
        SessionStateData(
            bot_state=BotStateEnum.AWAITING_THREAT_CONFIRMATION
        ).active_intent()
        == IntentType.SINGLE_THREAT_ANALYSIS
    )
    assert (
        SessionStateData(active_threat_id="t1").active_intent()
        == IntentType.DISCUSS_MODIFY
    )
    assert (
        SessionStateData(
            bot_state=BotStateEnum.AWAITING_THREAT_SELECTION
        ).active_intent()
        == IntentType.DISCUSS_MODIFY
    )


def test_executor_registry_routing_and_overrides():
    factory = MagicMock()
    intent_chain = MagicMock()
    factory.get_intent_chain.return_value = intent_chain

    mock_handlers = {}
    for intent_type in (
        IntentType.SINGLE_THREAT_ANALYSIS,
        IntentType.RAG_INFO,
        IntentType.BATCH_ASSESSMENT,
        IntentType.REEVALUATE_FILTERED,
        IntentType.DISCUSS_MODIFY,
        IntentType.ASSET_EXTRACT,
    ):
        handler = MagicMock(spec=IntentHandler)
        handler.handle.side_effect = lambda req, label=intent_type.value: (
            f"{label} ok",
            req.state,
        )
        mock_handlers[intent_type] = handler

    executor = RiskAgentExecutor(chain_factory=factory, handlers=mock_handlers)

    state_pending = SessionStateData(pending_threat={"threat": "Threat Alpha"})
    out, st = executor.process_message("cancel", state_pending)
    assert "cancelled" in out.lower()
    assert len(st.chat_history) == 2

    for intent_type, handler in mock_handlers.items():
        intent_chain.invoke.return_value = IntentOutput(
            intent=intent_type, extracted_entities={"k": "v"}
        )
        out, st = executor.process_message("test input", SessionStateData())
        assert out == f"{intent_type.value} ok"
        handler.handle.assert_called_once()
        req = handler.handle.call_args.args[0]
        assert isinstance(req, IntentRequest)
        assert req.user_input == "test input"
        assert req.entities == {"k": "v"}
        assert len(st.chat_history) == 2

    # Unknown / router failure falls back to generic English message
    intent_chain.invoke.side_effect = RuntimeError("Router failure")
    out_unk, _ = executor.process_message("???", SessionStateData())
    assert "Intent not recognized" in out_unk

    # Router short-circuit: when state has an active flow, intent_chain.invoke is NOT called
    intent_chain.invoke.reset_mock()
    intent_chain.invoke.side_effect = None
    intent_chain.invoke.return_value = IntentOutput(intent=IntentType.RAG_INFO)

    out_p, _ = executor.process_message(
        "Service A and Control A",
        SessionStateData(pending_threat={"threat": "Threat Alpha"}),
    )
    assert out_p == f"{IntentType.SINGLE_THREAT_ANALYSIS.value} ok"
    intent_chain.invoke.assert_not_called()

    out_confirm, _ = executor.process_message(
        "confirm",
        SessionStateData(
            bot_state=BotStateEnum.AWAITING_THREAT_CONFIRMATION,
            pending_threat={
                "threat": "Threat Alpha",
                "affected_assets": "Service A",
                "security_measures": "None",
            },
        ),
    )
    assert out_confirm == f"{IntentType.SINGLE_THREAT_ANALYSIS.value} ok"
    intent_chain.invoke.assert_not_called()

    out_cancel_confirm, st_cancel_confirm = executor.process_message(
        "cancel",
        SessionStateData(
            bot_state=BotStateEnum.AWAITING_THREAT_CONFIRMATION,
            pending_threat={
                "threat": "Threat Alpha",
                "affected_assets": "Service A",
                "security_measures": "None",
            },
        ),
    )
    assert "cancelled" in out_cancel_confirm.lower()
    assert st_cancel_confirm.bot_state == BotStateEnum.IDLE
    assert st_cancel_confirm.pending_threat is None
    intent_chain.invoke.assert_not_called()

    out_d, _ = executor.process_message(
        "Change score", SessionStateData(active_threat_id="t1")
    )
    assert out_d == f"{IntentType.DISCUSS_MODIFY.value} ok"
    intent_chain.invoke.assert_not_called()

    out_sel, _ = executor.process_message(
        "1",
        SessionStateData(
            bot_state=BotStateEnum.AWAITING_THREAT_SELECTION,
            pending_discussion_candidates=["t1", "t2"],
        ),
    )
    assert out_sel == f"{IntentType.DISCUSS_MODIFY.value} ok"
    intent_chain.invoke.assert_not_called()


def test_build_default_executor_wires_registry_and_supports_registration(
    mock_rag_engine,
):
    factory = MagicMock()
    analyzer = MagicMock()
    extractor = MagicMock()

    executor = build_default_executor(
        chain_factory=factory,
        rag_engine=mock_rag_engine,
        risk_analyzer=analyzer,
        asset_extractor=extractor,
    )
    for intent_type in (
        IntentType.SINGLE_THREAT_ANALYSIS,
        IntentType.RAG_INFO,
        IntentType.BATCH_ASSESSMENT,
        IntentType.REEVALUATE_FILTERED,
        IntentType.DISCUSS_MODIFY,
        IntentType.ASSET_EXTRACT,
    ):
        assert isinstance(executor._handlers[intent_type], IntentHandler)

    # Custom handler registration works without modifying RiskAgentExecutor
    custom_handler = MagicMock(spec=IntentHandler)
    custom_handler.handle.return_value = ("custom ok", SessionStateData())
    executor.register_handler(IntentType.UNKNOWN, custom_handler)
    factory.get_intent_chain.return_value.invoke.return_value = IntentOutput(
        intent=IntentType.UNKNOWN
    )
    out, _ = executor.process_message("custom", SessionStateData())
    assert out == "custom ok"
    custom_handler.handle.assert_called_once()
