from unittest.mock import MagicMock, patch
import pytest

from models import (
    EvaluationStatus,
    ImpactOutput,
    LikelihoodOutput,
    MeasureAnalysis,
    SynthesisOutput,
    TypeOfMeasures,
)
from core.risk_analyzer import RiskAnalyzer, RiskEvaluationError


def _make_analyzer(
    mock_rag_engine,
    max_retries: int = 2,
    retry_wait_seconds: float = 0.0,
    parallel_enabled=None,
    max_workers=None,
):
    factory = MagicMock()

    cls_chain = MagicMock()
    l_chain = MagicMock()
    i_chain = MagicMock()
    s_chain = MagicMock()

    factory.get_classification_chain.return_value = cls_chain
    factory.get_likelihood_chain.return_value = l_chain
    factory.get_impact_chain.return_value = i_chain
    factory.get_synthesis_chain.return_value = s_chain

    analyzer = RiskAnalyzer(
        chain_factory=factory,
        rag_engine=mock_rag_engine,
        max_retries=max_retries,
        retry_wait_seconds=retry_wait_seconds,
        parallel_enabled=parallel_enabled,
        max_workers=max_workers,
    )
    return analyzer, cls_chain, l_chain, i_chain, s_chain


def test_classify_security_measures_success_and_fallback(mock_rag_engine):
    analyzer, cls_chain, _, _, _ = _make_analyzer(mock_rag_engine)

    cls_chain.invoke.return_value = TypeOfMeasures(
        measures=[
            MeasureAnalysis(
                measure_name="Control A",
                is_preventive=True,
                preventive_rationale="Blocks unauthorized access",
                is_mitigative=False,
                mitigative_rationale="N/A",
            ),
            MeasureAnalysis(
                measure_name="Control B",
                is_preventive=False,
                preventive_rationale="N/A",
                is_mitigative=True,
                mitigative_rationale="Restores service state",
            ),
        ]
    )
    prev, mit = analyzer.classify_security_measures(
        "Threat X", "Asset Y", "Control A, Control B"
    )
    assert prev == "Control A"
    assert mit == "Control B"

    # Hallucinated measure not in input `measures` must be filtered out
    cls_chain.invoke.return_value = TypeOfMeasures(
        measures=[
            MeasureAnalysis(
                measure_name="Control A",
                is_preventive=True,
                preventive_rationale="Blocks unauthorized access",
                is_mitigative=False,
                mitigative_rationale="N/A",
            ),
            MeasureAnalysis(
                measure_name="Removed Control",
                is_preventive=True,
                preventive_rationale="Hallucinated from RAG",
                is_mitigative=True,
                mitigative_rationale="Hallucinated from RAG",
            ),
        ]
    )
    prev, mit = analyzer.classify_security_measures("Threat X", "Asset Y", "Control A")
    assert prev == "Control A"
    assert mit == "None"

    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    prev, mit = analyzer.classify_security_measures("Threat X", "Asset Y", "None")
    assert prev == "None"
    assert mit == "None"

    cls_chain.invoke.side_effect = RuntimeError("LLM down")
    prev, mit = analyzer.classify_security_measures(
        "Threat X", "Asset Y", "Control A, Control B"
    )
    assert prev == "Control A, Control B"
    assert mit == "Control A, Control B"


def test_evaluate_likelihood_and_impact_success_and_error(mock_rag_engine):
    analyzer, _, l_chain, i_chain, _ = _make_analyzer(mock_rag_engine, max_retries=2)

    l_chain.invoke.return_value = LikelihoodOutput(
        historical_frequency_analysis="Freq",
        preventive_controls_evaluation="Strong",
        ease_of_execution="Hard",
        likelihood_reasoning="Low likelihood",
        likelihood_score=2,
    )
    res_l = analyzer.evaluate_likelihood(
        "Threat X", "Asset Y", "Control A", "ctx", "", ""
    )
    assert res_l.likelihood_score == 2

    l_chain.invoke.reset_mock()
    l_chain.invoke.side_effect = RuntimeError("Timeout")
    with pytest.raises(RiskEvaluationError, match="Failed to evaluate likelihood"):
        analyzer.evaluate_likelihood("Threat X", "Asset Y", "Control A", "ctx", "", "")
    assert l_chain.invoke.call_count == 2

    i_chain.invoke.return_value = ImpactOutput(
        worst_case_scenario="Service disruption",
        mitigative_controls_evaluation="Weak",
        human_safety_and_business_impact="High operational loss",
        impact_reasoning="High impact",
        impact_score=4,
    )
    res_i = analyzer.evaluate_impact("Threat X", "Asset Y", "Control B", "ctx", "", "")
    assert res_i.impact_score == 4

    i_chain.invoke.reset_mock()
    i_chain.invoke.side_effect = RuntimeError("Timeout")
    with pytest.raises(RiskEvaluationError, match="Failed to evaluate impact"):
        analyzer.evaluate_impact("Threat X", "Asset Y", "Control B", "ctx", "", "")
    assert i_chain.invoke.call_count == 2


def test_evaluate_likelihood_retries_transient_error(mock_rag_engine):
    analyzer, _, l_chain, _, _ = _make_analyzer(mock_rag_engine, max_retries=2)

    expected = LikelihoodOutput(
        historical_frequency_analysis="Occasional",
        preventive_controls_evaluation="Moderate",
        ease_of_execution="Medium",
        likelihood_reasoning="Recovered after retry",
        likelihood_score=3,
    )
    l_chain.invoke.side_effect = [RuntimeError("Transient"), expected]

    result = analyzer.evaluate_likelihood(
        "Threat X", "Asset Y", "Control A", "ctx", "", ""
    )
    assert result.likelihood_score == 3
    assert result.likelihood_reasoning == "Recovered after retry"
    assert l_chain.invoke.call_count == 2


def test_synthesize_reasoning_success_and_fallback(mock_rag_engine):
    analyzer, _, _, _, s_chain = _make_analyzer(mock_rag_engine)

    s_chain.invoke.return_value = SynthesisOutput(
        synthesized_reasoning="Unified reason."
    )
    assert (
        analyzer.synthesize_reasoning("Threat X", "Likelihood", 3, ["r1", "r2"])
        == "Unified reason."
    )

    s_chain.invoke.side_effect = RuntimeError("Fail")
    assert (
        analyzer.synthesize_reasoning("Threat X", "Likelihood", 3, ["r1", "r2"]) == "r1"
    )
    assert (
        analyzer.synthesize_reasoning("Threat X", "Likelihood", 3, [])
        == "Errore di calcolo nella sintesi."
    )


def test_evaluate_single_threat_preserves_scores_on_error(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, i_chain, _ = _make_analyzer(mock_rag_engine)

    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    l_chain.invoke.side_effect = RuntimeError("Ollama timeout")

    rec = sample_threat_factory(
        threat_id="t_err_l",
        threat="Threat Critical",
        affected_assets="Core DB",
        security_measures="Firewall",
        likelihood=4,
        impact=5,
        risk_factor=20,
    )
    out = analyzer.evaluate_single_threat(
        rec, "Synthetic Platform", "", "", raise_on_error=False
    )
    assert out.likelihood == 4
    assert out.impact == 5
    assert out.risk_factor == 20
    assert "[ERRORE VALUTAZIONE LLM]" in out.likelihood_reasoning
    assert out.status == EvaluationStatus.ERROR
    assert out.error_message is not None and "Ollama timeout" in out.error_message

    # Also test impact failure preserving original scores
    l_chain.invoke.side_effect = None
    l_chain.invoke.return_value = LikelihoodOutput(
        historical_frequency_analysis="Freq",
        preventive_controls_evaluation="Weak",
        ease_of_execution="Easy",
        likelihood_reasoning="L ok",
        likelihood_score=2,
    )
    i_chain.invoke.side_effect = RuntimeError("Impact timeout")
    rec_i = sample_threat_factory(
        threat_id="t_err_i",
        threat="Threat Critical 2",
        affected_assets="Core DB",
        security_measures="Firewall",
        likelihood=4,
        impact=5,
        risk_factor=20,
    )
    out_i = analyzer.evaluate_single_threat(
        rec_i, "Synthetic Platform", "", "", raise_on_error=False
    )
    assert out_i.likelihood == 4
    assert out_i.impact == 5
    assert out_i.risk_factor == 20
    assert "[ERRORE VALUTAZIONE LLM]" in out_i.impact_reasoning
    assert out_i.status == EvaluationStatus.ERROR
    assert out_i.error_message is not None and "Impact timeout" in out_i.error_message


def test_evaluate_single_threat_raise_on_error_true(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, _, _ = _make_analyzer(mock_rag_engine)
    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    l_chain.invoke.side_effect = RuntimeError("Hard failure")

    rec = sample_threat_factory(
        threat_id="t_raise",
        threat="Threat Raise",
        affected_assets="Core DB",
        security_measures="Firewall",
        likelihood=4,
        impact=5,
    )
    with pytest.raises(RiskEvaluationError, match="Failed to evaluate likelihood"):
        analyzer.evaluate_single_threat(
            rec, "Synthetic Platform", "", "", raise_on_error=True
        )


def test_conservative_mode_selects_highest_on_tie(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, i_chain, s_chain = _make_analyzer(mock_rag_engine)

    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    l_chain.invoke.side_effect = [
        LikelihoodOutput(
            historical_frequency_analysis="Low",
            preventive_controls_evaluation="Good",
            ease_of_execution="Hard",
            likelihood_reasoning="Score 2 reason",
            likelihood_score=2,
        ),
        LikelihoodOutput(
            historical_frequency_analysis="High",
            preventive_controls_evaluation="Weak",
            ease_of_execution="Easy",
            likelihood_reasoning="Score 4 reason",
            likelihood_score=4,
        ),
    ]
    i_chain.invoke.side_effect = [
        ImpactOutput(
            worst_case_scenario="Low",
            mitigative_controls_evaluation="Good",
            human_safety_and_business_impact="Low",
            impact_reasoning="Impact 2",
            impact_score=2,
        ),
        ImpactOutput(
            worst_case_scenario="High",
            mitigative_controls_evaluation="Weak",
            human_safety_and_business_impact="High",
            impact_reasoning="Impact 5",
            impact_score=5,
        ),
    ]
    s_chain.invoke.return_value = SynthesisOutput(
        synthesized_reasoning="Conservative synthesis."
    )

    rec = sample_threat_factory(
        threat_id="t_tie",
        threat="Threat Tie",
        affected_assets="Service A",
        security_measures="Control Z",
    )
    out = analyzer.evaluate_single_threat(
        rec, "Synthetic Platform", "", "", num_iterations=2
    )
    assert out.likelihood == 4
    assert out.impact == 5
    assert out.risk_factor == 20
    assert out.status == EvaluationStatus.EVALUATED
    assert out.error_message is None

    with pytest.raises(ValueError):
        RiskAnalyzer._select_conservative_mode([])


def test_evaluate_list_of_threats_invokes_progress_callback(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, i_chain, _ = _make_analyzer(mock_rag_engine)

    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    l_chain.invoke.return_value = LikelihoodOutput(
        historical_frequency_analysis="Often",
        preventive_controls_evaluation="Partial",
        ease_of_execution="Medium",
        likelihood_reasoning="L reason",
        likelihood_score=3,
    )
    i_chain.invoke.return_value = ImpactOutput(
        worst_case_scenario="Outage",
        mitigative_controls_evaluation="Partial",
        human_safety_and_business_impact="Moderate",
        impact_reasoning="I reason",
        impact_score=4,
    )

    t1 = sample_threat_factory(threat_id="t1", threat="Threat 1")
    t2 = sample_threat_factory(threat_id="t2", threat="Threat 2")
    progress_events = []

    def _on_progress(current: int, total: int, rec) -> None:
        progress_events.append((current, total, rec.id))

    results = analyzer.evaluate_list_of_threats(
        [t1, t2],
        "Synthetic Platform",
        "",
        "",
        num_iterations=1,
        progress_callback=_on_progress,
    )
    assert len(results) == 2
    assert progress_events == [(1, 2, "t1"), (2, 2, "t2")]


def test_evaluate_single_threat_sequential_vs_parallel_modes(
    mock_rag_engine, sample_threat_factory
):
    def _configure_chains(cls_chain, l_chain, i_chain):
        cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
        l_chain.invoke.return_value = LikelihoodOutput(
            historical_frequency_analysis="Often",
            preventive_controls_evaluation="Partial",
            ease_of_execution="Medium",
            likelihood_reasoning="L reason",
            likelihood_score=3,
        )
        i_chain.invoke.return_value = ImpactOutput(
            worst_case_scenario="Outage",
            mitigative_controls_evaluation="Partial",
            human_safety_and_business_impact="Moderate",
            impact_reasoning="I reason",
            impact_score=4,
        )

    # Sequential mode (default parallel_enabled=False): ThreadPoolExecutor must NOT be instantiated
    seq_analyzer, cls_c, l_c, i_c, _ = _make_analyzer(
        mock_rag_engine, parallel_enabled=False, max_workers=2
    )
    _configure_chains(cls_c, l_c, i_c)

    with patch("core.risk_analyzer.ThreadPoolExecutor") as mock_pool:
        rec_seq = sample_threat_factory(threat_id="t_seq", threat="Threat Seq")
        out_seq = seq_analyzer.evaluate_single_threat(
            rec_seq, "Synthetic Platform", "", "", num_iterations=1
        )
        mock_pool.assert_not_called()
        assert out_seq.likelihood == 3
        assert out_seq.impact == 4
        assert out_seq.risk_factor == 12
        assert out_seq.status == EvaluationStatus.EVALUATED

    # Parallel mode (parallel_enabled=True, max_workers=2): executes cleanly via ThreadPoolExecutor
    par_analyzer, cls_p, l_p, i_p, _ = _make_analyzer(
        mock_rag_engine, parallel_enabled=True, max_workers=2
    )
    _configure_chains(cls_p, l_p, i_p)

    rec_par = sample_threat_factory(threat_id="t_par", threat="Threat Par")
    out_par = par_analyzer.evaluate_single_threat(
        rec_par, "Synthetic Platform", "", "", num_iterations=1
    )
    assert out_par.likelihood == 3
    assert out_par.impact == 4
    assert out_par.risk_factor == 12
    assert out_par.status == EvaluationStatus.EVALUATED


def test_evaluate_single_and_list_of_threats_single_and_multi_iterations(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, i_chain, s_chain = _make_analyzer(mock_rag_engine)

    cls_chain.invoke.return_value = TypeOfMeasures(
        measures=[
            MeasureAnalysis(
                measure_name="Control Z",
                is_preventive=True,
                preventive_rationale="Blocks",
                is_mitigative=True,
                mitigative_rationale="Contains",
            )
        ]
    )
    l_chain.invoke.return_value = LikelihoodOutput(
        historical_frequency_analysis="Often",
        preventive_controls_evaluation="Partial",
        ease_of_execution="Medium",
        likelihood_reasoning="L reason",
        likelihood_score=3,
    )
    i_chain.invoke.return_value = ImpactOutput(
        worst_case_scenario="Outage",
        mitigative_controls_evaluation="Partial",
        human_safety_and_business_impact="Moderate",
        impact_reasoning="I reason",
        impact_score=4,
    )
    s_chain.invoke.return_value = SynthesisOutput(synthesized_reasoning="Synthesized.")

    rec = sample_threat_factory(
        threat_id="t1",
        threat="Threat A",
        affected_assets="Service A",
        security_measures="Control Z",
    )
    out = analyzer.evaluate_single_threat(
        rec, "Synthetic Platform", "", "", num_iterations=1
    )
    assert out.likelihood == 3
    assert out.impact == 4
    assert out.risk_factor == 12
    assert out.likelihood_reasoning == "L reason"
    assert out.preventive_measures == "Control Z"
    assert out.status == EvaluationStatus.EVALUATED

    out_multi = analyzer.evaluate_list_of_threats(
        [
            sample_threat_factory(
                threat_id="t2",
                threat="Threat B",
                affected_assets="Service B",
                security_measures="Control Z",
            )
        ],
        "Synthetic Platform",
        "",
        "",
        num_iterations=3,
    )
    assert len(out_multi) == 1
    assert out_multi[0].likelihood_reasoning == "Synthesized."
    assert out_multi[0].impact_reasoning == "Synthesized."
    assert out_multi[0].status == EvaluationStatus.EVALUATED


def test_classify_security_measures_fast_path_and_flexible_matching(mock_rag_engine):
    analyzer, cls_chain, _, _, _ = _make_analyzer(mock_rag_engine)

    for empty_val in ("", "None", "N/D", "n/a", "Nessuna"):
        prev, mit = analyzer.classify_security_measures("Brute Force", "API", empty_val)
        assert (prev, mit) == ("None", "None")

    cls_chain.invoke.assert_not_called()
    mock_rag_engine.retrieve_context.assert_not_called()

    cls_chain.invoke.return_value = TypeOfMeasures(
        measures=[
            MeasureAnalysis(
                measure_name="Next-Generation Firewall",
                is_preventive=True,
                preventive_rationale="Filters traffic",
                is_mitigative=False,
                mitigative_rationale="",
            ),
            MeasureAnalysis(
                measure_name="Unrelated Hallucinated Control",
                is_preventive=True,
                preventive_rationale="Hallucinated",
                is_mitigative=True,
                mitigative_rationale="Hallucinated",
            ),
        ]
    )
    prev, mit = analyzer.classify_security_measures(
        "DDoS", "Perimeter", "Next-Gen Firewall"
    )
    assert prev == "Next-Generation Firewall"
    assert mit == "None"


def test_consolidate_dimension_skips_synthesis_for_single_valid_reason(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, i_chain, s_chain = _make_analyzer(mock_rag_engine)
    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])

    l_chain.invoke.side_effect = [
        LikelihoodOutput(
            historical_frequency_analysis="Low",
            preventive_controls_evaluation="Good",
            ease_of_execution="Hard",
            likelihood_reasoning="Reason 2",
            likelihood_score=2,
        ),
        LikelihoodOutput(
            historical_frequency_analysis="Medium",
            preventive_controls_evaluation="Partial",
            ease_of_execution="Medium",
            likelihood_reasoning="Reason 3",
            likelihood_score=3,
        ),
        LikelihoodOutput(
            historical_frequency_analysis="High",
            preventive_controls_evaluation="Weak",
            ease_of_execution="Easy",
            likelihood_reasoning="Unique conservative reason 4",
            likelihood_score=4,
        ),
    ]
    i_chain.invoke.return_value = ImpactOutput(
        worst_case_scenario="Outage",
        mitigative_controls_evaluation="Partial",
        human_safety_and_business_impact="Moderate",
        impact_reasoning="Impact reason",
        impact_score=3,
    )

    rec = sample_threat_factory(
        threat_id="t_skip_synth",
        threat="Threat Skip Synth",
        affected_assets="DB",
        security_measures="Firewall",
    )
    out = analyzer.evaluate_single_threat(
        rec, "Synthetic Platform", "", "", num_iterations=3
    )
    assert out.likelihood == 4
    assert out.likelihood_reasoning == "Unique conservative reason 4"
    s_chain.invoke.assert_called_once()


def test_evaluate_single_threat_rollback_preserves_valid_reasoning(
    mock_rag_engine, sample_threat_factory
):
    analyzer, cls_chain, l_chain, _, _ = _make_analyzer(mock_rag_engine)
    cls_chain.invoke.return_value = TypeOfMeasures(measures=[])
    l_chain.invoke.side_effect = RuntimeError("Transient LLM outage")

    rec = sample_threat_factory(
        threat_id="t_preserve_reason",
        threat="Threat Preserve",
        affected_assets="Core DB",
        security_measures="Firewall",
        likelihood=4,
        impact=5,
        risk_factor=20,
    )
    rec.likelihood_reasoning = "Previous valid likelihood analysis."
    rec.impact_reasoning = "Previous valid impact analysis."
    out = analyzer.evaluate_single_threat(
        rec, "Synthetic Platform", "", "", raise_on_error=False
    )
    assert out.likelihood == 4
    assert out.impact == 5
    assert out.risk_factor == 20
    assert out.likelihood_reasoning == "Previous valid likelihood analysis."
    assert out.impact_reasoning == "Previous valid impact analysis."
    assert out.status == EvaluationStatus.ERROR
    assert out.error_message is not None
    assert "Transient LLM outage" in out.error_message


def test_none_structured_output_raises_risk_evaluation_error_and_acronym_matching(
    mock_rag_engine,
):
    analyzer, _, l_chain, _, _ = _make_analyzer(mock_rag_engine)
    l_chain.invoke.return_value = None

    with pytest.raises(RiskEvaluationError, match="empty structured output"):
        analyzer.evaluate_likelihood("Threat N", "Asset N", "MFA", "ctx", "", "")

    assert analyzer._measure_matches("Multi-Factor Authentication", "mfa, firewall")
    assert analyzer._measure_matches("Controllo Integrità", "controllo integrità")
