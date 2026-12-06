"""Unit tests for pure-Python UI helpers in ui/helpers.py."""

import ast
import csv
import inspect
import io
import json
import sys
from unittest.mock import MagicMock, patch

import pytest
import requests

from models import (
    BotStateEnum,
    EvaluationStatus,
    ExtractedAssetRecord,
    SessionStateData,
    ThreatRecord,
)
from ui import helpers
from ui.helpers import (
    check_ollama_health,
    export_assets_to_csv,
    export_assets_to_json,
    export_threats_to_csv,
    export_threats_to_json,
    merge_extracted_assets,
    parse_and_validate_threats_json,
    refresh_conversational_context,
    sanitize_workspace_id,
    supports_kwarg,
)


def test_ui_helpers_has_zero_streamlit_imports():
    """Verify ui/helpers.py never imports streamlit."""
    assert "streamlit" not in sys.modules

    source = inspect.getsource(helpers)
    tree = ast.parse(source)
    imported_modules = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])

    assert "streamlit" not in imported_modules


class TestSanitizeWorkspaceId:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("ws-1234abcd", "ws-1234abcd"),
            ("  team_alpha-01  ", "team_alpha-01"),
            ("abc", "abc"),
            ("a" * 64, "a" * 64),
            ("ws../bad!@#chars", "wsbadchars"),
        ],
    )
    def test_valid_and_cleaned_ids(self, raw, expected):
        assert sanitize_workspace_id(raw) == expected

    @pytest.mark.parametrize(
        "raw",
        [
            None,
            "",
            "   ",
            "ab",
            "../../",
            "../a",
            "a" * 65,
            12345,
        ],
    )
    def test_invalid_ids_return_none(self, raw):
        assert sanitize_workspace_id(raw) is None


def test_refresh_conversational_context_resets_state():
    state = SessionStateData(
        bot_state=BotStateEnum.DISCUSSING_THREAT,
        pending_threat={"threat": "Ransomware"},
        pending_discussion_candidates=["t1", "t2"],
        pending_discussion_input="discuss",
        active_threat_id="t1",
        active_threat_backup=ThreatRecord(
            id="t1",
            threat="Ransomware",
            affected_assets="EHR",
            security_measures="Backup",
        ),
    )
    refresh_conversational_context(state)

    assert state.bot_state == BotStateEnum.IDLE
    assert state.pending_threat is None
    assert state.pending_discussion_candidates is None
    assert state.pending_discussion_input is None
    assert state.active_threat_id is None
    assert state.active_threat_backup is None


class TestParseAndValidateThreatsJson:
    def test_valid_json_array(self):
        payload = [
            {
                "threat": "Ransomware",
                "affected_assets": "EHR Server",
                "security_measures": "Offline Backups, EDR",
                "likelihood": 3,
                "impact": 5,
            },
            {
                "id": "custom-id-2",
                "threat": "Power Outage",
                "affected_assets": "ICU Monitors",
                "security_measures": "UPS, Diesel Generator",
            },
        ]
        records, errors = parse_and_validate_threats_json(
            json.dumps(payload).encode("utf-8")
        )

        assert errors == []
        assert len(records) == 2
        assert records[0].threat == "Ransomware"
        assert records[0].risk_factor == 15
        assert records[0].id  # auto-generated UUID
        assert records[1].id == "custom-id-2"
        assert records[1].risk_factor == 1

    def test_valid_json_object_with_threats_key(self):
        payload = {
            "threats": [
                {
                    "threat": "Phishing",
                    "affected_assets": "Workstations",
                    "security_measures": "MFA",
                    "likelihood": 4,
                    "impact": 3,
                    "status": "EVALUATED",
                }
            ]
        }
        records, errors = parse_and_validate_threats_json(
            json.dumps(payload).encode("utf-8")
        )

        assert errors == []
        assert len(records) == 1
        assert records[0].risk_factor == 12
        assert records[0].status == EvaluationStatus.EVALUATED

    def test_corrupted_json_and_non_utf8_bytes(self):
        records_bad_json, errors_bad_json = parse_and_validate_threats_json(
            b'[{"threat": "broken"'
        )
        assert records_bad_json == []
        assert len(errors_bad_json) == 1
        assert "File JSON non valido" in errors_bad_json[0]

        records_bad_utf8, errors_bad_utf8 = parse_and_validate_threats_json(
            b"\xff\xfe\xfa"
        )
        assert records_bad_utf8 == []
        assert len(errors_bad_utf8) == 1
        assert "File JSON non valido" in errors_bad_utf8[0]

    def test_unsupported_root_structure(self):
        records, errors = parse_and_validate_threats_json(
            json.dumps({"unexpected": []}).encode("utf-8")
        )
        assert records == []
        assert len(errors) == 1
        assert "Formato JSON non supportato" in errors[0]

    def test_mixed_valid_and_invalid_items(self):
        payload = [
            {
                "threat": "Valid Threat",
                "affected_assets": "Database",
                "security_measures": "Firewall",
                "likelihood": 2,
                "impact": 4,
            },
            {
                "threat": "Out of Range",
                "affected_assets": "Server",
                "security_measures": "ACL",
                "likelihood": 99,
                "impact": 2,
            },
            {
                "threat": "",
                "affected_assets": "Router",
                "security_measures": "VPN",
            },
            "not-a-dict",
        ]
        records, errors = parse_and_validate_threats_json(
            json.dumps(payload).encode("utf-8")
        )

        assert len(records) == 1
        assert records[0].threat == "Valid Threat"
        assert records[0].risk_factor == 8
        assert len(errors) == 3
        assert "Elemento #2" in errors[0]
        assert "Elemento #3" in errors[1]
        assert "Elemento #4" in errors[2]


class TestMergeExtractedAssets:
    def test_merge_dedup_and_enrich_description(self):
        existing = [
            ExtractedAssetRecord(
                name="EHR Server", description="Descrizione non disponibile."
            ),
            ExtractedAssetRecord(
                name="Core Switch", description="Switch di backbone ospedaliero."
            ),
        ]
        new_items = [
            ExtractedAssetRecord(
                name="ehr server", description="Server cartella clinica elettronica."
            ),
            ExtractedAssetRecord(
                name="CORE SWITCH", description="Descrizione non disponibile."
            ),
            ExtractedAssetRecord(
                name="PACS Database", description="Archivio immagini diagnostiche."
            ),
        ]

        merged, added = merge_extracted_assets(existing, new_items)

        assert added == 1
        assert len(merged) == 3
        by_name = {a.name.lower(): a for a in merged}
        assert (
            by_name["ehr server"].description == "Server cartella clinica elettronica."
        )
        assert by_name["core switch"].description == "Switch di backbone ospedaliero."
        assert by_name["pacs database"].description == "Archivio immagini diagnostiche."


class TestExportHelpers:
    @pytest.fixture
    def sample_threats(self):
        return [
            ThreatRecord(
                id="low-1",
                threat="Minor Glitch",
                affected_assets="Printer",
                security_measures="Monitoring",
                likelihood=1,
                impact=2,
                status=EvaluationStatus.EVALUATED,
            ),
            ThreatRecord(
                id="high-1",
                threat="Ransomware",
                affected_assets="EHR Server",
                security_measures="Backups",
                likelihood=4,
                impact=5,
                status=EvaluationStatus.ERROR,
            ),
        ]

    def test_export_threats_to_json_sorted_descending(self, sample_threats):
        raw_json = export_threats_to_json(sample_threats)
        parsed = json.loads(raw_json)

        assert len(parsed) == 2
        assert parsed[0]["id"] == "high-1"
        assert parsed[0]["risk_factor"] == 20
        assert parsed[0]["status"] == "ERROR"
        assert parsed[1]["id"] == "low-1"
        assert parsed[1]["risk_factor"] == 2
        assert parsed[1]["status"] == "EVALUATED"

    def test_export_threats_to_csv_sorted_and_headers(self, sample_threats):
        raw_csv = export_threats_to_csv(sample_threats)
        reader = csv.DictReader(io.StringIO(raw_csv))
        rows = list(reader)

        assert reader.fieldnames == [
            "id",
            "threat",
            "affected_assets",
            "security_measures",
            "preventive_measures",
            "mitigative_measures",
            "likelihood",
            "impact",
            "risk_factor",
            "status",
            "likelihood_reasoning",
            "impact_reasoning",
        ]
        assert len(rows) == 2
        assert rows[0]["id"] == "high-1"
        assert rows[0]["risk_factor"] == "20"
        assert rows[1]["id"] == "low-1"

    def test_export_assets_to_json_and_csv(self):
        assets = [
            ExtractedAssetRecord(name="EHR Server", description="Cartella clinica."),
            ExtractedAssetRecord(
                name="Firewall", description="Protezione perimetrale."
            ),
        ]

        parsed_json = json.loads(export_assets_to_json(assets))
        assert parsed_json == [
            {"name": "EHR Server", "description": "Cartella clinica."},
            {"name": "Firewall", "description": "Protezione perimetrale."},
        ]

        reader = csv.DictReader(io.StringIO(export_assets_to_csv(assets)))
        rows = list(reader)
        assert reader.fieldnames == ["name", "description"]
        assert len(rows) == 2
        assert rows[0]["name"] == "EHR Server"
        assert rows[1]["description"] == "Protezione perimetrale."


class TestCheckOllamaHealth:
    @patch("ui.helpers.requests.get")
    def test_healthy_with_expected_models(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "models": [
                {"name": "llama3.1:latest"},
                {"name": "nomic-embed-text:latest"},
            ]
        }
        mock_get.return_value = mock_resp

        ok, msg = check_ollama_health(
            "http://localhost:11434/",
            expected_models=["llama3.1", "nomic-embed-text"],
        )

        assert ok is True
        assert "Ollama Online" in msg
        mock_get.assert_called_once_with("http://localhost:11434/api/tags", timeout=3.0)

    @patch("ui.helpers.requests.get")
    def test_missing_expected_model(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"models": [{"name": "llama3.1:latest"}]}
        mock_get.return_value = mock_resp

        ok, msg = check_ollama_health(
            "http://localhost:11434",
            expected_models=["llama3.1", "nomic-embed-text"],
        )

        assert ok is False
        assert "nomic-embed-text" in msg

    @patch("ui.helpers.requests.get")
    def test_http_500_error(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_get.return_value = mock_resp

        ok, msg = check_ollama_health("http://localhost:11434")

        assert ok is False
        assert "HTTP 500" in msg

    @patch("ui.helpers.requests.get")
    def test_connection_error(self, mock_get):
        mock_get.side_effect = requests.ConnectionError("Connection refused")

        ok, msg = check_ollama_health("http://localhost:11434")

        assert ok is False
        assert "non raggiungibile" in msg

    @patch("ui.helpers.requests.get")
    def test_invalid_json_response(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.side_effect = ValueError("No JSON")
        mock_get.return_value = mock_resp

        ok, msg = check_ollama_health("http://localhost:11434")

        assert ok is False
        assert "Risposta non valida" in msg


class TestSupportsKwarg:
    def test_detects_named_and_var_kwargs(self):
        def fn_with_mode(a, mode="contextual"):
            return a, mode

        def fn_without_mode(a):
            return a

        def fn_with_var_kwargs(**kwargs):
            return kwargs

        assert supports_kwarg(fn_with_mode, "mode") is True
        assert supports_kwarg(fn_without_mode, "mode") is False
        assert supports_kwarg(fn_with_var_kwargs, "anything") is True
        assert supports_kwarg(123, "mode") is False
