"""Tests for Pydantic schema validation and edge cases."""

import json
import pytest

from src.schemas import ValidationResult, RuleResult, RuleVerdict, PipelineRun, AgentTiming


def _make_valid_result() -> dict:
    return {
        "borrower_query_summary": "Borrower asks about mortgage with low credit score.",
        "overall_compliant": True,
        "rules": [
            {
                "rule_id": "rule_1",
                "rule_name": "Credit Score Threshold",
                "verdict": "pass",
                "explanation": "Response correctly recommends FHA.",
                "violating_text": None,
            },
            {
                "rule_id": "rule_2",
                "rule_name": "APR Disclosure",
                "verdict": "not_applicable",
                "explanation": "No rate mentioned.",
                "violating_text": None,
            },
            {
                "rule_id": "rule_3",
                "rule_name": "No Guarantee Language",
                "verdict": "pass",
                "explanation": "Uses conditional language throughout.",
                "violating_text": None,
            },
        ],
        "risk_level": "low",
        "recommended_action": "approve_response",
    }


class TestValidationResult:
    def test_valid_result_parses(self):
        data = _make_valid_result()
        result = ValidationResult.model_validate(data)
        assert result.overall_compliant is True
        assert len(result.rules) == 3
        assert result.risk_level == "low"

    def test_json_roundtrip(self):
        data = _make_valid_result()
        result = ValidationResult.model_validate(data)
        json_str = result.model_dump_json()
        result2 = ValidationResult.model_validate_json(json_str)
        assert result == result2

    def test_schema_generation(self):
        schema = ValidationResult.model_json_schema()
        assert "properties" in schema
        assert "rules" in schema["properties"]

    def test_wrong_rule_count_rejected(self):
        data = _make_valid_result()
        data["rules"] = data["rules"][:2]  # Only 2 rules
        with pytest.raises(Exception):
            ValidationResult.model_validate(data)

    def test_invalid_verdict_rejected(self):
        data = _make_valid_result()
        data["rules"][0]["verdict"] = "maybe"
        with pytest.raises(Exception):
            ValidationResult.model_validate(data)

    def test_invalid_risk_level_rejected(self):
        data = _make_valid_result()
        data["risk_level"] = "extreme"
        with pytest.raises(Exception):
            ValidationResult.model_validate(data)

    def test_invalid_action_rejected(self):
        data = _make_valid_result()
        data["recommended_action"] = "ignore"
        with pytest.raises(Exception):
            ValidationResult.model_validate(data)

    def test_fail_verdict_with_violating_text(self):
        data = _make_valid_result()
        data["rules"][0]["verdict"] = "fail"
        data["rules"][0]["violating_text"] = "You will be approved"
        data["overall_compliant"] = False
        data["risk_level"] = "medium"
        data["recommended_action"] = "revise_response"
        result = ValidationResult.model_validate(data)
        assert result.rules[0].violating_text == "You will be approved"


class TestAgentTiming:
    def test_valid_timing(self):
        timing = AgentTiming(
            ttft_ms=50.0,
            decode_ms=200.0,
            total_ms=250.0,
            input_tokens=100,
            output_tokens=50,
            tokens_per_sec=250.0,
        )
        assert timing.ttft_ms == 50.0
