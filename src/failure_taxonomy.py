"""Classify structured output failures into one of 11 categories."""

from __future__ import annotations

import json


def classify_failure(raw_output: str) -> str:
    """Classify a raw model output into a failure category.

    Categories:
        json_syntax_error   — Not valid JSON at all
        markdown_wrapping   — JSON wrapped in ```json``` code blocks
        preamble_text       — Natural language before the JSON
        trailing_text       — Extra text after closing brace
        schema_violation    — Valid JSON but fails Pydantic validation
        wrong_rule_count    — rules array != 3 items
        hallucinated_field  — Extra fields not in schema
        wrong_enum_value    — verdict/risk_level not in allowed set
        truncation          — JSON cut off mid-generation
        empty_response      — Empty string or whitespace
        semantic_error      — Valid schema but objectively wrong verdicts
    """
    text = raw_output.strip()

    if not text:
        return "empty_response"

    # Check for markdown wrapping
    if text.startswith("```"):
        return "markdown_wrapping"

    # Check for preamble (text before JSON)
    if not text.startswith("{") and not text.startswith("["):
        # Could be preamble or pure non-JSON
        brace_pos = text.find("{")
        if brace_pos > 0:
            return "preamble_text"
        return "json_syntax_error"

    # Check for trailing text
    # Find last } and see if there's text after it
    last_brace = text.rfind("}")
    if last_brace >= 0 and last_brace < len(text) - 1:
        trailing = text[last_brace + 1 :].strip()
        if trailing:
            return "trailing_text"

    # Try to parse as JSON
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        # Check if it looks truncated
        if text.count("{") > text.count("}"):
            return "truncation"
        return "json_syntax_error"

    if not isinstance(data, dict):
        return "json_syntax_error"

    # Check for hallucinated fields
    expected_fields = {
        "borrower_query_summary",
        "overall_compliant",
        "rules",
        "risk_level",
        "recommended_action",
    }
    actual_fields = set(data.keys())
    extra_fields = actual_fields - expected_fields
    if extra_fields:
        return "hallucinated_field"

    # Check rules count
    rules = data.get("rules", [])
    if not isinstance(rules, list) or len(rules) != 3:
        return "wrong_rule_count"

    # Check enum values
    valid_verdicts = {"pass", "fail", "not_applicable"}
    valid_risk = {"low", "medium", "high"}
    valid_actions = {"approve_response", "revise_response", "escalate_to_human"}

    risk = data.get("risk_level", "")
    if risk not in valid_risk:
        return "wrong_enum_value"

    action = data.get("recommended_action", "")
    if action not in valid_actions:
        return "wrong_enum_value"

    for rule in rules:
        if isinstance(rule, dict):
            verdict = rule.get("verdict", "")
            if verdict not in valid_verdicts:
                return "wrong_enum_value"

    # If we got here, it's valid JSON with correct structure but Pydantic
    # still rejected it — likely a type mismatch or missing required field
    return "schema_violation"
