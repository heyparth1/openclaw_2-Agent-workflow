"""Pydantic models for the entire pipeline: inputs, validation output, and benchmark data."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ── Validation output schema (what Agent 2 must produce) ─────────────────────

class RuleVerdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    NOT_APPLICABLE = "not_applicable"


class RuleResult(BaseModel):
    """Result of checking a single compliance rule."""

    rule_id: str = Field(..., description="Rule identifier: rule_1, rule_2, or rule_3")
    rule_name: str = Field(..., description="Short human-readable rule name")
    verdict: RuleVerdict = Field(..., description="Whether the response passes this rule")
    explanation: str = Field(
        ..., description="1-2 sentence explanation of why this verdict was assigned"
    )
    violating_text: str | None = Field(
        None,
        description="The specific text from the response that violates the rule, if applicable",
    )


class ValidationResult(BaseModel):
    """Complete structured output from the Validation Agent."""

    borrower_query_summary: str = Field(
        ..., description="One-sentence summary of what the borrower asked"
    )
    overall_compliant: bool = Field(
        ..., description="True only if ALL rules pass or are not_applicable"
    )
    rules: list[RuleResult] = Field(
        ..., min_length=3, max_length=3, description="Exactly 3 rule results"
    )
    risk_level: Literal["low", "medium", "high"] = Field(
        ...,
        description="Overall risk: low=all pass, medium=1 fail, high=2+ fails",
    )
    recommended_action: Literal[
        "approve_response", "revise_response", "escalate_to_human"
    ] = Field(
        ...,
        description="What should happen next based on compliance assessment",
    )


# ── Benchmark data schemas ───────────────────────────────────────────────────

class AgentTiming(BaseModel):
    """Timing breakdown for a single agent call."""

    ttft_ms: float = Field(..., description="Time to first token in milliseconds")
    decode_ms: float = Field(..., description="Total decode time in milliseconds")
    total_ms: float = Field(..., description="Total wall-clock time for this agent call")
    input_tokens: int = Field(..., description="Number of input (prompt) tokens")
    output_tokens: int = Field(..., description="Number of output (completion) tokens")
    tokens_per_sec: float = Field(..., description="Output tokens / decode_seconds")


class PipelineRun(BaseModel):
    """Timing and result data for one complete two-agent pipeline run."""

    run_id: int
    query: str
    credit_score: int | None
    model: str
    tier: Literal["raw", "constrained", "constrained_retry"]
    prompt_variant: str = "detailed"
    agent1_timing: AgentTiming
    agent2_timing: AgentTiming
    inter_agent_overhead_ms: float
    total_e2e_ms: float
    validation_result: dict | None = None  # Serialized ValidationResult or None
    structured_output_valid: bool
    semantic_accuracy: bool | None = None  # None if structural parse failed
    failure_type: str | None = None
    failure_detail: str | None = None
    raw_agent1_output: str
    raw_agent2_output: str
