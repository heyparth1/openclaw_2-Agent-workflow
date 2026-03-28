"""Two-agent orchestration pipeline with full timing instrumentation.

Supports two modes:
  1. OpenClaw mode: agents are loaded from OpenClaw workspace configs, routing
     is validated against openclaw.json, and prompts come from AGENTS.md/SOUL.md.
  2. Direct mode (legacy): agents use hardcoded prompts, no OpenClaw dependency.

When USE_MOCK=1, the pipeline uses mock LLM responses for GPU-free demonstration.
"""

from __future__ import annotations

import os
import time
from typing import Literal

from openai import OpenAI

from src.borrower_agent import run_borrower_agent
from src.config import BorrowerQuery
from src.ground_truth import score_semantic_accuracy
from src.llm_client import LLMResponse
from src.schemas import AgentTiming, PipelineRun, ValidationResult
from src.validation_agent import run_validation

# OpenClaw integration — imported at module level for availability
from src.openclaw_runtime import (
    OpenClawConfig,
    OpenClawPipeline,
    load_openclaw_config,
)

# Global OpenClaw pipeline instance (initialized lazily)
_openclaw_pipeline: OpenClawPipeline | None = None


def get_openclaw_pipeline() -> OpenClawPipeline:
    """Get or create the global OpenClaw pipeline instance."""
    global _openclaw_pipeline
    if _openclaw_pipeline is None:
        config = load_openclaw_config()
        _openclaw_pipeline = OpenClawPipeline(config)
    return _openclaw_pipeline


def _to_agent_timing(resp: LLMResponse) -> AgentTiming:
    return AgentTiming(
        ttft_ms=resp.ttft_ms,
        decode_ms=resp.decode_ms,
        total_ms=resp.total_ms,
        input_tokens=resp.input_tokens,
        output_tokens=resp.output_tokens,
        tokens_per_sec=resp.tokens_per_sec,
    )


def _use_mock() -> bool:
    """Check if mock mode is enabled (no GPU/vLLM available)."""
    return os.getenv("USE_MOCK", "0").strip().lower() in ("1", "true", "yes")


def run_pipeline(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    tier: Literal["raw", "constrained", "constrained_retry"],
    run_id: int = 0,
    prompt_variant: str = "detailed",
    temperature: float = 0.0,
    use_openclaw: bool = True,
) -> PipelineRun:
    """Execute the full two-agent pipeline once.

    1. Load agent configs from OpenClaw workspaces (if use_openclaw=True)
    2. Validate agent-to-agent routing via OpenClaw config
    3. Agent 1 (Borrower Advisor) generates a response
    4. Agent 2 (Compliance Validator) validates it
    5. Ground-truth checker scores semantic accuracy

    All timing is captured via time.perf_counter_ns().
    """
    e2e_start = time.perf_counter_ns()

    # ── OpenClaw: load workspace prompts and validate routing ──────────
    borrower_prompt: str | None = None
    validator_prompt: str | None = None

    if use_openclaw:
        oc = get_openclaw_pipeline()

        # Validate that borrower -> validator route is allowed
        oc.validate_route("borrower-advisor", "compliance-validator")

        # Load workspace-derived system prompts
        borrower_agent = oc.get_agent("borrower-advisor", model_override=model)
        validator_agent = oc.get_agent("compliance-validator", model_override=model)

        borrower_prompt = borrower_agent.system_prompt
        validator_prompt = validator_agent.system_prompt

    # ── Mock mode: use canned responses instead of real LLM ───────────
    if _use_mock():
        from src.mock_llm import mock_borrower_response, mock_validation_response

        agent1_resp = mock_borrower_response(query)

        agent1_end = time.perf_counter_ns()
        agent2_start = time.perf_counter_ns()

        agent2_resp, validation_result = mock_validation_response(query, agent1_resp.content, tier)

        e2e_end = time.perf_counter_ns()

        inter_agent_ns = agent2_start - agent1_end
        total_e2e_ns = e2e_end - e2e_start

        semantic_accurate, _mismatches = score_semantic_accuracy(
            validation_result, agent1_resp.content, query.credit_score
        )

        return PipelineRun(
            run_id=run_id,
            query=query.question,
            credit_score=query.credit_score,
            model=model,
            tier=tier,
            prompt_variant=prompt_variant,
            agent1_timing=_to_agent_timing(agent1_resp),
            agent2_timing=_to_agent_timing(agent2_resp),
            inter_agent_overhead_ms=inter_agent_ns / 1_000_000,
            total_e2e_ms=total_e2e_ns / 1_000_000,
            validation_result=validation_result.model_dump(mode="json"),
            structured_output_valid=True,
            semantic_accuracy=semantic_accurate,
            failure_type=None,
            failure_detail=None,
            raw_agent1_output=agent1_resp.content,
            raw_agent2_output=agent2_resp.content,
        )

    # ── Agent 1: Borrower Advisor ────────────────────────────────────────
    agent1_resp = run_borrower_agent(
        client, model, query, temperature,
        openclaw_system_prompt=borrower_prompt,
    )

    agent1_end = time.perf_counter_ns()

    # ── Inter-agent overhead (serialization, prompt construction) ────────
    agent2_start = time.perf_counter_ns()

    # ── Agent 2: Compliance Validator ────────────────────────────────────
    agent2_resp, validation_result, failure_type, failure_detail = run_validation(
        client=client,
        model=model,
        query=query,
        advisor_response=agent1_resp.content,
        tier=tier,
        prompt_variant=prompt_variant,
        temperature=temperature,
        openclaw_system_prompt=validator_prompt,
    )

    e2e_end = time.perf_counter_ns()

    # ── Compute inter-agent overhead ─────────────────────────────────────
    inter_agent_ns = agent2_start - agent1_end
    total_e2e_ns = e2e_end - e2e_start

    # ── Semantic accuracy check ──────────────────────────────────────────
    semantic_accurate: bool | None = None
    if validation_result is not None:
        semantic_accurate, _mismatches = score_semantic_accuracy(
            validation_result, agent1_resp.content, query.credit_score
        )

    # ── Build result ─────────────────────────────────────────────────────
    return PipelineRun(
        run_id=run_id,
        query=query.question,
        credit_score=query.credit_score,
        model=model,
        tier=tier,
        prompt_variant=prompt_variant,
        agent1_timing=_to_agent_timing(agent1_resp),
        agent2_timing=_to_agent_timing(agent2_resp),
        inter_agent_overhead_ms=inter_agent_ns / 1_000_000,
        total_e2e_ms=total_e2e_ns / 1_000_000,
        validation_result=validation_result.model_dump(mode="json") if validation_result else None,
        structured_output_valid=validation_result is not None,
        semantic_accuracy=semantic_accurate,
        failure_type=failure_type,
        failure_detail=failure_detail,
        raw_agent1_output=agent1_resp.content,
        raw_agent2_output=agent2_resp.content,
    )
