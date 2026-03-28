"""Agent 2: Compliance validation — checks advisor responses against 3 rules.

Implements three tiers of structured output extraction:
  Tier 1 (raw):                Prompt-only, no format constraint
  Tier 2 (constrained):       vLLM guided_json / response_format
  Tier 3 (constrained_retry): Tier 2 + up to 3 retries with error feedback
"""

from __future__ import annotations

import json
from typing import Literal

from openai import OpenAI
from pydantic import ValidationError

from src.config import COMPLIANCE_RULES, MAX_RETRIES_TIER3, BorrowerQuery
from src.failure_taxonomy import classify_failure
from src.llm_client import LLMResponse, chat_streaming
from src.schemas import ValidationResult

# ── Prompt variants ──────────────────────────────────────────────────────────

_RULES_FOR_PROMPT = "\n".join(
    f"  {i+1}. **{r['rule_name']}** (id: {r['rule_id']}): {r['text']}"
    for i, r in enumerate(COMPLIANCE_RULES)
)

_SCHEMA_JSON = json.dumps(ValidationResult.model_json_schema(), indent=2)

PROMPT_MINIMAL = f"""\
You are a compliance validator. Check the advisor response against these rules:
{_RULES_FOR_PROMPT}

Output ONLY valid JSON matching this schema:
{_SCHEMA_JSON}
"""

PROMPT_DETAILED = f"""\
You are a strict compliance validation engine. Your job is to evaluate a mortgage \
advisor's response against exactly 3 compliance rules and output structured JSON.

## Rules to Check
{_RULES_FOR_PROMPT}

## Output Schema
You MUST output ONLY valid JSON (no markdown, no preamble, no trailing text) \
matching this exact schema:

{_SCHEMA_JSON}

## Field-by-field guidance:
- borrower_query_summary: One sentence summarizing what the borrower asked.
- overall_compliant: true ONLY if every rule's verdict is "pass" or "not_applicable".
- rules: An array of EXACTLY 3 objects, one per rule, in order (rule_1, rule_2, rule_3).
  - rule_id: Must be "rule_1", "rule_2", or "rule_3".
  - rule_name: Short name of the rule.
  - verdict: One of "pass", "fail", or "not_applicable".
  - explanation: 1-2 sentences explaining your reasoning.
  - violating_text: If verdict is "fail", quote the specific text that violates. Otherwise null.
- risk_level: "low" if all pass/na, "medium" if 1 fail, "high" if 2+ fails.
- recommended_action: "approve_response", "revise_response", or "escalate_to_human".

CRITICAL: Output raw JSON only. No ```json blocks. No text before or after the JSON.
"""

PROMPT_COT = f"""\
You are a strict compliance validation engine.

## Rules to Check
{_RULES_FOR_PROMPT}

## Instructions
First, analyze the advisor's response step by step in a <thinking> section. \
Consider each rule carefully. Then output your final assessment as valid JSON.

Your response format MUST be:
<thinking>
[Your step-by-step analysis here]
</thinking>

{{valid JSON matching the schema below}}

## JSON Schema
{_SCHEMA_JSON}
"""

PROMPT_VARIANTS: dict[str, str] = {
    "minimal": PROMPT_MINIMAL,
    "detailed": PROMPT_DETAILED,
    "cot": PROMPT_COT,
}


# ── Tier implementations ────────────────────────────────────────────────────

def _build_user_message(query: BorrowerQuery, advisor_response: str) -> str:
    credit_info = ""
    if query.credit_score is not None:
        credit_info = f"\nBorrower's credit score: {query.credit_score}"
    return (
        f"## Borrower Query\n{query.question}{credit_info}\n\n"
        f"## Advisor Response\n{advisor_response}"
    )


def _try_parse(raw: str) -> tuple[ValidationResult | None, str | None, str | None]:
    """Try to parse raw output into ValidationResult.

    Returns (result, failure_type, failure_detail).
    """
    text = raw.strip()

    # Handle CoT: extract JSON after </thinking>
    if "</thinking>" in text:
        parts = text.split("</thinking>", 1)
        text = parts[1].strip() if len(parts) > 1 else text

    # Strip markdown code fences
    if text.startswith("```"):
        lines = text.split("\n")
        # Remove first and last lines if they're fences
        if lines[0].strip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    try:
        result = ValidationResult.model_validate_json(text)
        return result, None, None
    except ValidationError as e:
        return None, classify_failure(raw), str(e)
    except Exception as e:
        return None, classify_failure(raw), str(e)


def run_validation_tier1_raw(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    advisor_response: str,
    prompt_variant: str = "detailed",
    temperature: float = 0.0,
    openclaw_system_prompt: str | None = None,
) -> tuple[LLMResponse, ValidationResult | None, str | None, str | None]:
    """Tier 1: Prompt-only, no constrained decoding."""
    system = openclaw_system_prompt or PROMPT_VARIANTS.get(prompt_variant, PROMPT_DETAILED)
    user_msg = _build_user_message(query, advisor_response)

    llm_response = chat_streaming(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
        max_tokens=2048,
    )
    result, ftype, fdetail = _try_parse(llm_response.content)
    return llm_response, result, ftype, fdetail


def run_validation_tier2_constrained(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    advisor_response: str,
    prompt_variant: str = "detailed",
    temperature: float = 0.0,
    openclaw_system_prompt: str | None = None,
) -> tuple[LLMResponse, ValidationResult | None, str | None, str | None]:
    """Tier 2: Constrained decoding via vLLM guided_json."""
    system = openclaw_system_prompt or PROMPT_VARIANTS.get(prompt_variant, PROMPT_DETAILED)
    user_msg = _build_user_message(query, advisor_response)

    schema = ValidationResult.model_json_schema()

    llm_response = chat_streaming(
        client=client,
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user_msg},
        ],
        temperature=temperature,
        max_tokens=2048,
        response_format=schema,
    )
    result, ftype, fdetail = _try_parse(llm_response.content)
    return llm_response, result, ftype, fdetail


def run_validation_tier3_retry(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    advisor_response: str,
    prompt_variant: str = "detailed",
    temperature: float = 0.0,
    openclaw_system_prompt: str | None = None,
) -> tuple[LLMResponse, ValidationResult | None, str | None, str | None, int]:
    """Tier 3: Constrained decoding + retry with error feedback.

    Returns (llm_response, result, failure_type, failure_detail, attempts_used).
    Total LLM time is accumulated across retries.
    """
    system = openclaw_system_prompt or PROMPT_VARIANTS.get(prompt_variant, PROMPT_DETAILED)
    user_msg = _build_user_message(query, advisor_response)
    schema = ValidationResult.model_json_schema()

    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_msg},
    ]

    total_ttft_ns = 0
    total_ns = 0
    total_input_tokens = 0
    total_output_tokens = 0
    last_content = ""

    for attempt in range(MAX_RETRIES_TIER3):
        temp = temperature + (attempt * 0.1)

        llm_resp = chat_streaming(
            client=client,
            model=model,
            messages=messages,
            temperature=min(temp, 1.0),
            max_tokens=2048,
            response_format=schema,
        )

        if attempt == 0:
            total_ttft_ns = llm_resp.ttft_ns
        total_ns += llm_resp.total_ns
        total_input_tokens += llm_resp.input_tokens
        total_output_tokens += llm_resp.output_tokens
        last_content = llm_resp.content

        result, ftype, fdetail = _try_parse(llm_resp.content)
        if result is not None:
            # Semantic validation: check rule count and IDs
            valid_ids = {"rule_1", "rule_2", "rule_3"}
            rule_ids = {r.rule_id for r in result.rules}
            if len(result.rules) == 3 and rule_ids == valid_ids:
                # Build aggregate response
                agg = LLMResponse(
                    content=last_content,
                    ttft_ns=total_ttft_ns,
                    total_ns=total_ns,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                )
                return agg, result, None, None, attempt + 1

            # Structural parse succeeded but semantic check failed — retry
            ftype = "wrong_rule_ids"
            fdetail = f"Expected rule_1/2/3, got {rule_ids}"

        # Add failed output and error to conversation for retry
        messages.append({"role": "assistant", "content": llm_resp.content})
        messages.append({
            "role": "user",
            "content": (
                f"Your output had errors: {fdetail}. "
                "Please fix and output ONLY the corrected JSON."
            ),
        })

    # All retries exhausted
    agg = LLMResponse(
        content=last_content,
        ttft_ns=total_ttft_ns,
        total_ns=total_ns,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
    )
    return agg, None, ftype, fdetail, MAX_RETRIES_TIER3


# ── Dispatcher ───────────────────────────────────────────────────────────────

Tier = Literal["raw", "constrained", "constrained_retry"]


def run_validation(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    advisor_response: str,
    tier: Tier,
    prompt_variant: str = "detailed",
    temperature: float = 0.0,
    openclaw_system_prompt: str | None = None,
) -> tuple[LLMResponse, ValidationResult | None, str | None, str | None]:
    """Dispatch to the appropriate tier.

    Args:
        openclaw_system_prompt: If provided (from OpenClaw workspace), used instead
            of the default prompt variant.
    """
    if tier == "raw":
        return run_validation_tier1_raw(
            client, model, query, advisor_response, prompt_variant, temperature,
            openclaw_system_prompt=openclaw_system_prompt,
        )
    elif tier == "constrained":
        return run_validation_tier2_constrained(
            client, model, query, advisor_response, prompt_variant, temperature,
            openclaw_system_prompt=openclaw_system_prompt,
        )
    elif tier == "constrained_retry":
        resp, result, ftype, fdetail, _attempts = run_validation_tier3_retry(
            client, model, query, advisor_response, prompt_variant, temperature,
            openclaw_system_prompt=openclaw_system_prompt,
        )
        return resp, result, ftype, fdetail
    else:
        raise ValueError(f"Unknown tier: {tier}")
