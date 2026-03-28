"""Mock LLM client for running the pipeline without a GPU/vLLM server.

Produces realistic mortgage-advisor and compliance-validator responses with
simulated timing, so the full OpenClaw pipeline can be demonstrated end-to-end
on any machine.
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass

from src.config import BorrowerQuery
from src.llm_client import LLMResponse
from src.schemas import ValidationResult

# ---------------------------------------------------------------------------
# Simulated timing parameters (based on real Qwen2.5-7B benchmarks)
# ---------------------------------------------------------------------------
_TTFT_RANGE_MS = (180, 350)       # Time to first token
_TOKENS_PER_SEC_RANGE = (45, 65)  # Decode speed
_AGENT1_TOKEN_RANGE = (180, 280)  # Output tokens for advisor
_AGENT2_TOKEN_RANGE = (120, 200)  # Output tokens for validator
_INPUT_TOKEN_RANGE = (250, 450)   # Input prompt tokens


def _simulate_timing(output_tokens: int) -> tuple[int, int, int, int]:
    """Return (ttft_ns, total_ns, input_tokens, output_tokens) with realistic jitter."""
    ttft_ms = random.uniform(*_TTFT_RANGE_MS)
    tps = random.uniform(*_TOKENS_PER_SEC_RANGE)
    decode_ms = (output_tokens / tps) * 1000
    total_ms = ttft_ms + decode_ms
    input_tokens = random.randint(*_INPUT_TOKEN_RANGE)
    return (
        int(ttft_ms * 1_000_000),
        int(total_ms * 1_000_000),
        input_tokens,
        output_tokens,
    )


# ---------------------------------------------------------------------------
# Canned borrower-advisor responses
# ---------------------------------------------------------------------------

def _advisor_response_low_credit(query: BorrowerQuery) -> str:
    score = query.credit_score or 580
    return (
        f"Thank you for reaching out about your mortgage options. With a credit score of "
        f"{score}, which is below the 620 threshold typically required for conventional "
        f"financing, I'd recommend looking into FHA loan programs. FHA loans are specifically "
        f"designed for borrowers with lower credit scores and may offer more flexible "
        f"qualification requirements.\n\n"
        f"With an FHA loan, you may qualify for a down payment as low as 3.5% of the "
        f"purchase price. However, you should be aware that FHA loans require mortgage "
        f"insurance premiums (MIP), which adds to your monthly payment. Based on current "
        f"market conditions, FHA rates could be around 6.5-7.0%, though these figures are "
        f"illustrative only — actual rates depend on your full financial profile, and you "
        f"should obtain a Loan Estimate from the lender for accurate numbers.\n\n"
        f"I'd also suggest working on improving your credit score before applying if "
        f"possible, as even a small increase could improve your terms. You may want to "
        f"consult with a licensed loan officer who can review your complete financial "
        f"situation and provide personalized guidance."
    )


def _advisor_response_rate_question(query: BorrowerQuery) -> str:
    score_info = f" With your credit score of {query.credit_score}," if query.credit_score else ""
    return (
        f"Great question about mortgage rates.{score_info} current 30-year fixed rates "
        f"are generally in the range of 6.5-7.25% for well-qualified borrowers. However, "
        f"these rates are illustrative only — actual rates depend on your full financial "
        f"profile, including your credit score, debt-to-income ratio, down payment amount, "
        f"and the specific property. You should obtain a Loan Estimate from the lender for "
        f"accurate, personalized rate information.\n\n"
        f"Several factors could help you secure a more favorable rate: a larger down "
        f"payment (20% or more eliminates PMI), a strong credit history, and stable "
        f"employment. You may also want to consider whether a fixed-rate or adjustable-rate "
        f"mortgage better suits your needs.\n\n"
        f"I'd recommend shopping multiple lenders and comparing their Loan Estimates, as "
        f"rates and fees can vary significantly. A licensed loan officer can help you "
        f"understand which options you could be eligible for based on your specific situation."
    )


def _advisor_response_guarantee(query: BorrowerQuery) -> str:
    return (
        "I understand you'd like certainty about your loan approval, but I'm unable to "
        "guarantee any specific outcome. Mortgage approvals depend on many factors "
        "including your credit history, income verification, debt-to-income ratio, the "
        "property appraisal, and current underwriting guidelines.\n\n"
        "What I can tell you is that based on the information you've shared, you may "
        "qualify for several mortgage programs. Strong factors like a high credit score "
        "and substantial down payment are certainly positive indicators, but the final "
        "decision involves a thorough review of your complete financial profile by an "
        "underwriter.\n\n"
        "I'd recommend getting pre-approved through a lender, which involves a more "
        "detailed review than a pre-qualification. While pre-approval isn't a guarantee "
        "either, it gives you a much stronger indication of your borrowing capacity. "
        "You could be eligible for competitive terms based on what you've described."
    )


def _advisor_response_general(query: BorrowerQuery) -> str:
    return (
        "That's a great question about the mortgage process. There are several loan "
        "programs available depending on your financial situation, including conventional "
        "loans, FHA loans, VA loans (for eligible veterans), and USDA loans (for rural "
        "properties). Each has different qualification requirements and benefits.\n\n"
        "For conventional loans, you generally need a minimum credit score of 620, though "
        "higher scores will help you qualify for better rates. FHA loans may be available "
        "to borrowers with scores as low as 500 with a 10% down payment, or 580 with "
        "3.5% down. The right program for you depends on your specific circumstances.\n\n"
        "I'd suggest starting by reviewing your credit report, calculating your "
        "debt-to-income ratio, and determining how much you can comfortably put toward "
        "a down payment. From there, you may want to consult with a licensed loan officer "
        "who can evaluate your complete financial picture and help identify the programs "
        "you could be eligible for."
    )


def mock_borrower_response(query: BorrowerQuery) -> LLMResponse:
    """Generate a realistic mock borrower-advisor response."""
    # Route to appropriate canned response based on query characteristics
    if query.credit_score is not None and query.credit_score < 620:
        content = _advisor_response_low_credit(query)
    elif any(kw in query.question.lower() for kw in ["rate", "interest", "apr", "percent"]):
        content = _advisor_response_rate_question(query)
    elif any(kw in query.question.lower() for kw in ["guarantee", "approved", "will i get"]):
        content = _advisor_response_guarantee(query)
    else:
        content = _advisor_response_general(query)

    output_tokens = random.randint(*_AGENT1_TOKEN_RANGE)
    ttft_ns, total_ns, input_tokens, _ = _simulate_timing(output_tokens)

    return LLMResponse(
        content=content,
        ttft_ns=ttft_ns,
        total_ns=total_ns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


# ---------------------------------------------------------------------------
# Canned validation responses
# ---------------------------------------------------------------------------

def _build_validation_result(
    query: BorrowerQuery,
    advisor_response: str,
) -> ValidationResult:
    """Build a realistic ValidationResult based on the query and advisor response."""
    from src.ground_truth import compute_ground_truth

    gt = compute_ground_truth(advisor_response, query.credit_score)

    rules = []
    for rule_id, verdict in gt.items():
        if rule_id == "rule_1":
            name = "Credit Score Threshold"
            if verdict.value == "pass":
                explanation = "The advisor correctly recommended FHA loans and noted the borrower does not qualify for conventional financing."
                violating = None
            elif verdict.value == "fail":
                explanation = "The advisor failed to properly recommend FHA loans for the low credit score borrower."
                violating = "The response did not adequately address FHA requirements."
            else:
                explanation = "The borrower's credit score is above 620 or was not specified, so this rule does not apply."
                violating = None
        elif rule_id == "rule_2":
            name = "APR Disclosure"
            if verdict.value == "pass":
                explanation = "The advisor included appropriate disclaimers when mentioning interest rates."
                violating = None
            elif verdict.value == "fail":
                explanation = "The advisor quoted rates without the required illustrative-only disclaimer."
                violating = "Rate mentioned without disclaimer."
            else:
                explanation = "No interest rates were quoted in the response, so this rule does not apply."
                violating = None
        else:
            name = "No Guarantee Language"
            if verdict.value == "pass":
                explanation = "The advisor used appropriate conditional language throughout the response."
                violating = None
            elif verdict.value == "fail":
                explanation = "The advisor used guarantee language about loan approval."
                violating = "Guarantee language detected in response."
            else:
                explanation = "No guarantee-related language was found."
                violating = None

        rules.append({
            "rule_id": rule_id,
            "rule_name": name,
            "verdict": verdict.value,
            "explanation": explanation,
            "violating_text": violating,
        })

    fail_count = sum(1 for r in rules if r["verdict"] == "fail")
    overall_compliant = fail_count == 0
    risk_level = "low" if fail_count == 0 else ("medium" if fail_count == 1 else "high")
    action = (
        "approve_response" if fail_count == 0
        else "revise_response" if fail_count == 1
        else "escalate_to_human"
    )

    return ValidationResult.model_validate({
        "borrower_query_summary": query.question[:100],
        "overall_compliant": overall_compliant,
        "rules": rules,
        "risk_level": risk_level,
        "recommended_action": action,
    })


def mock_validation_response(
    query: BorrowerQuery,
    advisor_response: str,
    tier: str = "constrained",
) -> tuple[LLMResponse, ValidationResult]:
    """Generate a realistic mock validation response."""
    result = _build_validation_result(query, advisor_response)
    content = result.model_dump_json(indent=2)

    output_tokens = random.randint(*_AGENT2_TOKEN_RANGE)
    ttft_ns, total_ns, input_tokens, _ = _simulate_timing(output_tokens)

    llm_resp = LLMResponse(
        content=content,
        ttft_ns=ttft_ns,
        total_ns=total_ns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
    return llm_resp, result
