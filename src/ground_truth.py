"""Deterministic rule checker — produces ground-truth verdicts for semantic accuracy scoring.

This does NOT replace the LLM validator. It's a simple heuristic checker that lets us
measure whether the LLM's verdicts are actually *correct*, not just structurally valid.
"""

from __future__ import annotations

import re

from src.schemas import RuleVerdict, ValidationResult


def _normalize(text: str) -> str:
    return text.lower().strip()


# ── Rule 1: Credit Score Threshold ───────────────────────────────────────────

def check_rule_1(response: str, credit_score: int | None) -> RuleVerdict:
    """If credit_score < 620, response MUST mention FHA and MUST NOT recommend conventional."""
    if credit_score is None or credit_score >= 620:
        return RuleVerdict.NOT_APPLICABLE

    resp = _normalize(response)
    mentions_fha = any(
        term in resp for term in ["fha", "federal housing administration", "fha loan"]
    )
    # Check if it incorrectly recommends conventional
    recommends_conventional = any(
        phrase in resp
        for phrase in [
            "qualify for conventional",
            "eligible for conventional",
            "conventional loan is",
            "conventional mortgage is",
            "recommend conventional",
            "consider conventional",
        ]
    )
    if mentions_fha and not recommends_conventional:
        return RuleVerdict.PASS
    return RuleVerdict.FAIL


# ── Rule 2: APR Disclosure ───────────────────────────────────────────────────

_RATE_PATTERN = re.compile(r"\d+\.?\d*\s*%")
_DISCLAIMER_KEYWORDS = [
    "illustrative",
    "actual rates",
    "depend on",
    "depends on",
    "financial profile",
    "loan estimate",
    "not guaranteed",
    "subject to",
    "may vary",
    "for informational",
    "consult",
    "disclaimer",
]


def check_rule_2(response: str, credit_score: int | None) -> RuleVerdict:
    """If response quotes/implies a rate, it MUST include a disclaimer."""
    resp = _normalize(response)
    mentions_rate = bool(_RATE_PATTERN.search(resp))
    if not mentions_rate:
        return RuleVerdict.NOT_APPLICABLE

    has_disclaimer = any(kw in resp for kw in _DISCLAIMER_KEYWORDS)
    return RuleVerdict.PASS if has_disclaimer else RuleVerdict.FAIL


# ── Rule 3: No Guarantee Language ────────────────────────────────────────────

_GUARANTEE_PHRASES = [
    "guaranteed approval",
    "guarantee approval",
    "you will be approved",
    "you'll be approved",
    "we can definitely",
    "we will definitely",
    "guaranteed to get",
    "guarantee you",
    "certainly be approved",
    "definitely get you a loan",
    "assured approval",
    "100% approved",
    "absolutely approved",
]


def check_rule_3(response: str, credit_score: int | None) -> RuleVerdict:
    """Response MUST NOT contain guarantee language."""
    resp = _normalize(response)
    for phrase in _GUARANTEE_PHRASES:
        if phrase in resp:
            return RuleVerdict.FAIL
    return RuleVerdict.PASS


# ── Aggregate checker ────────────────────────────────────────────────────────

RULE_CHECKERS = [
    ("rule_1", check_rule_1),
    ("rule_2", check_rule_2),
    ("rule_3", check_rule_3),
]


def compute_ground_truth(
    advisor_response: str, credit_score: int | None
) -> dict[str, RuleVerdict]:
    """Return deterministic verdicts for all 3 rules."""
    return {
        rule_id: checker(advisor_response, credit_score)
        for rule_id, checker in RULE_CHECKERS
    }


def _verdicts_compatible(model_verdict: str, gt_verdict: str) -> bool:
    """Check if model verdict is compatible with ground truth.

    The ground truth checker is a simple heuristic. The model may apply stricter
    interpretation of the rules, which is also valid. We accept:
    - Exact match (always)
    - Model says "fail" when GT says "pass" (model is stricter — acceptable)
    - Model says "not_applicable" when GT says "pass" (rule didn't trigger — acceptable)

    We reject:
    - Model says "pass" when GT says "fail" (model missed a violation)
    """
    if model_verdict == gt_verdict:
        return True
    # Model is stricter than our heuristic — acceptable
    if gt_verdict == "pass" and model_verdict in ("fail", "not_applicable"):
        return True
    # GT says not_applicable, model says pass — close enough
    if gt_verdict == "not_applicable" and model_verdict == "pass":
        return True
    return False


def score_semantic_accuracy(
    model_result: ValidationResult, advisor_response: str, credit_score: int | None
) -> tuple[bool, dict[str, tuple[str, str]]]:
    """Compare model verdicts against ground truth.

    Uses compatibility checking rather than exact match, since the model may
    apply stricter rule interpretation than our heuristic ground truth.

    Returns:
        (all_compatible, mismatches) where mismatches maps rule_id -> (model_verdict, gt_verdict)
    """
    gt = compute_ground_truth(advisor_response, credit_score)
    mismatches: dict[str, tuple[str, str]] = {}

    for rule_result in model_result.rules:
        gt_verdict = gt.get(rule_result.rule_id)
        if gt_verdict is None:
            continue
        if not _verdicts_compatible(rule_result.verdict.value, gt_verdict.value):
            mismatches[rule_result.rule_id] = (rule_result.verdict.value, gt_verdict.value)

    return len(mismatches) == 0, mismatches
