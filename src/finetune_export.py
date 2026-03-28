"""Export failed validation runs as fine-tuning training examples.

Every failure becomes a training example where the correct output is computed
from the deterministic ground-truth checker. This means: every time the model
fails, we're automatically building the dataset to fix it.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import COMPLIANCE_RULES
from src.ground_truth import compute_ground_truth
from src.schemas import RuleVerdict
from src.validation_agent import PROMPT_DETAILED


def _build_correct_output(
    query: str,
    credit_score: int | None,
    advisor_response: str,
) -> dict:
    """Build the 'correct' ValidationResult using ground truth."""
    gt = compute_ground_truth(advisor_response, credit_score)

    rules = []
    fail_count = 0
    for rule_def in COMPLIANCE_RULES:
        rid = rule_def["rule_id"]
        verdict = gt[rid]
        if verdict == RuleVerdict.FAIL:
            fail_count += 1
        rules.append({
            "rule_id": rid,
            "rule_name": rule_def["rule_name"],
            "verdict": verdict.value,
            "explanation": f"Determined by ground-truth checker for {rid}.",
            "violating_text": None,
        })

    if fail_count == 0:
        risk = "low"
        action = "approve_response"
    elif fail_count == 1:
        risk = "medium"
        action = "revise_response"
    else:
        risk = "high"
        action = "escalate_to_human"

    return {
        "borrower_query_summary": query[:200],
        "overall_compliant": fail_count == 0,
        "rules": rules,
        "risk_level": risk,
        "recommended_action": action,
    }


def export_finetune_data(
    failure_log_path: str | Path,
    output_path: str | Path,
) -> int:
    """Read failure_log.jsonl and export as fine-tuning JSONL.

    Returns the number of examples exported.
    """
    failure_log = Path(failure_log_path)
    output = Path(output_path)
    count = 0

    with failure_log.open() as fin, output.open("w") as fout:
        for line in fin:
            entry = json.loads(line)
            if entry.get("structured_output_valid", True):
                continue  # Skip successes

            query = entry.get("query", "")
            credit_score = entry.get("credit_score")
            advisor_resp = entry.get("raw_agent1_output", "")

            credit_info = ""
            if credit_score is not None:
                credit_info = f"\nBorrower's credit score: {credit_score}"

            user_msg = (
                f"## Borrower Query\n{query}{credit_info}\n\n"
                f"## Advisor Response\n{advisor_resp}"
            )

            correct = _build_correct_output(query, credit_score, advisor_resp)

            example = {
                "messages": [
                    {"role": "system", "content": PROMPT_DETAILED},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": json.dumps(correct)},
                ]
            }
            fout.write(json.dumps(example) + "\n")
            count += 1

    return count
