"""Agent 1: Borrower mortgage advisor — generates free-form responses to borrower queries.

When an OpenClaw workspace config is provided, the system prompt is loaded from
the workspace's SOUL.md + AGENTS.md files. Otherwise falls back to the hardcoded
prompt (for backwards compatibility with non-OpenClaw runs).
"""

from __future__ import annotations

from openai import OpenAI

from src.config import RULES_TEXT_BLOCK, BorrowerQuery
from src.llm_client import LLMResponse, chat_streaming

# Fallback prompt used when no OpenClaw workspace is available
SYSTEM_PROMPT = f"""\
You are a knowledgeable mortgage lending advisor. You provide helpful, accurate \
information about mortgages, home loans, and the lending process.

## Your Core Rules (you MUST follow these)

{RULES_TEXT_BLOCK}

## Response Guidelines
- Respond conversationally in 2-4 paragraphs.
- Be specific and helpful — give concrete information the borrower can act on.
- Always use conditional language ("you may qualify", "you could be eligible") \
rather than guarantees.
- If the borrower mentions a credit score, factor it into your advice.
- If you mention any interest rate, include the required disclaimer.
"""


def run_borrower_agent(
    client: OpenAI,
    model: str,
    query: BorrowerQuery,
    temperature: float = 0.0,
    openclaw_system_prompt: str | None = None,
) -> LLMResponse:
    """Run Agent 1 on a borrower query. Returns the response with timing data.

    Args:
        openclaw_system_prompt: If provided (from OpenClaw workspace), used instead
            of the hardcoded SYSTEM_PROMPT.
    """
    system = openclaw_system_prompt or SYSTEM_PROMPT

    user_content = query.question
    if query.credit_score is not None:
        user_content += f"\n\n(Borrower's stated credit score: {query.credit_score})"
    if query.context:
        user_content += f"\n\nAdditional context: {query.context}"

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_content},
    ]
    return chat_streaming(
        client=client,
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=1024,
    )
