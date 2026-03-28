"""Thin OpenAI-compatible client for vLLM/Ollama with streaming, TTFT capture, and accurate token counts."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

from openai import OpenAI

from src.config import VLLM_BASE_URL, VLLM_API_KEY


def _is_ollama(client: OpenAI) -> bool:
    """Detect if the client is pointed at an Ollama server."""
    base = str(client.base_url) if client.base_url else ""
    return "11434" in base or "ollama" in base.lower()


@dataclass
class LLMResponse:
    """Captured response with timing and token metadata."""

    content: str
    ttft_ns: int  # Time to first token (nanoseconds)
    total_ns: int  # Total generation time (nanoseconds)
    input_tokens: int
    output_tokens: int

    @property
    def ttft_ms(self) -> float:
        return self.ttft_ns / 1_000_000

    @property
    def total_ms(self) -> float:
        return self.total_ns / 1_000_000

    @property
    def decode_ms(self) -> float:
        return (self.total_ns - self.ttft_ns) / 1_000_000

    @property
    def tokens_per_sec(self) -> float:
        decode_s = self.decode_ms / 1_000
        if decode_s <= 0:
            return 0.0
        return self.output_tokens / decode_s


def create_client(base_url: str | None = None, api_key: str | None = None) -> OpenAI:
    return OpenAI(
        base_url=base_url or VLLM_BASE_URL,
        api_key=api_key or VLLM_API_KEY,
    )


def chat_streaming(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    response_format: dict | None = None,
) -> LLMResponse:
    """Send a chat completion request with streaming; capture TTFT and token counts.

    Adapts to backend:
      - vLLM: uses guided_json for constrained decoding, stream_options for usage
      - Ollama: uses response_format {"type": "json_object"}, counts chunks for tokens
    """
    ollama = _is_ollama(client)

    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }

    if not ollama:
        # vLLM supports stream_options for accurate token counts
        kwargs["stream_options"] = {"include_usage": True}

    if response_format is not None:
        if ollama:
            # Ollama: use JSON mode (no schema-level constraint, but enforces valid JSON)
            kwargs["response_format"] = {"type": "json_object"}
        else:
            # vLLM: use guided_json for schema-level constrained decoding
            kwargs["extra_body"] = {"guided_json": json.dumps(response_format)}

    start_ns = time.perf_counter_ns()
    ttft_ns: int | None = None
    chunks: list[str] = []
    input_tokens = 0
    output_tokens = 0

    stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        # Usage info comes in the final chunk (vLLM) or per-chunk (Ollama)
        if chunk.usage is not None:
            input_tokens = chunk.usage.prompt_tokens or input_tokens
            output_tokens = chunk.usage.completion_tokens or output_tokens

        if chunk.choices and chunk.choices[0].delta.content:
            if ttft_ns is None:
                ttft_ns = time.perf_counter_ns() - start_ns
            chunks.append(chunk.choices[0].delta.content)

    total_ns = time.perf_counter_ns() - start_ns

    if ttft_ns is None:
        ttft_ns = total_ns  # Edge case: no streamed content

    # Ollama may not report token counts via streaming; estimate from chunks
    if output_tokens == 0 and chunks:
        output_tokens = len(chunks)  # rough estimate (1 chunk ≈ 1 token for most backends)

    return LLMResponse(
        content="".join(chunks),
        ttft_ns=ttft_ns,
        total_ns=total_ns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )


def chat_non_streaming(
    client: OpenAI,
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    response_format: dict | None = None,
) -> LLMResponse:
    """Non-streaming variant. TTFT = total time (single response)."""
    kwargs: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format is not None:
        kwargs["extra_body"] = {"guided_json": json.dumps(response_format)}

    start_ns = time.perf_counter_ns()
    response = client.chat.completions.create(**kwargs)
    total_ns = time.perf_counter_ns() - start_ns

    content = response.choices[0].message.content or ""
    usage = response.usage
    input_tokens = usage.prompt_tokens if usage else 0
    output_tokens = usage.completion_tokens if usage else 0

    return LLMResponse(
        content=content,
        ttft_ns=total_ns,
        total_ns=total_ns,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
