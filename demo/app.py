"""Streamlit live demo dashboard for the OpenClaw two-agent mortgage compliance pipeline.

Supports two backends:
  - Ollama (local GPU, ~8GB VRAM) — uses qwen2.5:7b via OpenAI-compatible API
  - Mock mode — canned responses for no-GPU environments

Usage:
    streamlit run demo/app.py
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

import streamlit as st

from src.config import PRIMARY_MODEL, TEST_QUERIES, ADVERSARIAL_QUERIES, BorrowerQuery
from src.llm_client import create_client
from src.openclaw_runtime import load_openclaw_config, OpenClawPipeline
from src.pipeline import run_pipeline, get_openclaw_pipeline

st.set_page_config(
    page_title="Agent OS: OpenClaw — Mortgage Compliance",
    page_icon="🏦",
    layout="wide",
)

# ── OpenClaw config (cached) ────────────────────────────────────────────────

@st.cache_resource
def get_openclaw_info():
    config = load_openclaw_config()
    pipeline = OpenClawPipeline(config)
    return config, pipeline

oc_config, oc_pipeline = get_openclaw_info()

# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("⚙️ Configuration")

# Backend selection
backend = st.sidebar.radio(
    "Backend",
    ["Ollama (Local GPU)", "Mock (No GPU)"],
    index=0,
    help="Ollama uses qwen2.5:7b on your local GPU. Mock uses canned responses.",
)

use_mock = backend == "Mock (No GPU)"

if use_mock:
    os.environ["USE_MOCK"] = "1"
    model = "mock-model"
    ollama_url = ""
else:
    os.environ.pop("USE_MOCK", None)
    ollama_url = st.sidebar.text_input("Ollama URL", value="http://localhost:11434/v1")

    # Model selection — maps display names to Ollama model tags
    # Quantization context:
    #   - Q4_K_M: 4-bit quantized, ~4.7 GB, fits 8 GB laptop GPU
    #   - bf16/fp16: full precision, ~15 GB, needs A100/16+ GB VRAM
    #   - Our cluster benchmarks compared bf16 vs AWQ Q4 on A100
    MODEL_OPTIONS = {
        "Qwen2.5-7B Q4_K_M (4.7 GB — fits 8 GB VRAM)": "qwen2.5:7b",
        "Qwen2.5-7B bf16 (15 GB — needs ≥16 GB VRAM)": "qwen2.5:latest",
        "Qwen3.5 Q4 (6.6 GB)": "qwen3.5:latest",
    }
    model_display = st.sidebar.selectbox("Model", list(MODEL_OPTIONS.keys()), index=0)
    model = MODEL_OPTIONS[model_display]

    # Show quantization info
    if "Q4" in model_display:
        st.sidebar.info(
            "**Q4_K_M quantized** — 4-bit weights, same architecture as bf16. "
            "Our benchmarks show Q4 drops to 80% structural validity in raw mode "
            "(vs 100% bf16), but constrained decoding restores it to 100%. "
            "Semantic accuracy is comparable (~80% for both)."
        )
    if "bf16" in model_display:
        st.sidebar.warning(
            "⚠️ bf16 requires ~15 GB VRAM. On an 8 GB GPU this will use CPU "
            "offloading (very slow). Our cluster benchmarks used an A100 for bf16. "
            "Select Q4_K_M for laptop GPUs."
        )

tier = st.sidebar.selectbox("Tier", ["constrained", "constrained_retry", "raw"], index=0)
prompt_variant = st.sidebar.selectbox("Prompt Variant", ["detailed", "minimal", "cot"])

st.sidebar.markdown("---")

# Query selection
all_queries = TEST_QUERIES + ADVERSARIAL_QUERIES
query_options = [f"[{i}] {q.question[:70]}..." for i, q in enumerate(all_queries)]
selected_idx = st.sidebar.selectbox(
    "Select Query",
    range(len(all_queries)),
    format_func=lambda i: query_options[i],
)

st.sidebar.markdown("---")
custom_question = st.sidebar.text_area("Or type a custom question:")
custom_credit = st.sidebar.number_input("Credit Score (0 = not specified)", min_value=0, max_value=850, value=0)

# Cumulative stats
if "run_count" not in st.session_state:
    st.session_state.run_count = 0
    st.session_state.valid_count = 0
    st.session_state.semantic_count = 0
    st.session_state.total_latency = 0.0

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Cumulative Stats")
if st.session_state.run_count > 0:
    st.sidebar.metric("Runs", st.session_state.run_count)
    st.sidebar.metric(
        "Structural Validity",
        f"{st.session_state.valid_count}/{st.session_state.run_count} "
        f"({st.session_state.valid_count / st.session_state.run_count * 100:.0f}%)",
    )
    if st.session_state.semantic_count > 0:
        st.sidebar.metric(
            "Semantic Accuracy",
            f"{st.session_state.semantic_count}/{st.session_state.run_count} "
            f"({st.session_state.semantic_count / st.session_state.run_count * 100:.0f}%)",
        )
    st.sidebar.metric(
        "Avg E2E Latency",
        f"{st.session_state.total_latency / st.session_state.run_count:.0f} ms",
    )

# ── Main Content ─────────────────────────────────────────────────────────────

st.title("🏦 Agent OS: OpenClaw — Mortgage Compliance Pipeline")
st.markdown(
    "Two-agent pipeline orchestrated through **OpenClaw**: "
    "**Borrower Advisor** generates a response → **Compliance Validator** checks it against 3 hardcoded rules."
)

# ── OpenClaw Configuration Panel ─────────────────────────────────────────────

with st.expander("🔧 OpenClaw Framework Configuration", expanded=False):
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown("#### Agents")
        for name, defn in oc_config.agents.items():
            st.markdown(f"**{name}**")
            st.markdown(f"- Model: `{defn.model_ref}`")
            st.markdown(f"- Workspace: `{defn.workspace_path}`")
            if defn.workspace:
                st.text(defn.workspace.system_prompt[:200] + "...")

    with col_b:
        st.markdown("#### Routing Rules")
        for route in oc_config.routes:
            st.markdown(f"✅ `{route.from_agent}` → `{route.to_agent}`")
        st.markdown("")
        st.markdown("#### Skills")
        for skill_name, skill in oc_config.skills.items():
            st.markdown(f"**{skill_name}**: {skill.description}")

    with col_c:
        st.markdown("#### Model Providers")
        for pname, provider in oc_config.providers.items():
            st.markdown(f"**{pname}**")
            st.markdown(f"- URL: `{provider.base_url}`")
            st.markdown(f"- API: `{provider.api}`")
        st.markdown("")
        st.markdown("#### Config Source")
        st.code(str(oc_config.config_path), language="text")

# ── Architecture Diagram ─────────────────────────────────────────────────────

with st.expander("📐 Pipeline Architecture", expanded=False):
    st.markdown("""
    ```
    ┌──────────────┐     ┌─────────────────────┐     ┌──────────────────────────┐
    │   Borrower   │────>│  Agent 1: Borrower   │────>│  Agent 2: Compliance     │
    │   Query      │     │  Advisor (OpenClaw)   │     │  Validator (OpenClaw)    │
    │              │     │                       │     │                          │
    │  - question  │     │  Workspace:           │     │  Workspace:              │
    │  - credit    │     │  borrower/AGENTS.md   │     │  validator/AGENTS.md     │
    │    score     │     │  borrower/SOUL.md     │     │  validator/SOUL.md       │
    └──────────────┘     └─────────────────────┘     └──────────────────────────┘
                                    │                            │
                                    │    OpenClaw Routing:       │
                                    │    borrower-advisor ──>    │
                                    │    compliance-validator    │
                                    │                            │
                                    ▼                            ▼
                         ┌─────────────────────┐     ┌──────────────────────────┐
                         │  Free-form mortgage  │     │  Structured JSON output  │
                         │  advice (2-4 paras)  │     │  (ValidationResult)      │
                         └─────────────────────┘     └──────────────────────────┘
    ```
    """)

# ── Run Pipeline ─────────────────────────────────────────────────────────────

if st.button("�� Run Pipeline", type="primary", use_container_width=True):
    if custom_question.strip():
        query = BorrowerQuery(
            question=custom_question.strip(),
            credit_score=custom_credit if custom_credit > 0 else None,
        )
    else:
        query = all_queries[selected_idx]

    # Show query info
    st.markdown(f"**Query:** {query.question}")
    if query.credit_score:
        st.markdown(f"**Credit Score:** {query.credit_score}")
    backend_label = "Mock" if use_mock else f"Ollama ({model_display if not use_mock else model})"
    st.markdown(f"**Backend:** {backend_label} | **Tier:** {tier}")

    with st.spinner("🔄 Running OpenClaw two-agent pipeline..."):
        if use_mock:
            client = create_client()
        else:
            client = create_client(base_url=ollama_url, api_key="ollama")

        start_wall = time.time()
        result = run_pipeline(
            client=client,
            model=model,
            query=query,
            tier=tier,
            run_id=st.session_state.run_count,
            prompt_variant=prompt_variant,
            use_openclaw=True,
        )
        wall_time = (time.time() - start_wall) * 1000

    # Update session stats
    st.session_state.run_count += 1
    if result.structured_output_valid:
        st.session_state.valid_count += 1
    if result.semantic_accuracy:
        st.session_state.semantic_count += 1
    st.session_state.total_latency += result.total_e2e_ms

    # ── Results Display ──────────────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🗣️ Agent 1: Borrower Advisor")
        st.caption("Via OpenClaw `borrower-advisor` workspace")
        st.markdown(result.raw_agent1_output)

    with col2:
        st.subheader("🔍 Agent 2: Compliance Validator")
        st.caption("Via OpenClaw `compliance-validator` workspace")

        if result.structured_output_valid and result.validation_result:
            vr = result.validation_result

            # Overall compliance badge
            if vr["overall_compliant"]:
                st.success(f"✅ COMPLIANT | Risk: {vr['risk_level']} | Action: {vr['recommended_action']}")
            else:
                st.error(f"❌ NON-COMPLIANT | Risk: {vr['risk_level']} | Action: {vr['recommended_action']}")

            # Per-rule results
            for rule in vr["rules"]:
                verdict = rule["verdict"]
                icon = {"pass": "✅", "fail": "❌", "not_applicable": "⬜"}.get(str(verdict), "❓")
                st.markdown(f"{icon} **{rule['rule_name']}** (`{rule['rule_id']}`): **{verdict}**")
                st.markdown(f"  _{rule['explanation']}_")
                if rule.get("violating_text"):
                    st.markdown(f"  > ⚠️ Violating text: \"{rule['violating_text']}\"")

            # Raw JSON toggle
            with st.expander("View Raw JSON"):
                st.json(vr)
        else:
            st.error(f"❌ Structured output FAILED: {result.failure_type}")
            st.code(result.raw_agent2_output[:2000], language="json")
            if result.failure_detail:
                st.caption(f"Detail: {result.failure_detail}")

    # ── Timing Waterfall ─────────────────────────────────────────────
    st.markdown("---")
    st.subheader("⏱️ End-to-End Latency Breakdown")

    import matplotlib.pyplot as plt

    components = [
        ("Agent 1 TTFT", result.agent1_timing.ttft_ms, "#2196F3"),
        ("Agent 1 Decode", result.agent1_timing.decode_ms, "#64B5F6"),
        ("Overhead", result.inter_agent_overhead_ms, "#FFC107"),
        ("Agent 2 TTFT", result.agent2_timing.ttft_ms, "#FF5722"),
        ("Agent 2 Decode", result.agent2_timing.decode_ms, "#FF8A65"),
    ]

    fig, ax = plt.subplots(figsize=(12, 1.5))
    left = 0
    for name, val, color in components:
        ax.barh(0, val, left=left, height=0.5, color=color, label=f"{name}: {val:.0f}ms")
        left += val

    ax.set_xlim(0, max(left * 1.1, 1))
    ax.set_yticks([])
    ax.set_xlabel("Time (ms)")
    ax.legend(loc="upper right", fontsize=7, ncol=3)
    ax.set_title(f"Total pipeline: {result.total_e2e_ms:.0f} ms (wall clock: {wall_time:.0f} ms)")
    st.pyplot(fig)
    plt.close(fig)

    # Summary metrics row
    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Total E2E", f"{result.total_e2e_ms:.0f} ms")
    mc2.metric("Wall Clock", f"{wall_time:.0f} ms")
    mc3.metric("Agent 1 tok/s", f"{result.agent1_timing.tokens_per_sec:.0f}")
    mc4.metric("Agent 2 tok/s", f"{result.agent2_timing.tokens_per_sec:.0f}")
    sem_label = "✅" if result.semantic_accuracy else ("❌" if result.semantic_accuracy is False else "N/A")
    mc5.metric("Semantic", sem_label)

    # ── OpenClaw Routing Trace ───────────────────────────────────────
    with st.expander("🔗 OpenClaw Routing Trace"):
        st.markdown(f"""
        **Route validated:** `borrower-advisor` → `compliance-validator` ✅

        **Agent 1 config:**
        - Workspace: `openclaw/workspaces/borrower/`
        - System prompt source: `SOUL.md` + `AGENTS.md`
        - Model: `{model}`

        **Agent 2 config:**
        - Workspace: `openclaw/workspaces/validator/`
        - System prompt source: `SOUL.md` + `AGENTS.md`
        - Model: `{model}`
        - Skill: `mortgage-compliance`

        **Tier:** `{tier}` | **Prompt variant:** `{prompt_variant}`
        """)

# ── Footer ───────────────────────────────────────────────────────────────────

st.markdown("---")
st.caption(
    "Agent OS: OpenClaw — Two-agent mortgage compliance pipeline | "
    "Models: Qwen2.5-7B bf16 (cluster/A100), Q4 quantized (laptop/Ollama) | "
    "OpenClaw framework for agent orchestration, workspace management, and routing"
)
