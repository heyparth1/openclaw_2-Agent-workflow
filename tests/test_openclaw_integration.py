"""Tests for OpenClaw framework integration.

Verifies that:
  - openclaw.json is loaded correctly
  - Workspace prompts are read from AGENTS.md + SOUL.md
  - Agent-to-agent routing is validated
  - The full pipeline runs end-to-end through OpenClaw (mock mode)
"""

from __future__ import annotations

import os
import pytest

from src.openclaw_runtime import (
    load_openclaw_config,
    OpenClawPipeline,
    OpenClawAgent,
)


class TestOpenClawConfig:
    """Test openclaw.json parsing and workspace loading."""

    def setup_method(self):
        self.config = load_openclaw_config()

    def test_agents_loaded(self):
        assert "borrower-advisor" in self.config.agents
        assert "compliance-validator" in self.config.agents

    def test_agent_model_refs(self):
        ba = self.config.agents["borrower-advisor"]
        cv = self.config.agents["compliance-validator"]
        assert ba.model_ref == "vllm/Qwen2.5-7B-Instruct"
        assert cv.model_ref == "vllm/Qwen2.5-7B-Instruct"
        assert ba.provider_name == "vllm"
        assert ba.model_id == "Qwen2.5-7B-Instruct"

    def test_workspace_prompts_loaded(self):
        ba = self.config.agents["borrower-advisor"]
        cv = self.config.agents["compliance-validator"]
        assert ba.workspace is not None
        assert cv.workspace is not None
        # Borrower workspace should contain mortgage advisor role
        assert "mortgage" in ba.workspace.agent_role.lower()
        # Validator workspace should contain compliance validation role
        assert "compliance" in cv.workspace.agent_role.lower()
        # SOUL.md content should be in system prompt
        assert "knowledgeable" in ba.workspace.system_prompt.lower()
        assert "precision" in cv.workspace.system_prompt.lower()

    def test_provider_loaded(self):
        assert "vllm" in self.config.providers
        p = self.config.providers["vllm"]
        assert p.base_url == "http://127.0.0.1:8000"
        assert p.api == "openai"

    def test_routes_loaded(self):
        assert len(self.config.routes) == 1
        assert self.config.routes[0].from_agent == "borrower-advisor"
        assert self.config.routes[0].to_agent == "compliance-validator"

    def test_route_validation(self):
        assert self.config.is_route_allowed("borrower-advisor", "compliance-validator")
        assert not self.config.is_route_allowed("compliance-validator", "borrower-advisor")

    def test_skills_loaded(self):
        assert "mortgage-compliance" in self.config.skills
        skill = self.config.skills["mortgage-compliance"]
        assert "compliance" in skill.description.lower()


class TestOpenClawPipeline:
    """Test pipeline orchestration through OpenClaw."""

    def setup_method(self):
        config = load_openclaw_config()
        self.pipeline = OpenClawPipeline(config)

    def test_get_agent(self):
        agent = self.pipeline.get_agent("borrower-advisor")
        assert isinstance(agent, OpenClawAgent)
        assert agent.name == "borrower-advisor"
        assert agent.system_prompt is not None

    def test_get_agent_with_override(self):
        agent = self.pipeline.get_agent("borrower-advisor", model_override="custom-model")
        assert agent.model_id == "custom-model"

    def test_get_unknown_agent_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.pipeline.get_agent("nonexistent-agent")

    def test_validate_route_allowed(self):
        # Should not raise
        self.pipeline.validate_route("borrower-advisor", "compliance-validator")

    def test_validate_route_denied(self):
        with pytest.raises(PermissionError, match="not allowed"):
            self.pipeline.validate_route("compliance-validator", "borrower-advisor")

    def test_describe(self):
        desc = self.pipeline.describe()
        assert "borrower-advisor" in desc["agents"]
        assert "compliance-validator" in desc["agents"]
        assert len(desc["routes"]) == 1
        assert "mortgage-compliance" in desc["skills"]


class TestOpenClawEndToEnd:
    """Test the full pipeline running through OpenClaw in mock mode."""

    def setup_method(self):
        os.environ["USE_MOCK"] = "1"

    def teardown_method(self):
        os.environ.pop("USE_MOCK", None)

    def test_pipeline_runs_with_openclaw(self):
        from src.config import TEST_QUERIES
        from src.llm_client import create_client
        from src.pipeline import run_pipeline

        client = create_client()
        query = TEST_QUERIES[0]  # 580 credit score

        result = run_pipeline(
            client=client,
            model="mock-model",
            query=query,
            tier="constrained",
            run_id=0,
            use_openclaw=True,
        )

        assert result.structured_output_valid is True
        assert result.validation_result is not None
        assert len(result.validation_result["rules"]) == 3
        assert result.raw_agent1_output != ""
        assert result.raw_agent2_output != ""

    def test_pipeline_semantic_accuracy(self):
        from src.config import TEST_QUERIES
        from src.llm_client import create_client
        from src.pipeline import run_pipeline

        client = create_client()

        # Run multiple queries and check semantic accuracy
        for i, query in enumerate(TEST_QUERIES[:5]):
            result = run_pipeline(
                client=client,
                model="mock-model",
                query=query,
                tier="constrained",
                run_id=i,
                use_openclaw=True,
            )
            assert result.structured_output_valid is True
            assert result.semantic_accuracy is True, (
                f"Query {i} ({query.question[:40]}...) failed semantic accuracy"
            )

    def test_all_tiers_work(self):
        from src.config import TEST_QUERIES
        from src.llm_client import create_client
        from src.pipeline import run_pipeline

        client = create_client()
        query = TEST_QUERIES[0]

        for tier in ["raw", "constrained", "constrained_retry"]:
            result = run_pipeline(
                client=client,
                model="mock-model",
                query=query,
                tier=tier,
                run_id=0,
                use_openclaw=True,
            )
            assert result.structured_output_valid is True
            assert result.tier == tier
