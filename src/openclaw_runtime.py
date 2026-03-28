"""OpenClaw runtime — loads agent configs, workspaces, and routing from openclaw.json.

This is the integration layer between the OpenClaw agent-OS framework and our
pipeline code. It reads the declarative config (openclaw/openclaw.json) and
workspace files (AGENTS.md, SOUL.md) to configure agents at runtime.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Config dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ModelProvider:
    """A model provider from openclaw.json models.providers."""
    name: str
    base_url: str
    api_key: str
    api: str  # "openai" for vLLM/Ollama


@dataclass
class AgentRoute:
    """An allowed agent-to-agent communication route."""
    from_agent: str
    to_agent: str


@dataclass
class WorkspaceConfig:
    """Parsed workspace: AGENTS.md role + SOUL.md personality."""
    agent_role: str       # Contents of AGENTS.md
    agent_soul: str       # Contents of SOUL.md
    system_prompt: str    # Combined prompt derived from both files


@dataclass
class AgentDefinition:
    """A single agent as declared in openclaw.json."""
    name: str
    model_ref: str             # e.g. "vllm/Qwen2.5-7B-Instruct"
    provider_name: str         # e.g. "vllm"
    model_id: str              # e.g. "Qwen2.5-7B-Instruct"
    workspace_path: str        # Relative path to workspace dir
    workspace: WorkspaceConfig | None = None


@dataclass
class SkillConfig:
    """A skill loaded from skills/<name>/SKILL.md."""
    name: str
    description: str
    content: str


@dataclass
class OpenClawConfig:
    """Complete parsed OpenClaw configuration."""
    config_path: Path
    agents: dict[str, AgentDefinition] = field(default_factory=dict)
    providers: dict[str, ModelProvider] = field(default_factory=dict)
    routes: list[AgentRoute] = field(default_factory=list)
    skills: dict[str, SkillConfig] = field(default_factory=dict)
    gateway_port: int = 3000

    def is_route_allowed(self, from_agent: str, to_agent: str) -> bool:
        """Check if agent-to-agent communication is allowed."""
        return any(
            r.from_agent == from_agent and r.to_agent == to_agent
            for r in self.routes
        )

    def get_provider(self, agent_name: str) -> ModelProvider:
        """Get the model provider for an agent."""
        agent = self.agents[agent_name]
        return self.providers[agent.provider_name]

    def get_model_id(self, agent_name: str) -> str:
        """Get the model identifier for an agent."""
        return self.agents[agent_name].model_id


# ---------------------------------------------------------------------------
# Workspace loader
# ---------------------------------------------------------------------------

def _load_workspace(workspace_dir: Path) -> WorkspaceConfig:
    """Load AGENTS.md and SOUL.md from a workspace directory."""
    agents_md = workspace_dir / "AGENTS.md"
    soul_md = workspace_dir / "SOUL.md"

    agent_role = agents_md.read_text(encoding="utf-8") if agents_md.exists() else ""
    agent_soul = soul_md.read_text(encoding="utf-8") if soul_md.exists() else ""

    # Combine: SOUL.md sets the personality, AGENTS.md sets the role and rules
    system_prompt = f"{agent_soul.strip()}\n\n{agent_role.strip()}"
    return WorkspaceConfig(
        agent_role=agent_role,
        agent_soul=agent_soul,
        system_prompt=system_prompt,
    )


def _load_skill(skill_dir: Path) -> SkillConfig:
    """Load a skill from its SKILL.md file."""
    skill_md = skill_dir / "SKILL.md"
    content = skill_md.read_text(encoding="utf-8") if skill_md.exists() else ""
    # Extract name and description from frontmatter-like content
    name = skill_dir.name
    description = ""
    for line in content.split("\n"):
        if line.strip().startswith("description:"):
            description = line.split(":", 1)[1].strip().strip('"')
            break
    return SkillConfig(name=name, description=description, content=content)


# ---------------------------------------------------------------------------
# Main loader
# ---------------------------------------------------------------------------

def load_openclaw_config(
    config_dir: str | Path | None = None,
) -> OpenClawConfig:
    """Load the full OpenClaw configuration from the openclaw/ directory.

    Args:
        config_dir: Path to the openclaw/ directory. Defaults to
                    <project_root>/openclaw/.
    """
    if config_dir is None:
        # Walk up from this file to find the project root
        project_root = Path(__file__).resolve().parent.parent
        config_dir = project_root / "openclaw"
    else:
        config_dir = Path(config_dir)

    config_file = config_dir / "openclaw.json"
    if not config_file.exists():
        raise FileNotFoundError(f"OpenClaw config not found: {config_file}")

    raw = json.loads(config_file.read_text(encoding="utf-8"))

    # Parse providers
    providers: dict[str, ModelProvider] = {}
    for pname, pconf in raw.get("models", {}).get("providers", {}).items():
        providers[pname] = ModelProvider(
            name=pname,
            base_url=pconf["baseUrl"],
            api_key=pconf.get("apiKey", "EMPTY"),
            api=pconf.get("api", "openai"),
        )

    # Parse agents
    agents: dict[str, AgentDefinition] = {}
    for aname, aconf in raw.get("agents", {}).items():
        model_ref = aconf["model"]["primary"]  # e.g. "vllm/Qwen2.5-7B-Instruct"
        parts = model_ref.split("/", 1)
        provider_name = parts[0]
        model_id = parts[1] if len(parts) > 1 else model_ref

        workspace_rel = aconf.get("workspace", "")
        workspace_path = config_dir / workspace_rel if workspace_rel else None

        workspace = None
        if workspace_path and workspace_path.exists():
            workspace = _load_workspace(workspace_path)

        agents[aname] = AgentDefinition(
            name=aname,
            model_ref=model_ref,
            provider_name=provider_name,
            model_id=model_id,
            workspace_path=workspace_rel,
            workspace=workspace,
        )

    # Parse routes
    routes: list[AgentRoute] = []
    a2a = raw.get("agentToAgent", {})
    if a2a.get("enabled", False):
        for route in a2a.get("allowedRoutes", []):
            routes.append(AgentRoute(
                from_agent=route["from"],
                to_agent=route["to"],
            ))

    # Load skills
    skills: dict[str, SkillConfig] = {}
    skills_dir = config_dir / "skills"
    if skills_dir.exists():
        for skill_subdir in skills_dir.iterdir():
            if skill_subdir.is_dir():
                skills[skill_subdir.name] = _load_skill(skill_subdir)

    gateway_port = raw.get("gateway", {}).get("port", 3000)

    return OpenClawConfig(
        config_path=config_file,
        agents=agents,
        providers=providers,
        routes=routes,
        skills=skills,
        gateway_port=gateway_port,
    )


# ---------------------------------------------------------------------------
# OpenClaw Agent — wraps an agent definition with runtime execution
# ---------------------------------------------------------------------------

class OpenClawAgent:
    """An agent instantiated from OpenClaw config, ready to execute."""

    def __init__(
        self,
        definition: AgentDefinition,
        provider: ModelProvider,
        model_override: str | None = None,
    ):
        self.definition = definition
        self.provider = provider
        self.name = definition.name
        self.model_id = model_override or definition.model_id
        self._system_prompt: str | None = None

        # Build system prompt from workspace
        if definition.workspace:
            self._system_prompt = definition.workspace.system_prompt

    @property
    def system_prompt(self) -> str | None:
        return self._system_prompt

    @property
    def base_url(self) -> str:
        return self.provider.base_url

    @property
    def api_key(self) -> str:
        return self.provider.api_key

    def __repr__(self) -> str:
        return f"OpenClawAgent(name={self.name!r}, model={self.model_id!r})"


# ---------------------------------------------------------------------------
# OpenClaw Pipeline — two-agent orchestration with routing validation
# ---------------------------------------------------------------------------

class OpenClawPipeline:
    """Orchestrates a two-agent flow with OpenClaw routing rules.

    Validates that the agent-to-agent communication route is allowed
    before executing the pipeline.
    """

    def __init__(self, config: OpenClawConfig):
        self.config = config
        self._agents: dict[str, OpenClawAgent] = {}

    def get_agent(self, name: str, model_override: str | None = None) -> OpenClawAgent:
        """Get or create an agent by name."""
        cache_key = f"{name}:{model_override or ''}"
        if cache_key not in self._agents:
            if name not in self.config.agents:
                raise ValueError(
                    f"Agent '{name}' not found in OpenClaw config. "
                    f"Available: {list(self.config.agents.keys())}"
                )
            defn = self.config.agents[name]
            provider = self.config.get_provider(name)
            self._agents[cache_key] = OpenClawAgent(defn, provider, model_override)
        return self._agents[cache_key]

    def validate_route(self, from_agent: str, to_agent: str) -> None:
        """Validate that the agent-to-agent route is allowed."""
        if not self.config.is_route_allowed(from_agent, to_agent):
            raise PermissionError(
                f"Route {from_agent} -> {to_agent} is not allowed. "
                f"Allowed routes: {[(r.from_agent, r.to_agent) for r in self.config.routes]}"
            )

    def get_skill(self, name: str) -> SkillConfig | None:
        """Get a skill by name."""
        return self.config.skills.get(name)

    def describe(self) -> dict[str, Any]:
        """Return a summary of the pipeline configuration."""
        return {
            "agents": {
                name: {
                    "model": defn.model_ref,
                    "workspace": defn.workspace_path,
                    "has_system_prompt": defn.workspace is not None,
                }
                for name, defn in self.config.agents.items()
            },
            "routes": [
                {"from": r.from_agent, "to": r.to_agent}
                for r in self.config.routes
            ],
            "skills": list(self.config.skills.keys()),
            "providers": {
                name: {"base_url": p.base_url, "api": p.api}
                for name, p in self.config.providers.items()
            },
        }
