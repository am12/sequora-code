"""Configuration for Sequora SDK."""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Anthropic API
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-5-5")

# Reasoning effort pinned on every SDK-spawned Claude Code CLI (low|medium|high|xhigh|max), so Sequora
# agents don't inherit it from the launching shell. Defaults to max; under the presets' fixed thinking
# budget xhigh changed nothing measurable (experiments/25_effort_spotcheck). SEQUORA_EFFORT overrides.
CLAUDE_EFFORT = os.getenv("SEQUORA_EFFORT") or "max"

# NCBI (for real API implementations)
NCBI_EMAIL = os.getenv("NCBI_EMAIL", "user@example.com")
NCBI_API_KEY = os.getenv("NCBI_API_KEY")

# NOTE: Mock tools were removed in v3.0 - all tools now accessed via MCP servers
# The USE_MOCK_TOOLS setting is DEPRECATED and has no effect

# Execution
PARALLEL_AGENTS = os.getenv("PARALLEL_AGENTS", "true").lower() == "true"
MAX_WORKERS = int(os.getenv("MAX_WORKERS", "4"))
AGENT_TIMEOUT = float(os.getenv("AGENT_TIMEOUT", "60.0"))

# Logging
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")


def load_config():
    """
    Load configuration from environment variables.

    Returns:
        Dict with configuration values
    """
    return {
        "anthropic_api_key": ANTHROPIC_API_KEY,
        "claude_model": CLAUDE_MODEL,
        "ncbi_email": NCBI_EMAIL,
        "ncbi_api_key": NCBI_API_KEY,
        "parallel_agents": PARALLEL_AGENTS,
        "max_workers": MAX_WORKERS,
        "agent_timeout": AGENT_TIMEOUT,
        "log_level": LOG_LEVEL,
        # NOTE: use_mock_tools removed in v3.0 - MCP-only architecture
    }
