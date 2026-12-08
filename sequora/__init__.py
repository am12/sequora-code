"""
Sequora: an evidence-based agent for biological sequence annotation.

    from sequora import analyze_sequence

    result = analyze_sequence("MKTAYIAKQR...", context="What does this protein do?")
    print(result["summary"])
    for claim in result["claims"]:
        print(claim["confidence"], claim["statement"])

The agent is a Claude model driven through the Claude Agent SDK; its 75 tools run
in six MCP servers from the ``sequora_mcp`` package. ``sequora.presets`` lists the
model setups, and the ``sequora`` command adds the data lake downloader and a tool
check (``sequora --help``).
"""

__version__ = "1.0.0"

from .keys import load_keys

# High-level API (recommended)
from .api import (
    # Preset API (recommended)
    analyze_sequence,
    estimate_cost,
    # Legacy API (backward compatibility)
    interpret_sequence,
    interpret_sequence_async,
    interpret_and_report,
    analyze_batch,
    interpret_sequence_actor_critic,
    interpret_sequence_actor_critic_async,
    estimate_analysis_cost,
)

# Agent class (advanced usage)
from .agent import (
    SequenceAnalysisAgent,
    analyze_sequence_sync,
    SYSTEM_PROMPT,
    get_mcp_server_configs,
    get_allowed_tools,
)
from .critic_agent import CriticAgent
# One critic with two review modes; CriticAgent remains the VERIFY backend.
from .critic import Critic, CriticMode
from .verification import VerificationPolicy

# Exploration agent (meta-analysis and open-ended questions)
from .exploration_agent import (
    ExplorationAgent,
    CriticAgent as ExplorationCriticAgent,
    explore_with_critique,
    explore_experiment,
)

# UI Wrapper (for frontend integration)
from .ui import UIWrapper, AnalysisConfig, quick_analyze

# Structured output types
from .schemas.claims import (
    Claim,
    ClaimType,
    Evidence,
    EvidenceType,
    InterpretationResult,
    ToolCall,
)

__all__ = [
    "__version__",
    "load_keys",
    # Preset API (recommended)
    "analyze_sequence",
    "estimate_cost",
    # High-level API (legacy - backward compatibility)
    "interpret_sequence",
    "interpret_sequence_async",
    "interpret_and_report",
    "analyze_batch",
    "interpret_sequence_actor_critic",
    "interpret_sequence_actor_critic_async",
    "estimate_analysis_cost",
    # Agent
    "SequenceAnalysisAgent",
    "analyze_sequence_sync",
    "SYSTEM_PROMPT",
    "get_mcp_server_configs",
    "get_allowed_tools",
    "CriticAgent",
    "Critic",
    "CriticMode",
    "VerificationPolicy",
    # Exploration Agent
    "ExplorationAgent",
    "ExplorationCriticAgent",
    "explore_with_critique",
    "explore_experiment",
    # UI Wrapper
    "UIWrapper",
    "AnalysisConfig",
    "quick_analyze",
    # Types
    "Claim",
    "ClaimType",
    "Evidence",
    "EvidenceType",
    "InterpretationResult",
    "ToolCall",
]
