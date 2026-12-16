"""
Sequora's sequence analysis agent.

A Claude model runs inside the Claude Agent SDK (ClaudeSDKClient), reaches the
75 tools through the six MCP servers in sequora_mcp, and returns structured
claims parsed from its final answer. Hooks record every tool call and its result.
"""

import os
import ast
import re
import sys
import json
import time
import asyncio
import logging
import tempfile
import hashlib
from pathlib import Path
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

# Claude Agent SDK imports
from claude_agent_sdk import (
    ClaudeSDKClient,
    ClaudeAgentOptions,
    AssistantMessage,
    TextBlock,
    ToolUseBlock,
    ToolResultBlock,
    ResultMessage,
    SystemMessage,
    ThinkingBlock,
    HookMatcher,
    HookContext,
    PreToolUseHookInput,
    PostToolUseHookInput,
    PostToolUseFailureHookInput,
)
from claude_agent_sdk.types import McpStdioServerConfig, McpHttpServerConfig
from sequora_mcp.paths import ENV_VARS as PATH_ENV_VARS

# Fallback models for graceful degradation when newer model IDs are unavailable
_MODEL_FALLBACKS: Dict[str, str] = {
    "claude-sonnet-4-6": "claude-sonnet-4-5",
    "claude-haiku-4-5-20251001": "claude-haiku-4-5",
}

# Effort used when none is given. These models take adaptive thinking and effort rather than a
# fixed thinking budget. claude-sonnet-5-5 rejects budget_tokens and thinking={"type": "disabled"}
# with a 400, so it must always go through the adaptive path; "xhigh" exists only on 5-series models.
_DEFAULT_EFFORT: Dict[str, str] = {
    "claude-sonnet-4-6": "medium",
    "claude-sonnet-5-5": "high",
}
_ADAPTIVE_ONLY_MODELS = frozenset({"claude-sonnet-5-5"})

# The model behind every analysis unless a preset or caller picks another.
DEFAULT_MODEL = "claude-sonnet-5-5"


def claude_cli_path() -> Optional[str]:
    """The Claude Code CLI to run: SEQUORA_CLAUDE_CLI if set, else the SDK's bundled CLI.

    The bundled CLI is the version the locked claude-agent-sdk was released with, so
    every installation runs the same harness, whatever else is on PATH.
    """
    return os.environ.get("SEQUORA_CLAUDE_CLI") or None


def thinking_options(model: str, effort: Optional[str] = None,
                     max_thinking_tokens: Optional[int] = None) -> Dict[str, Any]:
    """ClaudeAgentOptions thinking fields for agents that do not set effort themselves.

    Adaptive-only models reject a fixed thinking budget, so they get adaptive
    thinking at ``effort`` (or the model's default); others keep the token budget.
    """
    if model in _ADAPTIVE_ONLY_MODELS:
        return {"thinking": {"type": "adaptive"}, "max_thinking_tokens": None,
                "effort": effort or _DEFAULT_EFFORT[model]}
    return {"max_thinking_tokens": max_thinking_tokens}

# Local imports for structured output
from .schemas.claims import (
    Claim, ClaimType, Evidence, EvidenceType,
    InterpretationResult, ToolCall
)
from .schemas.reasoning import ReasoningLogger
from .verification import normalize_tool_response
from .config import CLAUDE_EFFORT
from .confidence_postprocessor import apply_confidence_calibration

logger = logging.getLogger(__name__)

# Keep large sequences out of the prompt; provide a file path instead.
INLINE_SEQUENCE_LIMIT = 2000
SEQUENCE_PREVIEW_CHARS = 500


# =============================================================================
# SYSTEM PROMPT FOR AUTONOMOUS BIOINFORMATICS ANALYSIS
# =============================================================================

SYSTEM_PROMPT = (Path(__file__).parent / "system_prompt.txt").read_text(encoding="utf-8")


# =============================================================================
# MCP SERVER CONFIGURATION
# =============================================================================

PAPERCLIP_URL = "https://paperclip.gxl.ai/mcp"

# Paperclip read-only tools. Ported from the Acropora de novo development arm
# (case_studies/02_acropora_hyacinthus/.../scripts/denovo_v2.py), which is the only
# place paperclip has actually been driven successfully. The previous config here
# registered a single tool named "mcp__paperclip__paperclip", which matches nothing
# paperclip serves, so no paperclip tool was ever callable even when opted in.
PAPERCLIP_READ_TOOLS = [
    "search", "lookup", "grep", "cat", "head", "tail", "ls", "tree", "evidence",
    "map", "reduce", "filter", "refine", "results", "scan", "sql", "intersect",
    "subtract", "merge", "status", "ask-image", "library", "git_citations",
    "git_log", "git_history", "git_status",
]

# Tools that mutate the shared paperclip account. The de novo arm disallows these
# explicitly rather than trusting the model not to call them; an analysis agent has
# no reason to delete or re-share a library.
PAPERCLIP_WRITE_TOOLS = [
    "rm", "mv", "cp", "mkdir", "share", "unshare", "import", "request-upload",
    "complete-upload", "library_rematch", "library_remove", "git", "git_add",
    "git_branch", "git_commit", "git_export", "git_init", "git_merge", "git_remove",
]


def get_paperclip_key() -> Optional[str]:
    """Paperclip API key from PAPERCLIP_API_KEY or ~/.keys/paperclip.key."""
    key = os.environ.get("PAPERCLIP_API_KEY")
    if key and key.strip():
        return key.strip()
    try:
        from sequora_mcp.middleware.auth import load_key
        key = load_key("paperclip")
        if key and key.strip():
            return key.strip()
    except Exception:
        pass
    path = Path.home() / ".keys" / "paperclip.key"
    try:
        if path.exists():
            key = path.read_text().strip()
            return key or None
    except OSError:
        pass
    return None


def _paperclip_server_config() -> Optional[McpHttpServerConfig]:
    """Paperclip HTTP config, or None when no credential is available.

    The previous config sent NO auth header, so paperclip returned 401 even when a
    caller explicitly opted in -- the server was effectively dead on arrival. The
    de novo arm authenticates with an X-API-Key header, which is what works.
    Returning None when unkeyed keeps an unreachable server out of the config
    entirely (an unreachable MCP server makes the agent abandon MCP and drive Bash
    by hand: 44 calls / $0.3148 measured 2026-11-07).
    """
    key = get_paperclip_key()
    if not key:
        return None
    return McpHttpServerConfig(
        type="http",
        url=PAPERCLIP_URL,
        headers={"X-API-Key": key},
    )


def get_paperclip_disallowed_tools() -> List[str]:
    """Fully-qualified paperclip tools that must never be called."""
    return [f"mcp__paperclip__{t}" for t in PAPERCLIP_WRITE_TOOLS]


def paperclip_in_play(server_names: Optional[List[str]] = None) -> bool:
    """Whether paperclip should be started for this server selection.

    Credential-gated, not opt-in. The system prompt names paperclip as the first choice for
    literature evidence, so leaving it out of the default set made the prompt point at a
    server that was never started: measured over studies 05 and 06 (5,297 C. auris proteins,
    2026-12), not one paperclip call was made and search_pubmed carried all literature work.

    What the opt-in default was protecting against -- a keyless install registering a server
    that 401s, which makes the agent abandon MCP and drive Bash by hand (44 calls, $0.3148,
    2026-11-07) -- is already handled by the key check here and in _paperclip_server_config():
    with no credential paperclip is left out exactly as before. Callers that name servers
    explicitly still have to name paperclip to get it.
    """
    if server_names is not None and "paperclip" not in server_names:
        return False
    if get_paperclip_key():
        return True
    if server_names is not None:
        logger.warning(
            "paperclip was requested but no API key was found "
            "(PAPERCLIP_API_KEY or ~/.keys/paperclip.key); "
            "skipping it so the agent does not call an unauthenticated server"
        )
    else:
        logger.info(
            "paperclip has no API key (PAPERCLIP_API_KEY or ~/.keys/paperclip.key); "
            "literature evidence will come from the literature-utilities server instead"
        )
    return False


def get_mcp_server_configs(server_names: Optional[List[str]] = None) -> Dict[str, McpStdioServerConfig]:
    """
    Get MCP server configurations for Claude Agent SDK.

    Args:
        server_names: If given, only start/connect these servers (by name, e.g.
            ["sequence-search", "protein-analysis"]) instead of all 6 + paperclip.
            Connecting fewer servers shortens the startup/registration window and
            reduces ToolSearch resolving against tools that haven't finished
            registering yet (see benchmark/01_cafa's cutoff run: all 4 ToolSearch
            failures out of 40 runs showed the needed server still listed under
            `pending_mcp_servers` at query time; 0 of 36 successes did).

    Returns:
        Dict mapping server names to McpStdioServerConfig objects
    """
    # Get the sequora root directory
    sequora_root = Path(__file__).parent.parent.absolute()

    # Get current Python interpreter to ensure conda environment is inherited
    python_executable = sys.executable

    # Build MINIMAL environment to avoid "Argument list too long" error
    # Only include essential variables needed for MCP servers to run
    essential_vars = [
        "PATH", "HOME", "USER", "SHELL", "PWD",
        "PYTHONPATH", "PYTHONHOME",
        "ANTHROPIC_API_KEY",
        # Optional service keys and the contact address EBI job submissions require;
        # keys can also live in ~/.keys/<service>.key.
        "NCBI_API_KEY", "NCBI_EMAIL", "OMIM_API_KEY", "BIOGRID_API_KEY", "EBI_CONTACT_EMAIL",
        # Explicitly preserve pinned benchmark resources across MCP processes.
        "SEQUORA_KNOWLEDGE_CUTOFF", "SEQUORA_SNAPSHOT_DIR", "SEQUORA_GO_SNAPSHOT",
        "SEQUORA_GO_ONTOLOGY", "SEQUORA_GO_EVIDENCE_POLICY", "SEQUORA_CAFA_REFERENCE_DIR",
        "MMSEQS_DB", "MMSEQS_BIN", "MMSEQS_THREADS", "HMMER_NCPU",
        # Variant tools: ClinVar-free runs (VEP benchmark) and the local AlphaMissense table.
        "SEQUORA_DISABLE_CLINVAR", "SEQUORA_ALPHAMISSENSE_INDEX",
        # Data, database and model locations (sequora_mcp/paths.py).
        *PATH_ENV_VARS,
        # Conda/virtual environment
        "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_EXE", "CONDA_PYTHON_EXE",
        "CONDA_SHLVL", "CONDA_PROMPT_MODIFIER",
        "VIRTUAL_ENV",
        # Locale
        "LANG", "LC_ALL", "LC_CTYPE",
        # Temp directories
        "TMPDIR", "TEMP", "TMP",
        # Library paths (needed for compiled libraries)
        "LD_LIBRARY_PATH", "LIBRARY_PATH",
        # SSL/certificates
        "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
        # HTTP proxy (if needed)
        "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
        "http_proxy", "https_proxy", "no_proxy",
    ]

    env = {}
    for var in essential_vars:
        if var in os.environ:
            env[var] = os.environ[var]

    # Tools run programs such as minimap2 and blastn by name. Put this environment's
    # bin/ first so they resolve even when the agent was started by absolute path
    # rather than from an activated environment.
    env_bin = str(Path(python_executable).parent)
    env["PATH"] = os.pathsep.join(
        [env_bin] + [d for d in env.get("PATH", "").split(os.pathsep) if d and d != env_bin])

    # Set PWD explicitly to sequora root
    env["PWD"] = str(sequora_root)

    # Ensure PYTHONPATH includes sequora root
    current_pythonpath = env.get("PYTHONPATH", "")
    if str(sequora_root) not in current_pythonpath:
        env["PYTHONPATH"] = f"{sequora_root}:{current_pythonpath}" if current_pythonpath else str(sequora_root)

    all_configs = {
        "sequence-search": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.sequence_search_server"],
            env=env,
        ),
        "genome-annotation": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.genome_annotation_server_v2"],
            env=env,
        ),
        "protein-analysis": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.protein_analysis_server"],
            env=env,
        ),
        "variant-regulation": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.variant_regulation_server"],
            env=env,
        ),
        "pathways-disease": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.pathways_disease_server"],
            env=env,
        ),
        "literature-utilities": McpStdioServerConfig(
            command=python_executable,
            args=["-m", "sequora_mcp.servers.literature_utilities_server"],
            env=env,
        ),
        "paperclip": _paperclip_server_config(),
    }
    if all_configs["paperclip"] is None:
        del all_configs["paperclip"]

    # paperclip is credential-gated rather than opt-in: in the default set when a key
    # exists, absent when it does not (see paperclip_in_play). A keyless install never
    # registers it, which is what the earlier opt-in default was protecting against.
    if not paperclip_in_play(server_names):
        all_configs.pop("paperclip", None)
    if server_names is None:
        return all_configs
    return {name: cfg for name, cfg in all_configs.items() if name in server_names}


LOCAL_SERVER_MODULES = {
    "sequence-search": "sequora_mcp/servers/sequence_search_server.py",
    "genome-annotation": "sequora_mcp/servers/genome_annotation_server_v2.py",
    "protein-analysis": "sequora_mcp/servers/protein_analysis_server.py",
    "variant-regulation": "sequora_mcp/servers/variant_regulation_server.py",
    "pathways-disease": "sequora_mcp/servers/pathways_disease_server.py",
    "literature-utilities": "sequora_mcp/servers/literature_utilities_server.py",
}


def get_allowed_tools(server_names: Optional[List[str]] = None) -> List[str]:
    """
    Get list of allowed MCP tool names for Claude Agent SDK.

    Tool names follow the pattern: mcp__{server_name}__{tool_name}

    Args:
        server_names: If given, only discover tools from these servers (must match
            the same subset passed to get_mcp_server_configs(), or allowed_tools
            will list tools whose server was never started).

    Returns:
        List of allowed tool name strings
    """
    server_module_map = LOCAL_SERVER_MODULES
    if server_names is not None:
        server_module_map = {
            name: path for name, path in server_module_map.items() if name in server_names
        }

    repo_root = Path(__file__).resolve().parent.parent
    tools: List[str] = []

    for server_name, rel_path in server_module_map.items():
        file_path = repo_root / rel_path
        if not file_path.exists():
            logger.warning("MCP server module missing while building allowed tools: %s", file_path)
            continue

        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to parse MCP server module %s: %s", file_path, exc)
            continue

        for node in tree.body:
            if not isinstance(node, ast.FunctionDef):
                continue

            has_mcp_tool_decorator = False
            for dec in node.decorator_list:
                if isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute):
                    if isinstance(dec.func.value, ast.Name) and dec.func.value.id == "mcp" and dec.func.attr == "tool":
                        has_mcp_tool_decorator = True
                        break
                elif isinstance(dec, ast.Attribute):
                    if isinstance(dec.value, ast.Name) and dec.value.id == "mcp" and dec.attr == "tool":
                        has_mcp_tool_decorator = True
                        break

            if has_mcp_tool_decorator:
                tools.append(f"mcp__{server_name}__{node.name}")

    # External MCP servers (not discoverable by AST parsing). Gated by the same
    # predicate get_mcp_server_configs uses, so the allowed list can never name tools
    # whose server was not started -- the agent would attempt them and fail.
    # Only the read-only tools are allowed; the account-mutating ones are returned
    # by get_paperclip_disallowed_tools() for the caller to pass as disallowed_tools.
    if paperclip_in_play(server_names):
        tools.extend(f"mcp__paperclip__{t}" for t in PAPERCLIP_READ_TOOLS)

    deduped = sorted(set(tools))
    logger.info("Discovered %d allowed MCP tools from server modules", len(deduped))
    return deduped


# =============================================================================
# SEQUENCE ANALYSIS AGENT
# =============================================================================

@dataclass
class ToolUsageTracker:
    """Tracks tool usage during analysis for structured output."""
    tool_calls: List[ToolCall] = field(default_factory=list)
    thinking_blocks: List[str] = field(default_factory=list)
    call_id_to_index: Dict[str, int] = field(default_factory=dict)

    def add_tool_use(self, name: str, input_params: Dict[str, Any], call_id: Optional[str] = None):
        """Record a tool use request."""
        self.tool_calls.append(ToolCall(
            tool_name=name,
            input_params=input_params,
            success=False,  # Will be updated when result arrives
            result_summary="Pending",
        ))
        if call_id:
            self.call_id_to_index[call_id] = len(self.tool_calls) - 1

    def update_tool_result(
        self,
        success: bool,
        summary: str,
        error: Optional[str] = None,
        call_id: Optional[str] = None,
    ):
        """Update a tool call with its result."""
        if not self.tool_calls:
            return

        if call_id and call_id in self.call_id_to_index:
            idx = self.call_id_to_index[call_id]
        else:
            idx = len(self.tool_calls) - 1

        self.tool_calls[idx].success = success
        self.tool_calls[idx].result_summary = summary
        self.tool_calls[idx].error = error

    def add_thinking(self, thinking: str):
        """Record a thinking block."""
        self.thinking_blocks.append(thinking)


class SequenceAnalysisAgent:
    """
    Autonomous sequence analysis agent using Claude Agent SDK.

    This is the core Sequora agent. It:
    - Uses ClaudeSDKClient for session management
    - Connects to the six MCP servers for bioinformatics tools
    - Produces structured claims with evidence citations
    - Provides complete reasoning traces for interpretability

    Example:
        async with SequenceAnalysisAgent() as agent:
            result = await agent.analyze_sequence(
                sequence="ATGCGATCGATCG...",
                context="Identify this gene and predict its function"
            )
            print(result.summary)
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_turns: int = 25,
        max_thinking_tokens: int = 10000,
        permission_mode: str = "acceptEdits",
        cwd: Optional[str] = None,
        # Backward-compatibility / legacy options
        api_key: Optional[str] = None,
        use_mock_tools: bool = False,
        enable_thinking: bool = True,
        thinking_budget: Optional[int] = None,
        shared_cache: Optional[Any] = None,
        system_prompt: Optional[str] = None,
        fallback_model: Optional[str] = None,
        mcp_servers_subset: Optional[List[str]] = None,
        cutoff_guard: Optional[Any] = None,
        verification_ledger: Optional[Any] = None,
        max_budget_usd: Optional[float] = None,
        task_mode: str = "analysis",
        calibrate_confidence: bool = True,
        require_mcp_servers: bool = False,
        reasoning_effort: Optional[str] = None,
        **kwargs: Any,
    ):
        """
        Initialize the sequence analysis agent.

        Args:
            model: Claude model to use (default: claude-sonnet-5-5)
            max_turns: Maximum conversation turns (default: 25)
            max_thinking_tokens: Legacy fixed thinking budget (default: 10000).
                Adaptive reasoning_effort controls Sonnet 4.6 instead of this budget.
            permission_mode: Permission mode for tool execution (default: acceptEdits)
            cwd: Working directory for the agent (default: sequora root)
            fallback_model: Model to use if primary model is unavailable.
                Defaults to the registered fallback for the primary model.
            mcp_servers_subset: Only start/connect these MCP servers instead of all
                6 + paperclip (e.g. ["sequence-search", "protein-analysis"]). Use
                when a task only needs a couple of servers -- fewer servers means a
                shorter startup window, which reduces ToolSearch resolving before
                the needed server has finished registering (see agent.py's
                get_mcp_server_configs() docstring).
            cutoff_guard: Optional sequora.cutoff_guard.CutoffGuard enforcing a
                temporal knowledge cutoff across the whole tool suite (hard-denies
                answer-lookup tools, date-filters literature search, redacts
                post-cutoff content). Used by the CAFA novel-target benchmark so the
                full architecture can run without being able to look up the answer.
                None (default) disables all cutoff enforcement.
            task_mode: "analysis" (default) asks for a comprehensive characterization
                of the sequence. "qa" is for short-answer questions (e.g. GeneTuring):
                the prompt asks the model to follow the context's instructions and
                answer, instead of also characterizing the sequence.
            calibrate_confidence: Apply the bundled deterministic confidence head
                after synthesis (default True). Unsupported claims retain raw scores;
                result.confidence_calibration records applicability and original values.
            reasoning_effort: Explicit adaptive reasoning effort. Sonnet 4.6 defaults
                to medium, matching the repaired confidence-calibration study; Sonnet 5.5
                defaults to high, the API default (it also accepts xhigh, and ignores
                max_thinking_tokens / thinking_budget). Other models preserve their
                existing settings when omitted.
        """
        if task_mode not in ("analysis", "qa"):
            raise ValueError(f"task_mode must be 'analysis' or 'qa', got {task_mode!r}")
        self.task_mode = task_mode
        if not isinstance(calibrate_confidence, bool):
            raise TypeError("calibrate_confidence must be a bool")
        self.calibrate_confidence = calibrate_confidence
        self.model = model
        self.reasoning_effort = reasoning_effort or _DEFAULT_EFFORT.get(model)
        valid_efforts = (None, "low", "medium", "high", "max") + (("xhigh",) if model in _ADAPTIVE_ONLY_MODELS else ())
        if self.reasoning_effort not in valid_efforts:
            raise ValueError("Invalid reasoning_effort")
        if model in _ADAPTIVE_ONLY_MODELS and not enable_thinking:
            raise ValueError(f"{model} always uses adaptive thinking; enable_thinking=False is not supported")
        self.fallback_model = fallback_model
        self.max_turns = max_turns
        self.mcp_servers_subset = mcp_servers_subset
        self.require_mcp_servers = require_mcp_servers
        # Populated from the SDK init SystemMessage: {server_name: status}.
        self.mcp_server_status: Dict[str, str] = {}
        self.cutoff_guard = cutoff_guard
        self.verification_ledger = verification_ledger
        self.max_budget_usd = max_budget_usd
        # Legacy compatibility
        self.api_key = api_key
        self.use_mock_tools = use_mock_tools
        self.enable_thinking = enable_thinking
        self.thinking_budget = thinking_budget if thinking_budget is not None else max_thinking_tokens
        self.shared_cache = shared_cache
        self.max_thinking_tokens = self.thinking_budget if self.enable_thinking else 0
        self.permission_mode = permission_mode
        self.cwd = cwd or str(Path(__file__).parent.parent.absolute())
        self.system_prompt = system_prompt or SYSTEM_PROMPT

        if self.api_key and not os.environ.get("ANTHROPIC_API_KEY"):
            os.environ["ANTHROPIC_API_KEY"] = self.api_key

        if kwargs:
            logger.warning("Ignoring unsupported legacy SequenceAnalysisAgent args: %s", sorted(kwargs.keys()))

        # Will be set when context manager enters
        self._client: Optional[ClaudeSDKClient] = None
        self._tracker: Optional[ToolUsageTracker] = None
        self._sequence_file_path: Optional[str] = None
        self._last_prompt_metadata: Dict[str, Any] = {}
        self._last_total_cost_usd: Optional[float] = None
        self._last_num_turns: Optional[int] = None
        # Pilot-instrumentation addition (2026-08-17, case_studies/03_hadza_strains
        # pilot): raw usage/model_usage dicts from claude_agent_sdk's ResultMessage,
        # captured so real per-protein cost can be cross-checked/recomputed from
        # token counts if total_cost_usd is ever null/unreliable. Not surfaced
        # through InterpretationResult or the api.py dict formatters -- read
        # directly off the agent instance (agent._last_usage) if needed.
        self._last_usage: Optional[Dict[str, Any]] = None
        self._last_model_usage: Optional[Dict[str, Any]] = None

        logger.info(f"Sequora Agent initialized: model={model}, max_turns={max_turns}")

    async def _pre_tool_use_hook(
        self,
        hook_input: PreToolUseHookInput,
        hook_id: Optional[str],
        context: HookContext,
    ) -> Dict[str, Any]:
        """Hook called before tool execution - enforces the knowledge cutoff, if armed.

        Runs at the SDK permission layer, so a Tier A denial here is a real block, not a
        prompt-level request the model can talk itself out of.
        """
        decision = {}
        if self.cutoff_guard:
            try:
                decision = self.cutoff_guard.pre_tool_use(
                    hook_input.get("tool_name", ""), hook_input.get("tool_input", {}) or {})
            except Exception:
                decision = {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                            "permissionDecisionReason": "Knowledge-cutoff check unavailable; tool blocked."}
            if decision.get("permissionDecision") == "deny":
                return {"hookSpecificOutput": decision}
        if self.verification_ledger:
            check = self.verification_ledger.pre_tool_use(
                hook_input.get("tool_name", ""),
                decision.get("updatedInput", hook_input.get("tool_input", {})) or {},
                hook_input.get("tool_use_id") or hook_id,
            )
            if check:
                decision = check
        return {"hookSpecificOutput": decision} if decision else {}

    async def _post_tool_use_hook(
        self,
        hook_input: PostToolUseHookInput,
        hook_id: Optional[str],
        context: HookContext,
    ) -> Dict[str, Any]:
        """Hook called after successful tool execution - captures tool results."""
        guard_output: Dict[str, Any] = {}
        if self.cutoff_guard:
            try:
                guard_output = await self.cutoff_guard.post_tool_use(
                    hook_input.get("tool_name", ""),
                    hook_input.get("tool_response", {}),
                )
            except Exception as e:  # noqa: BLE001 - never let the guard break a run
                logger.error(f"cutoff_guard.post_tool_use failed: {e}")
                guard_output = {"hookEventName": "PostToolUse", "updatedMCPToolOutput": {
                    "success": False, "error": "Knowledge-cutoff check unavailable; evidence withheld."}}

        tool_response = guard_output.get("updatedToolOutput", guard_output.get(
            "updatedMCPToolOutput", hook_input.get("tool_response")))
        if self.verification_ledger:
            evidence_output = self.verification_ledger.record(
                hook_input.get("tool_name", ""), hook_input.get("tool_use_id") or hook_id, tool_response)
            guard_output["hookEventName"] = "PostToolUse"
            guard_output["additionalContext"] = "\n".join(filter(None, [
                guard_output.get("additionalContext"), evidence_output.get("additionalContext")]))
        if self._tracker:
            success, summary = normalize_tool_response(tool_response)
            self._tracker.update_tool_result(
                success=success,
                summary=summary[:6000],
                error=summary[:1000] if not success else None,
                call_id=hook_input.get("tool_use_id"),
            )
            # INFO (was debug, 2026-08-18 hang investigation): this hook -- not
            # the ToolResultBlock branch in _analyze_sequence_async's message
            # loop -- is the path that actually fires for real tool
            # completions (tool results stream back as UserMessage content,
            # not as ToolResultBlock inside AssistantMessage.content, so that
            # branch is empirically dead). At debug level this was invisible
            # under normal logging, so tool completions -- unlike tool call
            # starts -- produced no visible progress signal at all.
            logger.info(f"Tool result: {'OK' if success else 'ERROR'} {hook_input.get('tool_name')} -> {summary[:150]}")
        return {"hookSpecificOutput": guard_output} if guard_output else {}

    async def _post_tool_failure_hook(
        self,
        hook_input: PostToolUseFailureHookInput,
        hook_id: Optional[str],
        context: HookContext,
    ) -> Dict[str, Any]:
        """Hook called after failed tool execution - captures error details."""
        if self.verification_ledger:
            self.verification_ledger.record(hook_input.get("tool_name", ""),
                hook_input.get("tool_use_id") or hook_id,
                {"success": False, "error": hook_input.get("error", "Tool execution failed")})
        if self._tracker:
            error_msg = hook_input.get("error", "Unknown error")
            self._tracker.update_tool_result(
                success=False,
                summary=f"Tool failed: {error_msg}",
                error=error_msg,
                call_id=hook_input.get("tool_use_id"),
            )
            logger.info(f"Tool result: ERROR {hook_input.get('tool_name')} -> {error_msg[:150]}")
        return {}

    def _build_options(self) -> ClaudeAgentOptions:
        """Build ClaudeAgentOptions with MCP server configuration and hooks."""
        cli_path = claude_cli_path()
        logger.info(f"Claude Code CLI: {cli_path or 'bundled with claude-agent-sdk'}")

        # Get MCP tool list (combined with built-in tools)
        mcp_tools = get_allowed_tools(server_names=self.mcp_servers_subset)

        # Set up hooks to capture tool results and failures
        hooks = {
            "PreToolUse": [
                HookMatcher(
                    matcher=None,  # Match all tools
                    hooks=[self._pre_tool_use_hook],
                )
            ],
            "PostToolUse": [
                HookMatcher(
                    matcher=None,  # Match all tools
                    hooks=[self._post_tool_use_hook],
                )
            ],
            "PostToolUseFailure": [
                HookMatcher(
                    matcher=None,  # Match all tools
                    hooks=[self._post_tool_failure_hook],
                )
            ],
        }

        # Auto-derive fallback model from registry if not explicitly provided
        effective_fallback = (
            self.fallback_model
            if self.fallback_model is not None
            else _MODEL_FALLBACKS.get(self.model)
        )

        return ClaudeAgentOptions(
            model=self.model,
            fallback_model=effective_fallback,
            max_turns=self.max_turns,
            max_budget_usd=self.max_budget_usd,
            max_thinking_tokens=None if self.reasoning_effort and self.enable_thinking else self.max_thinking_tokens,
            thinking={"type": "adaptive"} if self.reasoning_effort and self.enable_thinking else None,
            effort=self.reasoning_effort,
            permission_mode=self.permission_mode,
            cwd=self.cwd,
            cli_path=cli_path,
            system_prompt={
                "type": "preset",
                "preset": "claude_code",
                "append": self.system_prompt,
            },
            mcp_servers=get_mcp_server_configs(server_names=self.mcp_servers_subset),
            allowed_tools=mcp_tools,
            # Block the paperclip tools that mutate the shared account whenever
            # paperclip is in play (ported from the de novo arm, which disallows
            # them explicitly rather than trusting the model to avoid them).
            disallowed_tools=(
                get_paperclip_disallowed_tools()
                if paperclip_in_play(self.mcp_servers_subset)
                else []
            ),
            tools=["Read", "ToolSearch"] if self.verification_ledger is not None else None,
            hooks=hooks,
            env={"CLAUDE_CODE_EFFORT_LEVEL": self.reasoning_effort or CLAUDE_EFFORT},
        )

    async def __aenter__(self):
        """Async context manager entry - connect to Claude."""
        # Validate API key early
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable not set. "
                "Set it to your Anthropic API key before creating agent."
            )

        try:
            self._client = ClaudeSDKClient(options=self._build_options())
            await self._client.connect()
            logger.info("Connected to Claude Agent SDK")
        except Exception as e:
            error_str = str(e)
            logger.error(f"Failed to connect to Claude Agent SDK: {error_str}")

            # Provide helpful error messages
            if "ANTHROPIC_API_KEY" in error_str or "authentication" in error_str.lower():
                raise RuntimeError(
                    "Failed to connect to Claude API. "
                    "Ensure ANTHROPIC_API_KEY environment variable is set correctly."
                ) from e
            elif "sequora_mcp" in error_str or "ModuleNotFoundError" in error_str:
                raise RuntimeError(
                    "Failed to start MCP servers. "
                    "Ensure sequora package is installed: pip install -e ."
                ) from e
            elif "claude" in error_str.lower() and "not found" in error_str.lower():
                raise RuntimeError(
                    "Claude Code CLI not found. The claude-agent-sdk package bundles one; "
                    "reinstall the environment, or point SEQUORA_CLAUDE_CLI at an installed `claude`."
                ) from e
            else:
                raise RuntimeError(f"Connection failed: {error_str}") from e

        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit - disconnect from Claude."""
        if self._client:
            try:
                await self._client.disconnect()
                logger.info("Disconnected from Claude Agent SDK")
            except Exception as e:
                # Log but don't raise - allow original exception to propagate
                logger.error(f"Error during disconnect (ignoring): {e}")
            finally:
                self._client = None
        return False  # Don't suppress exceptions

    async def _analyze_sequence_async(
        self,
        sequence: str,
        context: Optional[str] = None,
    ) -> InterpretationResult:
        """
        Analyze a DNA or protein sequence.

        Args:
            sequence: DNA or protein sequence string
            context: Optional user context/instruction about the sequence

        Returns:
            InterpretationResult with claims, summary, and reasoning trace
        """
        if not self._client:
            raise RuntimeError("Agent not connected. Use 'async with SequenceAnalysisAgent() as agent:'")

        start_time = time.time()
        self._last_total_cost_usd = None
        self._last_num_turns = None
        self._last_usage = None
        self._last_model_usage = None

        # Clean sequence
        sequence = self._clean_sequence(sequence)

        # Initialize tracker for this analysis
        self._tracker = ToolUsageTracker()

        # Initialize reasoning logger
        reasoning_logger = ReasoningLogger(
            task_id=f"seq_{abs(hash(sequence)) % 100000000}",
            sequence=sequence[:100],
            instruction=context or "Analyze this sequence"
        )

        # Build user prompt (avoid huge inline sequences)
        prompt_sequence, sequence_path, prompt_truncated = self._prepare_sequence_for_prompt(sequence)
        self._last_prompt_metadata = {
            "inline_sequence": not prompt_truncated,
            "sequence_path": sequence_path,
            "sequence_length": len(sequence),
        }
        user_prompt = self._build_user_prompt(prompt_sequence, context)

        # Send query to Claude
        logger.info(f"Analyzing sequence ({len(sequence)} residues)...")
        await self._client.query(user_prompt)

        # Process all messages from the response
        #
        # Progress logging (2026-08-18 hang investigation): a real analyze_sequence()
        # call can legitimately run 3-4+ minutes (comprehensive multi-tool analysis,
        # slow external APIs, long model reasoning) but previously emitted NOTHING
        # between "Analyzing sequence..." and "Analysis complete" -- a normal
        # successful run was indistinguishable from a genuine hang to anyone
        # watching logs. These INFO lines make in-progress tool activity visible.
        # NOTE: they do NOT cover time spent purely inside a single ThinkingBlock
        # (receive_response() yields fully-assembled messages, not incremental
        # stream deltas) -- a long single-turn reasoning phase is still a silent
        # gap.
        final_chunks: List[str] = []
        execution_status = "incomplete"
        async for message in self._client.receive_response():
            if isinstance(message, SystemMessage) and getattr(message, "subtype", None) == "init":
                # MCP preflight, ported from the Acropora de novo arm. A server that
                # fails to start degrades the run silently: the agent just stops using
                # those tools and (measured) falls back to driving Bash by hand. The
                # old smoke test only checked servers were CONFIGURED, which missed
                # the 2026-10-26 incident where the env became a symlink the container
                # could not follow and every server failed to start.
                self.mcp_server_status = {
                    s.get("name"): s.get("status")
                    for s in (message.data or {}).get("mcp_servers", [])
                    if s.get("name")
                }
                expected = self.mcp_servers_subset or [
                    n for n in get_mcp_server_configs().keys()
                ]
                bad = {
                    n: self.mcp_server_status.get(n, "missing")
                    for n in expected
                    if self.mcp_server_status.get(n) != "connected"
                }
                if bad:
                    msg = (
                        "MCP preflight: %d of %d expected server(s) not connected: %s. "
                        "Tool coverage for this run is reduced." % (
                            len(bad), len(expected),
                            ", ".join(f"{n}={s}" for n, s in sorted(bad.items())),
                        )
                    )
                    if self.require_mcp_servers:
                        raise RuntimeError(msg + " (require_mcp_servers=True)")
                    logger.warning(msg)
                else:
                    logger.info(
                        "MCP preflight: all %d expected server(s) connected", len(expected)
                    )
            elif isinstance(message, AssistantMessage):
                for block in message.content:
                    if isinstance(block, TextBlock):
                        final_chunks.append(block.text)
                    elif isinstance(block, ThinkingBlock):
                        self._tracker.add_thinking(block.thinking)
                        reasoning_logger.log_task_analysis(block.thinking[:500])
                        logger.info(f"Thinking ({len(block.thinking or '')} chars)...")
                    elif isinstance(block, ToolUseBlock):
                        call_id = getattr(block, "id", None)
                        self._tracker.add_tool_use(block.name, block.input, call_id=call_id)
                        reasoning_logger.log_tool_execution(
                            block.name,
                            f"Called with {len(block.input)} parameters"
                        )
                        logger.info(f"Tool call #{len(self._tracker.tool_calls)}: {block.name}")
                    elif isinstance(block, ToolResultBlock):
                        is_error = bool(getattr(block, "is_error", False))
                        tool_use_id = getattr(block, "tool_use_id", None)
                        summary = self._summarize_tool_result_content(getattr(block, "content", None))
                        self._tracker.update_tool_result(
                            success=not is_error,
                            summary=summary,
                            error=summary if is_error else None,
                            call_id=tool_use_id,
                        )
                        logger.info(f"Tool result {'ERROR' if is_error else 'OK'}: {summary[:150]}")
            elif isinstance(message, ResultMessage):
                execution_status = "failed" if getattr(message, "is_error", False) else getattr(message, "subtype", "success")
                cost = message.total_cost_usd
                cost_str = f"${cost:.4f}" if cost is not None else "unknown"
                logger.info(f"Analysis complete: {message.num_turns} turns, {cost_str}")
                self._last_total_cost_usd = message.total_cost_usd
                self._last_num_turns = message.num_turns
                self._last_usage = message.usage
                self._last_model_usage = message.model_usage

        final_text = "\n".join(final_chunks).strip()

        # Parse final response to extract claims
        claims, summary, confidence = self._parse_claims_response(final_text)

        # Finalize reasoning trace
        reasoning_trace = reasoning_logger.finalize()

        # Collect all evidence
        all_evidence = []
        for claim in claims:
            all_evidence.extend(claim.evidence)

        # Create InterpretationResult
        processing_time = time.time() - start_time

        result = InterpretationResult(
            input_sequence=sequence,
            sequence_length=len(sequence),
            claims=claims,
            summary=summary,
            agents_used=["sequence_analysis_agent"],
            total_evidence_sources=len(set(f"{e.source}:{e.source_id}" for e in all_evidence)),
            processing_time=processing_time,
            total_cost_usd=self._last_total_cost_usd,
            num_turns=self._last_num_turns,
            mean_confidence=confidence,
            min_agreement_ratio=1.0,
            references=all_evidence,
            tool_calls=self._tracker.tool_calls,
            total_tools_called=len(self._tracker.tool_calls),
            reasoning_trace=reasoning_trace,
        )
        # Pilot-instrumentation addition (2026-08-17): attach raw usage dicts as
        # dynamic attributes (not declared dataclass fields) so callers that need
        # token-level cost cross-checking don't have to reach into the agent
        # instance separately. Mirrors CriticOutput.usage/model_usage.
        result.usage = self._last_usage
        result.model_usage = self._last_model_usage
        result.execution_status = execution_status
        self._cleanup_sequence_file()
        apply_confidence_calibration(
            result, model=self.model, system_prompt=self.system_prompt,
            task_mode=self.task_mode, enabled=self.calibrate_confidence,
            standard_prompt=self.system_prompt == SYSTEM_PROMPT,
            reasoning_effort=self.reasoning_effort if self.enable_thinking else "disabled",
        )
        return result

    def analyze_sequence(
        self,
        sequence: str,
        context: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> Any:
        """
        Backward-compatible entry point.

        - If connected via async context manager, returns coroutine for awaiting.
        - Otherwise, runs synchronously via an internal async wrapper.

        Args:
            timeout: Optional hard wall-clock timeout in seconds for the whole
                call. If exceeded, raises asyncio.TimeoutError instead of
                blocking unbounded. Default (None) preserves the original
                unbounded behavior -- added 2026-08-18 as part of the hang
                investigation: a real
                analyze_sequence() call can legitimately take 3-4+ minutes, so
                there is no safe universal default to enforce automatically,
                but callers now have a way to bound it explicitly.
        """
        if self._client is not None:
            coro = self._analyze_sequence_async(sequence, context)
            if timeout is not None:
                return asyncio.wait_for(coro, timeout=timeout)
            return coro
        return self.analyze_sequence_sync(sequence, context, timeout=timeout)

    async def analyze_sequence_async(
        self,
        sequence: str,
        context: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> InterpretationResult:
        """Explicit async API for callers that prefer clear coroutine naming.

        Args:
            timeout: Optional hard wall-clock timeout in seconds (see analyze_sequence).
        """
        coro = self._analyze_sequence_async(sequence, context)
        if timeout is not None:
            return await asyncio.wait_for(coro, timeout=timeout)
        return await coro

    def analyze_sequence_sync(
        self,
        sequence: str,
        context: Optional[str] = None,
        timeout: Optional[float] = None,
    ) -> InterpretationResult:
        """Synchronous API that manages the async client lifecycle per call.

        Args:
            timeout: Optional hard wall-clock timeout in seconds. If exceeded,
                the coroutine is cancelled and asyncio.TimeoutError is raised
                instead of blocking forever. Default (None) preserves the
                original unbounded behavior. Mirrors the timeout= parameter
                already supported by the module-level analyze_sequence_sync()
                free function below -- this closes the same gap for callers
                using the class API directly.
        """
        async def _run() -> InterpretationResult:
            async with SequenceAnalysisAgent(
                model=self.model,
                max_turns=self.max_turns,
                max_thinking_tokens=self.max_thinking_tokens,
                permission_mode=self.permission_mode,
                cwd=self.cwd,
                api_key=self.api_key,
                use_mock_tools=self.use_mock_tools,
                enable_thinking=self.enable_thinking,
                thinking_budget=self.thinking_budget,
                shared_cache=self.shared_cache,
                system_prompt=self.system_prompt,
                mcp_servers_subset=self.mcp_servers_subset,
                cutoff_guard=self.cutoff_guard,
                verification_ledger=self.verification_ledger,
                max_budget_usd=self.max_budget_usd,
                task_mode=self.task_mode,
                calibrate_confidence=self.calibrate_confidence,
                reasoning_effort=self.reasoning_effort,
            ) as agent:
                coro = agent._analyze_sequence_async(sequence, context)
                if timeout is not None:
                    return await asyncio.wait_for(coro, timeout=timeout)
                return await coro

        return asyncio.run(_run())

    def _clean_sequence(self, sequence: str) -> str:
        """Clean and normalize sequence."""
        return re.sub(r'[^A-Za-z]', '', sequence.upper())

    def _build_user_prompt(self, sequence: str, context: Optional[str]) -> str:
        """Build user prompt for Claude.

        `sequence` comes from _prepare_sequence_for_prompt: the full sequence when
        it fits inline, otherwise a preview plus a file path. Truncating it again
        here hid residues 501-2000 from the agent with no path to the rest.
        """
        seq_length = self._last_prompt_metadata.get("sequence_length", len(sequence))
        seq_label = "Sequence (preview)" if self._last_prompt_metadata.get("sequence_path") else "Sequence"

        prompt = f"""Analyze this biological sequence:

{seq_label}: {sequence}
Length: {seq_length} residues
"""

        if context:
            prompt += f"\nContext/Instruction: {context}\n"

        if self._last_prompt_metadata.get("sequence_path"):
            prompt += (
                f"\nFull sequence is stored at: {self._last_prompt_metadata['sequence_path']}\n"
                "Use the Read tool to load the full sequence for any tool calls.\n"
            )

        if self.task_mode == "qa":
            # Short-answer questions: the comprehensive-analysis steps below pulled
            # Haiku into characterizing the input after it already had the answer
            # (GeneTuring smoke test 2026-10-06), running out of turns unanswered.
            prompt += """
This is a question-answering task, not a sequence characterization:
1. Follow the Context/Instruction above -- call only the tools it needs
2. Answer the question; do not identify or characterize the input beyond that
3. Put the bare answer in the "summary" field; "claims" may be empty
"""
        else:
            prompt += """
Please perform a comprehensive analysis:
1. Determine if this is DNA/RNA or protein
2. Use the MCP bioinformatics tools to identify and characterize the sequence
3. Gather evidence about function, domains, pathways, and features
4. Generate structured claims with supporting evidence
"""
        prompt += """
**CRITICAL: Your final response MUST be a valid JSON object with this exact structure:**

```json
{
  "claims": [
    {
      "claim_type": "GENE_IDENTITY|HOMOLOGY|FUNCTION|PATHWAY|PROCESS|DOMAIN|MOTIF|SECONDARY|PROMOTER|ENHANCER|BINDING_SITE|VARIANT|PATHOGENICITY|EXPRESSION|REGULATION|LOCALIZATION|INTERACTION|CONSERVATION",
      "statement": "Clear statement with inline citations like [UniProt:P04637]",
      "confidence": 0.85,
      "evidence": [
        {
          "evidence_type": "SEQUENCE_ALIGNMENT|DATABASE_ANNOTATION|LITERATURE|MOTIF_MATCH",
          "source": "Database name (UniProt, PubMed, BLAST, etc.)",
          "source_id": "Accession or PMID",
          "description": "What this evidence shows"
        }
      ]
    }
  ],
  "summary": "Natural language summary paragraph with inline citations [Source:ID]",
  "mean_confidence": 0.85
}
```

Every claim MUST have at least one piece of supporting evidence. Use ONLY the MCP bioinformatics tools available to you."""

        return prompt

    def _prepare_sequence_for_prompt(self, sequence: str) -> tuple[str, Optional[str], bool]:
        """Prepare a sequence for prompting, writing to file if too large."""
        if len(sequence) <= INLINE_SEQUENCE_LIMIT:
            return sequence, None, False

        # Write to a temp file in cwd for model access via Read tool
        seq_hash = hashlib.sha1(sequence.encode()).hexdigest()[:10]
        file_path = Path(self.cwd) / f".sequora_sequence_{seq_hash}.fasta"

        if not file_path.exists():
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(">sequence\n")
                f.write(sequence + "\n")

        self._sequence_file_path = str(file_path)
        preview = sequence[:SEQUENCE_PREVIEW_CHARS] + "..."
        return preview, self._sequence_file_path, True

    def _cleanup_sequence_file(self):
        """Clean up any temporary sequence file created for prompting."""
        if not self._sequence_file_path:
            return
        try:
            Path(self._sequence_file_path).unlink(missing_ok=True)
        except Exception:
            logger.debug("Failed to remove temp sequence file: %s", self._sequence_file_path)
        finally:
            self._sequence_file_path = None

    def _summarize_tool_result_content(self, content: Any) -> str:
        """Create a short human-readable summary from SDK tool-result content blocks."""
        if content is None:
            return "No tool result content"

        try:
            if isinstance(content, str):
                return content[:240]

            if isinstance(content, list):
                chunks: List[str] = []
                for item in content:
                    text = getattr(item, "text", None)
                    if text:
                        chunks.append(text.strip())
                    elif isinstance(item, dict):
                        if "text" in item and isinstance(item["text"], str):
                            chunks.append(item["text"].strip())
                        else:
                            chunks.append(json.dumps(item)[:160])
                    else:
                        chunks.append(str(item)[:160])
                joined = " | ".join([c for c in chunks if c])
                return joined[:240] if joined else "Empty tool result list"

            return str(content)[:240]
        except Exception:
            return "Unparseable tool result content"

    def _parse_claims_response(self, response: str) -> tuple:
        """
        Parse Claude's JSON response into Claims.

        Returns:
            (claims, summary, mean_confidence)
        """
        try:
            # Try multiple strategies to extract JSON from response
            data = None
            try:
                parsed = json.loads(response)
                if isinstance(parsed, dict) and "claims" in parsed:
                    data = parsed
            except json.JSONDecodeError:
                pass

            # A streamed attempt can end mid-object before a complete response
            # is appended. Decode complete objects from the end so an earlier
            # partial code fence cannot swallow the final synthesis.
            if data is None:
                decoder = json.JSONDecoder()
                for match in reversed(list(re.finditer(r'\{', response))):
                    try:
                        parsed, _ = decoder.raw_decode(response, match.start())
                        if isinstance(parsed, dict) and isinstance(parsed.get("claims"), list):
                            data = parsed
                            break
                    except json.JSONDecodeError:
                        continue

            if data is None:
                # Fallback: return minimal result with the text response as summary
                logger.warning("Could not extract JSON from response - using text as summary")
                # Try to create a basic summary from the response.
                #
                # Keep the TAIL as well as the head (2026-10-06). `response` here is the
                # concatenation of every assistant text block, so when a run narrates
                # between tool calls the model's actual final answer sits at the END. A
                # plain response[:2000] therefore kept the narration and silently
                # discarded the answer -- which in a forced-output-tag study reads as
                # "the model declined to answer" rather than "the envelope failed to
                # parse". Found on the ahya-heat-deg-v2 pair smoke test, where one call
                # in four lost its CHOICE/CONFIDENCE tags this way.
                if len(response) > 5000:
                    summary = (response[:1500]
                               + "\n...[middle truncated]...\n"
                               + response[-3500:])
                else:
                    summary = response
                return [], summary, 0.5

            # Convert to Claim objects
            claims = []
            for claim_data in data.get("claims", []):
                if not isinstance(claim_data, dict):
                    logger.warning("Skipping malformed claim: expected an object")
                    continue
                # Convert evidence
                evidence_list = []
                evidence_data = claim_data.get("evidence", [])
                if not isinstance(evidence_data, list):
                    evidence_data = []
                for ev in evidence_data:
                    try:
                        # Handle evidence_type - try both exact match and case variations
                        ev_type_str = ev.get("evidence_type", ev.get("type", "DATABASE_ANNOTATION"))
                        try:
                            ev_type = EvidenceType[ev_type_str]
                        except KeyError:
                            # Try uppercase
                            ev_type = EvidenceType[ev_type_str.upper().replace(" ", "_")]

                        evidence_list.append(Evidence(
                            evidence_type=ev_type,
                            source=ev.get("source", ""),
                            source_id=ev.get("source_id", ""),
                            description=ev.get("description", ""),
                            url=ev.get("url")
                        ))
                    except (KeyError, ValueError, AttributeError, TypeError) as e:
                        logger.debug(f"Skipping malformed evidence: {e}")
                        continue

                try:
                    # Handle claim_type - try both exact match and case variations
                    claim_type_str = claim_data.get("claim_type", "FUNCTION")
                    try:
                        claim_type = ClaimType[claim_type_str]
                    except KeyError:
                        # Try uppercase
                        claim_type = ClaimType[claim_type_str.upper().replace(" ", "_")]

                    claims.append(Claim(
                        claim_type=claim_type,
                        statement=claim_data.get("statement", ""),
                        confidence=float(claim_data.get("confidence", 0.7)),
                        agent_id="sequence_analysis_agent",
                        evidence=evidence_list,
                        sequence_region=claim_data.get("sequence_region"),
                        start_position=claim_data.get("start_position"),
                        end_position=claim_data.get("end_position")
                    ))
                except (KeyError, ValueError, AttributeError, TypeError) as e:
                    logger.warning(f"Skipping malformed claim: {e}")
                    continue

            summary = data.get("summary", "")
            confidence = sum(claim.confidence for claim in claims) / len(claims) if claims else 0.0

            logger.info(f"Parsed {len(claims)} claims with {sum(len(c.evidence) for c in claims)} total evidence items")

            return claims, summary, confidence

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error: {e}")
            return [], response[:500], 0.5
        except Exception as e:
            logger.error(f"Error parsing claims: {e}")
            import traceback
            traceback.print_exc()
            return [], response[:500], 0.5


# =============================================================================
# SYNCHRONOUS WRAPPER
# =============================================================================

def analyze_sequence_sync(
    sequence: str,
    context: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    max_turns: int = 25,
    api_key: Optional[str] = None,
    use_mock_tools: bool = False,
    enable_thinking: bool = True,
    thinking_budget: Optional[int] = None,
    timeout: Optional[float] = None,
    **kwargs: Any,
) -> InterpretationResult:
    """
    Synchronous wrapper for sequence analysis.

    This is a convenience function that handles the async context management.
    For multiple analyses, use the async API directly for better performance.

    Args:
        sequence: DNA or protein sequence string
        context: Optional user context about the sequence
        model: Claude model to use
        max_turns: Maximum conversation turns
        timeout: Hard wall-clock timeout in seconds. If a tool call hangs, the
            subprocess is terminated and TimeoutError is raised. Default: no limit.

    Returns:
        InterpretationResult with claims, summary, and reasoning trace
    """
    async def _run():
        async with SequenceAnalysisAgent(
            model=model,
            max_turns=max_turns,
            api_key=api_key,
            use_mock_tools=use_mock_tools,
            enable_thinking=enable_thinking,
            thinking_budget=thinking_budget,
            **kwargs,
        ) as agent:
            coro = agent.analyze_sequence_async(sequence, context)
            if timeout is not None:
                return await asyncio.wait_for(coro, timeout=timeout)
            return await coro

    return asyncio.run(_run())
