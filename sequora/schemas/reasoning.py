"""
Chain-of-Thought reasoning visibility for multi-agent system.

Captures and exposes the reasoning process at every step:
- Agent decision making
- Tool call rationale
- Claim generation logic
- Consensus voting reasoning
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from datetime import datetime
from enum import Enum
import json


class ReasoningType(Enum):
    """Types of reasoning steps."""
    TASK_ANALYSIS = "task_analysis"        # Understanding what to do
    TOOL_SELECTION = "tool_selection"      # Choosing which tool to call
    TOOL_EXECUTION = "tool_execution"      # Running the tool
    RESULT_INTERPRETATION = "result_interpretation"  # Understanding results
    CLAIM_GENERATION = "claim_generation"  # Creating a claim from evidence
    CONFIDENCE_ASSESSMENT = "confidence_assessment"  # Deciding confidence
    CONSENSUS_VOTE = "consensus_vote"      # Voting on claims
    CONFLICT_RESOLUTION = "conflict_resolution"  # Handling contradictions
    SYNTHESIS = "synthesis"                # Generating final output


@dataclass
class ReasoningStep:
    """Single step in the reasoning chain."""
    step_type: ReasoningType
    thought: str                    # Natural language reasoning
    input_data: Optional[Dict] = None   # What the step received
    output_data: Optional[Dict] = None  # What the step produced
    decision: Optional[str] = None      # Decision made (if any)
    confidence: float = 1.0             # Confidence in this step
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent_id: Optional[str] = None      # Which agent produced this

    def to_dict(self) -> Dict:
        return {
            "type": self.step_type.value,
            "thought": self.thought,
            "decision": self.decision,
            "confidence": self.confidence,
            "agent": self.agent_id,
            "timestamp": self.timestamp,
        }

    def __str__(self) -> str:
        return f"[{self.step_type.value}] {self.thought}"


@dataclass
class ReasoningTrace:
    """
    Complete reasoning trace for an analysis.

    Captures the full chain-of-thought across all agents and the
    consensus process, making the system's reasoning interpretable.
    """
    task_id: str
    input_sequence: str
    instruction: Optional[str] = None

    # Reasoning steps (chronological)
    steps: List[ReasoningStep] = field(default_factory=list)

    # Agent-specific traces
    agent_traces: Dict[str, List[ReasoningStep]] = field(default_factory=dict)

    # Consensus reasoning
    consensus_reasoning: List[ReasoningStep] = field(default_factory=list)

    # Metadata
    start_time: str = field(default_factory=lambda: datetime.now().isoformat())
    end_time: Optional[str] = None
    total_steps: int = 0

    def add_step(self, step: ReasoningStep):
        """Add a reasoning step to the trace."""
        self.steps.append(step)
        self.total_steps += 1

        # Also add to agent-specific trace
        if step.agent_id:
            if step.agent_id not in self.agent_traces:
                self.agent_traces[step.agent_id] = []
            self.agent_traces[step.agent_id].append(step)

    def add_consensus_step(self, step: ReasoningStep):
        """Add a consensus reasoning step."""
        self.consensus_reasoning.append(step)
        self.steps.append(step)
        self.total_steps += 1

    def finalize(self):
        """Mark the trace as complete."""
        self.end_time = datetime.now().isoformat()

    def to_markdown(self) -> str:
        """Export reasoning trace as readable markdown."""
        lines = [
            "# Reasoning Trace",
            "",
            f"**Task ID:** {self.task_id}",
            f"**Sequence Length:** {len(self.input_sequence)} bp",
            f"**Total Steps:** {self.total_steps}",
            "",
        ]

        if self.instruction:
            lines.extend([
                "## Instruction",
                f"> {self.instruction}",
                "",
            ])

        # Agent reasoning
        lines.append("## Agent Reasoning")
        lines.append("")

        for agent_id, agent_steps in self.agent_traces.items():
            lines.append(f"### {agent_id}")
            lines.append("")
            for i, step in enumerate(agent_steps, 1):
                lines.append(f"**Step {i} ({step.step_type.value}):**")
                lines.append(f"> {step.thought}")
                if step.decision:
                    lines.append(f"> *Decision:* {step.decision}")
                lines.append("")

        # Consensus reasoning
        if self.consensus_reasoning:
            lines.append("## Consensus Reasoning")
            lines.append("")
            for i, step in enumerate(self.consensus_reasoning, 1):
                lines.append(f"**Step {i} ({step.step_type.value}):**")
                lines.append(f"> {step.thought}")
                if step.decision:
                    lines.append(f"> *Decision:* {step.decision}")
                lines.append("")

        return "\n".join(lines)

    def to_json(self) -> str:
        """Export as JSON for programmatic access."""
        return json.dumps({
            "task_id": self.task_id,
            "sequence_length": len(self.input_sequence),
            "instruction": self.instruction,
            "steps": [s.to_dict() for s in self.steps],
            "agent_traces": {
                agent: [s.to_dict() for s in steps]
                for agent, steps in self.agent_traces.items()
            },
            "consensus_reasoning": [s.to_dict() for s in self.consensus_reasoning],
            "metadata": {
                "start_time": self.start_time,
                "end_time": self.end_time,
                "total_steps": self.total_steps,
            }
        }, indent=2)


class ReasoningLogger:
    """
    Logger for capturing reasoning during analysis.

    Use as context manager or directly in agents.
    """

    def __init__(self, task_id: str, sequence: str, instruction: str = None):
        self.trace = ReasoningTrace(
            task_id=task_id,
            input_sequence=sequence,
            instruction=instruction,
        )
        self._current_agent: Optional[str] = None

    def set_agent(self, agent_id: str):
        """Set current agent context."""
        self._current_agent = agent_id

    def log(
        self,
        step_type: ReasoningType,
        thought: str,
        decision: str = None,
        confidence: float = 1.0,
        input_data: Dict = None,
        output_data: Dict = None,
    ):
        """Log a reasoning step."""
        step = ReasoningStep(
            step_type=step_type,
            thought=thought,
            decision=decision,
            confidence=confidence,
            input_data=input_data,
            output_data=output_data,
            agent_id=self._current_agent,
        )
        self.trace.add_step(step)
        return step

    def log_task_analysis(self, thought: str, **kwargs):
        """Log task analysis step."""
        return self.log(ReasoningType.TASK_ANALYSIS, thought, **kwargs)

    def log_tool_selection(self, thought: str, tool: str, **kwargs):
        """Log tool selection step."""
        return self.log(ReasoningType.TOOL_SELECTION, thought, decision=f"Use {tool}", **kwargs)

    def log_tool_execution(self, tool: str, result_summary: str, **kwargs):
        """Log tool execution step."""
        return self.log(
            ReasoningType.TOOL_EXECUTION,
            f"Executed {tool}: {result_summary}",
            **kwargs
        )

    def log_claim_generation(self, thought: str, claim: str, confidence: float, **kwargs):
        """Log claim generation step."""
        return self.log(
            ReasoningType.CLAIM_GENERATION,
            thought,
            decision=f"Claim: {claim}",
            confidence=confidence,
            **kwargs
        )

    def log_consensus(self, thought: str, decision: str = None, **kwargs):
        """Log consensus reasoning step."""
        step = ReasoningStep(
            step_type=ReasoningType.CONSENSUS_VOTE,
            thought=thought,
            decision=decision,
            agent_id="consensus_aggregator",
            **kwargs
        )
        self.trace.add_consensus_step(step)
        return step

    def finalize(self) -> ReasoningTrace:
        """Finalize and return the trace."""
        self.trace.finalize()
        return self.trace


# Global reasoning logger (for easy access across modules)
_current_logger: Optional[ReasoningLogger] = None


def get_logger() -> Optional[ReasoningLogger]:
    """Get current reasoning logger."""
    return _current_logger


def set_logger(logger: ReasoningLogger):
    """Set current reasoning logger."""
    global _current_logger
    _current_logger = logger


def clear_logger():
    """Clear current reasoning logger."""
    global _current_logger
    _current_logger = None
