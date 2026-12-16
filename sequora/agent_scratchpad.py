"""
Scratchpad-enabled agent for complex multi-step reasoning.

Extends SequenceAnalysisAgent with explicit working memory to track:
- Hypotheses tested
- Observations made
- Dead-ends encountered
- Complex reasoning chains

This implements the ReAct pattern (Reasoning + Acting) where the agent
explicitly records its thought process in a scratchpad that persists
across turns.
"""
from typing import Dict, Any, Optional
import json

from .agent import SequenceAnalysisAgent
from .scratchpad import ScratchpadContext, ScratchpadTool
from .schemas.claims import InterpretationResult


class ScratchpadAgent(SequenceAnalysisAgent):
    """
    Agent with explicit working memory (scratchpad).

    Extends SequenceAnalysisAgent with:
    - Scratchpad tool for tracking reasoning
    - Modified system prompt encouraging scratchpad use
    - Context injection showing scratchpad state each turn
    """

    # Extended system prompt that includes scratchpad instructions
    SCRATCHPAD_SYSTEM_PROMPT_EXTENSION = """

==============================================================================
WORKING MEMORY (SCRATCHPAD)
==============================================================================
You have access to a SCRATCHPAD tool for explicit reasoning tracking.

**Purpose:**
The scratchpad is your working memory. Use it to track hypotheses, observations,
and decisions as you work through complex analysis tasks.

**When to use:**
1. **Before testing a hypothesis**: Record what you're about to test
2. **After getting tool results**: Record your interpretation
3. **When eliminating an approach**: Mark it REJECTED to avoid re-trying
4. **When extracting regions**: Store subsequences for focused analysis
5. **Throughout reasoning**: Build an explicit chain of logic

**Scratchpad Actions:**
- scratchpad(action="append", entry_type="HYPOTHESIS", content="...")
- scratchpad(action="append", entry_type="OBSERVATION", content="...")
- scratchpad(action="append", entry_type="THOUGHT", content="...")
- scratchpad(action="append", entry_type="DECISION", content="...")
- scratchpad(action="read", max_entries=10)
- scratchpad(action="mark", entry_id=1, status="CONFIRMED")
- scratchpad(action="mark", entry_id=2, status="REJECTED")
- scratchpad(action="extract_subsequence", subseq_id="domain1", sequence="...")

**Entry Types:**
- HYPOTHESIS: A testable hypothesis about the sequence
- OBSERVATION: Result or interpretation from a tool call
- THOUGHT: Reasoning step or analysis
- DECISION: Action taken based on evidence
- SUBSEQUENCE: Extracted region for focused analysis

**Status Values:**
- ACTIVE: Currently investigating
- CONFIRMED: Supported by evidence
- REJECTED: Contradicted by evidence (dead-end)
- UNCERTAIN: Inconclusive results

**Workflow Example:**
```

1. scratchpad(action="append", entry_type="HYPOTHESIS",
              content="This could be a kinase domain based on sequence motif")

2. search_interpro(sequence="MAKG...")  # Test the hypothesis

3. scratchpad(action="append", entry_type="OBSERVATION",
              content="InterPro found kinase domain IPR008266 with high confidence")

4. scratchpad(action="mark", entry_id=1, status="CONFIRMED")

5. scratchpad(action="append", entry_type="DECISION",
              content="Classifying as serine/threonine protein kinase")
```

**Benefits:**
- Avoid redundant tool calls (check REJECTED entries)
- Build complex multi-step reasoning chains
- Show your work for full transparency
- Track what's been tried vs what remains

**Important:**
- Use scratchpad for complex tasks with multiple steps
- Simple tasks may not need extensive scratchpad use
- The scratchpad makes your reasoning EXPLICIT and AUDITABLE
"""

    def __init__(self, *args, **kwargs):
        """
        Initialize scratchpad agent.

        Accepts all arguments from SequenceAnalysisAgent plus scratchpad configuration.
        """
        super().__init__(*args, **kwargs)

        # Create scratchpad context for this agent session
        self.scratchpad_context = ScratchpadContext()

        # Create scratchpad tool
        self.scratchpad_tool = ScratchpadTool(self.scratchpad_context)

        # Extend system prompt with scratchpad instructions
        self.system_prompt = self.system_prompt + self.SCRATCHPAD_SYSTEM_PROMPT_EXTENSION

    def analyze_sequence(
        self,
        sequence: str,
        context: Optional[str] = None
    ) -> InterpretationResult:
        """
        Analyze sequence with scratchpad support.

        The scratchpad will be automatically injected into the prompt
        and available as a tool for the agent to use.

        Args:
            sequence: DNA, RNA, or protein sequence
            context: Analysis instruction/context

        Returns:
            InterpretationResult with claims, reasoning, and scratchpad trace
        """
        # Inject scratchpad state into initial context if not empty
        scratchpad_context = ""
        if self.scratchpad_context.entries:
            scratchpad_context = f"""

## Your Scratchpad (Working Memory)
{self.scratchpad_context.format_for_prompt()}

"""

        # Modify context to include scratchpad
        enhanced_context = (context or "") + scratchpad_context

        # Call parent analyze_sequence with enhanced context
        result = super().analyze_sequence(sequence, enhanced_context)

        # Attach scratchpad trace to result
        if hasattr(result, '__dict__'):
            result.__dict__['scratchpad_trace'] = self.scratchpad_context.to_dict()

        return result

    async def analyze_sequence_async(
        self,
        sequence: str,
        context: Optional[str] = None
    ) -> InterpretationResult:
        """Async version of analyze_sequence."""
        # For now, just call sync version
        # TODO: Implement true async if needed
        return self.analyze_sequence(sequence, context)

    def _handle_scratchpad_tool_call(self, tool_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Handle scratchpad tool call from agent.

        Args:
            tool_input: Tool call parameters

        Returns:
            Tool result
        """
        action = tool_input.get("action", "")

        if action == "append":
            return self.scratchpad_tool.append(
                entry_type=tool_input.get("entry_type", ""),
                content=tool_input.get("content", ""),
                related_tool_calls=tool_input.get("related_tool_calls")
            )
        elif action == "read":
            return self.scratchpad_tool.read(
                max_entries=tool_input.get("max_entries")
            )
        elif action == "mark":
            return self.scratchpad_tool.mark(
                entry_id=tool_input.get("entry_id", 0),
                status=tool_input.get("status", "")
            )
        elif action == "extract_subsequence":
            return self.scratchpad_tool.extract_subsequence(
                subseq_id=tool_input.get("subseq_id", ""),
                sequence=tool_input.get("sequence", ""),
                start=tool_input.get("start"),
                end=tool_input.get("end"),
                description=tool_input.get("description")
            )
        else:
            return {
                "success": False,
                "error": f"Unknown scratchpad action: {action}"
            }

    def get_scratchpad_summary(self) -> Dict[str, Any]:
        """Get summary of current scratchpad state."""
        return self.scratchpad_context.summary()

    def get_scratchpad_trace(self) -> Dict[str, Any]:
        """Get full scratchpad trace for export."""
        return self.scratchpad_context.to_dict()

    def clear_scratchpad(self) -> None:
        """Clear scratchpad (for starting new analysis)."""
        self.scratchpad_context = ScratchpadContext()
        self.scratchpad_tool = ScratchpadTool(self.scratchpad_context)
