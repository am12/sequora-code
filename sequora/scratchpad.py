"""
True scratchpad (working memory) for multi-step reasoning.

Implements ReAct-style working memory where agents can:
- Track hypotheses and intermediate thoughts
- Record observations from tool calls
- Mark entries as confirmed/rejected
- Extract and analyze subsequences
- Build explicit reasoning chains

This is different from chunking.py (formerly also called scratchpad.py),
which handles spatial chunking of long sequences. This module handles
temporal reasoning across multiple agent turns.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Literal
from datetime import datetime
import json


@dataclass
class ScratchpadEntry:
    """
    Single entry in agent's working memory.

    Represents one step in the agent's reasoning process, such as:
    - A hypothesis to be tested
    - An observation from a tool call
    - A thought or reasoning step
    - A decision or action taken
    - A subsequence extracted for analysis
    """
    entry_id: int
    timestamp: datetime
    entry_type: Literal["HYPOTHESIS", "OBSERVATION", "THOUGHT", "DECISION", "SUBSEQUENCE"]
    content: str
    status: Literal["ACTIVE", "CONFIRMED", "REJECTED", "UNCERTAIN"] = "ACTIVE"
    related_tool_calls: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        """Format entry for display in prompt."""
        status_symbol = {
            "ACTIVE": "⚡",
            "CONFIRMED": "✓",
            "REJECTED": "✗",
            "UNCERTAIN": "?"
        }[self.status]

        return f"[{self.entry_id}] {status_symbol} {self.entry_type}: {self.content}"

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization."""
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp.isoformat(),
            "entry_type": self.entry_type,
            "content": self.content,
            "status": self.status,
            "related_tool_calls": self.related_tool_calls,
            "metadata": self.metadata
        }


class ScratchpadContext:
    """
    Manages scratchpad state across agent turns.

    Stores all entries and provides methods for:
    - Adding new entries
    - Formatting for prompt injection
    - Marking entry status
    - Storing subsequences
    """

    def __init__(self):
        self.entries: List[ScratchpadEntry] = []
        self.sequence_store: Dict[str, str] = {}  # For subsequence storage
        self.next_id = 1

    def add_entry(
        self,
        entry_type: Literal["HYPOTHESIS", "OBSERVATION", "THOUGHT", "DECISION", "SUBSEQUENCE"],
        content: str,
        related_tool_calls: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> int:
        """
        Add a new entry to the scratchpad.

        Args:
            entry_type: Type of entry
            content: Entry content
            related_tool_calls: Optional list of related tool call names
            metadata: Optional additional metadata

        Returns:
            Entry ID of the new entry
        """
        entry = ScratchpadEntry(
            entry_id=self.next_id,
            timestamp=datetime.now(),
            entry_type=entry_type,
            content=content,
            related_tool_calls=related_tool_calls or [],
            metadata=metadata or {}
        )
        self.entries.append(entry)
        self.next_id += 1
        return entry.entry_id

    def get_entry(self, entry_id: int) -> Optional[ScratchpadEntry]:
        """Retrieve an entry by ID."""
        for entry in self.entries:
            if entry.entry_id == entry_id:
                return entry
        return None

    def mark_status(
        self,
        entry_id: int,
        status: Literal["ACTIVE", "CONFIRMED", "REJECTED", "UNCERTAIN"]
    ) -> bool:
        """
        Mark an entry's status.

        Args:
            entry_id: ID of entry to mark
            status: New status

        Returns:
            True if entry was found and updated, False otherwise
        """
        entry = self.get_entry(entry_id)
        if entry:
            entry.status = status
            return True
        return False

    def store_subsequence(self, subseq_id: str, sequence: str) -> None:
        """Store a subsequence for later reference."""
        self.sequence_store[subseq_id] = sequence

    def get_subsequence(self, subseq_id: str) -> Optional[str]:
        """Retrieve a stored subsequence."""
        return self.sequence_store.get(subseq_id)

    def format_for_prompt(self, max_entries: Optional[int] = None) -> str:
        """
        Format scratchpad for injection into agent prompt.

        Args:
            max_entries: Maximum number of recent entries to include (None = all)

        Returns:
            Formatted string representation of scratchpad
        """
        if not self.entries:
            return "(Empty - no entries yet)"

        # Get recent entries
        entries_to_show = self.entries[-max_entries:] if max_entries else self.entries

        lines = []
        for entry in entries_to_show:
            lines.append(entry.format())

        return "\n".join(lines)

    def get_active_hypotheses(self) -> List[ScratchpadEntry]:
        """Get all ACTIVE hypotheses."""
        return [
            e for e in self.entries
            if e.entry_type == "HYPOTHESIS" and e.status == "ACTIVE"
        ]

    def get_confirmed_findings(self) -> List[ScratchpadEntry]:
        """Get all CONFIRMED entries."""
        return [e for e in self.entries if e.status == "CONFIRMED"]

    def get_rejected_approaches(self) -> List[ScratchpadEntry]:
        """Get all REJECTED entries (dead-ends to avoid)."""
        return [e for e in self.entries if e.status == "REJECTED"]

    def summary(self) -> Dict[str, Any]:
        """Get summary statistics of scratchpad."""
        return {
            "total_entries": len(self.entries),
            "by_type": {
                entry_type: len([e for e in self.entries if e.entry_type == entry_type])
                for entry_type in ["HYPOTHESIS", "OBSERVATION", "THOUGHT", "DECISION", "SUBSEQUENCE"]
            },
            "by_status": {
                status: len([e for e in self.entries if e.status == status])
                for status in ["ACTIVE", "CONFIRMED", "REJECTED", "UNCERTAIN"]
            },
            "stored_subsequences": len(self.sequence_store)
        }

    def to_dict(self) -> Dict[str, Any]:
        """Export scratchpad for serialization."""
        return {
            "entries": [e.to_dict() for e in self.entries],
            "sequence_store": self.sequence_store,
            "summary": self.summary()
        }


class ScratchpadTool:
    """
    Tool for agent working memory operations.

    Provides methods for the agent to interact with its scratchpad:
    - append: Add new entries
    - read: View current state
    - mark: Update entry status
    - extract: Store subsequences
    """

    def __init__(self, context: ScratchpadContext):
        """
        Initialize tool with scratchpad context.

        Args:
            context: ScratchpadContext instance to manage
        """
        self.context = context
        self.name = "scratchpad"
        self.description = """Working memory tool for tracking reasoning process.

Use this to:
- Record hypotheses before testing them
- Log observations from tool calls
- Mark entries as CONFIRMED or REJECTED
- Extract subsequences for focused analysis
- Track your thought process explicitly"""

    def append(
        self,
        entry_type: str,
        content: str,
        related_tool_calls: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Append a new entry to scratchpad.

        Args:
            entry_type: One of: HYPOTHESIS, OBSERVATION, THOUGHT, DECISION, SUBSEQUENCE
            content: Entry content
            related_tool_calls: Optional list of tool names this relates to

        Returns:
            Dict with success status and entry_id
        """
        valid_types = ["HYPOTHESIS", "OBSERVATION", "THOUGHT", "DECISION", "SUBSEQUENCE"]
        if entry_type.upper() not in valid_types:
            return {
                "success": False,
                "error": f"Invalid entry_type. Must be one of: {', '.join(valid_types)}"
            }

        entry_id = self.context.add_entry(
            entry_type=entry_type.upper(),
            content=content,
            related_tool_calls=related_tool_calls
        )

        return {
            "success": True,
            "entry_id": entry_id,
            "message": f"Added entry [{entry_id}] of type {entry_type}"
        }

    def read(self, max_entries: Optional[int] = None) -> Dict[str, Any]:
        """
        Read current scratchpad state.

        Args:
            max_entries: Maximum number of recent entries to show (None = all)

        Returns:
            Dict with formatted scratchpad content and summary
        """
        return {
            "success": True,
            "content": self.context.format_for_prompt(max_entries),
            "summary": self.context.summary()
        }

    def mark(self, entry_id: int, status: str) -> Dict[str, Any]:
        """
        Mark an entry's status.

        Args:
            entry_id: ID of entry to mark
            status: One of: ACTIVE, CONFIRMED, REJECTED, UNCERTAIN

        Returns:
            Dict with success status
        """
        valid_statuses = ["ACTIVE", "CONFIRMED", "REJECTED", "UNCERTAIN"]
        if status.upper() not in valid_statuses:
            return {
                "success": False,
                "error": f"Invalid status. Must be one of: {', '.join(valid_statuses)}"
            }

        success = self.context.mark_status(entry_id, status.upper())

        if success:
            return {
                "success": True,
                "message": f"Marked entry [{entry_id}] as {status}"
            }
        else:
            return {
                "success": False,
                "error": f"Entry [{entry_id}] not found"
            }

    def extract_subsequence(
        self,
        subseq_id: str,
        sequence: str,
        start: Optional[int] = None,
        end: Optional[int] = None,
        description: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Extract and store a subsequence for focused analysis.

        Args:
            subseq_id: Identifier for this subsequence
            sequence: Full sequence or subsequence to store
            start: Optional start position (for documentation)
            end: Optional end position (for documentation)
            description: Optional description

        Returns:
            Dict with success status
        """
        # Store the subsequence
        self.context.store_subsequence(subseq_id, sequence)

        # Create a scratchpad entry to track this
        content = f"Extracted subsequence '{subseq_id}'"
        if start is not None and end is not None:
            content += f" (positions {start}-{end})"
        if description:
            content += f": {description}"

        entry_id = self.context.add_entry(
            entry_type="SUBSEQUENCE",
            content=content,
            metadata={
                "subseq_id": subseq_id,
                "length": len(sequence),
                "start": start,
                "end": end,
                "description": description
            }
        )

        return {
            "success": True,
            "subseq_id": subseq_id,
            "entry_id": entry_id,
            "length": len(sequence),
            "message": f"Stored subsequence '{subseq_id}' ({len(sequence)} residues)"
        }

    def get_tool_schema(self) -> Dict[str, Any]:
        """Get tool schema for Claude API."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["append", "read", "mark", "extract_subsequence"],
                        "description": "Action to perform"
                    },
                    "entry_type": {
                        "type": "string",
                        "enum": ["HYPOTHESIS", "OBSERVATION", "THOUGHT", "DECISION", "SUBSEQUENCE"],
                        "description": "Type of entry (for append action)"
                    },
                    "content": {
                        "type": "string",
                        "description": "Entry content (for append action)"
                    },
                    "entry_id": {
                        "type": "integer",
                        "description": "Entry ID (for mark action)"
                    },
                    "status": {
                        "type": "string",
                        "enum": ["ACTIVE", "CONFIRMED", "REJECTED", "UNCERTAIN"],
                        "description": "New status (for mark action)"
                    },
                    "subseq_id": {
                        "type": "string",
                        "description": "Subsequence identifier (for extract action)"
                    },
                    "sequence": {
                        "type": "string",
                        "description": "Sequence to store (for extract action)"
                    },
                    "start": {
                        "type": "integer",
                        "description": "Start position (for extract action, optional)"
                    },
                    "end": {
                        "type": "integer",
                        "description": "End position (for extract action, optional)"
                    },
                    "max_entries": {
                        "type": "integer",
                        "description": "Max entries to show (for read action, optional)"
                    }
                },
                "required": ["action"]
            }
        }

    def execute(self, action: str, **kwargs) -> Dict[str, Any]:
        """
        Execute a scratchpad action.

        Args:
            action: Action to perform (append, read, mark, extract_subsequence)
            **kwargs: Action-specific parameters

        Returns:
            Action result
        """
        if action == "append":
            return self.append(
                entry_type=kwargs.get("entry_type", ""),
                content=kwargs.get("content", ""),
                related_tool_calls=kwargs.get("related_tool_calls")
            )
        elif action == "read":
            return self.read(max_entries=kwargs.get("max_entries"))
        elif action == "mark":
            return self.mark(
                entry_id=kwargs.get("entry_id", 0),
                status=kwargs.get("status", "")
            )
        elif action == "extract_subsequence":
            return self.extract_subsequence(
                subseq_id=kwargs.get("subseq_id", ""),
                sequence=kwargs.get("sequence", ""),
                start=kwargs.get("start"),
                end=kwargs.get("end"),
                description=kwargs.get("description")
            )
        else:
            return {
                "success": False,
                "error": f"Unknown action: {action}"
            }
