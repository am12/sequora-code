"""
Scratchpad data structures for multi-chunk sequence analysis.

Enables agents to process long sequences by breaking them into manageable chunks,
analyzing each independently, and synthesizing results.
"""
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime
import json


@dataclass
class SequenceChunk:
    """Represents a portion of a long sequence."""
    chunk_id: str
    sequence: str
    start_pos: int
    end_pos: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __len__(self):
        return len(self.sequence)

    def to_dict(self):
        return {
            "chunk_id": self.chunk_id,
            "sequence_preview": self.sequence[:100] + ("..." if len(self.sequence) > 100 else ""),
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "length": len(self.sequence),
            "metadata": self.metadata
        }


@dataclass
class ScratchpadEntry:
    """Entry in the scratchpad for a single chunk analysis."""
    chunk_id: str
    chunk: SequenceChunk

    # Tool results from this chunk's analysis
    tool_results: Dict[str, Any] = field(default_factory=dict)

    # Reasoning notes (thinking blocks)
    reasoning_notes: List[str] = field(default_factory=list)

    # Extracted claims from this chunk
    partial_claims: List[Any] = field(default_factory=list)

    # Metadata
    timestamp: datetime = field(default_factory=datetime.now)
    turns_used: int = 0
    tokens_used: int = 0
    processing_time: float = 0.0

    def add_tool_result(self, tool_name: str, result: Any):
        """Add a tool result to this entry."""
        self.tool_results[tool_name] = result

    def add_reasoning(self, thinking_text: str):
        """Add a reasoning note (thinking block)."""
        self.reasoning_notes.append(thinking_text)

    def to_dict(self):
        """Convert to dict for synthesis prompt."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_info": self.chunk.to_dict(),
            "tool_results": self.tool_results,
            "reasoning_summary": " | ".join(note[:200] for note in self.reasoning_notes[-3:]),  # Last 3 notes
            "num_claims": len(self.partial_claims),
            "tokens_used": self.tokens_used,
            "processing_time": self.processing_time
        }


@dataclass
class Scratchpad:
    """Manages scratchpad entries for multi-chunk sequence analysis."""
    full_sequence: str
    sequence_id: str

    entries: List[ScratchpadEntry] = field(default_factory=list)
    chunking_strategy: str = "dynamic"
    total_chunks: int = 0

    # Synthesis result
    synthesis_result: Optional[Dict[str, Any]] = None

    def add_entry(self, entry: ScratchpadEntry):
        """Add a new scratchpad entry."""
        self.entries.append(entry)

    def get_entry(self, chunk_id: str) -> Optional[ScratchpadEntry]:
        """Retrieve entry by chunk ID."""
        for entry in self.entries:
            if entry.chunk_id == chunk_id:
                return entry
        return None

    def get_all_tool_results(self, tool_name: str) -> List[Any]:
        """Collect all results for a specific tool across chunks."""
        results = []
        for entry in self.entries:
            if tool_name in entry.tool_results:
                results.append({
                    "chunk_id": entry.chunk_id,
                    "result": entry.tool_results[tool_name]
                })
        return results

    def get_synthesis_context(self) -> str:
        """Generate context string for synthesis prompt."""
        context = f"""# Scratchpad Analysis Summary

Total Sequence Length: {len(self.full_sequence)} residues
Number of Chunks Analyzed: {len(self.entries)}
Chunking Strategy: {self.chunking_strategy}

## Per-Chunk Results:

"""
        for i, entry in enumerate(self.entries, 1):
            context += f"""
### Chunk {i}: {entry.chunk_id}
- Position: {entry.chunk.start_pos}-{entry.chunk.end_pos}
- Length: {len(entry.chunk.sequence)} residues
- Tools Used: {', '.join(entry.tool_results.keys())}
- Turns: {entry.turns_used}, Time: {entry.processing_time:.1f}s
- Key Findings:
"""
            # Add tool result summaries
            for tool_name, result in entry.tool_results.items():
                if isinstance(result, dict):
                    if result.get("success"):
                        context += f"  * {tool_name}: {self._summarize_tool_result(tool_name, result.get('data'))}\n"
                    else:
                        context += f"  * {tool_name}: ERROR - {result.get('error', 'Unknown')}\n"

            # Add reasoning summary
            if entry.reasoning_notes:
                context += f"  * Agent Notes: {entry.reasoning_notes[-1][:200]}...\n"

            context += "\n"

        return context

    def _summarize_tool_result(self, tool_name: str, data: Any) -> str:
        """Create brief summary of tool result."""
        if tool_name == "blast_protein":
            if isinstance(data, dict) and "hits" in data:
                top_hit = data["hits"][0] if data["hits"] else None
                if top_hit:
                    return f"Top hit: {top_hit.get('description', 'N/A')} (E={top_hit.get('evalue', 'N/A')})"
            return "No hits found"

        elif tool_name == "search_go_annotations":
            if isinstance(data, dict) and "annotations" in data:
                num_terms = len(data["annotations"])
                return f"Found {num_terms} GO terms"
            return "No annotations found"

        elif tool_name == "translate_dna_to_protein":
            if isinstance(data, dict) and "protein_sequence" in data:
                prot_len = len(data["protein_sequence"])
                return f"Translated to {prot_len} aa protein"
            return "Translation completed"

        else:
            return f"Result received ({len(str(data))} bytes)"

    def to_dict(self) -> Dict[str, Any]:
        """Export scratchpad for logging/debugging."""
        return {
            "sequence_id": self.sequence_id,
            "full_sequence_length": len(self.full_sequence),
            "total_chunks": self.total_chunks,
            "entries_processed": len(self.entries),
            "chunking_strategy": self.chunking_strategy,
            "entries": [entry.to_dict() for entry in self.entries],
            "synthesis_complete": self.synthesis_result is not None
        }
