"""
Structured claims for multi-agent genomic interpretation.

Each agent produces claims in a standardized format that can be:
- Aggregated across agents
- Verified against sources
- Voted on for consensus
- Cited in final output
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
from enum import Enum
import hashlib
import math
from datetime import datetime


class ClaimType(Enum):
    """Categories of claims agents can make about a sequence."""
    # Sequence identity
    HOMOLOGY = "homology"           # Similar to known sequence
    GENE_IDENTITY = "gene_identity" # This is gene X

    # Function
    FUNCTION = "function"           # What the sequence does
    PATHWAY = "pathway"             # Involved in pathway X
    PROCESS = "process"             # Biological process

    # Structure
    DOMAIN = "domain"               # Contains domain X
    MOTIF = "motif"                 # Contains motif X at position Y
    SECONDARY = "secondary"         # Secondary structure prediction

    # Regulatory
    PROMOTER = "promoter"           # Promoter element
    ENHANCER = "enhancer"           # Enhancer element
    BINDING_SITE = "binding_site"   # TF binding site

    # Clinical/Variant
    VARIANT = "variant"             # Known variant at position
    PATHOGENICITY = "pathogenicity" # Disease association

    # Expression
    EXPRESSION = "expression"       # Expressed in tissue/condition
    REGULATION = "regulation"       # Regulated by X

    # Other
    LOCALIZATION = "localization"   # Subcellular location
    INTERACTION = "interaction"     # Interacts with X
    CONSERVATION = "conservation"   # Evolutionary conservation


class EvidenceType(Enum):
    """Types of evidence supporting a claim."""
    SEQUENCE_ALIGNMENT = "sequence_alignment"   # BLAST, etc.
    DATABASE_ANNOTATION = "database_annotation" # UniProt, RefSeq, etc.
    LITERATURE = "literature"                   # Published paper
    MOTIF_MATCH = "motif_match"                 # JASPAR, etc.
    STRUCTURE_PREDICTION = "structure_prediction"
    EXPERIMENTAL = "experimental"               # Direct experimental evidence
    COMPUTATIONAL = "computational"             # Prediction/inference


@dataclass
class Evidence:
    """Supporting evidence for a claim."""
    evidence_type: EvidenceType
    source: str                     # Database name or DOI
    source_id: str                  # Accession, PMID, etc.
    description: str                # Human-readable description
    url: Optional[str] = None       # Link to source
    raw_data: Optional[Dict] = None # Original API response
    retrieval_date: str = field(default_factory=lambda: datetime.now().isoformat())

    def validate(self) -> None:
        """Require a usable reference, without verifying its contents."""
        if not isinstance(self.evidence_type, EvidenceType):
            raise ValueError("Evidence must have a valid evidence type")
        for name in ("source", "source_id", "description"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Evidence {name} must be nonempty")

    def __post_init__(self):
        self.validate()

    def to_citation(self) -> str:
        """Format as inline citation."""
        if self.evidence_type == EvidenceType.LITERATURE:
            return f"[PMID:{self.source_id}]"
        elif self.evidence_type == EvidenceType.DATABASE_ANNOTATION:
            return f"[{self.source}:{self.source_id}]"
        elif self.evidence_type == EvidenceType.SEQUENCE_ALIGNMENT:
            return f"[BLAST:{self.source_id}]"
        else:
            return f"[{self.source}]"


def _validate_claim_evidence(evidence: List[Evidence]) -> None:
    if not evidence:
        raise ValueError("A claim must contain at least one evidence item")
    for item in evidence:
        if not isinstance(item, Evidence):
            raise ValueError("Claim evidence must contain Evidence objects")
        item.validate()


@dataclass
class ToolCall:
    """
    Structured information about a tool execution.

    Enables programmatic analysis of tool usage patterns without parsing logs.
    """
    tool_name: str                  # Name of tool called
    input_params: Dict[str, Any]    # Parameters passed to tool
    success: bool                   # Whether call succeeded
    result_summary: str             # Brief summary of result
    error: Optional[str] = None     # Error message if failed
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    processing_time: Optional[float] = None  # Seconds (if available)

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        return {
            "tool": self.tool_name,
            "params": self.input_params,
            "success": self.success,
            "summary": self.result_summary,
            "error": self.error,
            "timestamp": self.timestamp,
            "time": self.processing_time,
        }


@dataclass
class Claim:
    """
    A single verifiable claim about a DNA sequence.

    Claims are the atomic unit of the consensus system.
    Each agent produces claims that are then aggregated and voted on.
    """
    # Core claim
    claim_type: ClaimType
    statement: str                  # Natural language statement
    confidence: float               # Agent's confidence [0, 1]

    # Provenance
    agent_id: str                   # Which agent made this claim
    evidence: List[Evidence]        # Supporting evidence

    # Sequence context
    sequence_region: Optional[str] = None  # Relevant subsequence
    start_position: Optional[int] = None   # Start in input sequence
    end_position: Optional[int] = None     # End in input sequence

    # For consensus
    claim_hash: str = field(default="")    # For deduplication

    def __post_init__(self):
        """Validate support and generate a claim hash for deduplication."""
        self.validate()
        if not self.claim_hash:
            # Hash based on claim type and normalized statement
            content = f"{self.claim_type.value}:{self.statement.lower().strip()}"
            self.claim_hash = hashlib.md5(content.encode()).hexdigest()[:12]

    def validate(self) -> None:
        _validate_claim_evidence(self.evidence)
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("Claim confidence must be finite and between 0 and 1")

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        self.validate()
        return {
            "claim_type": self.claim_type.value,
            "statement": self.statement,
            "confidence": self.confidence,
            "agent_id": self.agent_id,
            "evidence": [
                {
                    "type": e.evidence_type.value,
                    "source": e.source,
                    "source_id": e.source_id,
                    "description": e.description,
                    "url": e.url,
                }
                for e in self.evidence
            ],
            "region": {
                "sequence": self.sequence_region,
                "start": self.start_position,
                "end": self.end_position,
            } if self.sequence_region else None,
            "claim_hash": self.claim_hash,
        }


@dataclass
class AgentOutput:
    """
    Complete output from a single agent's analysis.
    """
    agent_id: str
    agent_type: str                 # "homology", "motif", "literature", etc.
    claims: List[Claim]
    processing_time: float          # Seconds
    tools_called: List[str]         # Which tools were used
    raw_outputs: Optional[Dict] = None  # For debugging
    error: Optional[str] = None     # If agent failed

    @property
    def success(self) -> bool:
        return self.error is None and len(self.claims) > 0


@dataclass
class ConsensusClaim:
    """
    A claim that has been through the consensus process.

    Aggregates support from multiple agents and sources.
    """
    claim_type: ClaimType
    statement: str                  # Canonical statement

    # Consensus metrics
    consensus_confidence: float     # Aggregated confidence
    supporting_agents: List[str]    # Agents that agree
    agreement_ratio: float          # Fraction of agents agreeing

    # All evidence (deduplicated)
    evidence: List[Evidence]

    # Original claims that contributed
    source_claims: List[Claim]

    # Deliberation history (if claim was contentious)
    deliberation_history: Optional[List[Any]] = None  # List of DeliberationRound objects

    def __post_init__(self):
        _validate_claim_evidence(self.evidence)

    def to_cited_statement(self) -> str:
        """Generate statement with inline citations."""
        _validate_claim_evidence(self.evidence)
        citations = [e.to_citation() for e in self.evidence[:3]]  # Top 3
        return f"{self.statement} {' '.join(citations)}"

    def to_dict(self) -> Dict:
        """Convert to dictionary for serialization."""
        _validate_claim_evidence(self.evidence)
        return {
            "claim_type": self.claim_type.value,
            "statement": self.statement,
            "consensus_confidence": self.consensus_confidence,
            "supporting_agents": self.supporting_agents,
            "agreement_ratio": self.agreement_ratio,
            "evidence_count": len(self.evidence),
            "source_claims_count": len(self.source_claims),
            "had_deliberation": self.deliberation_history is not None and len(self.deliberation_history) > 0,
        }


@dataclass
class InterpretationResult:
    """
    Final grounded interpretation of a DNA sequence.
    """
    # Input
    input_sequence: str
    sequence_length: int

    # Claims (ordered by confidence)
    # Note: For single-agent analysis, these are Claim objects
    # For multi-agent consensus, use ConsensusResult.consensus_claims instead
    claims: List[Claim]

    # Natural language summary
    summary: str                    # Generated NL description

    # Metadata
    agents_used: List[str]
    total_evidence_sources: int
    processing_time: float

    # Quality metrics
    mean_confidence: float
    min_agreement_ratio: float      # Lowest agreement among included claims

    # Full citations
    references: List[Evidence]

    # Fields with defaults (must come after non-default fields)
    total_cost_usd: Optional[float] = None
    num_turns: Optional[int] = None
    tool_calls: List[ToolCall] = field(default_factory=list)
    total_tools_called: int = 0
    reasoning_trace: Optional[Any] = None  # ReasoningTrace object
    confidence_calibration: Optional[Dict[str, Any]] = None

    def to_json(self) -> Dict:
        """
        Convert to raw JSON format with all claims and evidence.

        This is the structured output format that can be used for further processing.
        """
        return {
            "sequence_length": self.sequence_length,
            "processing_time": self.processing_time,
            "total_cost_usd": self.total_cost_usd,
            "mean_confidence": self.mean_confidence,
            "confidence_calibration": self.confidence_calibration,
            "total_tools_called": self.total_tools_called,
            "total_evidence_sources": self.total_evidence_sources,
            "claims": [claim.to_dict() for claim in self.claims],
            "summary": self.summary,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "references": [
                {
                    "type": ref.evidence_type.value,
                    "source": ref.source,
                    "source_id": ref.source_id,
                    "description": ref.description,
                    "url": ref.url,
                }
                for ref in self.references
            ],
        }

    def to_report(self) -> str:
        """Generate full report with citations."""
        lines = [
            f"# Sequence Analysis Report",
            f"**Length:** {self.sequence_length} bp",
            f"**Agents:** {', '.join(self.agents_used)}",
            f"**Confidence:** {self.mean_confidence:.2%}",
            "",
            "## Summary",
            self.summary,
            "",
            "## Key Findings",
        ]

        for i, claim in enumerate(self.claims[:10], 1):
            # Handle both Claim and ConsensusClaim objects
            confidence = getattr(claim, 'consensus_confidence', claim.confidence)
            agreement = getattr(claim, 'agreement_ratio', 1.0)

            # Build citation string from evidence
            citations = []
            for ev in claim.evidence[:3]:
                citations.append(ev.to_citation())
            citation_str = " ".join(citations)

            lines.append(f"{i}. [{claim.claim_type.value}] {claim.statement} {citation_str} "
                        f"(confidence: {confidence:.2%})")

        lines.extend([
            "",
            "## Evidence Sources",
        ])

        for i, ref in enumerate(self.references[:20], 1):
            lines.append(f"{i}. {ref.source}: {ref.source_id} - {ref.description}")

        return "\n".join(lines)
