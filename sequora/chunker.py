"""
Dynamic sequence chunker for splitting long sequences into manageable pieces.

Intelligently chunks sequences based on context budget while optionally
respecting biological features like codon boundaries.
"""
from typing import List
from .chunking import SequenceChunk
from .context_budget import ContextBudget


class DynamicSequenceChunker:
    """
    Intelligently chunks long sequences based on context budget.
    """

    def __init__(self, context_budget: ContextBudget):
        self.context_budget = context_budget

    def should_chunk(self, sequence: str, threshold_ratio: float = 0.7) -> bool:
        """
        Determine if sequence should be chunked.

        Args:
            sequence: The sequence to evaluate
            threshold_ratio: Chunk if sequence uses > this ratio of available budget

        Returns:
            True if sequence should be chunked
        """
        max_chunk_size = self.context_budget.calculate_max_chunk_size()
        threshold = max_chunk_size * threshold_ratio
        return len(sequence) > threshold

    def chunk_sequence(
        self,
        sequence: str,
        sequence_id: str = "seq_001",
        overlap: int = 0
    ) -> List[SequenceChunk]:
        """
        Chunk a sequence into manageable pieces.

        Args:
            sequence: Full sequence to chunk
            sequence_id: ID for the sequence
            overlap: Number of characters to overlap between chunks (default: 0)

        Returns:
            List of SequenceChunk objects
        """
        max_chunk_size = self.context_budget.calculate_max_chunk_size()

        # If sequence fits in one chunk, return it
        if len(sequence) <= max_chunk_size:
            return [SequenceChunk(
                chunk_id=f"{sequence_id}_chunk_0",
                sequence=sequence,
                start_pos=0,
                end_pos=len(sequence),
                metadata={"total_chunks": 1, "chunk_index": 0}
            )]

        # Calculate chunk boundaries
        chunks = []
        start = 0
        chunk_index = 0

        while start < len(sequence):
            end = min(start + max_chunk_size, len(sequence))

            # Create chunk
            chunk = SequenceChunk(
                chunk_id=f"{sequence_id}_chunk_{chunk_index}",
                sequence=sequence[start:end],
                start_pos=start,
                end_pos=end,
                metadata={
                    "chunk_index": chunk_index,
                    "overlap": overlap,
                    "is_first": chunk_index == 0,
                    "is_last": end >= len(sequence)
                }
            )
            chunks.append(chunk)

            # Move to next chunk (accounting for overlap)
            start = end - overlap
            chunk_index += 1

        # Add total_chunks metadata to all chunks
        for chunk in chunks:
            chunk.metadata["total_chunks"] = len(chunks)

        return chunks

    def chunk_by_biological_features(
        self,
        sequence: str,
        sequence_id: str = "seq_001",
        feature_type: str = "codon"
    ) -> List[SequenceChunk]:
        """
        Chunk respecting biological features.

        Args:
            sequence: Sequence to chunk
            sequence_id: Sequence identifier
            feature_type: Type of feature to respect ("codon", "domain", etc.)

        Returns:
            List of SequenceChunk objects
        """
        max_chunk_size = self.context_budget.calculate_max_chunk_size()

        if feature_type == "codon":
            # Ensure chunks end on codon boundaries (multiples of 3)
            adjusted_chunk_size = (max_chunk_size // 3) * 3

            chunks = []
            start = 0
            chunk_index = 0

            while start < len(sequence):
                end = min(start + adjusted_chunk_size, len(sequence))

                # Adjust end to codon boundary if not at sequence end
                if end < len(sequence):
                    end = (end // 3) * 3

                chunk = SequenceChunk(
                    chunk_id=f"{sequence_id}_chunk_{chunk_index}",
                    sequence=sequence[start:end],
                    start_pos=start,
                    end_pos=end,
                    metadata={
                        "chunk_index": chunk_index,
                        "codon_aligned": True,
                        "is_first": chunk_index == 0,
                        "is_last": end >= len(sequence)
                    }
                )
                chunks.append(chunk)

                start = end
                chunk_index += 1

            for chunk in chunks:
                chunk.metadata["total_chunks"] = len(chunks)

            return chunks

        else:
            # Fallback to simple chunking
            return self.chunk_sequence(sequence, sequence_id)
