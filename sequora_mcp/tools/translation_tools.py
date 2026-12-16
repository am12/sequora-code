"""
Sequence translation tools for converting DNA to protein.

Supports standard genetic code and multiple reading frames.
"""
import re
from typing import Dict, List
from .base import BioinformaticsTool, ToolResult


# Standard genetic code (NCBI Table 1)
STANDARD_GENETIC_CODE = {
    'TTT': 'F', 'TTC': 'F', 'TTA': 'L', 'TTG': 'L',
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S',
    'TAT': 'Y', 'TAC': 'Y', 'TAA': '*', 'TAG': '*',
    'TGT': 'C', 'TGC': 'C', 'TGA': '*', 'TGG': 'W',
    'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',
    'CAT': 'H', 'CAC': 'H', 'CAA': 'Q', 'CAG': 'Q',
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R',
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I', 'ATG': 'M',
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',
    'AAT': 'N', 'AAC': 'N', 'AAA': 'K', 'AAG': 'K',
    'AGT': 'S', 'AGC': 'S', 'AGA': 'R', 'AGG': 'R',
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',
    'GAT': 'D', 'GAC': 'D', 'GAA': 'E', 'GAG': 'E',
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',
}


class TranslateDnaToProteinTool(BioinformaticsTool):
    """
    Translate DNA sequence to protein sequence.

    Supports:
    - All 6 reading frames (3 forward, 3 reverse)
    - Standard genetic code
    - ORF detection
    """

    @property
    def schema(self) -> Dict:
        """Anthropic tool schema for Claude."""
        return {
            "name": "translate_dna_to_protein",
            "description": "Translate DNA sequence to protein sequence using standard genetic code. Can translate all 6 reading frames and detect open reading frames (ORFs).",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "DNA sequence (ATGC characters)"
                    },
                    "frame": {
                        "type": "integer",
                        "description": "Reading frame: 1-3 for forward, -1 to -3 for reverse (default: 1)",
                        "enum": [1, 2, 3, -1, -2, -3],
                        "default": 1
                    },
                    "find_orfs": {
                        "type": "boolean",
                        "description": "Find open reading frames (start with ATG, end with stop codon)",
                        "default": False
                    },
                    "min_orf_length": {
                        "type": "integer",
                        "description": "Minimum ORF length in amino acids (default: 50)",
                        "default": 50
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(
        self,
        sequence: str,
        frame: int = 1,
        reading_frame: int = None,
        find_orfs: bool = False,
        min_orf_length: int = 50,
        genetic_code: int = 1,
        **kwargs
    ) -> ToolResult:
        """
        Execute DNA to protein translation.

        Args:
            sequence: DNA sequence
            frame: Reading frame (1-3 forward, -1 to -3 reverse)
            reading_frame: Alias for frame parameter
            find_orfs: If True, detect ORFs
            min_orf_length: Minimum ORF length in amino acids
            genetic_code: Genetic code table (currently only standard code 1 supported)
            **kwargs: Accept other parameters gracefully

        Returns:
            ToolResult with translated protein sequence(s)
        """
        # Handle parameter alias
        if reading_frame is not None:
            frame = reading_frame
        try:
            # Clean sequence
            sequence = re.sub(r'[^ATGCUatgcu]', '', sequence.upper())
            sequence = sequence.replace('U', 'T')  # Convert RNA to DNA

            if len(sequence) < 3:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Sequence too short (minimum 3 nucleotides)"
                )

            result = {}

            if find_orfs:
                # Find ORFs in all 6 frames
                orfs = self._find_all_orfs(sequence, min_orf_length)
                result = {
                    "orfs": orfs,
                    "num_orfs": len(orfs),
                    "longest_orf": max(orfs, key=lambda x: x["length"]) if orfs else None
                }
            else:
                # Translate single frame
                protein = self._translate_frame(sequence, frame)
                result = {
                    "protein_sequence": protein,
                    "length": len(protein),
                    "frame": frame,
                    "molecular_weight": self._calculate_mw(protein)
                }

            return ToolResult(
                success=True,
                data=result,
                metadata={"sequence_length": len(sequence)}
            )

        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Translation failed: {type(e).__name__}: {e}"
            )

    def mock_execute(self, **kwargs) -> ToolResult:
        """Mock translation for testing."""
        sequence = kwargs.get("sequence", "")
        find_orfs = kwargs.get("find_orfs", False)

        if find_orfs:
            return ToolResult(
                success=True,
                data={
                    "orfs": [
                        {
                            "frame": 1,
                            "start": 0,
                            "end": 300,
                            "length": 100,
                            "protein_sequence": "MTEYKLVVVGAGGVGKSALTIQLIQNHFVDEYDPTIEDSYRKQVVIDGETCLLDILDTAGQEEYSAMRDQYMRTGEGFLCVFAINNTKSFEDIHHYREQIKRVKDSEDVPMVLVGNKCDLPSRTVDTKQAQDLARSYGIPFIETSAKTRQGVDDAFYTLVREIRQYRLKKISKEEKTPGCVKIKKCIIM",
                            "molecular_weight": 21100.0,
                            "has_start_codon": True,
                            "has_stop_codon": True
                        }
                    ],
                    "num_orfs": 1,
                    "longest_orf": {
                        "frame": 1,
                        "length": 100
                    }
                },
                metadata={"mock": True}
            )
        else:
            # Simple mock protein
            mock_protein = "MTEYKLVVVGAGGVGKSALTIQLIQNHFV" * (len(sequence) // 87 + 1)
            mock_protein = mock_protein[:len(sequence) // 3]

            return ToolResult(
                success=True,
                data={
                    "protein_sequence": mock_protein,
                    "length": len(mock_protein),
                    "frame": kwargs.get("frame", 1),
                    "molecular_weight": len(mock_protein) * 110.0
                },
                metadata={"mock": True}
            )

    def _translate_frame(self, sequence: str, frame: int) -> str:
        """
        Translate a single reading frame.

        Args:
            sequence: DNA sequence
            frame: Reading frame (1-3 forward, -1 to -3 reverse)

        Returns:
            Protein sequence
        """
        # Handle reverse frames
        if frame < 0:
            sequence = self._reverse_complement(sequence)
            frame = abs(frame)

        # Adjust for frame (1-based to 0-based indexing)
        start_pos = frame - 1

        # Translate
        protein = []
        for i in range(start_pos, len(sequence) - 2, 3):
            codon = sequence[i:i+3]
            if len(codon) == 3:
                aa = STANDARD_GENETIC_CODE.get(codon, 'X')
                protein.append(aa)

        return ''.join(protein)

    def _reverse_complement(self, sequence: str) -> str:
        """Get reverse complement of DNA sequence."""
        complement = {'A': 'T', 'T': 'A', 'G': 'C', 'C': 'G'}
        return ''.join(complement.get(base, 'N') for base in reversed(sequence))

    def _find_all_orfs(self, sequence: str, min_length: int) -> List[Dict]:
        """
        Find all ORFs in all 6 reading frames.

        Args:
            sequence: DNA sequence
            min_length: Minimum ORF length in amino acids

        Returns:
            List of ORF dictionaries
        """
        orfs = []

        # Check all 6 frames
        for frame in [1, 2, 3, -1, -2, -3]:
            frame_orfs = self._find_orfs_in_frame(sequence, frame, min_length)
            orfs.extend(frame_orfs)

        return orfs

    def _find_orfs_in_frame(self, sequence: str, frame: int, min_length: int) -> List[Dict]:
        """Find ORFs in a single reading frame."""
        orfs = []

        # Get sequence for this frame
        if frame < 0:
            seq = self._reverse_complement(sequence)
            frame_num = abs(frame)
        else:
            seq = sequence
            frame_num = frame

        start_pos = frame_num - 1

        # Look for start codons (ATG)
        i = start_pos
        while i < len(seq) - 2:
            codon = seq[i:i+3]

            if codon == 'ATG':
                # Found start codon, look for stop codon
                protein = []
                orf_start = i

                for j in range(i, len(seq) - 2, 3):
                    codon = seq[j:j+3]
                    if len(codon) < 3:
                        break

                    aa = STANDARD_GENETIC_CODE.get(codon, 'X')
                    protein.append(aa)

                    if aa == '*':  # Stop codon
                        # Found complete ORF
                        if len(protein) >= min_length:
                            orfs.append({
                                "frame": frame,
                                "start": orf_start,
                                "end": j + 3,
                                "length": len(protein),
                                "protein_sequence": ''.join(protein),
                                "molecular_weight": self._calculate_mw(''.join(protein)),
                                "has_start_codon": True,
                                "has_stop_codon": True
                            })
                        break

                # Move past this start codon
                i += 3
            else:
                i += 3

        return orfs

    def _calculate_mw(self, protein: str) -> float:
        """
        Calculate approximate molecular weight in Daltons.

        Uses average amino acid weight of 110 Da.
        """
        # Remove stop codons
        protein = protein.replace('*', '')
        return len(protein) * 110.0
