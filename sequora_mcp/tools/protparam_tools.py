"""
ProtParam tool for calculating protein physicochemical properties.

Uses BioPython's ProtParam module to compute:
- Molecular weight
- Theoretical pI (isoelectric point)
- Amino acid composition
- Atomic composition
- Instability index
- Gravy (grand average of hydropathy)
- Aromaticity
- Secondary structure fraction
- Molar extinction coefficient
"""

from typing import Dict, Any
from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class ProtParamTool(BioinformaticsTool):
    """Calculate protein physicochemical properties using BioPython ProtParam."""

    @property
    def schema(self) -> Dict:
        return {
            "name": "calculate_protein_properties",
            "description": (
                "Calculate basic physicochemical properties of a protein sequence using BioPython's ProtParam. "
                "Returns molecular weight, theoretical pI, amino acid composition, instability index, "
                "GRAVY (hydropathy), aromaticity, and predicted secondary structure fractions. "
                "Input must be a valid protein sequence (single-letter amino acid codes)."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Protein sequence (single-letter amino acid codes, e.g., 'MKTAYIAKQR...')"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str) -> ToolResult:
        """
        Calculate protein properties using BioPython ProtParam.

        Args:
            sequence: Protein sequence (amino acid single-letter codes)

        Returns:
            ToolResult with physicochemical properties
        """
        try:
            from Bio.SeqUtils.ProtParam import ProteinAnalysis

            # Clean sequence (remove whitespace, convert to uppercase)
            clean_seq = sequence.strip().replace(" ", "").replace("\n", "").upper()

            # Validate sequence contains only valid amino acids
            valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
            invalid_chars = set(clean_seq) - valid_aa
            if invalid_chars:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"Invalid amino acid characters: {', '.join(sorted(invalid_chars))}"
                )

            if len(clean_seq) == 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error="Empty sequence provided"
                )

            # Create ProteinAnalysis object
            analyzed_seq = ProteinAnalysis(clean_seq)

            # Calculate all properties
            # Using attribute instead of get_amino_acids_percent() to avoid deprecation warning
            try:
                # Try newer attribute-based access (BioPython 1.78+)
                # This returns actual percentages (0-100), not fractions
                aa_percentages = {aa: round(pct, 2) for aa, pct in analyzed_seq.amino_acids_percent.items()}
            except AttributeError:
                # Fall back to method for older versions (returns fractions 0.0-1.0)
                aa_fractions = analyzed_seq.get_amino_acids_percent()
                aa_percentages = {aa: round(frac * 100, 2) for aa, frac in aa_fractions.items()}

            properties = {
                "sequence_length": len(clean_seq),
                "molecular_weight": round(analyzed_seq.molecular_weight(), 2),
                "theoretical_pI": round(analyzed_seq.isoelectric_point(), 2),
                "amino_acid_composition": aa_percentages,
                "atomic_composition": analyzed_seq.count_amino_acids(),
                "instability_index": round(analyzed_seq.instability_index(), 2),
                "gravy": round(analyzed_seq.gravy(), 3),
                "aromaticity": round(analyzed_seq.aromaticity(), 3),
                "secondary_structure_fraction": analyzed_seq.secondary_structure_fraction(),
                "molar_extinction_coefficient": analyzed_seq.molar_extinction_coefficient(),
                "flexibility": analyzed_seq.flexibility()
            }

            # Add interpretation
            properties["interpretation"] = {
                "stability": "Unstable" if properties["instability_index"] > 40 else "Stable",
                "hydropathy": (
                    "Hydrophobic" if properties["gravy"] > 0
                    else "Hydrophilic" if properties["gravy"] < 0
                    else "Neutral"
                ),
                "pI_classification": (
                    "Acidic" if properties["theoretical_pI"] < 7
                    else "Basic" if properties["theoretical_pI"] > 7
                    else "Neutral"
                )
            }

            return ToolResult(
                success=True,
                data=properties,
                metadata={
                    "tool": "BioPython ProtParam",
                    "version": "1.76+",
                    "sequence_length": len(clean_seq)
                }
            )

        except ImportError as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"BioPython not installed or ProtParam module not available: {str(e)}"
            )
        except Exception as e:
            return ToolResult(
                success=False,
                data=None,
                error=f"Failed to calculate protein properties: {str(e)}"
            )

    def mock_execute(self, sequence: str) -> ToolResult:
        """
        Mock execution for testing.

        Args:
            sequence: Protein sequence

        Returns:
            ToolResult with mock protein properties
        """
        # Return realistic mock data
        mock_properties = {
            "sequence_length": len(sequence.strip().replace(" ", "").replace("\n", "")),
            "molecular_weight": 45231.67,
            "theoretical_pI": 6.84,
            "amino_acid_composition": {
                "A": 8.2, "C": 1.5, "D": 5.3, "E": 6.7, "F": 3.9,
                "G": 7.1, "H": 2.4, "I": 5.8, "K": 6.2, "L": 9.8,
                "M": 2.1, "N": 4.3, "P": 5.0, "Q": 3.9, "R": 5.5,
                "S": 7.2, "T": 5.6, "V": 6.8, "W": 1.3, "Y": 3.2
            },
            "atomic_composition": {
                "A": 33, "C": 6, "D": 21, "E": 27, "F": 16,
                "G": 29, "H": 10, "I": 24, "K": 25, "L": 40,
                "M": 9, "N": 18, "P": 20, "Q": 16, "R": 22,
                "S": 29, "T": 23, "V": 28, "W": 5, "Y": 13
            },
            "instability_index": 38.42,
            "gravy": -0.152,
            "aromaticity": 0.084,
            "secondary_structure_fraction": [0.312, 0.423, 0.265],  # helix, turn, sheet
            "molar_extinction_coefficient": [42500, 43000],  # reduced, oxidized
            "flexibility": [1.02, 0.98, 1.05, 0.95, 1.01],  # partial list
            "interpretation": {
                "stability": "Stable",
                "hydropathy": "Hydrophilic",
                "pI_classification": "Acidic"
            }
        }

        return ToolResult(
            success=True,
            data=mock_properties,
            metadata={
                "tool": "BioPython ProtParam (MOCK)",
                "version": "1.76+",
                "sequence_length": len(sequence.strip())
            }
        )
