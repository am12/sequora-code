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

from typing import Dict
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

            clean_seq = sequence.strip().replace(" ", "").replace("\n", "").upper()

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

            analyzed_seq = ProteinAnalysis(clean_seq)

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
