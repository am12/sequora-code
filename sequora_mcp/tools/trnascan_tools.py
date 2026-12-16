"""
tRNAscan-SE tool for tRNA gene prediction.

High-accuracy tRNA detection in genomic sequences.
Website: http://lowelab.ucsc.edu/tRNAscan-SE/
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Dict, List

from sequora_mcp.tools.base import BioinformaticsTool, ToolResult


class tRNAscanTool(BioinformaticsTool):
    """tRNAscan-SE tool for tRNA gene prediction."""

    def __init__(self, use_mock: bool = False):
        super().__init__(use_mock=use_mock)
        self.trnascan_bin = "tRNAscan-SE"

    @property
    def schema(self) -> Dict:
        return {
            "name": "trnascan_se",
            "description": "Predict tRNA genes using tRNAscan-SE. High accuracy for all domains of life.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "sequence": {
                        "type": "string",
                        "description": "Genomic DNA sequence (FASTA format)"
                    },
                    "organism": {
                        "type": "string",
                        "enum": ["bacteria", "archaea", "eukaryote", "general"],
                        "default": "bacteria",
                        "description": "Organism type for search model"
                    },
                    "output_format": {
                        "type": "string",
                        "enum": ["default", "gff", "bed"],
                        "default": "default"
                    }
                },
                "required": ["sequence"]
            }
        }

    def real_execute(self, sequence: str, organism: str = "bacteria",
                     output_format: str = "default", **kwargs) -> ToolResult:
        """Execute tRNAscan-SE."""
        try:
            # Write sequence to file
            with tempfile.NamedTemporaryFile(mode='w', suffix='.fasta', delete=False) as f:
                if not sequence.startswith('>'):
                    f.write(">input_sequence\n")
                f.write(sequence + "\n")
                input_file = f.name

            output_file = tempfile.mktemp(suffix='.out')

            # Build command based on organism
            cmd = [self.trnascan_bin]

            if organism == "bacteria":
                cmd.append("-B")
            elif organism == "archaea":
                cmd.append("-A")
            elif organism == "eukaryote":
                cmd.append("-E")
            # general uses default settings

            if output_format == "gff":
                cmd.append("--gff")
            elif output_format == "bed":
                cmd.append("--bed")

            cmd.extend(["-o", output_file, input_file])

            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=600
            )

            if result.returncode != 0:
                return ToolResult(
                    success=False,
                    data=None,
                    error=f"tRNAscan-SE failed: {result.stderr}"
                )

            # Parse results
            trnas = self._parse_trnascan_output(output_file, output_format)

            return ToolResult(
                success=True,
                data={
                    "trna_genes": trnas,
                    "total_trnas": len(trnas),
                    "organism": organism,
                    "output_file": output_file
                }
            )

        except subprocess.TimeoutExpired:
            return ToolResult(success=False, data=None, error="tRNAscan-SE timed out")
        except Exception as e:
            return ToolResult(success=False, data=None, error=f"tRNAscan-SE failed: {type(e).__name__}: {e}")

    def _parse_trnascan_output(self, output_file: str, output_format: str) -> List[Dict]:
        """Parse tRNAscan-SE output."""
        trnas = []
        with open(output_file) as f:
            for line in f:
                if line.startswith('#') or line.startswith('Sequence') or not line.strip():
                    continue
                parts = line.strip().split()
                if len(parts) >= 5:
                    trnas.append({
                        "seqid": parts[0],
                        "trna_number": int(parts[1]) if parts[1].isdigit() else parts[1],
                        "start": int(parts[2]) if parts[2].isdigit() else None,
                        "end": int(parts[3]) if parts[3].isdigit() else None,
                        "trna_type": parts[4] if len(parts) > 4 else "Unknown"
                    })
        return trnas

    def mock_execute(self, organism: str = "bacteria", **kwargs) -> ToolResult:
        """Mock tRNAscan-SE output."""
        return ToolResult(
            success=True,
            data={
                "trna_genes": [
                    {"seqid": "seq1", "trna_number": 1, "start": 1000, "end": 1072, "trna_type": "Ala"},
                    {"seqid": "seq1", "trna_number": 2, "start": 5000, "end": 5073, "trna_type": "Gly"}
                ],
                "total_trnas": 2,
                "organism": organism,
                "note": "Mock data"
            }
        )
